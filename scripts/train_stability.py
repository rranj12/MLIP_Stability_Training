"""Stage B for our method (and CRMSE): load a Stage A checkpoint, run the loop.

    python scripts/train_stability.py --config configs/margin/aspirin_schnet.yml
    python scripts/train_stability.py --config configs/crmse/base.yml --method crmse \
        --molecule aspirin --model schnet

Writes <results_dir>/<molecule>_<model>_seed<seed>/{ckpt.pt, history.json}.
The loops live in mlipstab.train; the StABlE/MDsim glue is mlipstab.mdsim_backend.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/StABlE-Training"))

from mlipstab.config import load_config  # noqa: E402
from mlipstab.detect import bond_deviation  # noqa: E402
from mlipstab.losses.anchors import make_anchor_fn  # noqa: E402
from mlipstab.mdsim_backend import MDSimBackend  # noqa: E402
from mlipstab.train.crmse_loop import CRMSEConfig, run_crmse  # noqa: E402
from mlipstab.train.stage_b import StageBConfig, run_stage_b  # noqa: E402


def optimizer_summary(optimizer):
    steps = [float(s["step"]) for s in optimizer.state.values() if "step" in s]
    return {"state_count": len(optimizer.state), "step_min": min(steps) if steps else None,
            "step_max": max(steps) if steps else None,
            "learning_rates": [g["lr"] for g in optimizer.param_groups]}


def seed_crmse_buffer(backend, cfg, size):
    """Chains start from a rollout of the pretrained model that is allowed to fail:
    frames up to (and including) each replica's first failure, sampled uniformly."""
    sim, det = cfg["simulate"], cfg["detect"]
    every = sim["check_every_steps"]
    dev = lambda x: bond_deviation(x, backend.bonds, backend.b0) > det["bond_threshold"]
    traj, _ = backend.langevin(backend.sample_train(sim["n_replicas"]),
                               int(round(sim["max_ps"] * 1000 / sim["timestep_fs"])), every, dev, sim)
    if sim.get("guard_before_force"):
        # Guarded trajectories reset before saving. Include the actual first crossing
        # and exclude all saved frames at or after that restart.
        keep = torch.ones(traj.shape[:2], dtype=torch.bool, device=traj.device)
        crossings = []
        for event in backend.last_rollout_events:
            first_reset = (event["step"] + every - 1) // every
            keep[first_reset:, event["replicas"]] = False
            crossings.append(event["x_fail"].to(traj.device))
        pool = torch.cat([traj[keep], *crossings])
    else:
        bad = dev(traj)  # (T, R)
        first = torch.where(bad.any(0), bad.float().argmax(0), torch.tensor(len(traj) - 1, device=bad.device))
        keep = torch.arange(len(traj), device=bad.device)[:, None] <= first[None]
        pool = traj[keep]
    return pool[torch.randint(len(pool), (size,), device=pool.device)].clone()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=["margin", "crmse"], default="margin")
    p.add_argument("--molecule", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--save-cycles", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    for key in ("molecule", "model", "seed"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if cfg.get("localize", {}).get("enabled"):
        raise NotImplementedError("localized energies need per-atom outputs, which StABlE's "
                                  "calculator only provides for GemNet-T")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    backend = MDSimBackend(cfg, cfg["molecule"], cfg["model"], root=ROOT)
    cfg["detect"]["bond_threshold"] = backend.train_threshold(cfg["detect"])  # resolves `auto`
    print(f"Stage B bond threshold: {cfg['detect']['bond_threshold']:.3f} Å")
    optimizer = backend.make_optimizer(cfg)
    initial_optimizer = optimizer_summary(optimizer)
    print(f"Initial optimizer: {initial_optimizer}")
    ef_loss_fn = backend.make_ef_loss_fn(cfg)
    out = ROOT / cfg["results_dir"] / f"{cfg['molecule']}_{cfg['model']}_seed{cfg['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_started.json").write_text(json.dumps({
        "config": cfg, "optimizer": {"source": backend.optimizer_source,
                                      "initial": initial_optimizer},
        "topology": {"bonds": backend.bonds.cpu().tolist(), "b0": backend.b0.cpu().tolist(),
                     "atomic_numbers": backend.data["train"]["z"].tolist()}}, indent=1))

    def save_cycle(history, replay):
        tmp = out / "cycle.tmp"
        torch.save({"state_dict": backend.model.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history, "replay": replay}, tmp)
        tmp.replace(out / f"cycle{len(history)}.pt")
        print(f"Saved cycle {len(history)}", history[-1], flush=True)

    checkpoint = save_cycle if args.save_cycles else None
    if args.method == "crmse":
        ccfg = CRMSEConfig(**cfg["crmse"], temperature=cfg["simulate"]["temperature"])
        buffer = seed_crmse_buffer(backend, cfg, ccfg.buffer_size)
        history = run_crmse(backend.model, optimizer, ccfg, buffer, backend.energy_fn, backend.forces,
                            ef_loss_fn, backend.sample_train, backend.val_force_mae_fn, checkpoint=checkpoint)
        used = dataclasses.asdict(ccfg)
    else:
        scfg = StageBConfig(**{**cfg["stage_b"], "device": str(backend.device)})
        obs_fn = None
        if scfg.obs_ratio > 0:  # option 2: StABlE's h(r) term; reference = training frames, as StABlE
            from mlipstab.losses.observable import frame_hr, hr_surrogate
            from mlipstab.units import kT
            train = backend.frames("train")
            g_ref = torch.cat([frame_hr(c) for c in train.split(1000)]).mean(0)

            def obs_fn(model, batch_size):
                pool = backend.stable_samples
                x = pool[torch.randint(len(pool), (batch_size,), device=pool.device)].to(backend.device)
                return hr_surrogate(backend.energy_fn, model, x, g_ref, kT(scfg.temperature))
        history = run_stage_b(
            backend.model, optimizer, scfg,
            simulate_fn=backend.make_simulate_fn(cfg, progress_dir=out / "rollouts"), energy_fn=backend.energy_fn,
            ef_loss_fn=ef_loss_fn, val_force_mae_fn=backend.val_force_mae_fn,
            anchor_fn=make_anchor_fn(scfg.anchor, backend.bonds, backend.b0, backend.frames("train")),
            bonds=backend.bonds, b0=backend.b0, obs_fn=obs_fn, checkpoint=checkpoint)
        used = dataclasses.asdict(scfg)

    backend.save(out / "ckpt.pt")
    report = {"config": cfg, "resolved": used, "history": history}
    report["optimizer"] = {"source": backend.optimizer_source, "initial": initial_optimizer,
                           "final": optimizer_summary(optimizer)}
    if args.method == "margin":
        planned = scfg.n_cycles * scfg.steps_per_cycle
        retained = sum(r["steps"] for r in history if not r.get("guardrail_tripped"))
        report["budget"] = {"planned_updates": planned,
                            "attempted_updates": sum(r["steps"] for r in history),
                            "retained_updates": retained, "complete": retained == planned}
    (out / "history.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
