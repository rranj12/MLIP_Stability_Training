"""Resolve and run Fu MD17 SchNet comparisons. See docs/schnet_comparisons.md."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from sweep_lambda import ROOT, _merge, load_config, load_sweep, sh, system_overrides

STABLE = ROOT / "third_party/StABlE-Training"
METHODS = ("stageA", "control", "roam", "plus", "stable", "crmse")


def configs(method, molecule, seed, out, step_size):
    sweep = load_sweep(ROOT / f"configs/sweep/schnet_nh_{molecule}.yml")
    system = sweep["systems"][f"{molecule}_schnet"]
    common = system_overrides(system, seed)
    tuning = system["select_eval"]
    evaluation = _merge(load_config(tuning["config"]), _merge(tuning["overrides"], common))
    train = system["train"]
    cfg = _merge(load_config(train["config"]), _merge(train["overrides"], common))
    cfg.update(molecule=molecule, model="schnet", seed=seed, results_dir=str(out))
    budget = cfg["stage_b"]
    if method == "stageA":
        return None, evaluation
    if method == "stable":
        stable = load_config(STABLE / "configs/stable_training/md17/train.yml")
        sim = cfg["simulate"]
        stable.update(src=str(out / "data"), molecule=molecule, model="schnet", seed=seed,
                      size=cfg["data"]["size"], model_dir=str(ROOT / common["pretrained"]["dir"]),
                      log_dir=str(out), temperature=sim["temperature"], timestep=sim["timestep_fs"],
                      n_replicas=sim["n_replicas"], integrator=sim["integrator"],
                      grad_clip_norm_threshold=budget["grad_clip"])
        return stable, evaluation
    if method != "plus":
        cfg["detect"].pop("pair_margin", None)
    if method == "crmse":
        crmse = load_config(ROOT / "configs/crmse/base.yml")["crmse"]
        crmse.update(batch_size=budget["batch_labeled"], epochs=budget["n_cycles"],
                     steps_per_epoch=budget["steps_per_cycle"], grad_clip=budget["grad_clip"],
                     step_size=step_size, log_every=1)
        cfg["crmse"] = crmse
        del cfg["stage_b"]
    else:
        budget["lam"] = 0.0 if method == "control" else 0.003
    return cfg, evaluation


def run_training(method, cfg, out):
    config_path = out / "train.yml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if method == "stable":
        from stable_from_margin import build_data
        build_data(cfg["molecule"], Path(cfg["src"]))
        # StABlE's CLI default overrides the YAML seed, so set both.
        subprocess.run([sys.executable, ROOT / "scripts/stable_from_margin.py", "--run-stable",
                        "--config-yml", config_path, "--seed", str(cfg["seed"])],
                       cwd=STABLE, check=True)
        checkpoints = list(out.glob("stable_training_results/*/*cycle*.pt"))
        if not checkpoints:
            raise RuntimeError("StABlE produced no learning checkpoint. Check trigger logs.")
        return max(checkpoints, key=lambda p: p.stat().st_mtime_ns)
    trainer = "crmse" if method == "crmse" else "margin"
    sh(sys.executable, "scripts/train_stability.py", "--method", trainer, "--config", config_path,
       "--save-cycles")
    run = out / f"{cfg['molecule']}_schnet_seed{cfg['seed']}"
    history = json.loads((run / "history.json").read_text())
    if "budget" in history and not history["budget"]["complete"]:
        raise RuntimeError("Stage B guardrail aborted the matched budget")
    return run / "ckpt.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check", "train", "tune", "accuracy"])
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--molecule", choices=["aspirin", "naphthalene"], default="aspirin")
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--tag", default="nh1")
    parser.add_argument("--step-size", type=float, help="CRMSE ULA step in A^2/eV")
    args = parser.parse_args()
    if not args.tag.isalnum():
        parser.error("use an alphanumeric run tag")
    if args.step_size is not None and (args.method != "crmse" or not math.isfinite(args.step_size)
                                       or args.step_size <= 0):
        parser.error("--step-size must be positive and finite, for CRMSE only")
    method, molecule, seed = args.method, args.molecule, args.seed
    if method == "crmse" and args.action == "train" and args.step_size is None:
        parser.error("specify a calibrated CRMSE --step-size in A^2/eV")
    tag = f"comparisons/{args.tag}/{molecule}/{method}/seed{seed}"
    out = ROOT / "results" / tag
    train, evaluation = configs(method, molecule, seed, out, args.step_size)
    stage_a = ROOT / evaluation["pretrained"]["dir"] / "schnet" / f"md17-{molecule}_10k_schnet/checkpoints"
    source = stage_a / "best_checkpoint.pt"
    checkpoint = out / "final.pt" if train else None
    if args.action == "plan":
        print(yaml.safe_dump({"source": str(source), "output": str(out), "train": train,
                              "tune": evaluation}, sort_keys=False))
        return

    if (stage_a / "best_training_checkpoint.pt").exists():
        raise RuntimeError("Expected Fu best_checkpoint.pt only. Resolve competing training weights.")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if load_config(stage_a / "config.yml")["seed"] != seed:
        raise ValueError(f"Wrong Stage A seed in {stage_a}")
    if args.action == "train":
        if train is None:
            parser.error("Stage A is frozen. Use check, tune or accuracy.")
        out.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        weights = run_training(method, train, out)
        summary = {"method": method, "source_sha256": digest, "weights": str(weights),
                   "elapsed_s": time.monotonic() - start}
        (out / "run.json").write_text(json.dumps(summary, indent=2))
        shutil.copyfile(weights, out / "pending.pt")
        (out / "pending.pt").replace(checkpoint)
        return

    if args.action != "check" and checkpoint:
        if json.loads((out / "run.json").read_text())["source_sha256"] != digest:
            raise ValueError("Stage A weights changed since training")
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
    if args.action == "tune":
        out.mkdir(parents=True, exist_ok=True)
        config_path = out / "tune.yml"
        config_path.write_text(yaml.safe_dump(evaluation))
        sh(sys.executable, "scripts/evaluate.py", "--config", config_path, "--tag", tag,
           "--model", "schnet", "--seed", seed, "--molecule", molecule,
           *(["--checkpoint", checkpoint] if checkpoint else []))
        return

    from mlipstab.mdsim_backend import MDSimBackend
    from mlipstab.units import EV_TO_KCAL_MOL
    backend = MDSimBackend(evaluation, molecule, "schnet", ROOT,
                           checkpoint if args.action == "accuracy" else None)
    if args.action == "check":
        sizes = {s: len(backend.data[s]["R"]) for s in ("train", "val", "test", "tune")}
        if sizes != dict(train=9500, val=500, test=10000, tune=1000):
            raise ValueError(sizes)
        print(source, digest, sizes, "validation MAE (eV, eV/A)", backend.errors("val"))
        if method == "crmse" and args.step_size is not None:
            import torch
            from mlipstab.losses.crmse import ula_step
            from mlipstab.units import kT
            torch.manual_seed(seed)
            x0 = x = backend.sample_train(32)
            for _ in range(train["crmse"]["ula_steps_per_epoch"]):
                x = ula_step(x, None, args.step_size, 1 / kT(train["simulate"]["temperature"]),
                             force_fn=backend.forces)
                if not torch.isfinite(x).all():
                    raise ValueError("Non-finite ULA chain")
            print("Per-atom displacement (A), mean/max", (x - x0).norm(dim=-1).mean().item(),
                  (x - x0).norm(dim=-1).max().item())
        return
    energy, force = backend.errors("test")
    metrics = {"energy_mae_kcal_mol": energy * EV_TO_KCAL_MOL,
               "force_mae_kcal_mol_A": force * EV_TO_KCAL_MOL, "source_sha256": digest}
    out.mkdir(parents=True, exist_ok=True)
    (out / "accuracy.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
