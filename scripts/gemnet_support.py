"""Freeze one completed/paused GemNet Stage A run and prepare an Option 1 campaign.

Preparation performs no MD or training. Use cloud/modal/gemnet_support.py for execution.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mlipstab.config import _merge, load_config
from mlipstab.data.bonds import bond_list, nonbonded_floor
from mlipstab.data.tune import used_by_positions
from mlipstab.detect import bond_deviation, nonbonded_collision, out_of_support, pair_range
from sweep_lambda import ckpt_path, load_sweep, lock_final, prepare_tune, split_dir, system_overrides

TEMPLATE = ROOT / "configs/sweep/gemnet_support.yml"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def campaign_dir(attempt):
    if not attempt or Path(attempt).name != attempt or attempt in (".", ".."):
        raise ValueError("attempt must be a single directory name")
    return ROOT / "results/gemnet_support" / attempt


def snapshot(run, destination, scale):
    ledger = json.loads((run / "budget.json").read_text())
    if ledger["status"] not in ("completed", "budget_exhausted", "paused"):
        raise ValueError("Finish or pause pretraining before freezing Stage A")
    progress = json.loads((run / "progress.json").read_text())
    source = Path(progress["best"]["ema"])
    cfg = yaml.safe_load((source.parent.parent / "config.yml").read_text())
    if cfg["seed"] != 0 or cfg["model"]["name"] != "gemnet_t":
        raise ValueError("This campaign expects the existing GemNet-T seed-0 run")
    if sha256(scale) != progress["identity"]["scale_sha256"]:
        raise ValueError("GemNet scale file differs from pretraining")
    checkpoints = destination / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, checkpoints / "best_checkpoint.pt")
    shutil.copyfile(scale, checkpoints / "scale.json")
    cfg["model"]["scale_file"] = str((checkpoints / "scale.json").resolve())
    cfg["run_dir"] = str(destination.resolve())
    (checkpoints / "config.yml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return {"training_status": ledger["status"], "best": progress["best"],
            "identity": progress["identity"], "weights_sha256": sha256(source),
            "model_dir": str(destination.resolve()), "optimizer": "fresh AdamW from EMA weights"}


def audit_data(system, out):
    """Verify split separation and zero false alarms on train/val/tune, without tuning on test."""
    base = split_dir(system)
    raw_path = ROOT / system["tune_split"]["backfill"]["path"].format(molecule=system["molecule"])
    raw = np.load(raw_path)
    data = {s: dict(np.load(base / s / "nequip_npz.npz")) for s in ("train", "val", "test", "tune")}
    indices = {s: used_by_positions(raw["R"], [d["R"]]) for s, d in data.items()}
    for s, idx in indices.items():
        if len(idx) != len(data[s]["R"]):
            raise ValueError(f"Duplicate frames in {s}")
    joined = np.concatenate(list(indices.values()))
    if len(np.unique(joined)) != len(joined):
        raise ValueError("Overlapping train/val/test/tune frames")
    np.savez(out / "split_indices.npz", **indices)  # raw-frame membership per split
    train = torch.tensor(data["train"]["R"], dtype=torch.float32)
    det = _merge(load_config(system["train"]["config"]), system["train"]["overrides"])["detect"]
    bonds, b0 = bond_list(data["train"]["z"], data["train"]["R"], det["bond_scale"])
    bonds, b0 = torch.tensor(bonds), torch.tensor(b0, dtype=torch.float32)
    threshold = (bond_deviation(train, bonds, b0).max().item() + det["auto_margin"]
                 if det["bond_threshold"] == "auto" else float(det["bond_threshold"]))
    lo, hi = pair_range(train)
    pairs, floor = nonbonded_floor(data["train"]["R"], bonds.numpy(), tol=0.5)
    pairs, floor = torch.tensor(pairs), torch.tensor(floor, dtype=torch.float32)
    counts = {}
    for s in ("train", "val", "tune"):
        x = torch.tensor(data[s]["R"], dtype=torch.float32)
        training = (bond_deviation(x, bonds, b0) > threshold) | out_of_support(x, lo, hi, det["pair_margin"])
        scoring = ((bond_deviation(x, bonds, b0) > 0.5) | nonbonded_collision(x, pairs, floor)
                   | out_of_support(x, lo, hi, 0.5))
        counts[s] = {"frames": len(x), "training_failures": int(training.sum()),
                     "selection_failures": int(scoring.sum())}
    report = {"training_bond_threshold_A": threshold, "training_pair_margin_A": det["pair_margin"],
              "counts": counts, "raw_sha256": sha256(raw_path),
              "split_sha256": {s: sha256(base / s / "nequip_npz.npz") for s in data},
              "test_use": "split-overlap audit only; no test-based buffer or lambda selection"}
    (out / "detector_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(r["training_failures"] or r["selection_failures"] for r in counts.values()):
        raise ValueError("Detector flags real train/val/tune frames; inspect detector_audit.json before proceeding")
    return report


def prepare(molecule, attempt, template=None):
    out = campaign_dir(attempt)
    out.mkdir(parents=True, exist_ok=False)  # every attempt has its own immutable snapshot and outputs
    run = ROOT / f"results/reproduce/fane_gemnet_t_{molecule}/full_seed0"
    model_dir = out / f"stage_a/gemnet_t/md17-{molecule}_10k_gemnet_t"
    frozen = snapshot(run, model_dir, ROOT / "third_party/StABlE-Training/configs/pretraining/md17/gemnet-T-scale.json")
    # Freeze resolved defaults, so later template edits cannot silently alter the experiment.
    cfg = load_config(ROOT / template if template else TEMPLATE)
    cfg["name"] = "sweep"
    cfg["results_dir"] = str(out.relative_to(ROOT))
    cfg["systems"] = [{"molecule": molecule, "model": "gemnet_t"}]
    cfg["defaults"]["pretrained_dir"] = str((out / "stage_a").relative_to(ROOT))
    cfg_path = out / "sweep.yml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    system = load_sweep(cfg_path)["systems"][f"{molecule}_gemnet_t"]
    raw_path = ROOT / system["tune_split"]["backfill"]["path"].format(molecule=molecule)
    existing_raw = raw_path.parent / molecule / raw_path.name
    if not raw_path.exists() and existing_raw.exists():
        shutil.copyfile(existing_raw, raw_path)
    prepare_tune(system)
    audit = audit_data(system, out)
    replicas = load_config(ROOT / "configs/reproduce/fane_gemnet_t_naphthalene/protocol.yml")["evaluation"]["replicas"]
    manifest = {"molecule": molecule, "model_seed": 0, "stage_a": frozen, "replicas": replicas,
                "sweep_config": str(cfg_path), "detector_audit": audit,
                "git_commit": os.environ.get("MLIP_SOURCE_COMMIT") or subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                                  [*sorted((ROOT / "src/mlipstab").rglob("*.py")),
                                   *sorted((ROOT / "scripts").glob("*.py"))]},
                "config_sha256": sha256(cfg_path)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_campaign(attempt):
    out = campaign_dir(attempt)
    manifest = json.loads((out / "manifest.json").read_text())
    if sha256(out / "sweep.yml") != manifest["config_sha256"]:
        raise ValueError("Sweep config changed; prepare a new attempt")
    checkpoint = Path(manifest["stage_a"]["model_dir"]) / "checkpoints/best_checkpoint.pt"
    if sha256(checkpoint) != manifest["stage_a"]["weights_sha256"]:
        raise ValueError("Frozen Stage A weights changed")
    return out, manifest, load_sweep(out / "sweep.yml")


def smoke_configs(attempt):
    """Paired, tiny runs test the backend and unchanged margin loop before a costly sweep."""
    out, manifest, cfg = load_campaign(attempt)
    s = cfg["systems"][f"{manifest['molecule']}_gemnet_t"]
    paths = []
    for lam in (0, 0.1):
        body = _merge(s["train"]["overrides"], {
            **system_overrides(s, 0), "seed": 0, "model": "gemnet_t", "molecule": s["molecule"],
            "simulate": {"n_replicas": 2, "max_ps": 0.1},
            "stage_b": {"n_cycles": 1, "steps_per_cycle": 5, "batch_labeled": 1, "batch_pairs": 1, "lam": lam},
            "results_dir": str((out / f"smoke/lam{lam:g}").relative_to(ROOT))})
        path = out / f"smoke_lam{lam:g}.yml"
        path.write_text(yaml.safe_dump({"includes": [s["train"]["config"]], **body}))
        paths.append(path)
    return paths


def verify_backend(attempt):
    """Check the Stage B loader against pinned MDsim on five tune starts."""
    from mlipstab.mdsim_backend import MDSimBackend
    from mlipstab.losses.margin import margin_loss
    from mlipstab.units import kT

    out, manifest, cfg = load_campaign(attempt)
    s = cfg["systems"][f"{manifest['molecule']}_gemnet_t"]
    config = _merge(load_config(s["train"]["config"]), s["train"]["overrides"])
    config = _merge(config, system_overrides(s, 0))
    backend = MDSimBackend(config, s["molecule"], "gemnet_t", root=ROOT)
    reference = np.load(out / "pinned_tune_forces.npy")
    forces = backend.forces(backend.frames("tune")[:5]).cpu().numpy()
    np.testing.assert_allclose(forces, reference, atol=1e-4, rtol=5e-3)
    differences = np.abs(forces - reference).max(axis=(1, 2)).tolist()
    e_mae, f_mae = backend.errors("val", batch_size=8)
    # Exercise the margin gradient even if the short smoke rollout finds no failures.
    anchor = backend.frames("train")[:1].clone()
    bad = anchor.clone()
    bad[:, 0, 0] += 1.0
    e_bad, e_anchor = backend.energy_fn(backend.model, bad), backend.energy_fn(backend.model, anchor)
    # Keep the diagnostic out of softplus saturation; production still uses 10 kT.
    loss = margin_loss(e_bad, e_anchor, (e_bad - e_anchor).detach() + 10 * kT(500), kT(500))
    grads = torch.autograd.grad(loss, [p for p in backend.model.parameters() if p.requires_grad], allow_unused=True)
    norm = sum(g.square().sum().item() for g in grads if g is not None) ** 0.5
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Synthetic margin gradient is nonfinite or zero; inspect before sweeping")
    report = {"start_force_max_abs_difference_eV_A": differences,
              "validation_force_mae_eV_A": f_mae, "validation_energy_mae_eV": e_mae,
              "synthetic_margin_gradient_norm": norm}
    # Estimate rollout time using the actual campaign batch sizes before long jobs start.
    report["force_call_seconds"] = {}
    for batch in (32, 64):
        x = backend.frames("tune")[:batch]
        backend.forces(x)
        torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(10):
            backend.forces(x)
        torch.cuda.synchronize()
        report["force_call_seconds"][str(batch)] = (time.monotonic() - started) / 10
    report["md_step_seconds"] = {}
    for batch in (32, 64):
        x = backend.frames("tune")[:batch]
        started = time.monotonic()
        backend.langevin(x, 200, 100, lambda positions: torch.zeros(
            len(positions), dtype=torch.bool, device=positions.device), config["simulate"])
        torch.cuda.synchronize()
        report["md_step_seconds"][str(batch)] = (time.monotonic() - started) / 200
    (out / "backend_check.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def validate_smoke(attempt):
    out, manifest, _ = load_campaign(attempt)
    for lam in (0, 0.1):
        history = json.loads((out / f"smoke/lam{lam:g}/{manifest['molecule']}_gemnet_t_seed0/history.json").read_text())
        if not history["budget"]["complete"] or any(r.get("guardrail_tripped") for r in history["history"]):
            raise ValueError(f"Smoke lambda={lam} failed the update budget or force-accuracy guardrail")
    (out / "smoke_passed.json").write_text(json.dumps({"lambdas": [0, 0.1], "updates_per_arm": 5}) + "\n")


def final_accuracy(attempt):
    """Full test accuracy, only after the tune selection has been locked."""
    from mlipstab.mdsim_backend import MDSimBackend

    out, manifest, cfg = load_campaign(attempt)
    sid = f"{manifest['molecule']}_gemnet_t"
    chosen = lock_final(cfg, include_control=True)[sid]
    system = cfg["systems"][sid]
    config = _merge(load_config(system["train"]["config"]), system["train"]["overrides"])
    config = _merge(config, system_overrides(system, 0))
    report = {}
    for lam in (None, *sorted({0., chosen})):
        weights = ckpt_path(cfg, system, lam, 0) if lam is not None else None
        backend = MDSimBackend(config, system["molecule"], "gemnet_t", root=ROOT, checkpoint=weights)
        e_mae, f_mae = backend.errors("test", batch_size=8)
        tag = "stageA" if lam is None else f"lam{lam:g}"
        report[tag] = {"energy_mae_eV": e_mae, "force_mae_eV_A": f_mae,
                       "frames": len(backend.data["test"]["R"])}
        del backend
    (out / "final_accuracy.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecule", required=True, choices=("naphthalene", "aspirin"))
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--template", help="sweep template relative to the repository root")
    args = parser.parse_args()
    print(json.dumps(prepare(args.molecule, args.attempt, args.template), indent=2))
