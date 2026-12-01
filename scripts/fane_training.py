"""Epoch-boundary continuation of the pinned MDsim trainer; no cloud calls here.

The upstream loop, loss and optimizer are unchanged. A scheduler hook saves AFTER
validation/scheduling, with RNG state and elapsed time absent from upstream saves.
Only these complete-epoch checkpoints are accepted for continuation.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

COMMIT = "61ca2cfba373fd374343592556789fa30fbe3b56"
TRAINER_SHA256 = "e81377f3e08243c55176c2a6b40e2956ed9da6b6759d630ef1b865d5b46ab2a7"
RUN = Path("/vol/results/reproduce/fane_gemnet_t_naphthalene/full_seed0")
MAX_BUDGET_S = 7 * 86400
SEGMENT_S = 23 * 3600


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def reserve_segment(ledger, expected_segment):
    """Charge the full allocation first: a killed container cannot reset its budget."""
    if ledger["next_segment"] != expected_segment:
        raise ValueError("Stale or duplicate segment request")
    remaining = ledger["budget_s"] - ledger["charged_s"]
    # Do not allocate a GPU for a fragment unlikely to finish an epoch.
    if remaining < ledger.get("epoch_allowance_s", 3600) + 300:
        return None
    allocation = min(SEGMENT_S, remaining)
    ledger["charged_s"] += allocation
    ledger["next_segment"] += 1
    ledger["status"] = "running"
    return allocation


def settle_segment(ledger, allocation, elapsed):
    # Failed/unknown segments retain their full reservation instead.
    ledger["charged_s"] += elapsed - allocation


def rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


class SegmentFinished(Exception):
    pass


def run_epochs(trainer, run_dir, identity, deadline, resume=None):
    """Run the native loop, checkpoint/stop only after its epoch scheduler step."""
    import torch

    run_dir = Path(run_dir)
    checkpoints = Path(trainer.config["cmd"]["checkpoint_dir"])
    steps_per_epoch = len(trainer.train_loader)
    state = {"epoch": 0, "step": 0, "elapsed_s": 0., "best": None,
             "epoch_allowance_s": 3600., "identity": identity}
    if resume is not None:
        saved = torch.load(resume, map_location="cpu")
        state = saved["continuation"]
        if state["identity"] != identity or saved["step"] % steps_per_epoch:
            raise ValueError("Resume requires matching config/source and a complete epoch")
        trainer.load_checkpoint(str(resume))
        restore_rng(saved["rng"])
        if trainer.step != state["step"] or trainer.elapsed != state["elapsed_s"]:
            raise ValueError("Checkpoint progress metadata disagrees")

    def stop_reason():
        if trainer.scheduler.get_lr() <= trainer.early_stopping_lr:
            return "lr_floor"
        if trainer.step >= steps_per_epoch * trainer.config["optim"]["max_epochs"]:
            return "max_epochs"
        if state["elapsed_s"] >= trainer.early_stopping_time:
            return "training_time_limit"
        if time.monotonic() + state["epoch_allowance_s"] + 120 >= deadline:
            return "segment_complete"
        return None

    latest_metrics = {}
    native_update = trainer.update_best
    native_scheduler_step = trainer.scheduler.step
    previous = time.monotonic()

    def update_best(primary_metric, val_metrics, **kwargs):
        if primary_metric != "forces_mae":
            raise ValueError("This run selects checkpoints by validation forces_mae")
        metric = float(val_metrics[primary_metric]["metric"])
        if not math.isfinite(metric):
            raise ValueError("Nonfinite validation force MAE")
        latest_metrics.clear()
        latest_metrics.update(val_metrics)
        # Retain upstream artifacts/behavior; select our true best independently.
        native_update(primary_metric, val_metrics, **kwargs)

    def scheduler_step(*args, **kwargs):
        nonlocal previous, state
        native_scheduler_step(*args, **kwargs)
        if trainer.step % steps_per_epoch or not latest_metrics:
            raise ValueError("Expected one validation/scheduler step per complete epoch")
        now = time.monotonic()
        epoch_s = now - previous
        elapsed = state["elapsed_s"] + epoch_s
        epoch = trainer.step // steps_per_epoch
        epoch_dir = checkpoints / f"epoch{epoch:04d}"
        epoch_dir.mkdir(exist_ok=True)
        raw_path, ema_path = epoch_dir / "resume.pt", epoch_dir / "ema.pt"
        metric = float(latest_metrics["forces_mae"]["metric"])
        best = state["best"]
        if best is None or metric < best["force_mae_eV_A"]:
            best = {"epoch": epoch, "force_mae_eV_A": metric,
                    "ema": str(ema_path), "raw": str(raw_path)}
        state = {"epoch": epoch, "step": trainer.step, "elapsed_s": elapsed,
                 "epoch_allowance_s": max(3600., epoch_s * 1.5),
                 "best": best, "identity": identity,
                 "resume": str(raw_path), "lr": trainer.scheduler.get_lr()}
        # Native save supplies raw optimizer/scheduler/EMA/normalizer/AMP payload.
        relative = str(raw_path.relative_to(checkpoints)) + ".tmp"
        trainer.save(metrics=latest_metrics, checkpoint_file=relative, training_state=True)
        payload = torch.load(str(raw_path) + ".tmp", map_location="cpu")
        payload.update(elapsed=elapsed, rng=rng_state(), continuation=state)
        torch.save(payload, str(raw_path) + ".tmp")
        os.replace(str(raw_path) + ".tmp", raw_path)
        trainer.save(metrics=latest_metrics,
                     checkpoint_file=str(ema_path.relative_to(checkpoints)) + ".tmp",
                     training_state=False)
        os.replace(str(ema_path) + ".tmp", ema_path)
        # Publish only after both raw and EMA files are complete. Crash recovery
        # uses this pointer, never upstream's pre-scheduler checkpoint.pt.
        write_json(run_dir / "progress.json", state)
        print(json.dumps({"epoch": epoch, "force_mae_eV_A": metric,
                          "lr": state["lr"], "elapsed_s": elapsed}), flush=True)
        previous = now  # Charge checkpoint-writing time to the following epoch.
        reason = stop_reason()
        if reason:
            state["stop_reason"] = reason
            raise SegmentFinished

    trainer.update_best = update_best
    trainer.scheduler.step = scheduler_step
    try:
        reason = stop_reason()
        if reason:
            state["stop_reason"] = reason
        else:
            try:
                trainer.train(disable_eval_tqdm=True)
            except SegmentFinished:
                pass
            if "stop_reason" not in state:
                if trainer.elapsed >= trainer.early_stopping_time:
                    state["stop_reason"] = "training_time_limit"
                else:
                    raise RuntimeError("Upstream training returned without a recognized stop condition")
    finally:
        trainer.update_best = native_update
        trainer.scheduler.step = native_scheduler_step
        for name in ("train_dataset", "val_dataset", "test_dataset"):
            dataset = getattr(trainer, name, None)
            if dataset is not None:
                dataset.close_db()
    write_json(run_dir / "segment_result.json", state)
    return state


def preflight(root, config_path):
    import yaml
    root, config_path = Path(root), Path(config_path)
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError("Unexpected MDsim revision")
    if hashlib.sha256((root / "mdsim/trainers/trainer.py").read_bytes()).hexdigest() != TRAINER_SHA256:
        raise ValueError("Pinned trainer was modified; review hook compatibility")
    config = yaml.safe_load(config_path.read_text())
    optim = config["optim"]
    if (optim["batch_size"] != 1 or optim["scheduler"] != "ReduceLROnPlateau"
            or optim["max_epochs"] != 2000 or optim.get("eval_every") is not None
            or optim["early_stopping_time"] != MAX_BUDGET_S):
        raise ValueError("Unexpected full-run training protocol")
    scale = root / config["model"]["scale_file"]
    scale_hash = hashlib.sha256(scale.read_bytes()).hexdigest()
    if scale_hash != "b237f00f7c79ac3a24483af9dea5a08362b2852fc398b9feabcbaa75aefb6ced":
        raise ValueError("Unexpected GemNet scale factors")
    identity = {"source_commit": actual, "trainer_sha256": TRAINER_SHA256,
                "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "scale_sha256": scale_hash, "seed": 0,
                "continuation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return config, identity


def train_segment(args):
    import yaml
    started = time.monotonic()
    config, identity = preflight(args.upstream, args.config)
    prepared = json.loads((args.run_dir / "provenance.json").read_text())
    if prepared != identity:
        raise ValueError("Run source/config changed since preparation")
    os.chdir(args.upstream)
    import sys
    sys.path.insert(0, str(args.upstream))
    from mdsim.common.registry import registry
    from mdsim.common.utils import compose_data_cfg, setup_imports, setup_logging
    setup_logging()
    setup_imports()
    train_data = compose_data_cfg(config["dataset"])
    config.update(dataset=[train_data, {"src": str(Path(train_data["src"]).parent / "val")}],
                  seed=0, local_rank=0, run_dir=str(args.run_dir), identifier="seed0")
    trainer = registry.get_trainer_class("trainer")(
        task=config["task"], model=copy.deepcopy(config["model"]), dataset=config["dataset"],
        optimizer=config["optim"], identifier="seed0", run_dir=str(args.run_dir),
        print_every=200, seed=0, logger=config["logger"], local_rank=0)
    if trainer.cpu:
        raise RuntimeError("Full training requires CUDA; refusing an accidental CPU run")
    if len(trainer.train_loader) != 9499 or len(trainer.val_loader) != 499:
        raise ValueError("Unexpected upstream loader lengths")
    checkpoint_dir = Path(trainer.config["cmd"]["checkpoint_dir"])
    (checkpoint_dir / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    progress_path = args.run_dir / "progress.json"
    resume = json.loads(progress_path.read_text())["resume"] if progress_path.exists() else None
    run_epochs(trainer, args.run_dir, identity, started + args.seconds, resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("/opt/MDsim"))
    parser.add_argument("--config", type=Path, default=Path("/opt/train.yml"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        print(json.dumps(preflight(args.upstream, args.config)[1], indent=2))
    elif args.seconds is None or not 0 < args.seconds <= SEGMENT_S:
        parser.error("--seconds must be positive and at most 23 hours")
    else:
        train_segment(args)
