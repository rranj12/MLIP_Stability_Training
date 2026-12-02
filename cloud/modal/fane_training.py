"""Full GemNet original-MD17 baseline (naphthalene or aspirin). Importing this file launches nothing.

Future launch: modal run --detach cloud/modal/fane_training.py::main --budget-hours 168
Explicit recovery: same command with --resume (budget cannot increase).
Evaluation is a separate entrypoint and is never started by training.
"""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import modal

from cloud.modal.fane_pilot import LOCAL, PYTHON, image as pilot_image, volume
from scripts.fane_training import RUN, MAX_BUDGET_S, SEGMENT_S, reserve_segment, settle_segment, write_json

image = (pilot_image
         # Modal's file entrypoint is mounted flat under /root. Explicitly ship
         # the two namespace-package imports used by the host-side functions.
         .add_local_file(LOCAL / "cloud/modal/fane_pilot.py", "/root/cloud/modal/fane_pilot.py")
         .add_local_file(LOCAL / "scripts/fane_training.py", "/root/scripts/fane_training.py")
         .add_local_file(LOCAL / "scripts/fane_training.py", "/opt/fane_training.py")
         .add_local_file(LOCAL / "scripts/fane_prepare_aspirin.py", "/opt/fane_prepare_aspirin.py")
         .add_local_file(LOCAL / "configs/reproduce/fane_gemnet_t_aspirin/train.yml",
                         "/opt/train_aspirin.yml")
         .add_local_file(LOCAL / "scripts/fane_diagnostics.py", "/opt/fane_diagnostics.py")
         .add_local_file(LOCAL / "scripts/fane_evaluate.py", "/opt/fane_evaluate.py")
         .add_local_dir(LOCAL / "src/mlipstab", "/opt/mlipstab"))
app = modal.App("fane-gemnet-md17-full", image=image)


def run_paths(molecule):
    if molecule == "naphthalene":
        return RUN, Path("/opt/train.yml")
    if molecule == "aspirin":
        return Path("/vol/results/reproduce/fane_gemnet_t_aspirin/full_seed0"), Path("/opt/train_aspirin.yml")
    raise ValueError("molecule must be naphthalene or aspirin")


@app.function(volumes={"/vol": volume}, timeout=10800, cpu=4, memory=16384, retries=0,
              max_containers=1)
def prepare_run(budget_s: float, resume: bool, molecule: str = "naphthalene"):
    run, config = run_paths(molecule)
    if not 7200 <= budget_s <= MAX_BUDGET_S:
        raise ValueError("Choose an explicit budget between 2 and 168 GPU hours")
    volume.reload()
    if resume:
        ledger = json.loads((run / "budget.json").read_text())
        if budget_s != ledger["budget_s"]:
            raise ValueError("Resume must retain the original cumulative budget")
        if ledger["status"] in ("completed", "budget_exhausted"):
            raise ValueError("This run has stopped; no further training will be scheduled")
        return ledger["next_segment"]
    if run.exists():
        raise FileExistsError(f"Run exists: {run}; use --resume to recover it")
    check = [PYTHON, "/opt/fane_training.py", "--config", str(config), "--check-only"]
    provenance = subprocess.check_output(check, text=True)
    if molecule == "aspirin":
        subprocess.run([PYTHON, "/opt/fane_prepare_aspirin.py"], check=True)
        run.mkdir(parents=True)
    else:
        subprocess.run([PYTHON, "-c",
                        "from pathlib import Path; from fane_diagnostics import prepare_threshold; "
                        "data = Path('/vol/data/forces_not_enough/md17/naphthalene/10k'); "
                        "assert (data.parent / 'md17_naphthalene.npz').exists(); "
                        f"prepare_threshold(data, Path({str(run)!r}) / 'diagnostics')"],
                       cwd="/opt", check=True)
    write_json(run / "provenance.json", json.loads(provenance))
    (run / "pip_freeze.txt").write_text(subprocess.check_output([PYTHON, "-m", "pip", "freeze"], text=True))
    write_json(run / "budget.json", {"budget_s": budget_s, "charged_s": 0.,
                                    "next_segment": 0, "status": "prepared"})
    volume.commit()
    return 0


@app.function(volumes={"/vol": volume}, timeout=600, cpu=2, memory=4096,
              retries=0, max_containers=1)
def extend_run(additional_s: float, expected_epoch: int, molecule: str):
    """Add an explicitly authorized allocation to a budget-stopped run."""
    run, config = run_paths(molecule)
    volume.reload()
    ledger = json.loads((run / "budget.json").read_text())
    progress = json.loads((run / "progress.json").read_text())
    if ledger["status"] != "budget_exhausted":
        raise ValueError("Extension requires a budget-exhausted run")
    if progress["epoch"] != expected_epoch:
        raise ValueError("Extension checkpoint epoch differs from the authorized epoch")
    new_budget = ledger["charged_s"] + additional_s
    if not 7200 <= additional_s or new_budget > MAX_BUDGET_S:
        raise ValueError("Extension must add at least 2 hours within the 168-hour cumulative cap")
    identity = json.loads(subprocess.check_output(
        [PYTHON, "/opt/fane_training.py", "--config", str(config), "--check-only"], text=True))
    if progress["identity"] != identity:
        raise ValueError("Extension requires unchanged source/config identity")
    for checkpoint in (progress["resume"], progress["best"]["ema"]):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    ledger.setdefault("extensions", []).append({
        "from_epoch": expected_epoch, "additional_s": additional_s,
        "previous_budget_s": ledger["budget_s"], "charged_s_at_extension": ledger["charged_s"],
        "new_budget_s": new_budget})
    ledger.update(budget_s=new_budget, status="prepared")
    write_json(run / "budget.json", ledger)
    volume.commit()
    return ledger["next_segment"]


@app.function(gpu="A100-80GB", volumes={"/vol": volume}, timeout=SEGMENT_S + 180,
              cpu=4, memory=16384, retries=0, max_containers=1)
def segment(expected_segment: int, molecule: str = "naphthalene"):
    run, config = run_paths(molecule)
    started = time.monotonic()
    volume.reload()
    ledger = json.loads((run / "budget.json").read_text())
    if ledger["status"] in ("completed", "budget_exhausted"):
        return ledger
    allocation = reserve_segment(ledger, expected_segment)
    if allocation is None:
        ledger["status"] = "budget_exhausted"
        write_json(run / "budget.json", ledger)
        volume.commit()
        return ledger
    write_json(run / "budget.json", ledger)
    volume.commit()  # Reserve before starting work, including interrupted attempts.
    command = [PYTHON, "-u", "/opt/fane_training.py", "--seconds", str(allocation - 240),
               "--config", str(config), "--run-dir", str(run)]
    try:
        with (run / f"segment{expected_segment:03d}.log").open("x") as log:
            with subprocess.Popen(command, cwd="/opt", stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True) as process:
                try:
                    while process.poll() is None:
                        remaining = allocation - 120 - (time.monotonic() - started)
                        if remaining <= 0:
                            raise TimeoutError("Segment wall cap; last complete epoch remains resumable")
                        try:
                            process.wait(timeout=min(30, remaining))
                        except subprocess.TimeoutExpired:
                            volume.commit()
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        result = json.loads((run / "segment_result.json").read_text())
        # Keep 120 seconds charged for commit/container shutdown overhead.
        settle_segment(ledger, allocation, time.monotonic() - started + 120)
        ledger["epoch_allowance_s"] = result["epoch_allowance_s"]
        ledger["stop_reason"] = result["stop_reason"]
        remaining = ledger["budget_s"] - ledger["charged_s"]
        if result["stop_reason"] != "segment_complete":
            ledger["status"] = "completed"
        elif remaining < result["epoch_allowance_s"] + 300:
            ledger["status"] = "budget_exhausted"
        else:
            ledger["status"] = "queued"
        write_json(run / "budget.json", ledger)
        volume.commit()
    except Exception as exc:
        ledger.update(status="failed", error=repr(exc))
        write_json(run / "budget.json", ledger)
        volume.commit()
        raise
    if ledger["status"] == "queued":
        call = segment.spawn(ledger["next_segment"], molecule=molecule)
        ledger["next_call_id"] = call.object_id
        write_json(run / "budget.json", ledger)
        volume.commit()
    return ledger


@app.local_entrypoint()
def main(budget_hours: float = 0, resume: bool = False, molecule: str = "naphthalene"):
    run, _ = run_paths(molecule)
    if not 2 <= budget_hours <= 168:
        raise ValueError("Pass --budget-hours explicitly (2 to 168); no implicit paid launch")
    next_segment = prepare_run.remote(budget_hours * 3600, resume, molecule=molecule)
    call = segment.spawn(next_segment, molecule=molecule)
    print(f"Training call: {call.object_id}; output: {run}")


@app.local_entrypoint()
def extend(additional_hours: float = 0, from_epoch: int = -1, molecule: str = "aspirin"):
    if not 2 <= additional_hours <= 168 or from_epoch < 1:
        raise ValueError("Pass explicit --additional-hours and --from-epoch")
    next_segment = extend_run.remote(additional_hours * 3600, from_epoch, molecule)
    call = segment.spawn(next_segment, molecule=molecule)
    print(f"Extension training call: {call.object_id}; output: {run_paths(molecule)[0]}")


@app.function(gpu="A100-80GB", volumes={"/vol": volume}, timeout=21600,
              cpu=4, memory=16384, retries=0, max_containers=1)
def evaluate_one(index: int):
    volume.reload()
    # At measured throughput a full 300 ps takes ~4.6 h. No automatic retry.
    with subprocess.Popen([PYTHON, "-u", "/opt/fane_evaluate.py", str(index)],
                          cwd="/opt", start_new_session=True) as process:
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    volume.commit()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, process.args)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            volume.commit()


@app.local_entrypoint()
def evaluate(index: int = -1):
    """Evaluate the predeclared naphthalene starts; aspirin training is separate."""
    if index not in range(5):
        raise ValueError("Choose a predeclared trajectory with --index 0 through 4")
    call = evaluate_one.spawn(index)  # detached: must not depend on the local client staying connected
    print(f"Evaluation call: {call.object_id}; index {index}")
