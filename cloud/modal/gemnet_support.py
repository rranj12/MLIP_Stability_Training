"""GemNet Option 1 campaign with gated, detached phase chaining.

Use --detach --phase all and a unique --attempt for the complete campaign. See docs/gemnet_support.md for commands and compute bounds.
"""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).parent))
from app import ROOT, REPO, image as train_image, volume
from fane_md import image as md_image
from fane_pilot import PYTHON

source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip() if modal.is_local() else ""
train_image = train_image.env({"MLIP_SOURCE_COMMIT": source_commit}).add_local_python_source("app", "fane_md", "fane_pilot")
md_image = (md_image.add_local_python_source("app", "fane_md", "fane_pilot")
            .add_local_file(REPO / "scripts/gemnet_backend_probe.py", "/opt/gemnet_backend_probe.py"))
app = modal.App("gemnet-support", image=train_image)
GPU = "A100-80GB"


def execute(command, record_dir, hours, cwd, gpu=GPU):
    """One attempt per job; never append to an earlier trajectory or silently retry."""
    volume.reload()  # a reused worker must see configs committed by the preceding phase
    record_dir = Path(record_dir)
    record_dir.mkdir(parents=True, exist_ok=False)
    record = {"command": list(map(str, command)), "status": "running", "cap_hours": hours, "gpu": gpu,
              "NVIDIA_TF32_OVERRIDE": "0"}
    started = time.monotonic()
    path = record_dir / "job.json"
    path.write_text(json.dumps(record, indent=2))
    volume.commit()
    try:
        with (record_dir / "stdout.log").open("w") as log:
            with subprocess.Popen(record["command"], cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True,
                                  env={**os.environ, "NVIDIA_TF32_OVERRIDE": "0"}) as process:
                try:
                    deadline = started + hours * 3600
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(record["command"], hours * 3600)
                        try:
                            code = process.wait(timeout=min(60, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            log.flush()
                            volume.commit()
                    if code:
                        raise subprocess.CalledProcessError(code, record["command"])
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)  # includes sweep subprocess children
                        process.wait()
        record["status"] = "completed"
    except BaseException as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        record["elapsed_s"] = time.monotonic() - started
        path.write_text(json.dumps(record, indent=2))
        volume.commit()


@app.function(gpu=GPU, image=md_image, volumes={"/vol": volume}, timeout=24 * 3600, retries=0,
              cpu=4, memory=16384)
def md_job(command: list, record: str, hours: float):
    execute(command, record, hours, "/opt")


@app.function(gpu=GPU, volumes={"/vol": volume}, timeout=24 * 3600, retries=0, cpu=4, memory=32768)
def train_job(command: list, record: str, hours: float):
    execute(command, record, hours, ROOT)


@app.function(image=md_image, volumes={"/vol": volume}, timeout=3 * 3600, retries=0, cpu=4, memory=16384)
def report_job(command: list, record: str):
    execute(command, record, 2.9, "/opt", gpu=None)


def run_phase(phase: str, molecule: str, attempt: str, job_hours: float, template: str = None):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, f"{ROOT}/scripts")
    from scripts import gemnet_support as campaign
    import sweep_lambda as sweep

    if phase == "prepare":
        campaign.prepare(molecule, attempt, template)
        volume.commit()
        return
    out, manifest, cfg = campaign.load_campaign(attempt)
    if manifest["molecule"] != molecule:
        raise ValueError("Attempt belongs to a different molecule")
    config = str(out / "sweep.yml")
    sid = f"{molecule}_gemnet_t"
    if phase == "tune":
        if not (out / "smoke_passed.json").exists():
            raise FileNotFoundError("Complete successful smoke checks before the sweep")
        for name in ("backend_check", "smoke_lam0", "smoke_lam0.1"):
            if json.loads((out / "jobs" / name / "job.json").read_text())["status"] != "completed":
                raise ValueError("Complete the backend check and both smoke runs before the sweep")
    (out / f"phase_{phase}").mkdir(exist_ok=False)
    volume.commit()
    if phase == "smoke":
        md_job.remote([PYTHON, "/opt/gemnet_backend_probe.py", str(out.resolve())],
                      str((out / "jobs/pinned_probe").resolve()), min(job_hours, 1))
        volume.reload()
        probe = ["python", "-c", f"import sys; sys.path.insert(0, 'scripts'); from gemnet_support import verify_backend; verify_backend({attempt!r})"]
        train_job.remote(probe, str(out / "jobs/backend_check"), min(job_hours, 1))
        volume.reload()
        for path in campaign.smoke_configs(attempt):
            volume.commit()
            train_job.remote(["python", "scripts/train_stability.py", "--config", str(path)],
                             str(out / "jobs" / path.stem), min(job_hours, 1))
            volume.reload()
        campaign.validate_smoke(attempt)
        volume.commit()
        return
    if phase == "tune":
        jobs = [(["python", "scripts/sweep_lambda.py", *j],
                 str(out / "jobs" / f"tune_lam{j[j.index('--lam') + 1]}_seed0"), job_hours)
                for j in sweep.jobs(cfg, "tune")]
        # Consume every result before failing: an early driver exit cancels healthy siblings.
        results = list(train_job.starmap(jobs, return_exceptions=True))
        failures = [result for result in results if isinstance(result, Exception)]
        if failures:
            raise RuntimeError(f"{len(failures)} tune jobs failed; completed siblings preserved") from failures[0]
        volume.reload()
        sweep.select(cfg)  # missing/failed arms block selection; no --allow-missing
        volume.commit()
        return
    if phase == "report":
        report_job.remote([PYTHON, "/opt/fane_hr.py", molecule, str((out / "fu_md").resolve())],
                          str((out / "jobs/hr").resolve()))
        return
    variants = {"stageA": ""}
    if phase == "final":
        selected = sweep.lock_final(cfg, include_control=True)[sid]
        variants.update({f"lam{lam:g}": str(sweep.ckpt_path(cfg, cfg["systems"][sid], lam, 0).resolve())
                    for lam in {0.0, selected}})
        volume.commit()
        command = ["python", "-c", f"import sys; sys.path.insert(0, 'scripts'); from gemnet_support import final_accuracy; final_accuracy({attempt!r})"]
        train_job.remote(command, str(out / "jobs/final_accuracy"), min(job_hours, 1))
        volume.reload()
    jobs = []
    for variant, weights in variants.items():
        if weights and not Path(weights).is_file():
            raise FileNotFoundError(weights)
        for replica in manifest["replicas"]:
            tag = f"{variant}_seed0/rep{replica['seed']}_init{replica['init_idx']}"
            command = [PYTHON, "/opt/fane_md.py", molecule, manifest["stage_a"]["model_dir"],
                       str((out / "fu_md" / tag).resolve()), str(replica["seed"]), str(replica["init_idx"]), "300.0"]
            jobs.append((command + ([weights] if weights else []), str((out / "jobs" / tag).resolve()), job_hours))
    volume.commit()
    list(md_job.starmap(jobs))


PHASES = ("prepare", "smoke", "tune", "final", "report")


@app.function(volumes={"/vol": volume}, timeout=24 * 3600, retries=0, cpu=4, memory=16384)
def driver(phase: str, molecule: str, attempt: str, job_hours: float, advance: bool = False,
           template: str = None):
    """Advance only after success; persist the next call so the laptop can disconnect."""
    volume.reload()
    record = Path(ROOT) / "results/gemnet_support" / attempt / f"phase_{phase}.json"
    try:
        run_phase(phase, molecule, attempt, job_hours, **({"template": template} if template else {}))
    except BaseException as exc:
        if record.parent.exists():
            record.write_text(json.dumps({"status": "failed", "error": repr(exc)}, indent=2))
            volume.commit()
        raise
    record.write_text(json.dumps({"status": "completed"}))
    volume.commit()
    if advance and phase != PHASES[-1]:
        following = PHASES[PHASES.index(phase) + 1]
        call = driver.spawn(following, molecule, attempt, job_hours, True)
        record.write_text(json.dumps({"status": "completed", "next_phase": following,
                                      "next_call_id": call.object_id}))
        volume.commit()
        print(f"Queued {following}: {call.object_id}", flush=True)


@app.local_entrypoint()
def main(phase: str, molecule: str, attempt: str, job_hours: float = 6, template: str = ""):
    if phase not in (*PHASES, "stage-a", "all"):
        raise ValueError("phase must be all, prepare, stage-a, smoke, tune, final, or report")
    if molecule not in ("naphthalene", "aspirin") or not 0 < job_hours <= 23:
        raise ValueError("Use naphthalene/aspirin and a per-job cap in (0, 23] hours")
    call = driver.spawn("prepare" if phase == "all" else phase, molecule, attempt, job_hours, phase == "all",
                        **({"template": template} if template else {}))  # only prepare reads the template
    print(f"Submitted {phase}: {call.object_id}", flush=True)
