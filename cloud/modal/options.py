"""Three fixes for the margin loss's distorted-but-bonded states, on aspirin / SchNet, 3 seeds each.

    modal run --detach cloud/modal/options.py            # everything below, in parallel
    then: modal run --detach cloud/modal/fane_md.py::main --molecule aspirin --lams "" --extra "<EXTRA>"

1  support margin   configs/sweep/aspirin_support.yml   margin loss; failure = bond rule OR any pair
                                                       outside its training range +/- 0.3 Å
2  margin + h(r)    configs/sweep/aspirin_hr0.3.yml,   margin loss + StABlE's h(r) term in our loop
                    aspirin_hr1.yml                     (obs gradient = 0.3x / 1x the E/F gradient)
3  margin -> StABlE scripts/stable_from_margin.py      unmodified StABlE from the margin models; also
                                                       StABlE's always-learn option, and StABlE from
                                                       Stage A (control)
Stage B runs go through scripts/sweep_lambda.py run-one (train, then the 100 ps tune-frame evaluation).
The driver runs remotely and is spawned, so the runs survive the local client exiting.
"""

import os
import sys
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).parent))
from app import ROOT, image, sh, volume  # noqa: E402  (the mlipstab image, which carries StABlE)

app = modal.App("margin-options", image=image.add_local_python_source("app"))
GPU = os.environ.get("MLIP_GPU", "A10G")
SEEDS = (0, 1, 2)
SWEEPS = ("aspirin_support", "aspirin_hr0.3", "aspirin_hr1")
STABLE = {"aspirin_schnet": ("lam0.001", "0"), "aspirin_schnet_always": ("lam0.001", "1"),
          "aspirin_schnet_fromA": ("stageA", "0")}  # out dir -> (start, always)


@app.function(gpu=GPU, volumes={"/vol": volume}, timeout=24 * 3600)
def stage_b(sweep: str, seed: int):
    sh("python", "scripts/sweep_lambda.py", "run-one", "--config", f"configs/sweep/{sweep}.yml",
       "--system", "aspirin_schnet", "--stage", "tune", "--lam", "0.001", "--seed", seed, commit_every_s=300)
    volume.commit()


@app.function(gpu=GPU, cpu=16, memory=65536, volumes={"/vol": volume}, timeout=24 * 3600)
def stage_b_shared(jobs: list):
    """Several stage_b runs as concurrent processes on one GPU (SchNet/aspirin uses a small fraction
    of an A10G; the account's GPU cap is taken by the StABlE runs). Same commands as stage_b."""
    import subprocess
    import time
    procs = {}
    for sweep, seed in jobs:
        cmd = ["python", "scripts/sweep_lambda.py", "run-one", "--config", f"configs/sweep/{sweep}.yml",
               "--system", "aspirin_schnet", "--stage", "tune", "--lam", "0.001", "--seed", str(seed)]
        log = open(f"/vol/results/sweeps/{sweep}_seed{seed}.log", "w")
        procs[(sweep, seed)] = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                env={**os.environ, "OMP_NUM_THREADS": "2"})
    while any(p.poll() is None for p in procs.values()):
        time.sleep(300)
        volume.commit()
    volume.commit()
    for k, p in procs.items():
        print(k, "exit", p.returncode)


@app.function(gpu=GPU, volumes={"/vol": volume}, timeout=24 * 3600)
def stable(name: str, seed: int, n_epochs: int = 500):
    start, always = STABLE[name]
    out = Path(f"/vol/results/stable_ft/{name}/seed{seed}")
    sh("python", f"{ROOT}/scripts/stable_from_margin.py", "aspirin", seed, out, n_epochs, start, always,
       commit_every_s=300)
    ckpts = sorted(out.glob("stable_training_results/*/*cycle*.pt"), key=lambda p: p.stat().st_mtime)
    final = out / "final.pt"
    final.unlink(missing_ok=True)
    if ckpts:
        final.symlink_to(ckpts[-1])
    print(f"{name} seed {seed}: {len(ckpts)} StABlE checkpoints; final = {ckpts[-1] if ckpts else 'none (no learning phase)'}")
    volume.commit()


@app.function(gpu=GPU, volumes={"/vol": volume}, timeout=1800)
def smoke(sweep: str):
    """One tiny Stage B run (1 cycle, 5 updates, 1 ps rollouts) with the sweep's settings."""
    import yaml
    sys.path.insert(0, f"{ROOT}/scripts")
    from sweep_lambda import _merge, load_sweep, system_overrides
    s = load_sweep(f"{ROOT}/configs/sweep/{sweep}.yml")["systems"]["aspirin_schnet"]
    body = _merge(s["train"]["overrides"], {**system_overrides(s, 0), "seed": 0, "molecule": "aspirin",
                  "model": "schnet", "results_dir": f"results/smoke/{sweep}",
                  "simulate": {"max_ps": 1.0}, "stage_b": {"lam": 0.001, "n_cycles": 1, "steps_per_cycle": 5}})
    Path("/tmp/smoke.yml").write_text(yaml.safe_dump({"includes": [s["train"]["config"]], **body}))
    sh("python", "scripts/train_stability.py", "--config", "/tmp/smoke.yml")


@app.local_entrypoint()
def smoke_all():
    for sweep, res in zip(SWEEPS[:2], smoke.map(SWEEPS[:2], return_exceptions=True)):
        print(sweep, "FAILED " + repr(res) if isinstance(res, Exception) else "ok")


@app.function(volumes={"/vol": volume}, timeout=24 * 3600)
def driver(n_epochs: int = 500, parts: str = "stage_b,stable"):
    calls = [stage_b.spawn(s, seed) for s in SWEEPS for seed in SEEDS] if "stage_b" in parts else []
    calls += [stable.spawn(n, seed, n_epochs) for n in STABLE for seed in SEEDS] if "stable" in parts else []
    for c in calls:
        try:
            c.get()
        except Exception as e:  # report and keep waiting for the rest
            print("FAILED", c.object_id, repr(e))


@app.local_entrypoint()
def shared(jobs: str):
    """jobs = "sweep:seed,sweep:seed,..." """
    call = stage_b_shared.spawn([(j.split(":")[0], int(j.split(":")[1])) for j in jobs.split(",")])
    print("shared", call.object_id)


@app.local_entrypoint()
def main(n_epochs: int = 500, parts: str = "stage_b,stable"):
    call = driver.spawn(n_epochs, parts)
    print("driver", call.object_id)
