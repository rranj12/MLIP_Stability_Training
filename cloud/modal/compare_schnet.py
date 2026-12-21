"""Run an explicit comparison phase using the existing mlipstab image and volume."""

import os
import sys
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).parent))
from app import image, sh, volume  # noqa: E402

app = modal.App("schnet-comparison", image=image.add_local_python_source("app"))


@app.function(gpu=os.environ.get("MLIP_GPU", "A10G"), volumes={"/vol": volume},
              timeout=int(os.environ.get("MLIP_RUN_TIMEOUT_S", 86400)), retries=0)
def job(action: str, method: str, molecule: str, seed: int, tag: str, step_size: float):
    args = ["--step-size", str(step_size)] if method == "crmse" and step_size else []
    sh("python", "scripts/compare_schnet.py", action, "--method", method, "--molecule", molecule,
       "--seed", seed, "--tag", tag, *args, commit_every_s=60)


@app.local_entrypoint()
def main(action: str = "check", methods: str = "stageA", molecule: str = "aspirin",
         seeds: str = "0", tag: str = "nh1", step_size: float = 0.0):
    import math
    from itertools import product

    if action not in ("check", "train", "tune", "accuracy") or molecule not in ("aspirin", "naphthalene"):
        raise ValueError("See docs/schnet_comparisons.md for supported phases and molecules")
    pairs = list(product(methods.split(","), map(int, seeds.split(","))))
    if len(set(pairs)) != len(pairs) or not tag.isalnum():
        raise ValueError("Use unique jobs and an alphanumeric tag")
    for method, seed in pairs:
        if seed not in range(3) or method not in ("stageA", "control", "roam", "plus", "stable", "crmse"):
            raise ValueError((method, seed))
        if action == "train" and method == "stageA":
            raise ValueError("Stage A is frozen")
        if method == "crmse" and (action == "train" or step_size):
            if not math.isfinite(step_size) or step_size <= 0:
                raise ValueError("Provide a positive calibrated --step-size for CRMSE")
    jobs = [(action, method, molecule, seed, tag, step_size) for method, seed in pairs]
    list(job.starmap(jobs))
