"""Run the pipeline on Modal. Data and results live on the `mlipstab` Volume.

    modal run --detach cloud/modal/app.py --molecule ethanol --model schnet
    modal run --detach cloud/modal/app.py --molecule aspirin --model gemnet_t
    modal run --detach cloud/modal/app.py --dataset md22 --molecule AT_AT_CG_CG --model schnet

Steps (comma-separated, default prepare,pretrain,eval):
    prepare   rMD17 or MD22 download + StABlE layout (skipped if already on the Volume)
    pretrain  Stage A (scripts/pretrain.sh), then link the run where StABlE expects it
    eval      scripts/evaluate.py on the Stage A model, or on --checkpoint
    margin    Stage B with our loss (scripts/train_stability.py on configs/margin/base.yml or md22.yml)

Large molecules: --pretrain-args="--optim.batch_size=16" is passed to scripts/pretrain.sh, and
--eval-overrides="{simulate: {n_replicas: 16}}" is merged over the evaluation config.

Lambda sweep (scripts/sweep_lambda.py), one GPU container per (lambda, seed):
    modal run --detach cloud/modal/app.py::sweep --config configs/sweep/lambda.yml --phase tune
    modal run --detach cloud/modal/app.py::sweep --config ... --phase final   # once, after reading selection.md

GPU: MLIP_GPU=A100 modal run ...   (default A10G)
Bounded runs: MLIP_RUN_TIMEOUT_S=600 caps one run invocation at 10 minutes (no retries).
Workspace: modal profile activate <workspace>, or MODAL_PROFILE=<workspace> modal run ...
Fetch results: modal volume get mlipstab results/eval/<tag> .
"""

import os
import subprocess
from pathlib import Path
from typing import Optional

import modal

ROOT = "/root/repo"
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(ROOT)  # in the container this file is /root/app.py
STABLE = f"{ROOT}/third_party/StABlE-Training"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("torch==2.3.0", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("torch-scatter", "torch-sparse", "torch-cluster",
                 find_links="https://data.pyg.org/whl/torch-2.3.0+cu121.html")
    .pip_install(
        "numpy>=1.25,<2", "nequip==0.6.1",  # nequip >= 0.7 breaks StABlE's loader
        "torch_geometric==2.5.3",  # newer releases need pyg-lib for radius_graph instead of torch-cluster
        "ase", "pymatgen>=2023.10.3", "numba", "orjson", "lmdb", "pyyaml", "submitit",
        "tensorboard", "tqdm", "wandb", "scikit-learn", "gsd", "lifelines",
        "matplotlib", "pandas", "scipy",
    )
    .env({"PYTHONPATH": f"{ROOT}/src:{STABLE}", "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO, ROOT, copy=True,
                   ignore=[".git", "data", "results", "**/__pycache__", "**/paper_stable_training_results"])
    # the scripts read and write <repo>/data and <repo>/results; point both at the Volume
    .run_commands(f"ln -s /vol/data {ROOT}/data && ln -s /vol/results {ROOT}/results")
)

app = modal.App("mlipstab", image=image)
volume = modal.Volume.from_name("mlipstab", create_if_missing=True)


def sh(*cmd, commit_every_s=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    cmd = [str(c) for c in cmd]
    if commit_every_s is None:
        subprocess.run(cmd, check=True, cwd=ROOT)
        return
    # Commit partial snapshots while the training subprocess is still running.
    with subprocess.Popen(cmd, cwd=ROOT) as process:
        try:
            while True:
                try:
                    returncode = process.wait(timeout=commit_every_s)
                    break
                except subprocess.TimeoutExpired:
                    volume.commit()
            if returncode:
                raise subprocess.CalledProcessError(returncode, cmd)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            volume.commit()


@app.function(gpu=os.environ.get("MLIP_GPU", "A10G"), volumes={"/vol": volume},
              timeout=int(os.environ.get("MLIP_RUN_TIMEOUT_S", 24 * 3600)), retries=0)
def run(molecule: str, model: str, steps: str, eval_ps: float, checkpoint: str, tag: str,
        margin_overrides: str = "", stage_a: str = "", dataset: str = "md17",
        pretrain_args: str = "", eval_overrides: str = "", seed: Optional[int] = None):
    import yaml
    if seed is not None and stage_a:
        raise ValueError("use --seed for independent Stage A runs or --stage-a for a legacy run, not both")
    os.environ["DATASET"] = dataset  # read by scripts/pretrain.sh
    if seed is not None:
        os.environ["TRAIN_SEED"] = str(seed)
    else:
        os.environ.pop("TRAIN_SEED", None)
    name = f"{dataset}-{molecule}_1k_{model}"  # StABlE's name for a Stage A run
    margin_cfg, eval_cfg = {"md17": ("base.yml", "rmd17_500K.yml"), "md22": ("md22.yml", "md22_500K.yml")}[dataset]
    os.makedirs("/vol/data", exist_ok=True)
    os.makedirs("/vol/results", exist_ok=True)
    sh("nvidia-smi")
    steps = steps.split(",")

    if "prepare" in steps and not os.path.exists(f"/vol/data/processed/{dataset}/{molecule}/1k/metadata.npy"):
        if dataset == "md22":
            sh("python", "scripts/prepare_md22.py", "--molecule", molecule)
        else:
            sh("python", "scripts/prepare_rmd17.py", "--molecule", molecule, "--reference", "same")
        volume.commit()

    if "pretrain" in steps:
        sh("bash", "scripts/pretrain.sh", model, molecule, "1k", *pretrain_args.split())
        volume.commit()

    # stage_a: name of a run under results/pretrain/<model>_<molecule>_1k/ to start from instead
    # of the latest one (e.g. the patience-5 run after a patience-50 run replaced the default link)
    pre = {}
    if seed is not None:
        pre = {"seed": seed, "pretrained": {"dir": f"results/checkpoints/qm_pretrained/seed{seed}",
                                           "seed": seed}}
    dump = lambda d: yaml.safe_dump(d) if d else ""  # safe_dump({}) is "{}", not valid after other keys
    if stage_a:
        dest = Path(f"/vol/results/checkpoints/qm_{stage_a}/{model}/{name}")
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest / "checkpoints").is_symlink():
            (dest / "checkpoints").symlink_to(f"/vol/results/pretrain/{model}_{molecule}_1k/{stage_a}/checkpoints")
        pre = {"pretrained": {"dir": f"results/checkpoints/qm_{stage_a}"}}

    if "margin" in steps:
        cfg = "/tmp/margin.yml"  # margin_overrides: YAML merged over base.yml, e.g. "{optim: {lr: 1.0e-5}}"
        Path(cfg).write_text(f"includes: [{ROOT}/configs/margin/{margin_cfg}]\n"
                             + dump({**(yaml.safe_load(margin_overrides or "{}") or {}), **pre}))
        sh("python", "scripts/train_stability.py", "--config", cfg, "--molecule", molecule, "--model", model,
           commit_every_s=30)
        volume.commit()

    if "eval" in steps:
        cfg = "/tmp/eval.yml"
        over = yaml.safe_load(eval_overrides or "{}") or {}
        over.setdefault("simulate", {})["length_ps"] = eval_ps
        Path(cfg).write_text(f"includes: [{ROOT}/configs/eval/{eval_cfg}]\n" + dump({**over, **pre}))
        cmd = ["python", "scripts/evaluate.py", "--config", cfg, "--molecule", molecule, "--model", model,
               "--tag", tag or (f"pretrained_{model}_{molecule}_{eval_ps:g}ps"
                                + (f"_seed{seed}" if seed is not None else "")),
               "--seed", str(seed if seed is not None else 0)]
        if checkpoint:
            cmd += ["--checkpoint", checkpoint]
        sh(*cmd)
        volume.commit()


@app.local_entrypoint()
def main(molecule: str = "ethanol", model: str = "schnet", steps: str = "prepare,pretrain,eval",
         eval_ps: float = 100.0, checkpoint: str = "", tag: str = "", margin_overrides: str = "", stage_a: str = "",
         dataset: str = "md17", pretrain_args: str = "", eval_overrides: str = "", seed: Optional[int] = None):
    run.remote(molecule, model, steps, eval_ps, checkpoint, tag, margin_overrides, stage_a,
               dataset, pretrain_args, eval_overrides, seed)


# ---------------------------------------------------------------- bounded diagnostic
@app.function(gpu="A100", volumes={"/vol": volume}, timeout=300, retries=0)
def bond_distortion_check():
    """Synthetic-pair check only: eight total updates, no MD or sweep."""
    try:
        sh("nvidia-smi")
        sh("python", "scripts/check_bond_distortion.py", "--out",
           "results/smoke/gemnet_t_naphthalene_distortion_20261125", commit_every_s=30)
    finally:
        volume.commit()


# ---------------------------------------------------------------- lambda sweep
@app.function(gpu=os.environ.get("MLIP_GPU", "A10G"), volumes={"/vol": volume}, timeout=24 * 3600)
def sweep_job(args: list):
    """One `scripts/sweep_lambda.py run-one ...` job: Stage B for one (lambda, seed), then its evaluation."""
    sh("python", "scripts/sweep_lambda.py", *args)
    volume.commit()


@app.function(volumes={"/vol": volume}, timeout=24 * 3600)
def runs_driver(jobs: list):
    for job, res in zip(jobs, sweep_job.map(jobs, return_exceptions=True)):
        print("FAILED:" if isinstance(res, Exception) else "done:", " ".join(job), repr(res) if res else "")


@app.local_entrypoint()
def runs(config: str, system: str, items: str):
    """Individual Stage B runs (train + tune scoring), e.g. --items 0.001:0,0.001:1 (lambda:seed).
    Queued with spawn, so with --detach a sleeping laptop cannot stop them."""
    jobs = [["run-one", "--config", config, "--system", system, "--stage", "tune", "--lam", lam, "--seed", seed]
            for lam, seed in (i.split(":") for i in items.split(","))]
    print(f"runs driver call: {runs_driver.spawn(jobs).object_id} ({len(jobs)} jobs)")


def _sweep_cli(*args):
    out = subprocess.run(["python", "scripts/sweep_lambda.py", *args], cwd=ROOT, check=True,
                         capture_output=True, text=True)
    print(out.stderr, end="")
    return out.stdout


@app.function(volumes={"/vol": volume}, timeout=24 * 3600)
def sweep_driver(config: str, phase: str, force: bool):
    """Runs remotely so `--detach` keeps the whole sweep going after the laptop disconnects."""
    import json
    if phase == "tune":
        print(_sweep_cli("prepare-tune", "--config", config))
        volume.commit()
    jobs = json.loads(_sweep_cli("plan", "--config", config, "--stage", phase, *(["--force"] if force else [])))
    volume.commit()  # the final lock is written by `plan`
    print(f"{len(jobs)} jobs")
    for job, res in zip(jobs, sweep_job.map(jobs, return_exceptions=True)):
        if isinstance(res, Exception):
            print("FAILED:", " ".join(job), "->", repr(res))
    volume.reload()
    step = ["select", "--config", config, "--allow-missing"] if phase == "tune" else ["summarize", "--config", config]
    print(_sweep_cli(*step))
    volume.commit()


@app.local_entrypoint()
def sweep(config: str = "configs/sweep/lambda.yml", phase: str = "tune", force: bool = False,
          spawn: bool = False):
    """--spawn returns once the driver is queued (use with --detach), so a sleeping laptop cannot stop it."""
    if spawn:
        call = sweep_driver.spawn(config, phase, force)
        print(f"sweep driver call: {call.object_id}")
    else:
        sweep_driver.remote(config, phase, force)


# ---------------------------------------------------------------- unattended follow-up
def _wait(path, poll_s=300):
    import time
    while not Path(path).exists():
        time.sleep(poll_s)
        volume.reload()


def _train_then_test(molecule, sweep_sel, opt1_cfg, margin_cfg, opt1_name, margin_name, tags):
    """Wait for sweep_sel/selection.json, train Option 1 (seeds 0-2) and the plain margin (seed 2) at the
    selected λ, then start the Fu 300 ps tests on CPU (fane-md17-md::launch, deployed)."""
    import json
    _wait(f"/vol/results/sweeps/{sweep_sel}/selection.json")
    lam = json.loads(Path(f"/vol/results/sweeps/{sweep_sel}/selection.json").read_text())["selected"][f"{molecule}_schnet"]
    print(molecule, sweep_sel, "selected λ =", lam, flush=True)
    if lam == 0:
        return f"{molecule}: λ = 0 selected, nothing to train"
    run = lambda cfg, seed: ["run-one", "--config", cfg, "--system", f"{molecule}_schnet", "--stage", "tune",
                             "--lam", f"{lam:g}", "--seed", str(seed)]
    jobs = [run(opt1_cfg, s) for s in (0, 1, 2)] + [run(margin_cfg, s) for s in (0, 1, 2)]
    for job, res in zip(jobs, sweep_job.map(jobs, return_exceptions=True)):
        print("FAILED:" if isinstance(res, Exception) else "done:", " ".join(job), flush=True)
    volume.reload()
    ckpt = lambda name: f"/vol/results/sweeps/{name}/{molecule}_schnet/train/lam{lam:g}/{molecule}_schnet_seed{{seed}}/ckpt.pt"
    opt1_tag, margin_tag = tags(lam)
    extra = f"{opt1_tag}={ckpt(opt1_name)},{margin_tag}={ckpt(margin_name)}"
    launch = modal.Function.from_name("fane-md17-md", "launch")
    print("fu tests:", extra, flush=True)
    launch.remote(molecule, "schnet", [0, 1, 2], [], sweep_sel, extra, 1, True)
    return f"{molecule}: λ = {lam:g} trained and tested"


@app.function(volumes={"/vol": volume}, timeout=24 * 3600)
def followup(kind: str, molecule: str):
    if kind == "nh":  # Nosé–Hoover: plain-margin sweep picks λ, Option 1 trained at it
        tags = lambda lam: (("nh_support", "nh_margin") if lam == 0.01 else (f"nh_support_lam{lam:g}", f"nh_margin_lam{lam:g}"))
        return _train_then_test(molecule, f"schnet_nh_{molecule}_margin", f"configs/sweep/schnet_nh_{molecule}.yml",
                                f"configs/sweep/schnet_nh_{molecule}_margin.yml", f"schnet_nh_{molecule}",
                                f"schnet_nh_{molecule}_margin", tags)
    if kind == "langevin":  # ethanol: Langevin sweep picks λ, Option 1 trained at it
        return _train_then_test(molecule, f"{molecule}_fu", f"configs/sweep/{molecule}_support.yml",
                                f"configs/sweep/{molecule}_fu.yml", f"{molecule}_support", f"{molecule}_fu",
                                lambda lam: ("support", f"lam{lam:g}"))
    if kind == "langevin_lam0.01":  # Langevin arms at NH's λ = 0.01; plain margin seeds 0-1 exist from the sweep
        run = lambda cfg, seed: ["run-one", "--config", cfg, "--system", f"{molecule}_schnet", "--stage", "tune",
                                 "--lam", "0.01", "--seed", str(seed)]
        jobs = [run(f"configs/sweep/{molecule}_support.yml", s) for s in (0, 1, 2)] + [run(f"configs/sweep/{molecule}.yml", 2)]
        for job, res in zip(jobs, sweep_job.map(jobs, return_exceptions=True)):
            print("FAILED:" if isinstance(res, Exception) else "done:", " ".join(job), repr(res)[:300], flush=True)
        volume.reload()
        w = f"/vol/results/sweeps/{molecule}_support/{molecule}_schnet/train/lam0.01/{molecule}_schnet_seed{{seed}}/ckpt.pt"
        modal.Function.from_name("fane-md17-md", "launch").remote(molecule, "schnet", [0, 1, 2], [0.01], f"{molecule}_fu",
                                                                    f"support_lam0.01={w}", 1, True)
        return f"{molecule}: Langevin λ = 0.01 trained and tested"
    if kind == "naph_support":  # Langevin Option 1 at λ = 0.003 (training already launched)
        for s in (0, 1, 2):
            _wait(f"/vol/results/eval/sweeps/naphthalene_support/naphthalene_schnet/tune/lam0.003_seed{s}/metrics.json")
        w = "/vol/results/sweeps/naphthalene_support/naphthalene_schnet/train/lam0.003/naphthalene_schnet_seed{seed}/ckpt.pt"
        modal.Function.from_name("fane-md17-md", "launch").remote("naphthalene", "schnet", [0, 1, 2], [],
                                                                    "naphthalene_fu", f"support={w}", 1, True)
        return "naphthalene support tested"


@app.local_entrypoint()
def followups(kind: str = ""):
    """Queue every follow-up (or only `kind`, for aspirin and naphthalene); with --detach they run without the laptop."""
    for args in [(kind, m) for m in ("aspirin", "naphthalene")] if kind else [("nh", "aspirin"), ("nh", "naphthalene"), ("nh", "ethanol"), ("langevin", "ethanol"),
                 ("naph_support", "naphthalene")]:
        print(args, followup.spawn(*args).object_id)


@app.function(volumes={"/vol": volume}, timeout=1800)
def select_remote(config: str):
    out = subprocess.run(["python", "scripts/sweep_lambda.py", "select", "--config", config, "--allow-missing"],
                         cwd=ROOT, capture_output=True, text=True)
    volume.commit()
    return out.returncode, out.stdout[-3000:], out.stderr[-3000:]


@app.local_entrypoint()
def select(config: str):
    code, out, err = select_remote.remote(config)
    print("exit", code, "\n", out, "\n", err)
