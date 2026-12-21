"""Fu et al. stability evaluation (scripts/fane_md.py) of Stage A and Stage B checkpoints, every
(variant, model seed, replica) in parallel.

    modal run --detach cloud/modal/fane_md.py::main --molecule naphthalene --seeds 0,1,2 --lams 0,0.003
    MLIP_GPU=A10G modal run --detach cloud/modal/fane_md.py::main ...   # default T4
    modal run cloud/modal/fane_md.py::report --molecule naphthalene      # mean ± SD table
    modal run cloud/modal/fane_md.py::hr_report                          # h(r) error, as Fu et al.

Stage A: results/checkpoints/fane_seed<seed>/<model>/ (cloud/modal/fane_train.py). Stage B (--lams):
the sweep's ckpt.pt under results/sweeps/<sweep>/. Any other weights: --extra tag=/vol/path/{seed}/x.pt. Missing checkpoints are skipped, and finished
replicas (result.json) are not rerun, so rerunning fills in the rest. Results:
results/fu_md/<molecule>_<model>/<variant>_seed<seed>/rep<replica seed>_init<idx>/result.json.
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).parent))
from fane_pilot import LOCAL, PYTHON, image, volume  # noqa: E402

PROTOCOL = "configs/reproduce/fane_gemnet_t_naphthalene/protocol.yml"  # the five replicas
image = (image.add_local_python_source("fane_pilot")
         .add_local_file(LOCAL / "scripts/fane_md.py", "/opt/fane_md.py")
         .add_local_file(LOCAL / "scripts/fane_hr.py", "/opt/fane_hr.py")
         .add_local_file(LOCAL / PROTOCOL, "/opt/protocol.yml"))
app = modal.App("fane-md17-md", image=image)
VOL = Path("/vol/results")


@app.function(gpu=os.environ.get("MLIP_GPU", "T4"), volumes={"/vol": volume},
              timeout=24 * 3600, cpu=2, memory=8192, retries=1)
def md(molecule: str, model_dir: str, out: str, seed: int, init_idx: int, weights: str = "", max_ps: float = 300.):
    cmd = [PYTHON, "/opt/fane_md.py", molecule, model_dir, out, str(seed), str(init_idx), str(max_ps)]
    process = subprocess.Popen(cmd + ([weights] if weights else []))
    while process.poll() is None:  # commit progress every 5 minutes
        try:
            process.wait(timeout=300)
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, cmd)


@app.function(volumes={"/vol": volume}, timeout=int(os.environ.get("MLIP_MD_TIMEOUT_S", 86400)),
              cpu=int(os.environ.get("MLIP_MD_CORES", 4)), memory=8192,
              retries=int(os.environ.get("MLIP_MD_RETRIES", 1)),
              env={"OMP_NUM_THREADS": os.environ.get("MLIP_MD_CORES", "4")})
def md_cpu(molecule: str, model_dir: str, out: str, seed: int, init_idx: int, weights: str = "", max_ps: float = 300.):
    """md() on a CPU-only container (no GPU visible, so MDsim's trainer runs on CPU). SchNet on a
    small molecule is launch-overhead bound, and CPU containers are not limited by the GPU cap."""
    cmd = [PYTHON, "/opt/fane_md.py", molecule, model_dir, out, str(seed), str(init_idx), str(max_ps)]
    process = subprocess.Popen(cmd + ([weights] if weights else []))
    while process.poll() is None:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, cmd)


@app.local_entrypoint()
def cpu_speed(ps: float = 2.0):
    import time
    t = time.time()
    md_cpu.remote("aspirin", str(VOL / "checkpoints/fane_seed0/schnet/md17-aspirin_10k_schnet"),
                  str(VOL / f"fu_md_cputest/aspirin_t{int(t)}"), 123, 857, "", ps)
    print(f"CPU: {ps} ps in {time.time() - t:.0f} s (incl. startup)")


@app.function(gpu=os.environ.get("MLIP_PACK_GPU", "A100-80GB"), volumes={"/vol": volume}, timeout=24 * 3600, cpu=16, memory=65536, retries=1)
def md_many(jobs: list):
    """Several md() replicas as concurrent processes on one GPU (SchNet replicas use a small fraction
    of it; for when the account's GPU cap is the bottleneck). Same command per replica as md()."""
    import time
    procs = []
    for molecule, model_dir, out, seed, init_idx, weights in jobs:
        cmd = [PYTHON, "/opt/fane_md.py", molecule, model_dir, out, str(seed), str(init_idx), "300.0"]
        procs.append(subprocess.Popen(cmd + ([weights] if weights else []),
                                      env={**os.environ, "OMP_NUM_THREADS": "1"}))
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        volume.commit()
    volume.commit()
    failed = [j[2] for j, p in zip(jobs, procs) if p.returncode]
    if failed:
        raise RuntimeError(f"replicas failed: {failed}")


@app.function(volumes={"/vol": volume}, timeout=24 * 3600)
def launch(molecule: str, model: str, seeds: list, lams: list, sweep: str, extra: str = "", pack: int = 1,
           cpu: bool = False, extras_only: bool = False):
    import json

    read = "import json, yaml; print(json.dumps(yaml.safe_load(open('/opt/protocol.yml'))['evaluation']['replicas']))"
    replicas = json.loads(subprocess.run([PYTHON, "-c", read], capture_output=True, text=True, check=True).stdout)
    jobs = []
    for seed in seeds:
        model_dir = VOL / f"checkpoints/fane_seed{seed}/{model}/md17-{molecule}_10k_{model}"
        variants = ([] if extras_only else [("stageA", "")]) + [
            (f"lam{lam:g}", str(VOL / f"sweeps/{sweep}/{molecule}_{model}/train/lam{lam:g}/{molecule}_{model}_seed{seed}/ckpt.pt"))
            for lam in lams] + [
            (tag, template.format(seed=seed)) for tag, template in (e.split("=", 1) for e in extra.split(",") if e)]
        for tag, weights in variants:
            if not (model_dir / "checkpoints/best_checkpoint.pt").exists() or (weights and not Path(weights).exists()):
                print("skip, no checkpoint:", tag, seed)
                continue
            for r in replicas:
                out = VOL / f"fu_md/{molecule}_{model}/{tag}_seed{seed}/rep{r['seed']}_init{r['init_idx']}"
                if not (out / "result.json").exists():
                    jobs.append((molecule, str(model_dir), str(out), r["seed"], r["init_idx"], weights))
    print(f"{len(jobs)} replicas")
    if cpu:
        for job, res in zip(jobs, md_cpu.starmap(jobs, return_exceptions=True)):
            if isinstance(res, Exception):
                print("FAILED", job[2], repr(res))
        return
    if pack > 1:
        chunks = [jobs[i::-(-len(jobs) // pack)] for i in range(-(-len(jobs) // pack))]
        for chunk, res in zip(chunks, md_many.map(chunks, return_exceptions=True)):
            if isinstance(res, Exception):
                print("FAILED", repr(res))
        return
    for job, res in zip(jobs, md.starmap(jobs, return_exceptions=True)):
        if isinstance(res, Exception):
            print("FAILED", job[2], repr(res))


@app.function(volumes={"/vol": volume}, timeout=600)
def summarize(molecule: str, model: str = "schnet") -> str:
    """Fu et al.'s metric per variant: time to first bond failure (ps), mean ± SD over replicas.
    A run that ends without failure counts as max_ps (censored, Fu et al. report 300 for these);
    a temperature-guard or numerical stop counts as failing at the time it stopped."""
    import json
    import statistics

    root = VOL / f"fu_md/{molecule}_{model}"
    rows, out = {}, [f"# Fu et al. stability: {molecule} / {model}", "",
                     "| variant | seed | replicas | failed | time to failure, ps (mean ± SD) |", "|---|---|---|---|---|"]
    for res in sorted(root.glob("*_seed*/rep*/result.json")):
        r = json.loads(res.read_text())
        t = r["first_failure_ps"] if r["first_failure_ps"] is not None else r["simulated_ps"]
        rows.setdefault(res.parent.parent.name, []).append((t, r["status"] != "horizon_reached"))
    pooled = {}
    for run, v in rows.items():
        variant, seed = run.rsplit("_seed", 1)
        pooled.setdefault(variant, []).extend(v)
        ts = [t for t, _ in v]
        out.append(f"| {variant} | {seed} | {len(v)} | {sum(f for _, f in v)} | "
                   f"{statistics.mean(ts):.1f} ± {statistics.stdev(ts) if len(ts) > 1 else 0:.1f} |")
    for variant, v in pooled.items():
        ts = [t for t, _ in v]
        out.append(f"| **{variant}** | all | {len(v)} | {sum(f for _, f in v)} | "
                   f"**{statistics.mean(ts):.1f} ± {statistics.stdev(ts) if len(ts) > 1 else 0:.1f}** |")
    text = "\n".join(out)
    (root / "summary.md").write_text(text + "\n")
    volume.commit()
    return text


@app.function(volumes={"/vol": volume}, timeout=3 * 3600, cpu=8, memory=32768)
def hr(molecule: str, model: str = "schnet", variants: str = "", out_name: str = "hr.json"):
    """h(r) error of every finished run (scripts/fane_hr.py) -> results/fu_md/<molecule>_<model>/hr.json."""
    subprocess.run([PYTHON, "/opt/fane_hr.py", molecule, str(VOL / f"fu_md/{molecule}_{model}")]
                   + ([variants, out_name] if variants else []), check=True)
    volume.commit()


@app.function(volumes={"/vol": volume}, timeout=3600, cpu=4)
def check_traj(molecule: str, model: str = "schnet", quarantine: bool = False):
    """Finished replicas whose atoms.traj is shorter than result.json says (a container from an
    earlier, stopped attempt committed over it). quarantine=True moves them to fu_md_bad/ for a rerun."""
    import json
    import shutil
    count = ("import sys; from ase.io import Trajectory; "
             "[print(len(Trajectory(p))) for p in sys.argv[1:]]")
    root = VOL / f"fu_md/{molecule}_{model}"
    results = sorted(root.glob("*_seed*/rep*/result.json"))
    trajs = [str(r.parent / "atoms.traj") for r in results]
    lens = subprocess.run([PYTHON, "-c", count, *trajs], capture_output=True, text=True, check=True).stdout.split()
    bad = []
    for res, have in zip(results, map(int, lens)):
        n = round(json.loads(res.read_text())["simulated_ps"] * 20) + 1
        if have < n:
            bad.append(f"{res.parent.relative_to(root)} {have}/{n}")
            if quarantine:
                dest = VOL / f"fu_md_bad/{molecule}_{model}/{res.parent.relative_to(root)}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(res.parent), str(dest))
    volume.commit()
    return bad


@app.local_entrypoint()
def check(molecule: str = "aspirin", quarantine: bool = False):
    bad = check_traj.remote(molecule, quarantine=quarantine)
    print(f"{len(bad)} short trajectories" + (" (quarantined)" if quarantine else ""))
    for b in bad:
        print(" ", b)


@app.local_entrypoint()
def hr_report(molecules: str = "naphthalene,aspirin", model: str = "schnet", variants: str = "",
              out_name: str = "hr.json"):
    list(hr.starmap([(m, model, variants, out_name) for m in molecules.split(",")]))


@app.local_entrypoint()
def report(molecule: str = "naphthalene", model: str = "schnet"):
    print(summarize.remote(molecule, model))


@app.local_entrypoint()
def main(molecule: str = "naphthalene", model: str = "schnet", seeds: str = "0,1,2",
         lams: str = "", sweep: str = "naphthalene_fu", extra: str = "", pack: int = 1, cpu: bool = False,
         spawn: bool = False, extras_only: bool = False):
    """--spawn (with --detach) returns once queued, so a sleeping laptop cannot stop the runs."""
    args = (molecule, model, [int(s) for s in seeds.split(",")],
            [float(x) for x in lams.split(",") if x], sweep, extra, pack, cpu, extras_only)
    if spawn:
        print(f"launch call: {launch.spawn(*args).object_id}")
    else:
        launch.remote(*args)
