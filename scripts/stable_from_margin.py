"""Option 3: StABlE Training (Raja et al., TMLR 2025), unmodified, starting from a margin-loss model.

    python stable_from_margin.py <molecule> <seed> <out_dir> <n_epochs> [start] [always]

start: lam<λ> (default lam0.001, a margin-loss model) or stageA (control: StABlE from Stage A).
always: 1 sets StABlE's own only_learn_if_unstable_threshold_reached: False, so it learns every epoch
(on stable replicas) instead of waiting until 75% of replicas are unstable.

1. Builds an MDsim model directory StABlE can load: the Stage A run's config.yml, and its
   best_checkpoint.pt with the weights replaced by the margin-loss Stage B weights
   (results/sweeps/<molecule>_fu/...). EMA is absent, so the margin weights are what StABlE trains.
2. Builds a data root over Fu et al.'s splits (StABlE's reference h(r) = the training frames'
   nequip_npz.npz, as StABlE does). StABlE also reads contiguous frames for a VACF it only logs;
   we give it the first 10,000 frames of the original MD17 trajectory.
3. Runs third_party/StABlE-Training/stable_training.py with the authors' MD17 config
   (configs/stable_training/md17/train.yml); only paths, molecule, size, seed and n_epochs change.
Runs in the mlipstab image of cloud/modal/app.py; launched by cloud/modal/options.py (stable).
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path("/root/repo")
STABLE = ROOT / "third_party/StABlE-Training"
FU = Path("/vol/data/forces_not_enough/md17")
DATA = Path("/vol/data/stable_fu")


def build_data(molecule, data=DATA):
    (data / "md17").mkdir(parents=True, exist_ok=True)
    link = data / "md17" / molecule
    if not link.exists():
        link.symlink_to(FU / molecule)
    contig = data / "contiguous-md17" / molecule / "10k" / "val"
    if not (contig / "nequip_npz.npz").exists():
        contig.mkdir(parents=True, exist_ok=True)
        raw = np.load(FU / f"md17_{molecule}.npz")
        np.savez(contig / "nequip_npz", z=raw["z"], R=raw["R"][:10000])
    # the reference h(r) and bond lengths StABlE uses must be Fu's training frames
    from mdsim.datasets.lmdb_dataset import LmdbDataset
    ref = np.load(FU / molecule / "10k/train/nequip_npz.npz")
    ds = LmdbDataset({"src": str(FU / molecule / "10k/train")})
    # MDsim's LMDB writer stores "length" as the last index, so every loader (Fu et al.'s training
    # included) sees one frame fewer than nequip_npz.npz holds.
    assert len(ref["R"]) - len(ds) in (0, 1), (len(ref["R"]), len(ds))
    for i in (0, len(ds) // 2, len(ds) - 1):
        np.testing.assert_allclose(ref["R"][i], ds[i].pos.numpy(), atol=1e-5)
    print(f"reference: {len(ds)} training frames of {molecule}", flush=True)


def build_model(molecule, seed, start, models):
    stage_a = Path(f"/vol/results/reproduce/fane_schnet_{molecule}/full_seed{seed}/"
                   f"md17-{molecule}_10k_schnet_seed{seed}/checkpoints")
    margin = Path(f"/vol/results/sweeps/{molecule}_fu/{molecule}_schnet/train/{start}/"
                  f"{molecule}_schnet_seed{seed}/ckpt.pt")
    dest = models / "schnet" / f"md17-{molecule}_10k_schnet" / "checkpoints"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(stage_a / "config.yml", dest / "config.yml")
    ckpt = torch.load(stage_a / "best_checkpoint.pt", map_location="cpu")
    a = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    m = a if start == "stageA" else {
        k.removeprefix("module."): v for k, v in torch.load(margin, map_location="cpu")["state_dict"].items()}
    assert set(a) - set(m) <= {"atomic_mass"} and not set(m) - set(a), (set(a) ^ set(m))
    ckpt["state_dict"] = {f"module.{k}": m.get(k, v) for k, v in a.items()}
    ckpt.pop("ema", None)
    torch.save(ckpt, dest / "best_checkpoint.pt")
    changed = max((m[k] - a[k]).abs().max().item() for k in m if m[k].dtype.is_floating_point)
    print(f"model: Stage A seed {seed} config + {start} weights (max change vs Stage A {changed:.4f})",
          flush=True)


def main(molecule, seed, out, n_epochs, start="lam0.001", always="0"):
    out = Path(out)
    build_data(molecule)
    build_model(molecule, seed, start, out / "init")
    cfg = {"includes": [str(STABLE / "configs/stable_training/md17/train.yml")],
           "src": str(DATA), "name": "md17", "molecule": molecule, "size": "10k", "model": "schnet",
           "model_dir": str(out / "init"), "log_dir": str(out), "seed": seed, "n_epochs": n_epochs}
    if always == "1":
        cfg["only_learn_if_unstable_threshold_reached"] = False
    (out / "stable.yml").write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, __file__, "--run-stable", "--config-yml", str(out / "stable.yml")],
                   cwd=STABLE, check=True)


def run_stable():
    """stable_training.py, unmodified, with one shim: StABlE's simulator and its OCPCalculator both
    open the test LMDB, and current py-lmdb refuses a second open of the same file in one process.
    Read-only handles are shared per path instead; nothing else changes."""
    import runpy
    sys.path.insert(0, str(STABLE))
    from mdsim.datasets import lmdb_dataset
    connect, cache = lmdb_dataset.LmdbDataset.connect_db, {}

    def connect_db(self, lmdb_path=None):
        key = str(Path(lmdb_path).resolve())
        if key not in cache:
            cache[key] = connect(self, lmdb_path)
        return cache[key]
    lmdb_dataset.LmdbDataset.connect_db = connect_db
    sys.argv = ["stable_training.py"] + sys.argv[2:]
    runpy.run_path(str(STABLE / "stable_training.py"), run_name="__main__")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--run-stable":
        run_stable()
    else:
        main(a[0], int(a[1]), a[2], int(a[3]), *a[4:6])
