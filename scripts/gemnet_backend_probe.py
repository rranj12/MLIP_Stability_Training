"""Pinned MDsim force predictions on tune frames, before any test evaluation."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml
from ase import Atoms
from mdsim.md.ase_utils import OCPCalculator


def run(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    model = Path(manifest["stage_a"]["model_dir"])
    data = Path("/vol/data/forces_not_enough/md17") / manifest["molecule"] / "10k"
    config = yaml.safe_load((model / "checkpoints/config.yml").read_text())
    config["run_dir"] = str(directory / "pinned_probe_calculator")
    os.chdir("/opt/MDsim")
    calculator = OCPCalculator(config_yml=config,
                               checkpoint=str(model / "checkpoints/best_checkpoint.pt"),
                               test_data_src=str(data / "train"))
    tune = np.load(data / "tune/nequip_npz.npz")
    forces = []
    for positions in tune["R"][:5]:
        atoms = Atoms(numbers=tune["z"], positions=positions, cell=[30., 30., 30.], pbc=True)
        atoms.calc = calculator
        forces.append(atoms.get_forces())
    np.save(directory / "pinned_tune_forces.npy", forces)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
