"""Final failure reporting must distinguish collapse from censoring."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from ase import Atoms
from ase.io import Trajectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fane_hr


def saved_run(tmp_path, lengths, steps, failure):
    run = tmp_path / "runs/stageA_seed0/rep123_init857"
    run.mkdir(parents=True)
    with Trajectory(str(run / "atoms.traj"), "w") as trajectory:
        for length in lengths:
            trajectory.write(Atoms("H2", positions=[[0, 0, 0], [length, 0, 0]], cell=[30]*3))
    (run / "result.json").write_text(json.dumps({
        "md_steps": steps, "save_every_steps": 100, "simulated_ps": steps * .0005,
        "first_failure_ps": failure, "status": "bond_failure" if failure else "temperature_guard"}))
    return run


def test_last_saved_frame_failure_is_not_reported_as_censored(tmp_path, monkeypatch):
    saved_run(tmp_path, [.74, .74, 1.5], 200, .1)
    np.savez(tmp_path / "md17_toy.npz", R=np.array([[[0, 0, 0], [.74, 0, 0]]]))
    monkeypatch.setattr(fane_hr, "DATA", tmp_path)
    fane_hr.main("toy", tmp_path / "runs")
    report = json.loads((tmp_path / "runs/hr.json").read_text())
    row = report["stageA_seed0/rep123_init857"]
    assert row["bond_failure_ps"] == .1
    assert row["termination_status"] == "bond_failure"


def test_termination_between_saves_does_not_require_nonexistent_frame(tmp_path):
    run = saved_run(tmp_path, [.74, .74], 160, None)
    reference = torch.tensor([[[0., 0, 0], [.74, 0, 0]]])
    trajectory, _, trimmed = fane_hr.load_run(run, reference)
    assert len(trajectory) == 2 and trimmed == 0
