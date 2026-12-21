from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_schnet import METHODS, configs
from train_stability import seed_crmse_buffer


def test_matched_schnet_configs(tmp_path):
    for molecule in ("aspirin", "naphthalene"):
        for seed in range(3):
            plans = {m: configs(m, molecule, seed, tmp_path / m, 1e-5) for m in METHODS}
            tune = plans["stageA"][1]
            assert all(evaluation == tune for _, evaluation in plans.values())
            assert tune["data"]["start_split"] == tune["accuracy"]["split"] == "tune"
            assert tune["criteria"]["pair_reference_split"] == "train"
            assert tune["pretrained"]["seed"] == seed
            stable = plans["stable"][0]
            crmse = plans["crmse"][0]
            plus = plans["plus"][0]
            assert Path(stable["model_dir"]).name == f"fane_seed{seed}"
            assert stable["size"] == crmse["data"]["size"] == "10k"
            assert stable["integrator"] == crmse["simulate"]["integrator"] == "NoseHoover"
            assert stable["n_replicas"] == crmse["simulate"]["n_replicas"] == 128
            assert crmse["optim"] == plus["optim"]
            assert not crmse["optim"]["reuse_stage_a_state"]
            assert crmse["crmse"]["batch_size"] == 100
            assert crmse["crmse"]["epochs"] * crmse["crmse"]["steps_per_epoch"] == 1500
            assert "stage_b" not in crmse
            assert plans["control"][0]["stage_b"]["lam"] == 0
            assert "pair_margin" not in plans["roam"][0]["detect"]
            assert plus["detect"]["pair_margin"] == 0.3


def test_guarded_crmse_buffer_keeps_crossings_excludes_restarts(monkeypatch):
    traj = torch.arange(6.).view(3, 2, 1, 1).expand(-1, -1, 2, 3)
    event = {"step": 3, "replicas": torch.tensor([0]), "x_fail": torch.full((1, 2, 3), 9.)}
    backend = SimpleNamespace(sample_train=lambda n: traj[0], device="cpu",
                              langevin=lambda *args: (traj, None), last_rollout_events=[event])
    cfg = {"detect": {}, "simulate": {"n_replicas": 2, "check_every_steps": 2,
                                      "guard_before_force": True, "timestep_fs": 0.5, "max_ps": 1}}
    monkeypatch.setattr(torch, "randint", lambda high, size, device: torch.arange(high))
    assert seed_crmse_buffer(backend, cfg, 6)[:, 0, 0].tolist() == [0, 1, 2, 3, 5, 9]


def test_stable_cli_preserves_nonzero_seed(tmp_path, monkeypatch):
    import compare_schnet
    import stable_from_margin

    def intercept(command, cwd, check):
        assert command[command.index("--seed") + 1] == "2"
        result = tmp_path / "stable_training_results/schnet"
        result.mkdir(parents=True)
        (result / "cycle1_epoch1.pt").touch()

    monkeypatch.setattr(stable_from_margin, "build_data", lambda *args: None)
    monkeypatch.setattr(compare_schnet.subprocess, "run", intercept)
    cfg, _ = configs("stable", "aspirin", 2, tmp_path, None)
    checkpoint = compare_schnet.run_training("stable", cfg, tmp_path)
    assert checkpoint.name == "cycle1_epoch1.pt"
