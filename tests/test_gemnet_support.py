"""GemNet campaign boundaries and support-only failures, without cloud compute."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gemnet_support as campaign
import sweep_lambda as sweep
import evaluate
from mlipstab.config import _merge, load_config
from mlipstab.detect import bond_deviation, out_of_support, pair_range
from mlipstab.mdsim_backend import MDSimBackend


def test_nose_hoover_pilot_template_changes_only_thermostat_exposure_and_grid():
    base = sweep.load_sweep(campaign.TEMPLATE)["systems"]["naphthalene_gemnet_t"]
    cfg = sweep.load_sweep(ROOT / "configs/sweep/gemnet_support_nh.yml")
    s = cfg["systems"]["naphthalene_gemnet_t"]
    assert cfg["grid"] == {"lam": [0, 30, 300], "seeds": [0]}
    resolve = lambda system, stage: _merge(load_config(system[stage]["config"]), system[stage]["overrides"])
    train, ev = resolve(s, "train"), resolve(s, "select_eval")
    assert train["simulate"]["integrator"] == ev["simulate"]["integrator"] == "NoseHoover"
    assert train["simulate"]["ttime"] == ev["simulate"]["ttime"] == 20.0
    assert train["simulate"]["guard_before_force"] and ev["simulate"]["guard_before_force"]
    assert (train["simulate"]["n_replicas"], train["stage_b"]["batch_pairs"], ev["simulate"]["length_ps"]) == (128, 16, 40)
    for stage, changed in (("train", train), ("select_eval", ev)):
        reference = resolve(base, stage)
        for section in changed:
            ignore = {"integrator", "ttime", "n_replicas", "length_ps", "batch_pairs"}
            if isinstance(changed[section], dict):
                assert ({k: v for k, v in changed[section].items() if k not in ignore}
                        == {k: v for k, v in reference[section].items() if k not in ignore}), section


def test_config_uses_fu_support_control_and_only_existing_pretraining_seed():
    cfg = sweep.load_sweep(campaign.TEMPLATE)
    assert len(sweep.jobs(cfg, "tune")) == 14
    assert cfg["grid"]["seeds"] == cfg["final"]["seeds"] == [0]
    assert cfg["select"]["criterion"] == "combined"
    for s in cfg["systems"].values():
        assert s["data"] == {"src": "data/forces_not_enough", "name": "md17", "size": "10k"}
        train = _merge(load_config(s["train"]["config"]), s["train"]["overrides"])
        assert train["detect"]["pair_margin"] == 0.3
        assert train["stage_b"]["fixed_budget"]
        assert train["simulate"]["guard_before_force"]
        assert train["stage_b"]["n_cycles"] * train["stage_b"]["steps_per_cycle"] == 1500
        assert not train["optim"]["reuse_stage_a_state"]
        assert train["stage_b"].get("obs_ratio", 0) == 0
        assert train["stage_b"]["restore_weight"] == 0
        ev = _merge(load_config(s["select_eval"]["config"]), s["select_eval"]["overrides"])
        assert ev["criteria"]["pair_reference_split"] == "train"
        assert ev["data"]["start_split"] == ev["accuracy"]["split"] == "tune"
        assert ev["observables"]["dihedrals"] is None
        assert ev["simulate"]["guard_before_force"]


def test_snapshot_copies_selected_ema_without_touching_pretraining(tmp_path):
    run, scale = tmp_path / "training", tmp_path / "scale.json"
    source = run / "model/checkpoints/epoch0260/ema.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"selected EMA")
    (source.parent / "resume.pt").write_bytes(b"raw optimizer")
    scale.write_text("{}")
    config = {"seed": 0, "model": {"name": "gemnet_t", "scale_file": "old"}}
    (source.parent.parent / "config.yml").write_text(yaml.safe_dump(config))
    (run / "budget.json").write_text(json.dumps({"status": "paused"}))
    (run / "progress.json").write_text(json.dumps({"best": {"ema": str(source), "epoch": 260},
                                                 "identity": {"scale_sha256": campaign.sha256(scale)}}))
    original = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    dest = tmp_path / "campaign/stage_a"
    record = campaign.snapshot(run, dest, scale)
    assert record["best"]["epoch"] == 260
    assert (dest / "checkpoints/best_checkpoint.pt").read_bytes() == b"selected EMA"
    assert not (dest / "checkpoints/best_training_checkpoint.pt").exists()
    saved = yaml.safe_load((dest / "checkpoints/config.yml").read_text())
    assert Path(saved["model"]["scale_file"]).read_text() == "{}"
    assert all(p.read_bytes() == b for p, b in original.items())
    with pytest.raises(FileExistsError):
        campaign.snapshot(run, dest, scale)
    (run / "budget.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(ValueError, match="Finish or pause"):
        campaign.snapshot(run, tmp_path / "other", scale)


def test_folded_nonbonded_pair_is_counted_by_training_and_selection():
    # Two O-H bonds retain length 1 while the H-O-H angle collapses.
    reference = torch.tensor([[[0., 0, 0], [1., 0, 0], [-0.3, 0.954, 0]]])
    folded = reference.clone()
    folded[0, 2] = torch.tensor([0.9, 0.436, 0])
    bonds, b0 = torch.tensor([[0, 1], [0, 2]]), torch.ones(2)
    assert not (bond_deviation(folded, bonds, b0) > 0.5).any()
    lo, hi = pair_range(reference)
    assert out_of_support(folded, lo, hi, 0.3).all()
    traj = torch.stack([reference, folded])
    assert evaluate.support_failures(traj, reference, 0.5).tolist() == [[False], [True]]


def test_support_backend_collects_failure_with_unchanged_bonds():
    backend = MDSimBackend.__new__(MDSimBackend)
    ref = torch.tensor([[[0., 0, 0], [1., 0, 0], [-0.3, 0.954, 0]]])
    bad = ref.clone()
    bad[0, 2] = torch.tensor([0.9, 0.436, 0])
    backend.bonds, backend.b0 = torch.tensor([[0, 1], [0, 2]]), torch.ones(2)
    backend.frames = lambda split: ref
    backend.sample_train = lambda n: ref

    def langevin(x, steps, every, failed_fn, sim, **kwargs):
        assert not failed_fn(ref).any() and failed_fn(bad).all()
        return torch.stack([ref, bad]), torch.tensor([True])

    backend.langevin = langevin
    cfg = {"simulate": {"check_every_steps": 100, "max_ps": 0.05, "timestep_fs": 0.5,
                        "n_replicas": 1, "end_phase_fail_frac": 1},
           "detect": {"bond_threshold": 0.5, "pair_margin": 0.3, "anchor_lag_steps": 100}}
    xf, xa, frac = backend.make_simulate_fn(cfg)(None)
    assert torch.equal(xf, bad) and torch.equal(xa, ref) and frac == 1


def test_fresh_optimizer_keeps_explicit_gemnet_parameters():
    backend = MDSimBackend.__new__(MDSimBackend)
    backend.model = torch.nn.Linear(2, 1)
    cfg = {"optim": {"name": "AdamW", "lr": 1e-5, "reuse_stage_a_state": False,
                     "params": {"eps": 1e-7, "weight_decay": 2e-6, "amsgrad": True}}}
    opt = backend.make_optimizer(cfg)
    assert not opt.state and backend.optimizer_source is None
    for k, v in cfg["optim"]["params"].items():
        assert opt.param_groups[0][k] == v


def test_audit_refuses_overlap_and_real_frame_false_alarms(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    s = sweep.load_sweep(ROOT / "configs/sweep/gemnet_support.yml")["systems"]["naphthalene_gemnet_t"]
    s["train"]["config"] = str(ROOT / "configs/margin/base.yml")
    rng = np.random.default_rng(42)
    ref = np.array([[0., 0, 0], [1., 0, 0], [-0.3, 0.954, 0]])
    coords = ref + rng.normal(0, 0.001, (24, 3, 3))
    raw = tmp_path / "data/forces_not_enough/md17/md17_naphthalene.npz"
    raw.parent.mkdir(parents=True)
    np.savez(raw, R=coords)
    base = sweep.split_dir(s)
    for i, sp in enumerate(("train", "val", "test", "tune")):
        (base / sp).mkdir(parents=True)
        np.savez(base / sp / "nequip_npz.npz", R=coords[6*i:6*(i+1)], z=[8, 1, 1])
    report = campaign.audit_data(s, tmp_path)
    assert all(r["training_failures"] == r["selection_failures"] == 0 for r in report["counts"].values())
    np.savez(base / "tune/nequip_npz.npz", R=coords[:6], z=[8, 1, 1])
    with pytest.raises(ValueError, match="Overlapping"):
        campaign.audit_data(s, tmp_path)
    coords[18:, 2] = [0.9, 0.436, 0]
    np.savez(raw, R=coords)
    np.savez(base / "tune/nequip_npz.npz", R=coords[18:], z=[8, 1, 1])
    with pytest.raises(ValueError, match="Detector flags real"):
        campaign.audit_data(s, tmp_path)


def test_generated_arms_share_checkpoint_and_control_budget(tmp_path, monkeypatch):
    cfg = sweep.load_sweep(campaign.TEMPLATE)
    s = cfg["systems"]["aspirin_gemnet_t"]
    s["pretrained_dir"] = "results/gemnet_support/aspirin-v1/stage_a"
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    commands = []
    monkeypatch.setattr(sweep, "sh", lambda *args: commands.append(args))
    for lam in (None, 0, 0.1):
        sweep.run_one(cfg, s, "tune", lam, 0)
    for command in commands:
        body = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
        assert body["pretrained"]["dir"] == s["pretrained_dir"]
        if command[1] == "scripts/train_stability.py":
            assert body["detect"]["pair_margin"] == 0.3
            assert body["stage_b"]["fixed_budget"]


def test_guardrail_aborted_smoke_cannot_unlock_sweep(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "load_campaign", lambda _: (tmp_path, {"molecule": "aspirin"}, {}))
    for lam in (0, 0.1):
        directory = tmp_path / f"smoke/lam{lam:g}/aspirin_gemnet_t_seed0"
        directory.mkdir(parents=True)
        (directory / "history.json").write_text(json.dumps({
            "budget": {"complete": lam == 0}, "history": [{"guardrail_tripped": lam > 0}]}))
    with pytest.raises(ValueError, match="guardrail"):
        campaign.validate_smoke("test")
    assert not (tmp_path / "smoke_passed.json").exists()


def test_final_accuracy_requires_locked_selection_and_deduplicates_control(tmp_path, monkeypatch):
    import mlipstab.mdsim_backend as backend_module
    cfg = sweep.load_sweep(campaign.TEMPLATE)
    calls = []
    monkeypatch.setattr(campaign, 'load_campaign', lambda _: (tmp_path, {'molecule': 'naphthalene'}, cfg))
    def blocked(*args, **kwargs):
        raise SystemExit('run select first')
    monkeypatch.setattr(campaign, 'lock_final', blocked)
    class Backend:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs['checkpoint'])
            self.data = {'test': {'R': np.zeros((10000, 1, 3))}}
        def errors(self, split, batch_size):
            assert split == 'test'
            return .01, .002
    monkeypatch.setattr(backend_module, 'MDSimBackend', Backend)
    with pytest.raises(SystemExit):
        campaign.final_accuracy('attempt')
    assert calls == []
    monkeypatch.setattr(campaign, 'lock_final', lambda *a, **k: {'naphthalene_gemnet_t': 0.})
    report = campaign.final_accuracy('attempt')
    assert len(calls) == 2 and calls[0] is None
    assert set(report) == {'stageA', 'lam0'}
    assert all(row['frames'] == 10000 for row in report.values())
