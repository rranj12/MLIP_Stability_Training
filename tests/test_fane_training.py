"""Budget tests and exact continuation through the actual pinned upstream loop.

Set FANE_UPSTREAM to a local checkout for the upstream integration tests. They
execute its train/save/load/update_best methods on a tiny CPU model, never GemNet.
"""

import ast
import importlib.util
import logging
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fane_training', ROOT / 'scripts/fane_training.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def test_budget_reservations_cannot_reset_or_duplicate():
    ledger = {'budget_s': 72 * 3600, 'charged_s': 0, 'next_segment': 0}
    allocation = training.reserve_segment(ledger, 0)
    assert allocation == 23 * 3600
    assert ledger['charged_s'] == allocation
    with pytest.raises(ValueError, match='duplicate'):
        training.reserve_segment(ledger, 0)
    # A killed first attempt remains fully charged when resumed.
    training.reserve_segment(ledger, 1)
    assert ledger['charged_s'] == 46 * 3600
    training.settle_segment(ledger, allocation, 10 * 3600)
    assert ledger['charged_s'] == 33 * 3600


def test_budget_exhaustion_and_overrun_accounting():
    ledger = {'budget_s': 4000, 'charged_s': 200, 'next_segment': 0}
    assert training.reserve_segment(ledger, 0) is None
    training.settle_segment(ledger, 100, 120)
    assert ledger['charged_s'] == 220  # Charge overruns too.


@pytest.fixture
def upstream():
    root = Path(os.environ.get('FANE_UPSTREAM', '/tmp/fane-upstream-pilot'))
    if not (root / 'mdsim/trainers/trainer.py').exists():
        pytest.skip('Set FANE_UPSTREAM to the pinned MDsim checkout')
    training.preflight(root, ROOT / 'configs/reproduce/fane_gemnet_t_naphthalene/train.yml')
    return root


@pytest.fixture
def toy_class(upstream):
    # Extract the exact methods without importing unavailable CUDA/PyG packages.
    tree = ast.parse((upstream / 'mdsim/trainers/trainer.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Trainer')
    wanted = {'train', 'save', 'load_checkpoint', 'update_best'}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    namespace = {'torch': torch, 'os': os, 'time': time, 'logging': logging,
                 'distutils': SimpleNamespace(is_master=lambda: True, initialized=lambda: False),
                 'save_checkpoint': lambda state, checkpoint_dir, checkpoint_file:
                     torch.save(state, Path(checkpoint_dir) / checkpoint_file)}
    exec(compile(ast.Module(body=methods, type_ignores=[]), '<pinned trainer methods>', 'exec'), namespace)
    ema_spec = importlib.util.spec_from_file_location('pinned_ema', upstream / 'mdsim/modules/exponential_moving_average.py')
    ema_module = importlib.util.module_from_spec(ema_spec)
    ema_spec.loader.exec_module(ema_module)

    class Toy:
        train = namespace['train']
        save = namespace['save']
        load_checkpoint = namespace['load_checkpoint']
        update_best = namespace['update_best']

        def __init__(self, directory, clock):
            directory.mkdir(parents=True, exist_ok=True)
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            self.model = torch.nn.Module()
            self.model.module = torch.nn.Linear(1, 1)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01, amsgrad=True)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=0, factor=0.5)
            self.scheduler = SimpleNamespace(scheduler=scheduler, scheduler_type='ReduceLROnPlateau',
                                             step=lambda metrics: scheduler.step(metrics),
                                             get_lr=lambda: self.optimizer.param_groups[0]['lr'])
            self.ema = ema_module.ExponentialMovingAverage(self.model.parameters(), 0.9)
            dataset = torch.utils.data.TensorDataset(torch.arange(4, dtype=torch.float32).reshape(-1, 1))
            self.train_sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0)
            self.train_loader = torch.utils.data.DataLoader(dataset, batch_size=1, sampler=self.train_sampler)
            self.config = {'optim': {'max_epochs': 4}, 'task': {'primary_metric': 'forces_mae'},
                           'cmd': {'checkpoint_dir': str(directory), 'print_every': 100}, 'noddp': True}
            self.evaluator = SimpleNamespace(task_primary_metric={'s2ef': 'forces_mae'},
                                              update=lambda key, value, metrics: {key: {'metric': value}})
            self.name, self.device, self.cpu = 's2ef', torch.device('cpu'), True
            self.is_debug = self.is_hpo = False
            self.logger = self.scaler = self.test_loader = None
            self.val_loader = True
            self.normalizers = {}
            self.epoch = self.step = self.elapsed = 0
            self.early_stopping_lr, self.early_stopping_time = 1e-6, 604800
            self.train_dataset = SimpleNamespace(close_db=lambda: None)
            self.clock = clock

        def _forward(self, batch):
            # Exercise all three RNG streams, including DataLoader iterator RNG.
            noise = torch.rand(1) + np.random.random() + random.random()
            return self.model.module(batch[0] + noise)

        def _compute_loss(self, out, batch):
            return (out - batch[0]).square().mean()

        def _backward(self, loss):
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.ema.update()

        def _compute_metrics(self, out, batch, evaluator, metrics):
            return {'forces_mae': {'metric': float(out.detach().abs().mean())}}

        def validate(self, **kwargs):
            self.clock[0] += 2000
            return {'forces_mae': {'metric': [0.3, 0.2, 0.4, 0.5][int(self.epoch) - 1]}}

    return Toy


def assert_nested_equal(left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right


def test_native_loop_resume_matches_uninterrupted_optimizer_scheduler_ema_rng(toy_class, tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(training.time, 'monotonic', lambda: clock[0])
    full_dir, split_dir = tmp_path / 'full', tmp_path / 'split'
    full = toy_class(full_dir / 'checkpoints', clock)
    training.run_epochs(full, full_dir, {'config': 'fixed'}, 100000)
    full_rng = training.rng_state()
    clock[0] = 0.
    part = toy_class(split_dir / 'checkpoints', clock)
    first = training.run_epochs(part, split_dir, {'config': 'fixed'}, 5000)
    assert first['epoch'] == 1 and first['stop_reason'] == 'segment_complete'
    resumed = toy_class(split_dir / 'checkpoints', clock)
    final = training.run_epochs(resumed, split_dir, {'config': 'fixed'}, 100000, first['resume'])
    assert final['epoch'] == 4 and final['stop_reason'] == 'max_epochs'
    for a, b in ((full.model.state_dict(), resumed.model.state_dict()),
                 (full.optimizer.state_dict(), resumed.optimizer.state_dict()),
                 (full.scheduler.scheduler.state_dict(), resumed.scheduler.scheduler.state_dict()),
                 (full.ema.state_dict(), resumed.ema.state_dict())):
        assert_nested_equal(a, b)
    torch.testing.assert_close(training.rng_state()['torch'], full_rng['torch'], rtol=0, atol=0)
    assert training.rng_state()['python'] == full_rng['python']
    np.testing.assert_array_equal(training.rng_state()['numpy'][1], full_rng['numpy'][1])
    assert final['elapsed_s'] == 8000
    assert final['best']['epoch'] == 2  # Upstream overwrites its best at epoch 4.
    actual_best = torch.load(final['best']['ema'], map_location='cpu')
    assert actual_best['val_metrics']['forces_mae']['metric'] == 0.2
    upstream_best = torch.load(split_dir / 'checkpoints/best_checkpoint.pt', map_location='cpu')
    assert upstream_best['val_metrics']['forces_mae']['metric'] == 0.5
    state = torch.load(final['resume'], map_location='cpu')
    assert state['elapsed'] == 8000
    assert state['scheduler']['last_epoch'] == 4


def test_reject_resume_config_drift_and_partial_epoch(toy_class, tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(training.time, 'monotonic', lambda: clock[0])
    trainer = toy_class(tmp_path / 'checkpoints', clock)
    first = training.run_epochs(trainer, tmp_path, {'config': 'a'}, 5000)
    with pytest.raises(ValueError, match='matching config'):
        training.run_epochs(toy_class(tmp_path / 'checkpoints', clock), tmp_path,
                            {'config': 'b'}, 100000, first['resume'])
    payload = torch.load(first['resume'], map_location='cpu')
    payload['step'] = 3
    torch.save(payload, first['resume'])
    with pytest.raises(ValueError, match='complete epoch'):
        training.run_epochs(toy_class(tmp_path / 'checkpoints', clock), tmp_path,
                            {'config': 'a'}, 100000, first['resume'])
