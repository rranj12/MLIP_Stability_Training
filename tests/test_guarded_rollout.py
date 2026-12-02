import sys
from pathlib import Path

import numpy as np
import torch

from mlipstab.md import guarded_rollout, rollout

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import event_failure_times, first_failure_with_events


def test_force_spike_is_counted_before_invalid_graph_and_collects_boundary_pair():
    x0 = torch.zeros(2, 2, 3)
    x0[:, 1, 0] = 1
    v0 = torch.zeros_like(x0)
    calls = []

    def force(x):
        assert x[:, 1, 0].max() < 3  # model cannot evaluate a scattered molecule
        calls.append(x.clone())
        f = torch.zeros_like(x)
        f[0, 1, 0] = 100000  # finite force spike at an otherwise intact geometry
        return f

    def step(x, v, f):
        pos = x + v
        f = force(pos)
        return pos, v + f, f

    bad = lambda x: (x[:, 1, 0] - 1).abs() > .5
    traj, failed, events = guarded_rollout(force, step, lambda x, v, f: x + v, x0, v0,
        n_steps=10, save_every=5, failed_fn=bad, anchor_lag=3)
    assert failed.tolist() == [True, False]
    assert len(events) == 1 and events[0]["step"] == 2
    assert events[0]["replicas"].tolist() == [0]
    assert bad(events[0]["x_fail"]).all()
    assert 1.5 < events[0]["x_fail"][0, 1, 0] < 1.501
    assert events[0]["proposal"][0, 1, 0] == 100001
    assert torch.equal(events[0]["x_anchor"], x0[:1])
    assert torch.equal(traj[:, 1], x0[1].expand(len(traj), -1, -1))
    # Post-restart snapshots are healthy, so evaluation must read the exact event.
    times = event_failure_times(events, 2, .5)
    t, observed = first_failure_with_events(np.zeros((len(traj), 2), bool), .0025, times)
    assert t.tolist() == [.001, .005] and observed.tolist() == [True, False]


def test_guard_leaves_healthy_integration_and_sampling_unchanged():
    x0, v0 = torch.zeros(2, 2, 3), torch.ones(2, 2, 3) * .01
    force = lambda x: -x
    def step(x, v, f):
        x = x + .1 * v
        f = force(x)
        return x, v + .1 * f + .001 * torch.randn_like(v), f
    bad = lambda x: torch.zeros(len(x), dtype=torch.bool)
    torch.manual_seed(0)
    expected, _ = rollout(force, step, x0, v0, 20, 5, bad)
    torch.manual_seed(0)
    actual, failed, events = guarded_rollout(force, step, lambda x, v, f: x + .1 * v,
        x0, v0, 20, 5, bad, anchor_lag=3)
    assert torch.equal(actual, expected) and not failed.any() and not events


def test_boundary_events_keep_actual_anchor_lag_and_failure_time():
    x0, v0 = torch.zeros(1, 1, 3), torch.zeros(1, 1, 3)
    v0[..., 0] = .1
    traj, failed, events = guarded_rollout(torch.zeros_like, lambda x, v, f: (x + v, v, f),
        lambda x, v, f: x + v, x0, v0, 10, 5, lambda x: x[:, 0, 0] > .65,
        anchor_lag=3, stop_frac=1)
    assert events[0]["step"] == 7
    assert torch.isclose(events[0]["x_anchor"][0, 0, 0], torch.tensor(.4))
    assert len(traj) == 3 and failed.all()


def test_restart_restores_forces_and_thermostat_state_for_integrators_that_step_from_forces():
    x0, v0 = torch.zeros(2, 1, 3), torch.zeros(2, 1, 3)
    calls, resets = [], []

    def force(x):
        assert x.abs().max() < 10  # the spiked force must never be integrated after the restart
        calls.append(1)
        f = torch.zeros_like(x)
        if len(calls) == 3:
            f[0] = 100000
        return f

    def step(x, v, f):  # Nose-Hoover-like: kicks with the forces it is handed
        v = v + f
        x = x + v
        return x, v, force(x)

    traj, failed, events = guarded_rollout(force, step, lambda x, v, f: x + v + f, x0, v0,
        n_steps=6, save_every=3, failed_fn=lambda x: x[:, 0, 0].abs() > .5, anchor_lag=1,
        reset_fn=lambda bad: resets.append(bad.tolist()))
    assert failed.tolist() == [True, False]
    assert len(events) == 1 and events[0]["step"] == 3
    assert resets == [[True, False]]
    assert torch.equal(traj, torch.zeros_like(traj))
