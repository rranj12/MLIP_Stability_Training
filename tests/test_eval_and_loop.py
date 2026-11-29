import numpy as np
import pytest
import torch

from mlipstab.buffer import FailureBuffer
from mlipstab.eval.observables import dihedral, free_energy_profile
from mlipstab.eval.stability import first_failure_time, kaplan_meier, median_survival
from mlipstab.train.stage_b import StageBConfig, run_stage_b


def test_first_failure_time_censors_survivors():
    unstable = np.array([[0, 0], [1, 0], [1, 0]], dtype=bool)
    t, obs = first_failure_time(unstable, dt_ps=10.0)
    assert t.tolist() == [10.0, 30.0] and obs.tolist() == [True, False]


def test_kaplan_meier_hand_example():
    # 4 replicas: failures at 1 and 2, two censored at 3 -> S = 3/4 then 3/4 * 2/3 = 1/2
    t, s = kaplan_meier([1, 2, 3, 3], [True, True, False, False])
    assert t.tolist() == [1, 2] and np.allclose(s, [0.75, 0.5])
    assert median_survival(t, s) == 2


def test_dihedral_known_angles():
    trans = np.array([[[1.0, 1, 0], [0, 0, 0], [0, 0, 1], [-1, -1, 1]]])
    cis = np.array([[[1.0, 0, 0], [0, 0, 0], [0, 0, 1], [1, 0, 1]]])
    assert np.isclose(abs(dihedral(trans, 0, 1, 2, 3)[0]), 180)
    assert np.isclose(dihedral(cis, 0, 1, 2, 3)[0], 0)


def test_free_energy_profile_min_is_zero():
    angles = np.random.default_rng(0).normal(0, 30, 10000)
    _, f = free_energy_profile(angles, kT=1.0, bins=36)
    assert np.isclose(np.nanmin(f), 0)


def test_buffer_is_fifo():
    buf = FailureBuffer(capacity=3)
    x = torch.arange(5.0).view(5, 1, 1).expand(5, 2, 3)
    buf.push(x, x)
    assert len(buf) == 3 and buf.items[0][0][0, 0].item() == 2.0


class Toy(torch.nn.Module):
    """U(x) = a * |x|^2 summed per configuration."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(0.0))


def test_stage_b_raises_failure_energy_and_stops():
    model = Toy()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    energy = lambda m, x: m.a * (x ** 2).sum(dim=(1, 2))
    fail = torch.ones(4, 2, 3)  # far from origin
    anchor = torch.zeros(4, 2, 3)
    calls = {"n": 0}

    def simulate(m):
        calls["n"] += 1
        frac = 0.5 if calls["n"] == 1 else 0.0
        return fail, anchor, frac

    cfg = StageBConfig(n_cycles=3, steps_per_cycle=300, margin_kT=10.0, lam=1.0)
    hist = run_stage_b(model, opt, cfg, simulate, energy,
                       ef_loss_fn=lambda m, b: torch.zeros(()),
                       val_force_mae_fn=lambda m: 1.0, log=lambda *_: None)
    gap = energy(model, fail[:1]) - energy(model, anchor[:1])
    assert gap.item() > 10.0 * 8.617e-5 * 500  # failure now sits above the margin
    assert len(hist) == 2  # second rollout has no failures -> stop


@pytest.mark.parametrize("fixed_budget", [False, True])
def test_stage_b_guardrail_restores_weights(fixed_budget):
    model = Toy()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    maes = iter([1.0, 2.0])  # baseline, then a 100% jump
    cfg = StageBConfig(n_cycles=3, steps_per_cycle=5, fixed_budget=fixed_budget)
    hist = run_stage_b(model, opt, cfg,
                       simulate_fn=lambda m: (torch.ones(2, 2, 3), torch.zeros(2, 2, 3), 0.5),
                       energy_fn=lambda m, x: m.a * (x ** 2).sum(dim=(1, 2)),
                       ef_loss_fn=lambda m, b: torch.zeros(()),
                       val_force_mae_fn=lambda m: next(maes), log=lambda *_: None)
    assert hist[-1]["guardrail_tripped"] and model.a.item() == 0.0


@pytest.mark.parametrize("lam", [0.0, 1.0])
@pytest.mark.parametrize("scenario", ["no_failures", "below_target", "margin_satisfied"])
def test_fixed_budget_keeps_supervised_updates(lam, scenario):
    model = Toy()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    cfg = StageBConfig(n_cycles=3, steps_per_cycle=4, fixed_budget=True, lam=lam)
    calls = {"ef": 0}
    fail = torch.ones(2, 2, 3) if scenario != "no_failures" else torch.empty(0, 2, 3)

    def energy(m, x):
        assert lam > 0, "lambda=0 must not depend on failure-energy calculations"
        # The margin is already satisfied; the shared offset has zero margin gradient.
        return m.a + 100 * (x ** 2).sum(dim=(1, 2))

    def ef_loss(m, batch):
        calls["ef"] += 1
        return (m.a - 1) ** 2

    cfg.grad_clip = 10.0
    hist = run_stage_b(model, opt, cfg,
                       simulate_fn=lambda m: (fail, torch.zeros_like(fail),
                                              0.5 if scenario == "margin_satisfied" else 0.001),
                       energy_fn=energy, ef_loss_fn=ef_loss,
                       val_force_mae_fn=lambda m: 1.0, log=lambda *_: None)
    assert calls["ef"] == 12
    assert [r["steps"] for r in hist] == [4, 4, 4]
    assert model.a.item() == pytest.approx(1 - 0.8 ** 12)


def test_stage_b_runs_with_counterfactual_anchor_and_restoring_hinge():
    from mlipstab.losses.anchors import make_anchor_fn

    model = Toy()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    bonds, b0 = torch.tensor([[0, 1]]), torch.tensor([1.0])
    x_fail = torch.tensor([[[0.0, 0, 0], [1.6, 0, 0]]])
    pushed = {}

    def anchor_fn(xf, xa):
        pushed["anchor"] = make_anchor_fn("counterfactual", bonds, b0)(xf, xa)
        return pushed["anchor"]

    cfg = StageBConfig(n_cycles=1, steps_per_cycle=20, restore_weight=0.1)
    hist = run_stage_b(model, opt, cfg,
                       simulate_fn=lambda m: (x_fail, torch.zeros_like(x_fail), 0.5),
                       energy_fn=lambda m, x: m.a * (x ** 2).sum(dim=(1, 2)),
                       ef_loss_fn=lambda m, b: torch.zeros(()),
                       val_force_mae_fn=lambda m: 1.0, anchor_fn=anchor_fn,
                       bonds=bonds, b0=b0, log=lambda *_: None)
    assert torch.isclose((pushed["anchor"][0, 1] - pushed["anchor"][0, 0]).norm(), torch.tensor(1.0))
    assert model.a.item() > 0 and hist[0]["steps"] >= 1


def test_stage_b_observable_term_is_scaled_to_ratio_and_logged():
    model = Toy()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    energy = lambda m, x: m.a * (x ** 2).sum(dim=(1, 2))
    x = torch.ones(2, 2, 3)
    ef = lambda m, b: (m.a - 1.0) ** 2  # gradient norm 2 at a = 0
    obs = lambda m, b: (3.0 * m.a, torch.tensor(0.5))  # surrogate gradient norm 3
    cfg = StageBConfig(n_cycles=1, steps_per_cycle=2, lam=0.0, fixed_budget=True, obs_ratio=0.5)
    hist = run_stage_b(model, opt, cfg, lambda m: (x, x, 0.5), energy, ef_loss_fn=ef,
                       val_force_mae_fn=lambda m: 1.0, log=lambda *_: None, obs_fn=obs)
    assert abs(hist[0]["obs_weight"] - 0.5 * 2 / 3) < 1e-6
    assert hist[0]["l_obs"] == 0.5
