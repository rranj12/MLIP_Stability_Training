import numpy as np
import torch

from mlipstab.data.bonds import bond_list, nonbonded_floor
from mlipstab.detect import bond_deviation, extract_failure_pairs, nonbonded_collision


def water(n=5, oh=0.96):
    # O at origin, two H at ~104.5 degrees, small jitter across frames.
    rng = np.random.default_rng(0)
    ang = np.radians(104.5)
    base = np.array([[0, 0, 0], [oh, 0, 0], [oh * np.cos(ang), oh * np.sin(ang), 0]])
    return np.array([8, 1, 1]), base + 0.01 * rng.standard_normal((n, 3, 3))


def test_bond_list_finds_oh_bonds_only():
    z, coords = water()
    bonds, b0 = bond_list(z, coords)
    assert sorted(map(tuple, bonds.tolist())) == [(0, 1), (0, 2)]
    assert np.allclose(b0, 0.96, atol=0.02)


def test_nonbonded_floor_is_hh_pair():
    z, coords = water()
    bonds, _ = bond_list(z, coords)
    pairs, floor = nonbonded_floor(coords, bonds, tol=0.5)
    assert pairs.tolist() == [[1, 2]]
    assert 0.9 < floor[0] < 1.1  # H-H ~1.52 Å minus 0.5


def test_bond_statistics_do_not_depend_on_chunking(monkeypatch):
    from mlipstab.data import bonds as module

    z, coords = water(n=7)
    bonds, b0 = bond_list(z, coords)
    pairs, floor = nonbonded_floor(coords, bonds)
    chunks = module.frame_chunks
    assert [len(c) for c in chunks(coords, budget=18)] == [2, 2, 2, 1]  # 3 atoms: 9 pairs per frame
    monkeypatch.setattr(module, "frame_chunks", lambda c: chunks(c, budget=18))
    bonds2, b02 = bond_list(z, coords)
    pairs2, floor2 = nonbonded_floor(coords, bonds2)
    assert (bonds == bonds2).all() and np.allclose(b0, b02)
    assert (pairs == pairs2).all() and np.allclose(floor, floor2)


def test_bond_deviation_and_collision():
    bonds = torch.tensor([[0, 1]])
    pos = torch.tensor([[[0.0, 0, 0], [1.5, 0, 0], [0.2, 0, 0]]])
    assert torch.isclose(bond_deviation(pos, bonds, torch.tensor([1.0])), torch.tensor([0.5])).all()
    assert nonbonded_collision(pos, torch.tensor([[0, 2]]), torch.tensor([0.5])).item()


def test_extract_failure_pairs_takes_first_failure_and_lagged_anchor():
    T, R = 6, 3
    bonds, b0 = torch.tensor([[0, 1]]), torch.tensor([1.0])
    traj = torch.zeros(T, R, 2, 3)
    traj[..., 1, 0] = 1.0  # all bonds at equilibrium
    traj[4:, 1, 1, 0] = 1.4  # replica 1 fails from frame 4 on
    traj[5, 2, 1, 0] = 1.3  # replica 2 fails at frame 5
    reps, t_fail, x_fail, x_anchor = extract_failure_pairs(traj, bonds, b0, 0.25, lag_frames=3)
    assert reps.tolist() == [1, 2]
    assert t_fail.tolist() == [4, 5]
    assert torch.isclose(x_fail[0, 1, 0], torch.tensor(1.4)) and x_anchor[0, 1, 0].item() == 1.0


def test_out_of_support_flags_folded_pair_but_not_reference_frames():
    from mlipstab.detect import extract_failure_pairs, out_of_support, pair_range
    torch.manual_seed(0)
    ref = torch.tensor([[0., 0, 0], [1, 0, 0], [3, 0, 0]]) + 0.05 * torch.randn(50, 3, 3)
    lo, hi = pair_range(ref)
    assert not out_of_support(ref, lo, hi, 0.3).any()
    folded = ref[0].clone()
    folded[2] = torch.tensor([1.0, 1.0, 0.0])  # atom 2 folds back next to atom 0 (2.0 Å -> ~1.4 Å from 0)
    assert out_of_support(folded, lo, hi, 0.3)
    traj = torch.stack([ref[:4], ref[4:8]], dim=0).transpose(0, 1)  # (T=4, R=2, N, 3)
    traj = traj.clone()
    traj[2, 1] = folded
    bad_fn = lambda t: out_of_support(t, lo, hi, 0.3)
    replicas, fail_t, x_fail, x_anchor = extract_failure_pairs(traj, None, None, None, 1, bad_fn)
    assert replicas.tolist() == [1] and fail_t.tolist() == [2]
    assert torch.equal(x_anchor[0], traj[1, 1])
