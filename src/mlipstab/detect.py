"""Failure detection on batched replica positions (torch, any device)."""

import torch


def _pair_dist(pos, pairs):
    # pos: (..., N, 3); pairs: (P, 2) long -> (..., P)
    return (pos[..., pairs[:, 0], :] - pos[..., pairs[:, 1], :]).norm(dim=-1)


def bond_deviation(pos, bonds, b0):
    """Max |r_ij - b_ij| over bonds (Fu et al. criterion). pos (..., N, 3) -> (...)."""
    return (_pair_dist(pos, bonds) - b0).abs().amax(dim=-1)


def worst_bond(pos, bonds, b0):
    """Index into `bonds` of the most deviated bond. pos (..., N, 3) -> (...) long."""
    return (_pair_dist(pos, bonds) - b0).abs().argmax(dim=-1)


def nonbonded_collision(pos, pairs, floor):
    """True where any non-bonded pair is closer than its floor. pos (..., N, 3) -> (...)."""
    return (_pair_dist(pos, pairs) < floor).any(dim=-1)


def unstable(pos, bonds, b0, threshold, nb_pairs=None, nb_floor=None):
    """Combined criterion: bond deviation > threshold, or (optionally) a non-bonded collision."""
    bad = bond_deviation(pos, bonds, b0) > threshold
    if nb_pairs is not None:
        bad = bad | nonbonded_collision(pos, nb_pairs, nb_floor)
    return bad


def pair_range(frames):
    """Per-pair min and max distance over reference frames (T, N, 3) -> two (N, N) tensors."""
    d = torch.cdist(frames, frames)
    return d.amin(dim=0), d.amax(dim=0)


def out_of_support(pos, lo, hi, margin):
    """True where any atom pair (bonded or not) leaves [lo - margin, hi + margin], the range it
    takes in the reference frames. pos (..., N, 3) -> (...). Catches distorted-but-bonded states
    (e.g. an H folded onto a non-bonded C) that the bond-deviation rule cannot see."""
    d = torch.cdist(pos, pos)
    return ((d < lo - margin) | (d > hi + margin)).flatten(-2).any(dim=-1)


def extract_failure_pairs(traj, bonds, b0, threshold, lag_frames, bad_fn=None):
    """Find (x_fail, x_anchor) pairs in a saved rollout.

    traj: (T, R, N, 3) positions saved every few MD steps.
    For each replica that ever trips the criterion, x_fail is the first failing
    frame and x_anchor is the frame `lag_frames` earlier (clamped to frame 0),
    which should still be valid. Returns (replica_idx, fail_t, x_fail, x_anchor).
    bad_fn: optional (T, R, N, 3) -> (T, R) bool replacing the bond criterion.
    """
    bad = bond_deviation(traj, bonds, b0) > threshold if bad_fn is None else bad_fn(traj)  # (T, R)
    failed = bad.any(dim=0)
    replicas = failed.nonzero(as_tuple=True)[0]
    fail_t = bad[:, replicas].float().argmax(dim=0)  # first True per replica
    anchor_t = (fail_t - lag_frames).clamp(min=0)
    x_fail = traj[fail_t, replicas]
    x_anchor = traj[anchor_t, replicas]
    return replicas, fail_t, x_fail, x_anchor
