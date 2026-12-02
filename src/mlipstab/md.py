"""Batched MD rollout with online failure checks (backend-agnostic).

    force_fn(x)        -> forces (R, N, 3)
    step_fn(x, v, f)   -> (x, v, f) after one integrator step
    failed_fn(x)       -> (R,) bool, evaluated on every saved frame

Replicas that fail a check are put back on their starting state so that one
collapsed geometry cannot produce NaN forces for the whole batch (StABlE's
calculator asserts on NaN). Their failing frame is saved before the reset, so
`first failure` is still read off the returned trajectory.
"""

from collections import deque

import torch


@torch.no_grad()
def boundary_frame(start, end, failed_fn):
    """Localize a finite failed proposal to the valid/invalid boundary on its drift segment."""
    if not torch.isfinite(end).all():
        raise FloatingPointError("Cannot localize a non-finite MD proposal")
    low = torch.zeros(len(start), 1, 1, device=start.device)
    high = torch.ones_like(low)
    for _ in range(40):
        mid = (low + high) / 2
        bad = failed_fn(start + mid * (end - start))[:, None, None]
        high, low = torch.where(bad, mid, high), torch.where(bad, low, mid)
    return start + high * (end - start)


@torch.no_grad()
def guarded_rollout(force_fn, step_fn, propose_fn, x0, v0, n_steps, save_every, failed_fn,
                    anchor_lag, stop_frac=None, store_device=None, progress_fn=None, event_fn=None,
                    reset_fn=None):
    """Check every drift before force evaluation; retain exact failure events separately.

    Position snapshots stay uniformly spaced. A failed replica restarts immediately;
    consumers must use events (not those post-restart snapshots) for first failures.
    propose_fn(x, v, f) is the integrator's next position. A restart also restores the
    starting forces (integrators that step from the current forces would otherwise reuse
    the spike), and reset_fn(bad) lets the caller reset per-replica thermostat state.
    """
    store_device = store_device or x0.device
    x, v = x0.clone(), v0.clone()
    failed = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    frames, history, events = [x0.detach().to(store_device)], deque(maxlen=anchor_lag), []
    history.append(x.detach())
    if progress_fn is not None:
        progress_fn(0, frames, failed)
    f = force_fn(x)
    f0 = f.clone()
    step = 0
    for step in range(1, n_steps + 1):
        try:
            proposal = propose_fn(x, v, f)
            bad = failed_fn(proposal) | ~torch.isfinite(proposal).all(dim=(1, 2))
            if bad.any():
                first = bad & ~failed
                if first.any():
                    ids = first.nonzero(as_tuple=True)[0]
                    xf = boundary_frame(x[ids], proposal[ids], failed_fn)
                    if not failed_fn(xf).all():
                        raise RuntimeError("Localized failure frame does not satisfy the detector")
                    events.append({"step": step, "replicas": ids.detach().cpu(),
                                   "x_fail": xf.detach().cpu(),
                                   "x_anchor": history[0][ids].detach().cpu(),
                                   "proposal": proposal[ids].detach().cpu()})
                    if event_fn is not None:
                        event_fn(events)
                failed |= bad
                sel = bad[:, None, None]
                x, v, f = torch.where(sel, x0, x), torch.where(sel, v0, v), torch.where(sel, f0, f)
                if reset_fn is not None:
                    reset_fn(bad)
            x, v, f = step_fn(x, v, f)
        except Exception as exc:
            if progress_fn is not None and hasattr(progress_fn, "failure"):
                progress_fn.failure(step, x, v, f, exc)
            raise
        history.append(x.detach())
        if step % save_every:
            continue
        frames.append(x.detach().to(store_device))
        if progress_fn is not None:
            progress_fn(step, frames, failed)
        if stop_frac is not None and failed.float().mean().item() >= stop_frac:
            break
    if progress_fn is not None:
        progress_fn(step, frames, failed, finished=True)
    return torch.stack(frames), failed, events


@torch.no_grad()
def rollout(force_fn, step_fn, x0, v0, n_steps, save_every, failed_fn,
            stop_frac=None, store_device=None, progress_fn=None, failure_fn=None):
    """Returns (traj (T, R, N, 3) with frame 0 = x0, failed_ever (R,) bool)."""
    store_device = store_device or x0.device
    x, v = x0.clone(), v0.clone()
    failed = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    frames = [x0.detach().to(store_device)]
    if progress_fn is not None:
        progress_fn(0, frames, failed)
    f = force_fn(x)
    step = 0
    for step in range(1, n_steps + 1):
        try:
            x, v, f = step_fn(x, v, f)
        except Exception as exc:
            if failure_fn is not None:
                failure_fn(step, x, v, f, exc)
            raise
        if step % save_every:
            continue
        frames.append(x.detach().to(store_device))
        bad = failed_fn(x) | ~torch.isfinite(x).all(dim=(1, 2))
        failed |= bad
        if bad.any():
            sel = bad[:, None, None]
            x, v = torch.where(sel, x0, x), torch.where(sel, v0, v)
            f = force_fn(x)
        if progress_fn is not None:
            progress_fn(step, frames, failed)
        if stop_frac is not None and failed.float().mean().item() >= stop_frac:
            break
    if progress_fn is not None:
        progress_fn(step, frames, failed, finished=True)
    return torch.stack(frames), failed
