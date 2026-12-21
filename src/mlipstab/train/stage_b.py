"""Stage B: alternate simulation (find failures) and learning (margin loss).

The loop is backend-agnostic: everything that touches MDsim / the model zoo is
injected as a callable, so the control flow is unit-testable on CPU and the
same loop drives SchNet, NequIP or MACE. See scripts/train_stability.py for
the MDsim glue.

    simulate_fn(model)            -> (x_fail (B,N,3), x_anchor (B,N,3), fail_frac float)
                                     run under torch.no_grad(); B may be 0
    energy_fn(model, x)           -> (B,) energies in eV for positions x (B,N,3)
    ef_loss_fn(model, batch_size) -> scalar energy/force loss on a labeled batch
    val_force_mae_fn(model)       -> float, validation force MAE (guardrail)

Optional:
    anchor_fn(x_fail, x_anchor)   -> replacement anchors (see losses/anchors.py)
    bonds, b0                     -> bond list + lengths, needed when restore_weight > 0
    obs_fn(model, batch_size)     -> (surrogate, h(r) loss) from losses/observable.py; used when
                                     obs_ratio > 0. Its weight is fixed at the first update so that
                                     the observable gradient norm is obs_ratio x the E/F gradient norm.
"""

import copy
from dataclasses import dataclass

import torch

from mlipstab.buffer import FailureBuffer
from mlipstab.detect import worst_bond
from mlipstab.losses.margin import bond_restoring_loss, margin_loss
from mlipstab.units import kT


@dataclass
class StageBConfig:
    n_cycles: int = 6
    steps_per_cycle: int = 500
    fixed_budget: bool = False  # keep all supervised updates; only the accuracy guardrail can abort
    batch_labeled: int = 8
    batch_pairs: int = 16
    lam: float = 0.1
    margin_kT: float = 10.0
    temperature: float = 500.0
    stop_grad_anchor: bool = False  # True only as an ablation (leaks into a global energy offset)
    anchor: str = "rollout"  # rollout | counterfactual | labeled (losses/anchors.py)
    restore_weight: float = 0.0  # weight of the bond-restoring force hinge; 0 = off
    restore_scale: float = 1.0  # eV/Å
    buffer_capacity: int = 2000
    stab_loss_tol: float = 1e-3  # end the learning phase early once failures are suppressed
    guardrail_rel: float = 0.10  # stop if val force MAE rises > 10% over Stage A
    stop_fail_frac: float = 0.05  # stop once < 5% of replicas fail in a rollout
    grad_clip: float = 1.0
    obs_ratio: float = 0.0  # > 0: add StABlE's h(r) term (option 2), scaled as described above
    obs_batch: int = 64
    device: str = "cpu"


def run_stage_b(model, optimizer, cfg, simulate_fn, energy_fn, ef_loss_fn,
                val_force_mae_fn, anchor_fn=None, bonds=None, b0=None, log=print, obs_fn=None,
                checkpoint=None):
    if cfg.restore_weight > 0 and bonds is None:
        raise ValueError("restore_weight > 0 needs bonds and b0")
    buffer = FailureBuffer(cfg.buffer_capacity)
    scale = kT(cfg.temperature)
    margin = cfg.margin_kT * scale
    base_mae = val_force_mae_fn(model)
    history = []
    obs_weight = None
    if cfg.obs_ratio > 0 and obs_fn is None:
        raise ValueError("obs_ratio > 0 needs obs_fn")

    for cycle in range(cfg.n_cycles):
        x_fail, x_anchor, fail_frac = simulate_fn(model)
        if x_fail.shape[0] > 0:
            if anchor_fn is not None:
                x_anchor = anchor_fn(x_fail, x_anchor)
            buffer.push(x_fail, x_anchor, cycle=cycle)
        record = {"cycle": cycle, "fail_frac": fail_frac, "buffer": len(buffer), "steps": 0}
        history.append(record)
        log(record)
        if not cfg.fixed_budget and fail_frac < cfg.stop_fail_frac:
            log("failure fraction below target; stopping")
            break
        if not cfg.fixed_budget and len(buffer) == 0:
            continue

        last_good = copy.deepcopy(model.state_dict())
        for step in range(cfg.steps_per_cycle):
            loss = ef_loss_fn(model, cfg.batch_labeled)
            l_stab = None
            l_obs = None
            if cfg.obs_ratio > 0:
                surrogate, l_obs = obs_fn(model, cfg.obs_batch)
                if obs_weight is None:
                    params = [p for p in model.parameters() if p.requires_grad]
                    norm = lambda y: torch.sqrt(sum((g ** 2).sum() for g in torch.autograd.grad(
                        y, params, retain_graph=True, allow_unused=True) if g is not None))
                    obs_weight = (cfg.obs_ratio * norm(loss) / norm(surrogate)).item()
                    log({"obs_weight": obs_weight})
                loss = loss + obs_weight * surrogate
            if len(buffer) and (cfg.lam != 0 or cfg.restore_weight > 0):
                xf, xa, _ = buffer.sample(cfg.batch_pairs, device=cfg.device)
                e_fail = energy_fn(model, xf)
                if cfg.stop_grad_anchor:
                    with torch.no_grad():
                        e_anchor = energy_fn(model, xa)
                else:
                    e_anchor = energy_fn(model, xa)
                l_stab = margin_loss(e_fail, e_anchor, margin, scale, cfg.stop_grad_anchor)
                loss = loss + cfg.lam * l_stab
                if cfg.restore_weight > 0:
                    k = worst_bond(xf, bonds, b0)
                    loss = loss + cfg.restore_weight * bond_restoring_loss(
                        xf, lambda x: energy_fn(model, x), bonds[k], b0[k], cfg.restore_scale)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if not cfg.fixed_budget and l_stab is not None and l_stab.item() < cfg.stab_loss_tol:
                break
        record.update(steps=step + 1, l_stab=l_stab.item() if l_stab is not None else None,
                      l_obs=l_obs.item() if l_obs is not None else None, obs_weight=obs_weight)

        mae = val_force_mae_fn(model)
        record["val_force_mae"] = mae
        if mae > (1 + cfg.guardrail_rel) * base_mae:
            log(f"guardrail: val force MAE {mae:.4f} > {1 + cfg.guardrail_rel:.2f} x "
                f"{base_mae:.4f}; restoring the previous cycle's weights and stopping")
            model.load_state_dict(last_good)
            record["guardrail_tripped"] = True
            break
        if checkpoint is not None:
            checkpoint(history, buffer.items)

    return history
