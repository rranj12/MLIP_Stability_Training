"""h(r) observable term (StABlE, Raja et al. TMLR 2025, Eq. 2 and 5) for our Stage B loop.

    L_obs = || <g>_theta - g_ref ||^2,   g(x) = h(r) of one frame (density histogram of all pair distances)

Its gradient needs no backpropagation through MD (Boltzmann estimator):

    dL/dtheta = 2 a^T d<g>/dtheta,   d<g>/dtheta = -(1/kT) Cov(g, dU/dtheta),   a = <g> - g_ref
             ~= sum_i w_i dU(x_i)/dtheta,   w_i = 2 a.(g_bar - g_i) / (kT (N - 1))

so the gradient of the surrogate sum_i w_i U(x_i), with w detached, is the unbiased N-sample estimator
(StABlE's Eq. 5 contracted with 2a). Samples x_i must come from the model's own Boltzmann distribution;
in our loop they are the stable frames of the cycle's rollout (off-policy by up to one cycle of updates;
StABlE re-simulates before every update).
"""

import torch

XLIM, N_BINS = 10.0, 500  # as Fu et al.'s observable.ipynb and scripts/fane_hr.py


def frame_hr(x, n_bins=N_BINS, xlim=XLIM):
    """Per-frame h(r): x (B, N, 3) -> (B, n_bins) density (integrates to 1 over (0, xlim])."""
    n = x.shape[1]
    i, j = torch.triu_indices(n, n, offset=1, device=x.device)
    d = (x[:, i] - x[:, j]).norm(dim=-1)  # (B, P)
    width = xlim / n_bins
    idx = (d / width).long().clamp(max=n_bins)  # n_bins = overflow, dropped
    counts = torch.zeros(x.shape[0], n_bins + 1, device=x.device).scatter_add_(1, idx, torch.ones_like(d))
    return counts[:, :n_bins] / (d.shape[1] * width)


def boltzmann_weights(g, g_ref, kT):
    """g (N, D) observables of N Boltzmann samples -> (w (N,), loss): sum_i w_i dU(x_i)/dtheta is the
    N-sample estimate of the gradient of loss = ||mean(g) - g_ref||^2."""
    g_bar = g.mean(dim=0)
    a = g_bar - g_ref
    return 2 * ((g_bar - g) @ a) / (kT * (g.shape[0] - 1)), (a ** 2).sum()


def hr_surrogate(energy_fn, model, x, g_ref, kT):
    """Returns (surrogate, loss): grad of `surrogate` w.r.t. parameters estimates grad of
    `loss` = ||mean_i h_i(r) - h_ref(r)||^2 on these samples (detached)."""
    with torch.no_grad():
        w, loss = boltzmann_weights(frame_hr(x), g_ref, kT)
    return (w * energy_fn(model, x)).sum(), loss
