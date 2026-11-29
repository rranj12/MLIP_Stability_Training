import numpy as np
import torch

from mlipstab.losses.observable import boltzmann_weights, frame_hr


def test_boltzmann_estimator_matches_exact_gradient():
    # U_theta(x) = theta x^2 / 2 at temperature kT: x ~ N(0, kT/theta), <x^2> = kT/theta,
    # so d/dtheta (<x^2> - c)^2 = 2 (kT/theta - c) (-kT/theta^2).
    torch.manual_seed(0)
    kT, theta, c = 0.5, 2.0, 0.1
    x = torch.randn(400_000, dtype=torch.float64) * (kT / theta) ** 0.5
    w, loss = boltzmann_weights((x ** 2)[:, None], torch.tensor([c], dtype=torch.float64), kT)
    th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    (w * th * x ** 2 / 2).sum().backward()
    exact = 2 * (kT / theta - c) * (-kT / theta ** 2)
    assert abs(th.grad.item() - exact) < 0.02 * abs(exact)
    assert abs(loss.item() - (kT / theta - c) ** 2) < 0.01


def test_frame_hr_matches_numpy_density_histogram():
    x = torch.rand(3, 7, 3) * 4
    bins = np.linspace(0, 10, 501)
    for b in range(3):
        d = torch.pdist(x[b]).numpy()
        ref = np.histogram(d, bins, density=True)[0]
        np.testing.assert_allclose(frame_hr(x[b:b + 1])[0].numpy(), ref, atol=1e-4)
