import torch
import numpy as np
from ah.math.quadrature import hermite

def test_quadrature_accuracy():
    # Integrate f(x) = x^2 with respect to standard normal density
    # The true value of E[X^2] = 1.
    device = "cpu"
    dtype = torch.float64
    for n in [3, 5]:
        xi, w = hermite(n, device, dtype)
        # Gauss–Hermite quadrature approximates \int f(x) e^{-x^2} dx
        # To integrate against the standard normal density, multiply by 1/sqrt(pi)
        f = xi**2
        approx = torch.sum(w * f)
        approx /= torch.sqrt(torch.tensor(np.pi, dtype=dtype))
        assert abs(float(approx - 1.0)) < 1e-4
