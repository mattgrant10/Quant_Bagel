"""Gauss–Hermite quadrature rules.

The blowout model uses low order Hermite quadrature to integrate over
Gaussian random effects on the logit scale.  This module stores a
precomputed table of nodes and weights for orders 3 and 5, and exposes a
function to return them as tensors on a given device.
"""

from __future__ import annotations

import torch

_TABLE = {
    3: (
        [-1.224744871, 0.0, 1.224744871],
        [0.295408975, 1.181635900, 0.295408975],
    ),
    5: (
        [-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287],
        [0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324],
    ),
}

def hermite(n: int, device: str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Return nodes and weights for Gauss–Hermite quadrature of order ``n``.

    Parameters
    ----------
    n : int
        Order of the quadrature rule (3 or 5).  A ValueError is raised
        for unsupported orders.
    device : str
        Device on which to allocate the tensors (e.g. ``"cpu"`` or ``"mps"``).
    dtype : torch.dtype
        Desired floating point precision.

    Returns
    -------
    (xi, w) : tuple of torch.Tensor
        1‑D tensors containing the nodes and weights.
    """
    if n not in _TABLE:
        raise ValueError(f"Unsupported quadrature order: {n}")
    xi, w = _TABLE[n]
    return (
        torch.tensor(xi, device=device, dtype=dtype),
        torch.tensor(w, device=device, dtype=dtype),
    )
