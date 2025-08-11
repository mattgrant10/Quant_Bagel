"""Conditional IID blowout engine.

The core of the blowout model lives in this file.  It defines a
batch‑compatible function for computing the probability that a tennis set
ends 6‑0, 6‑1 or 6‑2 given point‑level covariates, feature activations and
prior weights.  The implementation follows the specification laid out in
the accompanying documentation and unit tests.
"""

from __future__ import annotations

import torch
from ah.math.quadrature import hermite
from ah.math.special import expit, g_of_p
from ah.math.dp import pb_mass_at_5_batch
from ah.features.priors import make_offsets

@torch.no_grad()
def blowout_probs_batch(
    xA: torch.Tensor,
    xB: torch.Tensor,
    z: torch.Tensor,
    s: torch.Tensor,
    wA: torch.Tensor,
    wB: torch.Tensor,
    beta: torch.Tensor,
    rho: float,
    sigma_g: float,
    sigma_s: float,
    s1: int,
    herm_u: int = 3,
    herm_v: int = 3,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Compute blowout probabilities for a batch of matches.

    Parameters
    ----------
    xA, xB : torch.Tensor
        Tensors of shape (B, K, D) containing point‑level covariates for
        players A and B respectively.
    z, s : torch.Tensor
        Tensors of shape (B, K, F) containing binary feature activations and
        shift values used to compute prior offsets.
    wA, wB : torch.Tensor
        Tensors of shape (B, K, F) containing signed weights for features
        that map into the prior offset for A and B.
    beta : torch.Tensor
        A tensor of length D+1 containing the intercept and linear weights
        for the point‑level covariates.
    rho : float
        Correlation parameter controlling the strength of the prior offsets.
    sigma_g, sigma_s : float
        Standard deviations of the game‑ and set‑level random effects.
    s1 : int
        Indicator whether A serves first (0) or B serves first (1).
    herm_u, herm_v : int
        Orders of the Gauss–Hermite quadrature for the game and set random
        effects.  Valid values are 3 or 5.
    device : str
        Device on which to perform the computation.
    dtype : torch.dtype
        Floating point precision.

    Returns
    -------
    dict
        A dictionary with keys ``"P60"``, ``"P61"``, ``"P62"`` and
        ``"P_blowout"`` containing 1‑D tensors of length B with the
        corresponding probabilities.
    """
    B, K, D = xA.shape
    xi_u, w_u = hermite(herm_u, device, dtype)
    xi_v, w_v = hermite(herm_v, device, dtype)

    oA, oB = make_offsets(z, s, wA, wB, rho, omax=1.5)
    b0, bw = beta[0], beta[1:]
    etaA = b0 + (xA @ bw) + oA
    etaB = b0 + (xB @ bw) + oB

    # Determine server identity per game: A serves on even games if s1 == 0
    serve_A_on = (torch.arange(K, device=device) % 2 == (0 if s1 == 0 else 1)).view(1, K)
    serve_A_on = serve_A_on.expand(B, K)

    P60 = torch.zeros(B, device=device, dtype=dtype)
    P61 = torch.zeros_like(P60)
    P62 = torch.zeros_like(P60)

    # Integrate over set‑level random effect v
    for j in range(len(xi_v)):
        v = (2.0**0.5) * sigma_s * xi_v[j]
        # Accumulate integrals over game‑level random effect u for each game
        acc = torch.zeros(B, K, device=device, dtype=dtype)
        for i in range(len(xi_u)):
            u = (2.0**0.5) * sigma_g * xi_u[i]
            pA = expit(etaA + u + v)
            pB = expit(etaB + u + v)
            pi = torch.where(serve_A_on, g_of_p(pA), 1.0 - g_of_p(pB))
            acc += w_u[i] * pi
        pi_v = acc  # (B,K)

        for r, store in zip([0, 1, 2], [P60, P61, P62]):
            N = 6 + r
            mass5 = pb_mass_at_5_batch(pi_v[:, : N - 1])
            store += w_v[j] * mass5 * pi_v[:, N - 1]

    return {
        "P60": P60,
        "P61": P61,
        "P62": P62,
        "P_blowout": P60 + P61 + P62,
    }
