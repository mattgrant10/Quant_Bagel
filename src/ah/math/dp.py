"""Poisson–binomial dynamic programming for game win distributions.

The function `pb_mass_at_5_batch` computes the probability of exactly five
successes in a sequence of Bernoulli trials with non‑identical success
probabilities.  It is used by the blowout model to evaluate the likelihood
that a set reaches the 5–0, 5–1 or 5–2 score before the final game.
"""

from __future__ import annotations

import torch

def pb_mass_at_5_batch(pi_prefix: torch.Tensor) -> torch.Tensor:
    """Compute the probability of winning exactly 5 games out of K.

    Parameters
    ----------
    pi_prefix : torch.Tensor
        A 2‑D tensor of shape (B, K) containing per‑game win probabilities
        for each batch element and game index.  The dynamic program will
        evaluate the probability of observing exactly five wins after K
        trials.

    Returns
    -------
    torch.Tensor
        A 1‑D tensor of length B with the probability of exactly five
        successes for each batch.
    """
    B, K = pi_prefix.shape
    f = torch.zeros(B, 6, device=pi_prefix.device, dtype=pi_prefix.dtype)
    f[:, 0] = 1.0
    for k in range(K):
        pk = pi_prefix[:, k]
        maxj = min(5, k + 1)
        for j in range(maxj, 0, -1):
            f[:, j] = f[:, j] * (1 - pk) + f[:, j - 1] * pk
        f[:, 0] = f[:, 0] * (1 - pk)
    return f[:, 5]
