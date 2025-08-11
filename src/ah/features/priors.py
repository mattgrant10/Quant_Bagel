"""Utilities for computing prior offsets.

The blowout model incorporates signed prior offsets to nudge the logits for
player A and player B in each game.  These offsets are based on micro, meso
and macro features indicating situational advantages and are scaled by a
correlation parameter `rho`.  The offsets are capped by `omax` to prevent
extreme values from destabilising the optimisation.
"""

from __future__ import annotations

import torch

def make_offsets(z: torch.Tensor, s: torch.Tensor, wA: torch.Tensor, wB: torch.Tensor,
                 rho: float, omax: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute prior offsets for players A and B.

    Parameters
    ----------
    z : torch.Tensor
        A (B,K,F) tensor of binary feature activations (1 if active, 0 otherwise).
    s : torch.Tensor
        A (B,K,F) tensor of shift values corresponding to the activation level
        of each feature.  Shifts are typically one of {0, 0.15, 0.30, 0.50}.
    wA : torch.Tensor
        A (B,K,F) tensor of signed weights mapping feature activations to
        player A's prior offset.
    wB : torch.Tensor
        A (B,K,F) tensor of signed weights mapping feature activations to
        player B's prior offset.
    rho : float
        Correlation parameter controlling the overall strength of the prior.
    omax : float
        Maximum absolute value of the offset.  Offsets will be clamped to
        ``[-omax, +omax]``.

    Returns
    -------
    (oA, oB) : tuple of torch.Tensor
        Each is a (B,K) tensor of prior offsets for players A and B.
    """
    # Multiply activation (z) by shift (s) and weight; then sum over features
    oA = (z * s * wA).sum(dim=-1) * rho
    oB = (z * s * wB).sum(dim=-1) * rho
    return oA.clamp(-omax, omax), oB.clamp(-omax, omax)
