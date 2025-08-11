"""Special functions used by the blowout model.

This module wraps a handful of useful scalar functions in a tensor aware
form.  Importantly, it defines `g_of_p`, the game win probability in
advantage scoring, which is not available in the PyTorch standard
library.
"""

from __future__ import annotations

import torch

def expit(x: torch.Tensor) -> torch.Tensor:
    """Logistic (sigmoid) function.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.

    Returns
    -------
    torch.Tensor
        Elementwise logistic transform of ``x``.
    """
    return torch.sigmoid(x)

def g_of_p(p: torch.Tensor) -> torch.Tensor:
    """Advantage scoring game win probability.

    Given a point win probability on serve (``p``), compute the probability
    that the server wins the game under advantage scoring.  See e.g.
    O'Malley (2008) for the derivation.

    Parameters
    ----------
    p : torch.Tensor
        Probability of winning a point on serve.  Must lie in [0,1].

    Returns
    -------
    torch.Tensor
        Probability of winning the game on serve.
    """
    q = 1.0 - p
    straight = p**4 * (1 + 4*q + 10*q*q)
    deuce_prob = 20.0 * (p**3) * (q**3)
    from_deuce = (p**2) / (p**2 + q**2)
    return straight + deuce_prob * from_deuce
