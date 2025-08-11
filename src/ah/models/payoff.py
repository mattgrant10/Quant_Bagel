"""Payoff and Kelly sizing utilities.

This module provides helper functions for working with decimal odds and
computing Kelly fractions.  It also includes a helper for evaluating the
pnl of a portfolio of straight‑set picks.
"""

from __future__ import annotations

import numpy as np

def implied_p(decimal_odds: float) -> float:
    """Convert decimal odds to implied probability.

    Parameters
    ----------
    decimal_odds : float
        Bookmaker decimal odds (e.g. 6.0 for 5/1).

    Returns
    -------
    float
        Implied probability (1 / decimal_odds).
    """
    return 1.0 / decimal_odds

def kelly_fraction(p: float, d: float) -> float:
    """Compute the Kelly fraction for a bet.

    Parameters
    ----------
    p : float
        Model probability of the outcome.
    d : float
        Decimal odds offered by the bookmaker.

    Returns
    -------
    float
        Fraction of bankroll to wager according to the Kelly criterion.  The
        result is clipped to the interval [0,1] and returns 0 when the
        bet has a negative edge or the odds are invalid.
    """
    b = d - 1.0
    if b <= 0:
        return 0.0
    return max(0.0, min(1.0, ((b * p) - (1 - p)) / b))

def portfolio_payoff(outcome_idx: int, picks: list[int], prices: list[float], stakes: list[float]) -> float:
    """Compute profit and loss of a portfolio on one outcome realisation.

    Parameters
    ----------
    outcome_idx : int
        Index of the actual outcome (e.g. 0 for 6‑0, 1 for 6‑1).
    picks : list[int]
        List of picked outcomes.  Each entry is an index corresponding to a
        particular scoreline.
    prices : list[float]
        Decimal odds for each pick.
    stakes : list[float]
        Fraction of bankroll staked on each pick.

    Returns
    -------
    float
        Profit and loss (pnl) relative to the bankroll.  Negative values
        indicate a loss.
    """
    pnl = -sum(stakes)
    if outcome_idx in picks:
        k = picks.index(outcome_idx)
        pnl += stakes[k] * (prices[k] - 1.0)
    return pnl
