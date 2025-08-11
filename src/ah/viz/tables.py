"""Tabular reporting utilities.

This module contains helper functions to assemble pandas DataFrames for
various diagnostics.  They are separate from the plotting code so that
tables can be generated independently of visualisation.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import List, Tuple

def quadrature_table(hermite_u: int, hermite_v: int, sigma_g: float, sigma_s: float):
    """Return a DataFrame describing the quadrature nodes and weights.

    Parameters
    ----------
    hermite_u, hermite_v : int
        Orders of the game and set quadrature rules.
    sigma_g, sigma_s : float
        Standard deviations of the random effects.

    Returns
    -------
    pd.DataFrame
        Columns: level ("game"/"set"), node, weight, sigma.
    """
    from ah.math.quadrature import hermite
    rows = []
    for level, n, sigma in [("game", hermite_u, sigma_g), ("set", hermite_v, sigma_s)]:
        xi, w = hermite(n, device="cpu", dtype=np.float64)
        for x, weight in zip(xi.numpy(), w.numpy()):
            rows.append({"level": level, "node": float(x), "weight": float(weight), "sigma": sigma})
    return pd.DataFrame(rows)

def offset_audit_table(match_id: str, oA: np.ndarray, oB: np.ndarray, active: List[List[str]]):
    """Create a table summarising prior offsets for a match.

    Parameters
    ----------
    match_id : str
        Identifier of the match.
    oA, oB : np.ndarray
        Offsets for players A and B of shape (K,).
    active : list of list of str
        Active feature names in each game.

    Returns
    -------
    pd.DataFrame
        Columns: match_id, game, oA, oB, active_features.
    """
    K = len(oA)
    rows = []
    for k in range(K):
        rows.append({
            "match_id": match_id,
            "game": k + 1,
            "oA": float(oA[k]),
            "oB": float(oB[k]),
            "active_features": ",".join(active[k]),
        })
    return pd.DataFrame(rows)
