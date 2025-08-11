"""Meso‑level feature construction.

Meso features capture game‑level context, such as momentum or streaks.  This
placeholder implementation does not compute any real meso features; instead
it returns zero activation and shift matrices of the correct shape.  When
extending the model, replace these stubs with logic that computes your
desired meso signals.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, List

def build_meso_features(num_games: int, num_features: int) -> Tuple[List[List[int]], List[List[float]], List[List[float]], List[List[float]]]:
    """Construct meso‑level activation and weight matrices.

    Parameters
    ----------
    num_games: int
        Number of games in the set (typically 8 for computing probabilities up to 6‑2).
    num_features: int
        Number of meso features to include.

    Returns
    -------
    (z, s, wA, wB): tuple of lists of lists
        z: binary activations (0/1)
        s: shift values (floats)
        wA, wB: signed weights mapping features to A and B offsets
    """
    z = np.zeros((num_games, num_features), dtype=int).tolist()
    s = np.zeros((num_games, num_features), dtype=float).tolist()
    wA = np.zeros((num_games, num_features), dtype=float).tolist()
    wB = np.zeros((num_games, num_features), dtype=float).tolist()
    return z, s, wA, wB
