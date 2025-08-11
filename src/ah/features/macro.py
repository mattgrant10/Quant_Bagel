"""Macro‑level feature construction.

Macro features capture set‑level trends such as player ratings or long‑term
form.  This placeholder implementation generates zero matrices for all
macro features.  Replace with your own domain knowledge to improve the
model.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, List

def build_macro_features(num_games: int, num_features: int) -> Tuple[List[List[int]], List[List[float]], List[List[float]], List[List[float]]]:
    """Construct macro‑level activation and weight matrices.

    Parameters
    ----------
    num_games: int
        Number of games in the set.
    num_features: int
        Number of macro features to include.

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
