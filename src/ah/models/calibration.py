"""Calibration utilities for the blowout model.

This module provides simple helpers for computing common calibration
metrics such as the Brier score and expected calibration error (ECE), as
well as generating reliability curves.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the Brier score for binary outcomes.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth binary labels (0 or 1).
    y_pred : np.ndarray
        Predicted probabilities.

    Returns
    -------
    float
        The mean squared error between predictions and labels.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean((y_pred - y_true) ** 2))

def expected_calibration_error(y_true: np.ndarray, y_pred: np.ndarray, bins: int = 10) -> float:
    """Compute the Expected Calibration Error (ECE).

    This metric partitions the predicted probabilities into `bins` equally sized
    intervals and computes the weighted average of the absolute difference
    between the mean prediction and the mean outcome in each bin.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth binary labels.
    y_pred : np.ndarray
        Predicted probabilities.
    bins : int
        Number of bins for the reliability partition.

    Returns
    -------
    float
        The expected calibration error.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if bins < 1 or y_pred.ndim != 1 or not y_pred.size or y_true.shape != y_pred.shape:
        raise ValueError("Expected aligned non-empty vectors and at least one bin")
    if not np.all((0 <= y_pred) & (y_pred <= 1)):
        raise ValueError("Probabilities must be finite and between 0 and 1")
    # Keep a forecast of exactly one in the final bin.
    inds = np.searchsorted(np.linspace(0.0, 1.0, bins + 1)[1:-1], y_pred, side="right")
    ece = 0.0
    for b in range(bins):
        mask = inds == b
        if np.any(mask):
            pred_bin = y_pred[mask]
            true_bin = y_true[mask]
            bin_prob = float(pred_bin.mean())
            bin_true = float(true_bin.mean())
            ece += (len(pred_bin) / len(y_pred)) * abs(bin_prob - bin_true)
    return float(ece)

def reliability_curve_plot(y_true: np.ndarray, y_pred: np.ndarray, bins: int = 10):
    """Create a reliability curve plot using matplotlib.

    Returns the figure object so that callers can save it or further
    customise it.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if bins < 1 or y_pred.ndim != 1 or not y_pred.size or y_true.shape != y_pred.shape:
        raise ValueError("Expected aligned non-empty vectors and at least one bin")
    if not np.all((0 <= y_pred) & (y_pred <= 1)):
        raise ValueError("Probabilities must be finite and between 0 and 1")
    # Keep a forecast of exactly one in the final bin.
    inds = np.searchsorted(np.linspace(0.0, 1.0, bins + 1)[1:-1], y_pred, side="right")
    xs = []
    ys = []
    sizes = []
    for b in range(bins):
        mask = inds == b
        if np.any(mask):
            pred_bin = y_pred[mask]
            true_bin = y_true[mask]
            xs.append(pred_bin.mean())
            ys.append(true_bin.mean())
            sizes.append(len(pred_bin))
    fig, ax = plt.subplots()
    ax.scatter(xs, ys, s=np.array(sizes) * 10, alpha=0.6)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical frequency")
    ax.set_title("Reliability curve")
    return fig
