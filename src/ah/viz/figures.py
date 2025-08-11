"""Plotting utilities for the blowout model.

Functions in this module produce static matplotlib figures given pandas
DataFrames or NumPy arrays.  They are intentionally free of any
interactive dependencies to facilitate use in automated pipelines.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Iterable, Tuple

def reliability_curve(pred: np.ndarray, true: np.ndarray, bins: int = 10):
    """Plot a reliability curve.

    Parameters
    ----------
    pred : np.ndarray
        Predicted probabilities.
    true : np.ndarray
        Ground truth binary outcomes (0/1).
    bins : int
        Number of bins for grouping predictions.

    Returns
    -------
    matplotlib.figure.Figure
        The resulting figure.
    """
    pred = np.asarray(pred)
    true = np.asarray(true)
    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    inds = np.digitize(pred, bin_edges) - 1
    xs = []
    ys = []
    sizes = []
    for b in range(bins):
        mask = inds == b
        if np.any(mask):
            xs.append(pred[mask].mean())
            ys.append(true[mask].mean())
            sizes.append(len(pred[mask]))
    fig, ax = plt.subplots()
    ax.scatter(xs, ys, s=np.array(sizes) * 10, alpha=0.6)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical probability")
    ax.set_title("Reliability curve")
    return fig

def payoff_discrete_plot(df: pd.DataFrame):
    """Plot discrete expected payoff for each outcome.

    The input DataFrame must contain columns: `P60`, `P61`, `P62`,
    `odds60`, `odds61`, `odds62`, `edge60`, `edge61`, `edge62`, `kelly60`,
    `kelly61`, `kelly62`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots()
    outcomes = ["6-0", "6-1", "6-2"]
    probs = [df["P60"].mean(), df["P61"].mean(), df["P62"].mean()]
    edges = [df["edge60"].mean(), df["edge61"].mean(), df["edge62"].mean()]
    kellys = [df["kelly60"].mean(), df["kelly61"].mean(), df["kelly62"].mean()]
    ax.bar(outcomes, probs, color="#4c72b0", alpha=0.6, label="Model probability")
    ax.set_ylabel("Probability / Expected edge")
    ax2 = ax.twinx()
    ax2.plot(outcomes, edges, color="#dd8452", marker="o", label="Edge")
    ax2.plot(outcomes, kellys, color="#55a868", marker="s", label="Kelly fraction")
    ax2.set_ylabel("Edge / Kelly fraction")
    ax.set_title("Discrete blowout payoffs")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    return fig

def payoff_smooth_plot(df: pd.DataFrame):
    """Plot smoothed expected payoff as a function of implied probability.

    This function uses a simple kernel density estimator to smooth the
    relationship between model probability and edge.  It can help
    visualise how the edge varies across the probability spectrum.

    Returns
    -------
    matplotlib.figure.Figure
    """
    # Concatenate data for all outcomes
    ps = np.concatenate([
        df["P60"].to_numpy(),
        df["P61"].to_numpy(),
        df["P62"].to_numpy(),
    ])
    edges = np.concatenate([
        df["edge60"].to_numpy(),
        df["edge61"].to_numpy(),
        df["edge62"].to_numpy(),
    ])
    # Sort by probability
    order = np.argsort(ps)
    ps_sorted = ps[order]
    edges_sorted = edges[order]
    # Smooth with a rolling average
    window = max(1, len(ps_sorted) // 20)
    smooth_edges = np.convolve(edges_sorted, np.ones(window)/window, mode="same")
    fig, ax = plt.subplots()
    ax.plot(ps_sorted, smooth_edges, color="#4c72b0")
    ax.set_xlabel("Model probability")
    ax.set_ylabel("Expected edge")
    ax.set_title("Smoothed blowout edge curve")
    return fig

def kelly_heatmap(df: pd.DataFrame):
    """Plot a heatmap of Kelly fractions across outcomes and matches.

    Each cell represents the Kelly fraction for a specific scoreline in a
    match.  Colours indicate the fraction size.  This function can help
    identify particularly favourable or unfavourable opportunities.
    """
    outcomes = ["kelly60", "kelly61", "kelly62"]
    data = df[outcomes].to_numpy()
    fig, ax = plt.subplots()
    cax = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["match_id"])
    ax.set_xticks(range(len(outcomes)))
    ax.set_xticklabels(["6-0", "6-1", "6-2"])
    ax.set_title("Kelly fraction heatmap")
    fig.colorbar(cax, ax=ax, label="Kelly fraction")
    return fig
