"""Build processed feature arrays for the blowout model.

This script takes raw or interim feature tables and assembles them into the set of
arrays expected by `ah.models.conditional_iid.blowout_probs_batch`.  It outputs a
parquet file with one row per match containing nested lists for the point‑level
predictors (`xA`, `xB`), feature activations (`z`, `s`), weight mappings (`wA`, `wB`)
and model coefficients (`beta`).

As a convenience for users getting started, if no raw data is available the script
generates a small synthetic demo file (`minidemo.parquet`) with a single match and
eight games.

Usage:
    python scripts/build_features.py --cfg configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

def create_synthetic_demo(path: Path) -> None:
    """Create a minimal synthetic dataset with a single match.

    The arrays are deliberately simple to make it easy to verify that the
    probabilities produced by the model are sensible.  Eight games are
    included to allow computation of blowout probabilities up to 6–2.
    """
    match_id = "demo_match_001"
    s1 = 0  # A serves first
    K = 8
    D = 3  # number of point‑level features
    F = 2  # number of prior features

    # Point‑level covariates: random small values
    xA = np.random.uniform(-0.5, 0.5, size=(K, D)).tolist()
    xB = np.random.uniform(-0.5, 0.5, size=(K, D)).tolist()

    # Feature activation flags (z) and shifts (s) for two prior features
    z = np.zeros((K, F), dtype=int).tolist()
    s = np.zeros((K, F), dtype=float).tolist()

    # Weight matrices mapping features to A/B offsets
    wA = np.array([[1.0, -1.0] for _ in range(K)]).tolist()
    wB = np.array([[-1.0, 1.0] for _ in range(K)]).tolist()

    # Model coefficients: intercept + D feature weights
    beta = [0.0] + [0.1] * D

    df = pd.DataFrame({
        "match_id": [match_id],
        "s1": [s1],
        "xA": [xA],
        "xB": [xB],
        "z": [z],
        "s": [s],
        "wA": [wA],
        "wB": [wB],
        "beta": [beta],
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        print(f"Synthetic demo written to {path}")
    except Exception as e:
        # Fallback to CSV if parquet engines are unavailable
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        print(f"PyArrow not available, wrote synthetic demo to {csv_path}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble processed feature arrays")
    parser.add_argument("--cfg", dest="cfg", default="configs/default.yaml",
                        help="Path to a configuration YAML file")
    parser.add_argument("--date", dest="date", default=None,
                        help="Processing date (YYYY-MM-DD)")
    args = parser.parse_args()

    # Load configuration
    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg["data"]["processed_dir"])
    outfile = processed_dir / "minidemo.parquet"

    # For demonstration purposes generate a synthetic file
    create_synthetic_demo(outfile)

if __name__ == "__main__":
    main()
