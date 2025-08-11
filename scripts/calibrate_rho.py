"""Calibrate the prior correlation ρ for the blowout model.

This script takes a labelled dataset of historical sets with a binary indicator
`is_blowout` (1 if the set ended 6‑0, 6‑1 or 6‑2, otherwise 0), sweeps over a
grid of ρ values and evaluates the Brier score of the predicted blowout
probability.  It writes a CSV summarising the results and optionally
produces a reliability curve.

Usage:
    python scripts/calibrate_rho.py --cfg configs/default.yaml --grid 0.0,0.1,0.2,...,1.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import yaml
import torch

from ah.models.conditional_iid import blowout_probs_batch
from ah.accel.torch_mps import pick_device
from ah.viz.figures import reliability_curve

def parse_grid(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x]

def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_pred - y_true) ** 2)

def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the prior correlation rho")
    parser.add_argument("--cfg", dest="cfg", default="configs/default.yaml",
                        help="Path to a configuration YAML file")
    parser.add_argument("--infile", dest="infile", default="data/processed/minidemo.csv",
                        help="Path to a processed feature file (CSV or Parquet) with features and labels")
    parser.add_argument("--grid", dest="grid", required=True,
                        help="Comma‑separated list of rho values to evaluate")
    parser.add_argument("--outdir", dest="outdir", default="reports",
                        help="Directory to write output tables and figures")
    args = parser.parse_args()

    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    rho_values = parse_grid(args.grid)
    device = pick_device(cfg["compute"]["device"])
    dtype = torch.float32 if cfg["compute"]["dtype"] == "float32" else torch.float64

    # Load processed dataset with labels
    # Load dataset; support parquet or CSV fallback
    try:
        df = pd.read_parquet(args.infile)
    except Exception:
        df = pd.read_csv(args.infile)
    if "is_blowout" not in df.columns:
        raise SystemExit("Input parquet must contain an 'is_blowout' column for calibration.")

    results = []

    # Preload tensors per match for efficiency
    grouped = df.groupby("match_id")
    batches = []
    for mid, g in grouped:
        rec = g.iloc[0]
        xA = torch.tensor(np.stack(rec["xA"]), device=device, dtype=dtype).unsqueeze(0)
        xB = torch.tensor(np.stack(rec["xB"]), device=device, dtype=dtype).unsqueeze(0)
        z  = torch.tensor(np.stack(rec["z"]),  device=device, dtype=dtype).unsqueeze(0)
        s  = torch.tensor(np.stack(rec["s"]),  device=device, dtype=dtype).unsqueeze(0)
        wA = torch.tensor(np.stack(rec["wA"]), device=device, dtype=dtype).unsqueeze(0)
        wB = torch.tensor(np.stack(rec["wB"]), device=device, dtype=dtype).unsqueeze(0)
        beta = torch.tensor(rec["beta"], device=device, dtype=dtype)
        y = g["is_blowout"].iloc[0]
        batches.append((mid, xA, xB, z, s, wA, wB, beta, int(rec["s1"]), y))

    for rho in rho_values:
        preds = []
        labels = []
        for mid, xA, xB, z, s, wA, wB, beta, s1, y in batches:
            res = blowout_probs_batch(
                xA, xB, z, s, wA, wB, beta,
                rho=rho,
                sigma_g=cfg["model"]["sigma_g"],
                sigma_s=cfg["model"]["sigma_s"],
                s1=s1,
                herm_u=cfg["model"]["hermite_u"],
                herm_v=cfg["model"]["hermite_v"],
                device=device, dtype=dtype
            )
            p_blowout = float(res["P_blowout"][0].cpu())
            preds.append(p_blowout)
            labels.append(y)

        preds_np = np.array(preds)
        labels_np = np.array(labels)
        score = brier_score(labels_np, preds_np)
        results.append({"rho": rho, "brier": score})

    outdir = Path(args.outdir) / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    out_csv = outdir / "calibration_grid.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"Calibration grid written to {out_csv}")

    # Plot reliability curve for the best rho
    best = min(results, key=lambda r: r["brier"])
    best_rho = best["rho"]
    # Compute predictions again for best rho
    preds = []
    labels = []
    for mid, xA, xB, z, s, wA, wB, beta, s1, y in batches:
        res = blowout_probs_batch(
            xA, xB, z, s, wA, wB, beta,
            rho=best_rho,
            sigma_g=cfg["model"]["sigma_g"],
            sigma_s=cfg["model"]["sigma_s"],
            s1=s1,
            herm_u=cfg["model"]["hermite_u"],
            herm_v=cfg["model"]["hermite_v"],
            device=device, dtype=dtype
        )
        preds.append(float(res["P_blowout"][0].cpu()))
        labels.append(y)

    # Generate reliability curve plot
    fig = reliability_curve(np.array(preds), np.array(labels), bins=cfg["calibration"]["bins"])
    fig_dir = Path(args.outdir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "reliability_curve.png"
    fig.savefig(fig_path)
    print(f"Reliability curve saved to {fig_path}")

if __name__ == "__main__":
    main()
