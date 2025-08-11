"""Plot payoff diagrams for blowout betting strategies.

This script demonstrates how to visualise the expected payoff of wagering on
straight–set outcomes under various price scenarios.  It loads a processed
dataset, obtains model probabilities and overlays bookmaker odds to compute
edges and Kelly fractions.

Usage:
    python scripts/plot_payoffs.py --cfg configs/default.yaml --infile data/processed/minidemo.parquet
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import torch

from ah.models.conditional_iid import blowout_probs_batch
from ah.models.payoff import implied_p, kelly_fraction
from ah.accel.torch_mps import pick_device
from ah.viz.figures import payoff_discrete_plot, payoff_smooth_plot

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot blowout payoff diagrams")
    parser.add_argument("--cfg", dest="cfg", default="configs/default.yaml",
                        help="Path to configuration YAML")
    parser.add_argument("--infile", dest="infile", default="data/processed/minidemo.csv",
                        help="Processed feature file (CSV or Parquet)")
    parser.add_argument("--odds", dest="odds", default="6.0,4.0,3.0",
                        help="Comma separated decimal odds for 6‑0,6‑1,6‑2 outcomes")
    parser.add_argument("--outdir", dest="outdir", default="reports",
                        help="Directory for generated figures")
    args = parser.parse_args()

    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    device = pick_device(cfg["compute"]["device"])
    dtype = torch.float32 if cfg["compute"]["dtype"] == "float32" else torch.float64

    # Load processed data
    # Load dataset; support parquet or CSV fallback
    try:
        df = pd.read_parquet(args.infile)
    except Exception:
        df = pd.read_csv(args.infile)
    odds_list = [float(x) for x in args.odds.split(",")]

    payoffs = []
    for _, rec in df.iterrows():
        xA = torch.tensor(np.stack(rec["xA"]), device=device, dtype=dtype).unsqueeze(0)
        xB = torch.tensor(np.stack(rec["xB"]), device=device, dtype=dtype).unsqueeze(0)
        z  = torch.tensor(np.stack(rec["z"]),  device=device, dtype=dtype).unsqueeze(0)
        s  = torch.tensor(np.stack(rec["s"]),  device=device, dtype=dtype).unsqueeze(0)
        wA = torch.tensor(np.stack(rec["wA"]), device=device, dtype=dtype).unsqueeze(0)
        wB = torch.tensor(np.stack(rec["wB"]), device=device, dtype=dtype).unsqueeze(0)
        beta = torch.tensor(rec["beta"], device=device, dtype=dtype)
        res = blowout_probs_batch(
            xA, xB, z, s, wA, wB, beta,
            rho=cfg["model"]["rho"],
            sigma_g=cfg["model"]["sigma_g"],
            sigma_s=cfg["model"]["sigma_s"],
            s1=int(rec["s1"]),
            herm_u=cfg["model"]["hermite_u"],
            herm_v=cfg["model"]["hermite_v"],
            device=device, dtype=dtype
        )
        ps = [float(res["P60"][0].cpu()), float(res["P61"][0].cpu()), float(res["P62"][0].cpu())]
        implied = [implied_p(o) for o in odds_list]
        edges = [p - q for p, q in zip(ps, implied)]
        kellys = [kelly_fraction(p, o) for p, o in zip(ps, odds_list)]
        payoffs.append({
            "match_id": rec["match_id"],
            "P60": ps[0], "P61": ps[1], "P62": ps[2],
            "odds60": odds_list[0], "odds61": odds_list[1], "odds62": odds_list[2],
            "edge60": edges[0], "edge61": edges[1], "edge62": edges[2],
            "kelly60": kellys[0], "kelly61": kellys[1], "kelly62": kellys[2],
        })

    outdir = Path(args.outdir) / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    df_payoff = pd.DataFrame(payoffs)
    fig1 = payoff_discrete_plot(df_payoff)
    fig1_path = outdir / "payoff_discrete.png"
    fig1.savefig(fig1_path)
    fig2 = payoff_smooth_plot(df_payoff)
    fig2_path = outdir / "payoff_smooth.png"
    fig2.savefig(fig2_path)
    print(f"Payoff diagrams saved to {fig1_path} and {fig2_path}")

if __name__ == "__main__":
    main()
