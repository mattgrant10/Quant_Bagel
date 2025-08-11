"""Command line interface for the blowout model.

This module uses [Typer](https://typer.tiangolo.com/) to expose a
collection of subcommands that make it easy to run the blowout engine,
calibrate hyperparameters, and inspect the results.  To see a list of
available commands run `python -m ah.cli --help`.
"""

from __future__ import annotations

import json
import typer
import yaml
import torch
import pandas as pd
import numpy as np
from pathlib import Path

from ah.models.conditional_iid import blowout_probs_batch
from ah.accel.torch_mps import pick_device

app = typer.Typer(no_args_is_help=True)

@app.command()
def blowout(
    cfg: str = typer.Option("configs/default.yaml", help="Path to configuration YAML"),
    infile: str = typer.Option("data/processed/minidemo.csv", help="Processed feature file (.csv or .parquet)"),
    outdir: str = typer.Option("reports", help="Directory for output tables"),
) -> None:
    """Compute blowout probabilities for a processed dataset.

    Reads a parquet file with one row per match containing nested lists for the
    arrays expected by the model, computes the probability of winning a set
    6‑0, 6‑1 and 6‑2 and writes the results to a CSV in `reports/tables/`.
    """
    with open(cfg, "r") as f:
        C = yaml.safe_load(f)
    device = pick_device(C["compute"]["device"])
    dtype = torch.float32 if C["compute"]["dtype"] == "float32" else torch.float64
    # Load dataset; support parquet or CSV fallback if parquet engine unavailable
    try:
        df = pd.read_parquet(infile)
    except Exception:
        # Assume CSV if parquet not readable
        df = pd.read_csv(infile)

    group = df.groupby("match_id")
    batches = []
    for mid, g in group:
        rec = g.iloc[0]
        xA = torch.tensor(np.stack(rec["xA"]), device=device, dtype=dtype).unsqueeze(0)
        xB = torch.tensor(np.stack(rec["xB"]), device=device, dtype=dtype).unsqueeze(0)
        z  = torch.tensor(np.stack(rec["z"]),  device=device, dtype=dtype).unsqueeze(0)
        s  = torch.tensor(np.stack(rec["s"]),  device=device, dtype=dtype).unsqueeze(0)
        wA = torch.tensor(np.stack(rec["wA"]), device=device, dtype=dtype).unsqueeze(0)
        wB = torch.tensor(np.stack(rec["wB"]), device=device, dtype=dtype).unsqueeze(0)
        beta = torch.tensor(rec["beta"], device=device, dtype=dtype)
        res = blowout_probs_batch(
            xA, xB, z, s, wA, wB, beta,
            rho=C["model"]["rho"],
            sigma_g=C["model"]["sigma_g"],
            sigma_s=C["model"]["sigma_s"],
            s1=int(rec["s1"]),
            herm_u=C["model"]["hermite_u"],
            herm_v=C["model"]["hermite_v"],
            device=device, dtype=dtype
        )
        out = {
            "match_id": mid,
            "P60": float(res["P60"][0].cpu()),
            "P61": float(res["P61"][0].cpu()),
            "P62": float(res["P62"][0].cpu()),
            "P_blowout": float(res["P_blowout"][0].cpu()),
        }
        batches.append(out)
    outdf = pd.DataFrame(batches)
    Path(outdir, "tables").mkdir(parents=True, exist_ok=True)
    out_path = Path(outdir) / "tables" / "blowout_probs.csv"
    outdf.to_csv(out_path, index=False)
    typer.echo(f"Saved {out_path}")

if __name__ == "__main__":
    app()
