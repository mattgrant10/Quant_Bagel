"""Ingest data from the GoalServe feed.

This script is currently a placeholder.  In a full implementation it would fetch and parse
GoalServe tennis XML or JSON feeds, perform any necessary cleaning and normalisation, and
write parquet files into the `data/raw/` directory.  Since GoalServe is a commercial
service with proprietary access, users must supply their own credentials and adapt this
script accordingly.

Usage:
    python scripts/ingest_goalserve.py --cfg configs/default.yaml --date 2025-08-11
"""

import argparse
import datetime as dt
from pathlib import Path

import yaml

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest GoalServe data")
    parser.add_argument("--cfg", dest="cfg", default="configs/default.yaml",
                        help="Path to a configuration YAML file")
    parser.add_argument("--date", dest="date", required=True,
                        help="Date of the data to ingest (YYYY-MM-DD)")
    args = parser.parse_args()

    # Load configuration
    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    # Parse date argument
    try:
        run_date = dt.datetime.strptime(args.date, "%Y-%m-%d").date()
    except ValueError as e:
        raise SystemExit(f"Invalid date format: {args.date}") from e

    # Placeholder implementation
    raw_dir = Path(cfg["data"]["processed_dir"]).parents[1] / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Would ingest GoalServe data for {run_date} into {raw_dir}")

if __name__ == "__main__":
    main()
