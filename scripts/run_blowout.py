"""Convenience wrapper to run the blowout engine on a processed dataset.

This script simply forwards its arguments to the Typer CLI defined in
`ah.cli`.  It exists as a separate entry point to make it easy to create a
PyCharm run configuration without manually specifying `-m ah.cli`.
"""

import argparse
import subprocess

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the blowout probability engine")
    parser.add_argument("--cfg", dest="cfg", default="configs/default.yaml",
                        help="Configuration YAML file")
    parser.add_argument("--infile", dest="infile", default="data/processed/minidemo.csv",
                        help="Processed feature file (CSV or Parquet)")
    args = parser.parse_args()
    cmd = [
        "python", "-m", "ah.cli", "blowout",
        "--cfg", args.cfg,
        "--infile", args.infile,
    ]
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
