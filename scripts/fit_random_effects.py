"""Placeholder script to fit random effects for the blowout model.

In a complete system this script would take historical data with labelled
blowout outcomes and use maximum likelihood or Bayesian techniques to fit the
hyperparameters controlling game and set level random effects (`sigma_g` and
`sigma_s`).  For now the script simply prints a message to remind users that
the functionality is not yet implemented.
"""

import argparse
import yaml

def main() -> None:
    parser = argparse.ArgumentParser(description="Fit random effects hyperparameters")
    parser.add_argument("--cfg", dest="cfg", default="configs/default.yaml",
                        help="Path to a configuration YAML file")
    args = parser.parse_args()

    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)
    print("Random effect fitting is not yet implemented.  Configure sigma_g and sigma_s in the YAML manually.")

if __name__ == "__main__":
    main()
