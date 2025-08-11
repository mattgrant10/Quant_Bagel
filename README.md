# Blowout Bayes

`blowout-bayes` is a research-grade implementation of a conditional IID tennis blowout model.  It
supports fully Bayesian estimation of straight–set blowout probabilities (6‑0/6‑1/6‑2) in tennis
using a flexible feature wiring scheme, Gauss–Hermite quadrature over random effects and an exact
Poisson–binomial dynamic program.  The model is designed to be extensible, GPU–accelerated
via PyTorch and amenable to calibration and diagnostics.

## Features

* **Modular feature wiring:** separate micro/meso/macro modules that assemble point‑, game‑ and
  set‑level covariates and prior offsets from CSV tables.  Priors are mapped onto logits by
  configurable shifts and capped to prevent pathological values.
* **Conditional IID blowout engine:** Gauss–Hermite quadrature on logit‑scale random effects
  (`σ_g`, `σ_s`) and an exact Poisson–binomial DP on the set layer.  Output probabilities for
  straight–set wins (6‑0, 6‑1, 6‑2) and aggregate blowout probability.
* **Device aware:** supports CPU and Apple Silicon GPU (Metal via PyTorch MPS) with automatic
  selection through the `ah.accel.torch_mps.pick_device` helper.
* **Calibration & diagnostics:** scripts to sweep over the prior correlation ρ, compute reliability
  curves and choose the ρ that minimises Brier score.  Additional plotting utilities generate
  offset audits, quadrature node tables, payoff charts and Kelly heatmaps.
* **Clean CLI:** a `typer` powered command line exposes common workflows such as running the
  blowout engine on processed datasets, calibrating ρ and plotting payoffs.  See `python -m
  ah.cli --help` for available commands.

## Installation

The project is packaged with a `pyproject.toml`.  To install the package and its
development dependencies into a virtual environment, run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

On Apple Silicon machines you may need the Metal build of PyTorch.  If
`torch.backends.mps.is_available()` returns `False` after installation, reinstall with the CPU
build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Getting started

The repository is organised as follows:

```
blowout-bayes/
├─ pyproject.toml        # Project metadata and dependencies
├─ README.md             # This file
├─ Makefile              # Convenience targets for development
├─ configs/              # YAML configuration files
├─ data/                 # Raw/interim/processed data (not committed)
├─ reports/              # Generated tables and figures
├─ scripts/              # One–off scripts for ingestion, calibration, plotting
├─ src/ah/               # Core library code (features, models, viz)
└─ tests/                # Unit tests
```

To smoke test the math kernels and ensure everything is wired correctly, run:

```bash
pytest -q
```

To generate blowout probabilities from a processed dataset (`data/processed/minidemo.parquet`),
execute:

```bash
python -m ah.cli blowout --cfg configs/default.yaml --infile data/processed/minidemo.parquet
```

This will write a CSV to `reports/tables/blowout_probs.csv` with the probabilities for each
match.

## Further reading

For a detailed description of the model, see the inline documentation in
`src/ah/models/conditional_iid.py` and the docstrings in `src/ah/math/`.  The unit tests in
`tests/` provide concrete examples of expected behaviour.
