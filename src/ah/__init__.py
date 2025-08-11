"""Top‑level package for the blowout model.

The `ah` namespace contains all submodules for AsymmetryHarvest (AH) lineage of
tennis modelling.  See the subpackages:

* `ah.math` – special functions, quadrature and dynamic programming.
* `ah.features` – feature wiring and prior mapping.
* `ah.models` – probabilistic models and payoff computation.
* `ah.viz` – tables and figures for diagnostics and reporting.
* `ah.cli` – command line interface using Typer.
"""

__all__ = [
    "math",
    "features",
    "models",
    "viz",
    "cli",
]
