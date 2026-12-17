# Short-set probabilities under a shared match effect

Game outcomes are conditionally independent given a latent effect. [Quadrature](src/ah/math/quadrature.py) integrates over that effect and a [Poisson–binomial recurrence](src/ah/math/dp.py) tracks the game count. The [model](src/ah/models/conditional_iid.py) combines these components.

For a small check, install NumPy, Matplotlib and pytest, then run `PYTHONPATH=src python -m pytest tests/test_calibration.py`. A forecast of 1.0 belongs in the rightmost bin even when the event fails. The full test suite also requires PyTorch. See [project dependencies](pyproject.toml).

The [example data](data/processed/minidemo.csv) illustrate the input shape. Recalibrate parameters on earlier observations and reserve later matches before interpreting the probabilities empirically.
