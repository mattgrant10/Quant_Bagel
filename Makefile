.PHONY: dev test lint blowout

# Install development dependencies in editable mode
dev:
	pip install -e ".[dev]"

# Run unit tests quietly
test:
	pytest -q

# Run the Ruff linter on source and tests
lint:
	ruff check src tests

# Execute the blowout CLI on the demo dataset
blowout:
	python -m ah.cli blowout --cfg configs/default.yaml --infile data/processed/minidemo.parquet
