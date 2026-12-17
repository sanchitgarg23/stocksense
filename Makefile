# StockSense task runner. Run `make help` for the list of targets.

PYTHON_BOOTSTRAP ?= python3.11
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.DEFAULT_GOAL := help
.PHONY: help setup test check-config data check-data eda clean clean-outputs

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## Create .venv and install dependencies + the stocksense package
	$(PYTHON_BOOTSTRAP) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

test: ## Run the test suite
	$(PY) -m pytest

check-config: ## Validate config.yaml (types, horizon, leakage guards)
	$(PY) -m stocksense.config config.yaml

data: ## Build the M5 panel from data/raw (parquet + validation report)
	$(PY) -m stocksense.data.pipeline config.yaml

check-data: ## Check the real panel: 90 series, dates, 174,690 rows; list store zero days
	$(PY) scripts/check_real_output.py config.yaml

eda: ## Execute the EDA notebook in place on the processed panel
	cd notebooks && ../$(VENV)/bin/jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb

clean: ## Remove caches and build files
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist src/*.egg-info

clean-outputs: ## Remove generated data, models and reports (keeps raw data)
	find data/interim data/processed artifacts -type f ! -name .gitkeep -delete

# --- Added in later phases ---------------------------------------------------
# features:  build leakage-safe feature tables
# backtest:  rolling-origin evaluation of every model
# forecast:  fit on all data, forecast the next 28 days
# reorder:   turn forecasts into reorder recommendations
# export:    write JSON to web/public/data
# web-dev / web-build: Next.js dev server / static export
