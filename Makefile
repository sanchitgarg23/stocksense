# StockSense task runner. Run `make help` for the list of targets.

PYTHON_BOOTSTRAP ?= python3.11
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.DEFAULT_GOAL := help
.PHONY: help setup test test-web check-config download data check-data verify-data eda all-data features baseline train compare compare-report calibrate inventory export clean clean-outputs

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

check-config: ## Validate config.yaml (types, buckets, per-bucket leakage guards)
	$(PY) -m stocksense.config config.yaml

download: ## Download the M5 archive from Zenodo, verify MD5, extract 3 CSVs into data/raw
	$(PY) scripts/download_data.py config.yaml

data: ## Build the M5 panel from data/raw (parquet + validation report)
	$(PY) -m stocksense.data.pipeline config.yaml

check-data: ## Check the real panel: 90 series, dates, 174,690 rows; list store zero days
	$(PY) scripts/check_real_output.py config.yaml

verify-data: ## Independently re-check the panel against the raw CSVs
	$(PY) scripts/verify_real_data.py config.yaml

eda: ## Execute the EDA notebook in place on the processed panel
	cd notebooks && ../$(VENV)/bin/jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb

all-data: ## download -> data -> check-data -> eda, stopping at the first failure
	$(MAKE) download
	$(MAKE) data
	$(MAKE) check-data
	$(MAKE) eda

features: ## Build per-bucket feature tables and run the leakage checks (needs `make data`)
	$(PY) -m stocksense.features.run config.yaml

baseline: ## Seasonal-naive baseline through all 6 backtest windows (needs `make data`)
	$(PY) -m stocksense.evaluation.run_baseline config.yaml

train: ## Tune every model on windows 1-3, select, write the frozen selection (needs `make data`)
	$(PY) -m stocksense.evaluation.train config.yaml

compare: ## Run every frozen model on all 6 windows and analyse (needs the tagged frozen selection)
	$(PY) -m stocksense.evaluation.compare config.yaml

compare-report: ## Rewrite the Phase 3 comparison report from saved outputs (no model is refitted or rescored)
	$(PY) -m stocksense.evaluation.compare config.yaml --report-only

calibrate: ## Phase 4: time check, weekly forecasts on windows 1-3, interval quantiles + shift threshold -> frozen/phase4_rules.json
	$(PY) -m stocksense.inventory.calibrate config.yaml

inventory: ## Phase 4, after the phase4-frozen tag: windows 4-6 forecasts, interval coverage, shift warning, inventory simulation
	$(PY) -m stocksense.inventory.run config.yaml

export: ## Refit the selected model on all data, forecast 28 days, write web/public/data/*.json (schema-checked)
	$(PY) -m stocksense.export.web config.yaml

test-web: ## Run the browser formula tests (needs bun)
	bun test web/src

clean: ## Remove caches and build files
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist src/*.egg-info

clean-outputs: ## Remove generated data, models and reports (keeps raw data)
	find data/interim data/processed artifacts -type f ! -name .gitkeep -delete

# --- Added in later phases ---------------------------------------------------
# web-dev / web-build: Next.js dev server / static export
