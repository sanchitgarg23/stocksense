# StockSense

Portfolio project: forecast 28 days of daily product demand and turn the
forecasts into reorder recommendations.

## Stack

- Python 3.11+, Pandas, Statsmodels, Scikit-learn, XGBoost, pytest.
- Frontend: Next.js, TypeScript, Tailwind, Recharts, exported as a static site.
- Python writes JSON files into `web/public/data/`; the frontend reads them.
  There is no backend.

## Rules

1. **Never invent metrics.** Every number in the UI and README comes from a
   pipeline run. If a number has not been produced by a run, leave a
   placeholder; do not estimate or type one in.
2. **No data leakage.** Features may use only data available at the forecast
   date (the forecast origin). This includes lags, rolling statistics,
   scaling/encoding fitted on data, early-stopping sets and any target-based
   feature.
3. **Logic lives in `src/` modules, not notebooks.** Notebooks may only import
   from `src/` to explore or plot. Use type hints everywhere and fixed seeds
   (`project.seed` in config.yaml).
4. **Settings live in `config.yaml`.** No magic numbers for horizons, lags,
   windows, hyperparameters, service levels or paths in code. Read them via
   `stocksense.config.load_config()`.
5. **Work only on the phase you are given.** At the end of each phase: run the
   tests, list what changed, state any weaknesses, and stop.

## Data caveat: sales are not demand

The target is units sold. Stockouts hide demand and M5 has no inventory
records, so forecasts are a lower bound on demand. Say so wherever forecasts
or reorder quantities are shown. Details: `docs/data.md`.

## Models and metrics

- Models: seasonal naive, SARIMAX, Random Forest, XGBoost (settings in
  `models`, strictly validated: unknown or missing keys are rejected).
- Primary metrics: WAPE and RMSSE. Secondary: MAE and bias.

## How leakage is guarded

- Forecast strategy is `direct`: one model predicts all 28 days from features
  known at the origin. Therefore every lag and the rolling-window shift must
  be `>= forecast.horizon_days`. `load_config()` rejects a config that breaks
  this.
- Backtest is locked: 6 consecutive, non-overlapping 28-day windows ending
  on the last sales date. Windows 1-3 are for tuning, 4-6 for final reporting
  only. Never tune on, or choose anything using, windows 4-6. Each window's
  model uses only data up to the day before it starts. Window dates come from
  `stocksense.evaluation.folds`, the single definition.
- Series selection ranks items only on data before window 1.
- Inventory uncertainty comes from tuning-window residuals only.
- Pre-launch days have `units_sold = NaN` and `status = not_launched`; never
  treat them as zeros.

## Layout

```
config.yaml             all settings
src/stocksense/
  config.py             typed config loader + validation
  seed.py               global seeding
  eda.py                EDA tables + computed findings (notebook only plots)
  viz.py                shared chart style and fixed colors
  data/                 M5 load, selection, joins, validation, pipeline CLI
  features/             leakage-safe features
  models/               seasonal naive, SARIMAX, Random Forest, XGBoost
  evaluation/           backtesting and metrics
  inventory/            reorder points and order quantities
  export/               JSON for the frontend
tests/                  pytest suite (m5_synthetic.py = M5-format fixture)
docs/data.md            dataset, schema, validation, backtest windows, caveats
scripts/                thin CLIs (download_data, check_real_output, verify_real_data)
data/{raw,interim,processed}/   data (git-ignored)
artifacts/{models,reports}/     run outputs (git-ignored)
notebooks/              exploration only
web/                    Next.js static site; reads web/public/data/*.json
```

## Commands

- `make setup` — create `.venv`, install requirements and the package
- `make test` — run pytest
- `make check-config` — validate config.yaml
- `make data` — build the M5 panel (needs the Kaggle files in data/raw/)
- `make download` — fetch the M5 archive from Zenodo (MD5-checked) into data/raw/
- `make all-data` — download → data → check-data → eda, stopping at the first failure
- `make verify-data` — independently re-check the panel against the raw CSVs
- `make check-data` — check the real panel against the specification
- `make eda` — execute notebooks/01_eda.ipynb
- `make help` — list all targets
