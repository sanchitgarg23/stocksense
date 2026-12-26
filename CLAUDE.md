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
records: sales may understate demand when stockouts occur. Say so wherever forecasts
or reorder quantities are shown. Details: `docs/data.md`.

## Models and metrics

- Models: seasonal naive, weekday-mean-4, SARIMAX, Random Forest, XGBoost and
  an equal-weight ensemble (settings in `models`, strictly validated: unknown
  or missing keys are rejected; at most 6 SARIMAX orders, 12 Random Forest and
  20 XGBoost configurations).
- One interface: `fit(train)`, `predict(horizon, future)`; `future` carries no
  sales. Seeds passed explicitly; forecasts clipped at 0 and 0 on 25 December.
- Selection is frozen from windows 1-3 in `frozen/phase3_selection.json`,
  committed and tagged `phase3-frozen`. Never edit that file or retune after
  seeing windows 4-6; `make compare` refuses a changed or untagged file.
- Phase 4 rules (interval quantiles, shift threshold, every inventory
  setting) are frozen from windows 1-3 in `frozen/phase4_rules.json`,
  committed and tagged `phase4-frozen`. `make inventory` and `make export`
  refuse a changed or untagged file, or config settings that differ from it.
  Details: `docs/inventory.md`.
- Stock, order and cost values are simulated; mark them so everywhere. Keep
  the real M5 IDs; never invent product names.
- Primary metrics: WAPE and RMSSE. Secondary: MAE and bias. RMSSE scale comes
  from each window's training data only, after launch. Definitions and the
  selection rule: `docs/modelling.md`.

## How leakage is guarded

- Forecast strategy is `direct_buckets`: the 28-day horizon is split into
  buckets 1-7, 8-14, 15-21 and 22-28 with one model per bucket. In each
  bucket every sales lag and the rolling-window shift must be `>=` the
  bucket's last day (minimum lags 7, 14, 21, 28). `load_config()` rejects a
  config that breaks this, per bucket.
- Prices never use a full-history statistic (only current and trailing
  values). Future prices, events and SNAP days are assumed known; see
  `docs/modelling.md`.
- Every 25 December is a known closure (`closures` in config): missing as a
  training target and in lag/rolling inputs, forecast forced to 0 for every
  model, kept in scoring. The raw panel is never changed.
- `make features` replaces every sale after each origin with random values and
  checks that no feature changes; a deliberately leaky lag-1 control must be
  caught. `make baseline` does the same for forecasts.
- Backtest is locked: 6 consecutive, non-overlapping 28-day windows ending
  on the last sales date. Windows 1-3 are for tuning, 4-6 for final reporting
  only. Never tune on, or choose anything using, windows 4-6. Until Phase 3
  selection is final, only models in `evaluation.reporting_windows_open_for`
  (the baseline) may be scored on 4-6; `run_backtest` refuses the rest. Each window's
  model uses only data up to the day before it starts. Window dates come from
  `stocksense.evaluation.folds`, the single definition.
- Series selection ranks items only on data before window 1.
- Inventory uncertainty comes from tuning-window residuals only: rolling
  forecasts at the 12 windows 1-3 origins, on days up to 2016-02-28. Daily
  and cumulative (1-28 day) error quantiles are computed separately; daily
  bounds are never summed. Origins in windows 4-6 run only after the
  phase4-frozen tag.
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
  inventory/            intervals, shift warning, reorder policy, simulation, Phase 4 freeze
  export/               JSON for the frontend (schema-checked)
tests/                  pytest suite (m5_synthetic.py = M5-format fixture)
docs/data.md            dataset, schema, validation, backtest windows, caveats
docs/modelling.md       buckets, features, closures, models, metrics, selection, freeze, limits
docs/inventory.md       rolling forecasts, intervals, shift warning, reorder policy, simulation, export
docs/bulk_upload.md     "Your data" page: CSV formats, method, limits
docs/live_check.md      Phase 7: published forecast scored against the M5 evaluation-period actuals
frozen/                 phase3_selection.json, phase4_rules.json, phase7_baseline.json (tracked, tagged)
.github/workflows/       ci.yml (lint, tests on synthetic fixtures, web checks), pages.yml (deploy main)
scripts/                thin CLIs (download_data, check_real_output, verify_real_data)
data/{raw,interim,processed}/   data (git-ignored)
artifacts/{models,reports}/     run outputs (git-ignored)
notebooks/              exploration only
web/                    Next.js static site; reads web/public/data/*.json
  public/data/schema.json   JSON schema for the exported files
  src/app/                  pages: overview, product/[id], simulator, bulk ("Your data"), results, method, not-found
  src/components/           runway, charts, tables, controls (status colours only for status)
  src/lib/                  types.ts, reorder.ts (browser formulas), reorder_cases.json (shared cases)
  e2e/                      Playwright browser tests + axe checks
  scripts/                  serve.mjs (static server with sub-path), screenshots.mjs, lighthouse.mjs
docs/phase5_progress.md     Phase 5 done/left list and design-review findings
docs/screenshots/           every page at 375/768/1440 px, light and dark
docs/lighthouse.json        last measured Lighthouse scores
```

## Commands

- `make setup` — create `.venv`, install requirements and the package
- `make test` — run pytest
- `make check-config` — validate config.yaml
- `make data` — build the M5 panel (needs the Kaggle files in data/raw/)
- `make download` — fetch the M5 archive from Zenodo (MD5-checked) and the evaluation-period actuals (size and SHA-256 pinned) into data/raw/
- `make all-data` — download → data → check-data → eda, stopping at the first failure
- `make verify-data` — independently re-check the panel against the raw CSVs
- `make check-data` — check the real panel against the specification
- `make eda` — execute notebooks/01_eda.ipynb
- `make features` — per-bucket feature tables + leakage checks
- `make baseline` — seasonal-naive baseline through all 6 windows
- `make train` — tune every model on windows 1-3, select, write the frozen selection
- `make compare` — after the tag: run every frozen model on all 6 windows and analyse
- `make compare-report` — rewrite the comparison report from saved outputs (no refit)
- `make calibrate` — Phase 4 time check, windows 1-3 weekly forecasts, quantiles → frozen/phase4_rules.json
- `make inventory` — after the phase4-frozen tag: windows 4-6 coverage, shift warning, simulation
- `make export` — refit the selected model on all data, write web/public/data/*.json
- `make live-baseline` — weekday-mean-4 for 23 May-19 Jun 2016 from frozen rules (frozen and tagged phase7-baseline-frozen; never rerun to change it)
- `make bulk-config` — settings (web/public/data/bulk.json) and Python reference cases for the "Your data" page; reads no M5 data
- `make live-check` — score the published XGBoost and the tagged baseline against the actuals; summary numbers only
- `make live-context` — read-only: sales in the forecast weeks vs the 4 weeks before (2016, 2015, 2014), by category and store
- `make test-web` — browser formula tests (bun)
- `make web` — build the static site into web/out for `WEB_BASE_PATH` (default /stocksense)
- `make web-test` — build, then bun unit tests and Playwright browser + axe tests
- `make web-serve` — serve web/out at http://localhost:4173/stocksense/
- `make web-lighthouse`, `make web-screenshots` — with web-serve running
- `make help` — list all targets
