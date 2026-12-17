# Data: M5 Forecasting - Accuracy

## Source

Kaggle competition "M5 Forecasting - Accuracy" (Walmart unit sales). Download it
yourself, accept the competition rules on Kaggle, and unzip into `data/raw/`:

```
data/raw/sales_train_evaluation.csv   (or sales_train_validation.csv)
data/raw/calendar.csv
data/raw/sell_prices.csv
```

Raw files are git-ignored and must never be committed. Check the competition's
rules before publishing anything derived from them.

## Building the panel

```
make data
```

This runs `python -m stocksense.data.pipeline config.yaml` and writes:

| File | Contents |
|---|---|
| `data/processed/m5_panel.parquet` | one row per series per day (schema below) |
| `data/processed/m5_selected_series.csv` | the chosen items, their rank and pre-cutoff volume |
| `artifacts/reports/data_validation.json` | every validation count, the longest price gap per series, the ranking cutoff and backtest windows |

All settings (stores, categories, N, file names) are in `config.yaml` under `data.m5`.

## Series selection

- Stores: `CA_1`, `TX_1`, `WI_1`. Categories: `FOODS`, `HOBBIES`, `HOUSEHOLD`.
- Per store and category, the top 10 items by total units sold: 90 series.
- **Ranking uses only days before backtest window 1** (on or before its
  origin, `stocksense.evaluation.folds`). With the locked backtest that is
  2015-12-06 and earlier.
  Ranking on full history would favour items that happened to sell well
  inside the evaluation windows, which flatters the backtest. A test plants
  such an item and checks it is not chosen.
- Ties break on `item_id`, so the selection is deterministic.

## Panel schema

| Column | Meaning |
|---|---|
| `series_id` | `item_id` + `_` + `store_id` |
| `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` | M5 ids |
| `date`, `d`, `wm_yr_wk`, `weekday`, `wday`, `month`, `year` | calendar |
| `event_name_1/2`, `event_type_1/2`, `is_event` | events (two can share a day) |
| `snap` | SNAP day for the store's own state |
| `sell_price` | weekly price as published; NaN when M5 has no price row |
| `price` | `sell_price` forward-filled within the series after launch (past values only) |
| `price_was_filled` | `price` came from forward-filling (no published price that day) |
| `units_sold` | units sold; **NaN before launch** |
| `status` | `not_launched`, `zero_sales` or `sold` |
| `is_launched`, `launch_date` | launch = earlier of first priced day and first day with sales |
| `first_price_date`, `first_sale_date` | inputs to `launch_date` |
| `store_zero_day` | every launched series in the store sold zero that day (likely closure) |

### Not yet launched vs zero sales

M5 pads every item with zeros from the first day, even before it was stocked.
Those leading zeros are not observations of zero demand. The pipeline treats a
series as launched from the earlier of its first price row and its first sale.
Before that, `status = not_launched` and `units_sold = NaN`. After launch, a
zero is `zero_sales`.

Note: `launch_date` is computed from the full history. That is fine for
describing the data, but a model must only use launch information that was
known at its forecast origin.

## Validation

Hard failures (the run stops, and the report is still written with `errors`):

- duplicate sales ids or store/item rows; duplicate price keys (store, item, week)
- duplicate or non-consecutive calendar dates; sales days missing from the calendar
- missing or negative sales values; zero or negative prices
- configured stores missing from the sales file
- in the panel: duplicate series/date rows, missing dates, missing sales after
  launch, series that never launch, a selection/panel mismatch

Counted, not failing: prices missing before launch (expected), price gaps after
launch (forward-filled and flagged with `price_was_filled`), the longest price
gap per series (`price_gaps_by_series`: longest run of launched days without a
published price, missing days, filled days), series with sales before their first price,
launched rows with no price yet, and store zero days.

## Backtest windows

Locked in `config.yaml`: 6 consecutive, non-overlapping 28-day windows ending on
the last sales date (2016-05-22 in `sales_train_evaluation.csv`).

| Window | Role | Dates |
|---|---|---|
| 1 | tuning | 2015-12-07 to 2016-01-03 |
| 2 | tuning | 2016-01-04 to 2016-01-31 |
| 3 | tuning | 2016-02-01 to 2016-02-28 |
| 4 | reporting | 2016-02-29 to 2016-03-27 |
| 5 | reporting | 2016-03-28 to 2016-04-24 |
| 6 | reporting | 2016-04-25 to 2016-05-22 |

Tuning windows (1-3) choose models and settings. Reporting windows (4-6) are
scored once, at the end, and only their results are published.
`tests/test_backtest_windows.py` pins these dates.

## Checking the real output

After `make data`, run `make check-data` (`scripts/check_real_output.py`). It
compares the panel with the specification: 90 series, 30 per store, 10 per
store and category, dates 2011-01-29 to 2016-05-22, and 174,690 rows with
pre-launch rows kept. It also lists store-wide zero-sales days by date. Any
mismatch fails the command. The expected values are fixed in
`stocksense.data.acceptance` and must not be changed to make a run pass.

## Sales are not demand

The target is **units sold**, which is a lower bound on demand, not demand itself.

- **Stockouts hide demand.** An empty shelf records zero or reduced sales even
  when customers wanted the item. In this data, "nobody wanted it" and "it
  wasn't there" look the same.
- **M5 has no inventory records**: no stock levels, deliveries or
  out-of-stock flags. Stockouts cannot be detected or corrected here.
- Models trained on sales learn those stockouts and will tend to
  under-forecast true demand for items that often run out. Reorder
  recommendations built on them inherit this bias and should be read as a floor.
- Whole-store zero days (e.g. Christmas closures) are flagged as
  `store_zero_day` so they are not mistaken for zero demand.

## Exploratory analysis

`notebooks/01_eda.ipynb` covers trend, weekly and yearly seasonality, event and
SNAP effects, price effects and zero-sales share. All computation is in
`src/stocksense/eda.py`, and each chart ends with a finding computed from the
data. Run it with `make eda` after `make data`.
