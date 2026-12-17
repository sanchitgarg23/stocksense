# Modelling design (Phase 2)

How forecasts are set up, which features each model may use, how results
are scored, and what the results do not cover. Settings are in `config.yaml`.
Numbers come from `make features` and `make baseline` and are written to
`artifacts/reports/`. This file contains no results.

## Forecast design: direct, in 4 buckets

A forecast is made at an **origin** (the last day with known sales) for the
next 28 days. The horizon is split into 4 buckets. Each bucket gets its own
feature table and, from Phase 3, its own model:

| Bucket | Horizon days | Minimum sales lag |
|---|---|---|
| `d01_07` | 1-7 | 7 |
| `d08_14` | 8-14 | 14 |
| `d15_21` | 15-21 | 21 |
| `d22_28` | 22-28 | 28 |

A row describes its target date *t*. Every sales-based feature reads only
days on or before *t* − (minimum lag). The minimum lag is at least the
bucket's last day, so for any target day in the bucket that is on or before
the origin. `load_config()` rejects a config where any sales lag or rolling
shift in a bucket is shorter than that bucket's last day.

## Features per bucket

Each bucket has 31 features. *m* is the bucket's minimum lag.

| Group | Features |
|---|---|
| Sales lags | `sales_lag_{m}`, `{m+7}`, `{m+14}`, `{m+21}` (the minimum lag and the next three weekly lags) and `sales_lag_364` |
| Rolling | mean and standard deviation over 7, 28 and 90 days, window ending *m* days before *t* |
| Calendar | day of week, day of month, ISO week of year, month |
| Events | `event_name_1/2`, `event_type_1/2`, `is_event`, days to the next event, days since the last event |
| SNAP | `snap` for the store's state |
| Price | `price` (that day's shelf price), week-on-week change, price ÷ mean price of the previous 90 days |
| Identity | `item_id`, `store_id`, `cat_id`, days since launch, `launched_at_data_start` |

Notes:

- Sales inputs treat **closure days and pre-launch days as missing**, not zero.
  Rolling statistics average the days that are present (mean needs at least
  1 day, standard deviation at least 2).
- `launched_at_data_start` = 1 for series already selling on 2011-01-29. Their
  true launch date is unknown, so their "days since launch" only counts from
  the start of the data.
- Prices never use a full-history statistic: only the current price, the
  price 7 days earlier and the trailing 90-day mean (days *t*−90 to *t*−1).
- `price_was_filled` is not used.
- Event distances use the full M5 calendar, which runs past the last sales
  date, so the next event is known near the end of the data too.

### Assumption: future prices, events and SNAP are known

Price, calendar, event and SNAP features use values dated *t* itself, which
for a forecast is after the origin. This assumes the retailer knows its own
planned prices and promotions, the event calendar and the SNAP schedule 28
days ahead. Events and SNAP days are published in advance. Planned prices are
a business assumption: if prices are not fixed 28 days ahead, these features
overstate accuracy. Launch status and days since launch are derived partly
from first-priced dates, so they rely on the same assumption.

## Known closures: 25 December

All three stores record zero or almost no sales on 25 December (see
`docs/data.md`). It is treated as a known closure:

- Excluded as a training target (target = missing).
- Missing in lag and rolling-feature inputs.
- Every model's forecast, the baseline's included, is forced to 0 that day.
- **Kept in scoring**, with its recorded sales as the actual.
- The raw panel is not changed; this all happens at the modelling layer.

## Backtest

Window dates come only from `stocksense.evaluation.folds` (see `docs/data.md`):
6 consecutive 28-day windows. Windows 1-3 are for tuning and 4-6 for
reporting. For each window the model gets the panel up to its origin only.
Not-launched days are excluded from training and scoring.

Until Phase 3 model selection is final, only the seasonal-naive baseline
may be scored on windows 4-6 (`evaluation.reporting_windows_open_for`).
`run_backtest` refuses any other model.

## Metrics

Over the scored rows, with actuals *y* and forecasts *f*:

- **WAPE** = Σ|*y* − *f*| / Σ*y*
- **MAE** = mean |*y* − *f*|
- **Bias** = (Σ*f* − Σ*y*) / Σ*y*, relative. Positive means over-forecast.
  |bias| > 5% is flagged.
- **RMSSE**, per series and window = √( mean (*y* − *f*)² / scale ). Scale =
  mean squared day-to-day change of that series' sales in the window's
  training data only (on or before the origin, after launch, closure days
  missing). A group's RMSSE is the unweighted mean over its (series, window)
  pairs. Pairs with a zero scale are left out and counted.

Results are reported overall and by window, category, store and bucket, for
windows 1-3, for windows 2-3 (without window 1, which contains Christmas) and,
for the baseline only, for windows 4-6.

## Model selection rule (applied in Phase 3)

1. Lowest mean RMSSE across windows 1-3 (mean of the per-window RMSSE).
2. Models within 1% of the best are tied. Among them the lowest WAPE on
   windows 1-3 wins.
3. Any model with |bias| > 5% is flagged.

Windows 4-6 are never used to choose anything.

## Baseline: seasonal naive

The forecast repeats the last 7 known days across the 28-day horizon. If one
of those days is missing (closure, or not yet launched), the same weekday one
week earlier is used, up to 52 weeks back. A series with no known history
forecasts 0. Closure days are then set to 0.

## Leakage tests

- Every launched sale after a window's origin is replaced with random values.
  Features on that window's test rows and on all training rows, plus the
  training target, must not change. Forecasts must not change either. For this
  check the model gets the full perturbed panel, so it tests the model, not the
  backtest's truncation.
- A deliberately leaky lag-1 feature must be caught, every time. The test
  suite also plants an unshifted rolling mean, a lag one day too short per
  bucket, and a model that copies future sales, and checks each is caught.

## What the results do not cover

- **Headline results do not test Christmas or year-end demand.** Windows 4-6
  run from 2016-02-29 to 2016-05-22, so they contain no December or January
  days.
- **Slow-moving products are not covered.** The 90 series are the top 10
  sellers per store and category, so results say nothing about intermittent,
  slow-moving items.
- **SNAP lift is not a SNAP effect.** The SNAP-day lift seen in FOODS also
  appears in HOBBIES, which SNAP benefits cannot buy. `snap` is a feature, but
  any lift it captures should not be read as caused by SNAP.
- **Sales are not demand.** Stockouts hide demand (see `docs/data.md`), so
  forecasts are a lower bound.
