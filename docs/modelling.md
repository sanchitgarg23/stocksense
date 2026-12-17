# Modelling design (Phases 2-3)

Phase 4 (intervals, shift warning, reorder policy, simulation, website data)
is described in `docs/inventory.md`.

How forecasts are set up, which features each model may use, how models are
trained, tuned, frozen and scored, and what the results do not cover.
Settings are in `config.yaml`. Numbers come from `make features`,
`make baseline`, `make train` and `make compare` and are written to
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

Windows 4-6 are locked. `run_backtest` scores them only for a model listed
in `evaluation.reporting_windows_open_for` (the seasonal naive, shown since
Phase 2) or for a model whose settings equal those in the frozen selection
(see "Freeze, then open windows 4-6" below).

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
after the Phase 3 freeze, for windows 4-6.

## Model selection rule

1. Lowest mean RMSSE across windows 1-3 (mean of the per-window RMSSE).
2. Models within 1% of the best are tied. Among them the lowest WAPE on
   windows 1-3 wins.
3. Any model with |bias| > 5% is flagged.

Windows 4-6 are never used to choose anything.

## Baselines

**Seasonal naive.** The forecast repeats the last 7 known days across the
28-day horizon. If one of those days is missing (closure, or not yet
launched), the same weekday one week earlier is used, up to 52 weeks back. A
series with no known history forecasts 0.

**Weekday-mean-4.** Each weekday's forecast is the mean of that weekday over
the last 4 known weeks. Closure and pre-launch days are skipped and the search
goes further back, up to 52 weeks. Fewer than 4 known values: their mean; none: 0.

Both are refit before every window, like every other model. Of the two, the
one the selection rule prefers on windows 1-3 is "the baseline to beat"; both
appear in every table.

### Why the seasonal naive is biased low in windows 2 and 3

The seasonal naive's bias in each window equals the gap between the week it
repeats and the window's actual level. `make baseline` computes this gap
("Why the bias" in `baseline_report.md`):

- **Window 2** repeats 28 December to 3 January. That whole holiday week,
  New Year's Day included, sells less than January does, so the forecast
  is too low. The low is the whole week, not just New Year's Day: other days
  in that week sell as little.
- **Window 3** repeats the last week of January, which sells less than
  February. The FOODS weekly totals rise into February.
- An earlier explanation ("window 1 carries December's level into January")
  was wrong: window 1 repeats late November and early December and is biased
  *high*, not low.

## Shared rules for every model

One interface: `fit(train)` then `predict(horizon, future)`. `train` is the
panel up to the origin. `future` holds only the horizon days'
known-in-advance columns (calendar, events, SNAP, prices, launch status),
with every sales-derived column removed (`models/base.py`). Every model:

- receives `project.seed` explicitly;
- is rebuilt and refit before every window, on data up to that window's origin;
- has its forecasts clipped at 0 (non-finite values become 0) and set to 0 on
  25 December;
- is tuned on windows 1-3 only;
- passes the future-sales leakage check (below) before the selection is frozen.

## SARIMAX

One statsmodels SARIMAX per series, with weekly seasonality (s = 7), a
constant, and regressors `is_event`, `snap` and log(price / trailing 90-day
mean price). A regressor that is constant in a series' training sample is
dropped for that series. Closure days are missing in the target, and the
Kalman filter skips them.

- **Order:** chosen per series by AIC among at most 6 candidates, all with
  d = D = 0 so their AICs are comparable, fitted only on data up to the
  window-1 origin. A candidate that fails or does not converge is not
  eligible. The order is then kept, and the parameters refit for every window.
- **Run time:** `make train` first times order selection plus refits on 5
  series. If the estimated full run exceeds 1 hour it trains on the latest
  730 days instead. The estimate and the decision are recorded in
  `train_report.md` and the frozen selection.
- **Fallback:** a series uses weekday-mean-4 for a window if its fit raises,
  does not converge, or its forecast is not finite or exceeds 3 × its
  training maximum. Every fallback is logged with its reason
  (`sarimax_fallbacks.csv` for windows 1-3; the comparison report for all 6).
- Series are fitted in parallel, one thread each.

## Random Forest and XGBoost

Global models, one per horizon bucket, trained on the Phase 2 features. Each
model rebuilds the features from what it is handed (training rows; then
training rows plus the future rows with sales missing).

- **Training rows:** dates up to the origin with an observed target (launched,
  not a closure day).
- **Scaling, compared in the search:** `none` uses raw values; `series_mean`
  divides the target and every sales lag/rolling feature by a per-series scale
  (mean observed sales over the last 365 training days, from training data
  only) and multiplies predictions back.
- **Missing values and categories:** Random Forest gets integer codes for
  categories, learned from training rows (unseen or missing = −1); missing
  numeric values use scikit-learn's native missing-value splits. XGBoost gets
  categorical columns with the training categories (native categorical
  splits); missing values use its learned default directions.
- **XGBoost early stopping:** a first fit stops on the last 28 days of the
  training data (never the test window), then the model is refit on all
  training rows with the best number of rounds. Squared-error and Tweedie
  objectives are both in the search.
- **Search:** at most 12 Random Forest and 20 XGBoost configurations
  (`config.yaml` lists them). Each is run on windows 1-3, and the best per
  model is chosen by the selection rule. Every configuration's per-window
  scores and run times are logged (`tuning_log.csv`, `tuning_summary.csv`).
- Random Forest predicts on one thread. Multi-threaded prediction adds the
  tree outputs in whatever order the threads finish, which changed the last
  digits between identical runs. The leakage check caught this.

## Ensemble

The equal-weight mean of the chosen SARIMAX, Random Forest and XGBoost
forecasts, each after the shared rules. Its weights are never tuned.

## Freeze, then open windows 4-6

1. `make train` tunes on windows 1-3, applies the selection rule (a baseline
   may win), runs the leakage check on every chosen model, and writes
   `frozen/phase3_selection.json`: the chosen settings of every model (the
   SARIMAX order of each series included), the selected model, the best
   baseline and the tuning scores.
2. That file is committed and tagged `phase3-frozen`.
3. `make compare` refuses to start unless the tag exists and the file is
   byte-identical to the tagged version. The backtest then scores windows 4-6
   only for models whose settings equal the frozen ones. Every model runs
   once on all 6 windows; windows 1-3 are rerun as a reproducibility check.
4. Nothing is tuned or reselected after windows 4-6 are seen. If a genuine
   bug forces a rerun, the bug and both sets of results are documented.

`make compare` reports every metric overall and by category, store, bucket and
window, the improvement over the best baseline, and the following:

- a paired bootstrap of the per-series RMSSE difference against the best
  baseline (10,000 resamples of the 90 series, 95% interval; an interval that
  includes 0 means no clear improvement). The bootstrap treats the series as
  independent. Series in the same store or category share shocks (weather,
  store traffic, promotions), so the interval may be too narrow;
- how many series each model wins;
- run times and the SARIMAX fallback count;
- permutation importance for both tree models on windows 1-3 (WAPE increase
  when one feature is shuffled across a window's test rows);
- the 5 best and 5 worst series of the selected model (by per-series RMSSE),
  with WAPE and bias beside RMSSE and causes marked as evidence or
  speculation. A series is marked **scale-driven** when its RMSSE is at or
  below the median of all series but its RMSSE on the scale of its last 28
  days before each window (`evaluation.diagnostics.recent_scale_days`) is
  above that measure's median: it looks good only because its older history
  moved much more. Causes of error are offered only for the worst series; a
  best series is called easy to forecast only when its level is stable and its
  noise low, never when it is scale-driven.

In Phase 4 the best/worst list was corrected (a worst series was given the
"easy to forecast" text, and price changes were printed as "0.0 of 12 weeks").
`make compare-report` rewrote the report from the saved Phase 3 outputs; no
model was refitted or rescored, and every table except that list is unchanged.

Every model's daily forecasts for all 6 windows are saved for Phase 4
(`model_forecasts.parquet`).

### Final test integrity

Windows 4-6 are not an untouched test set. What was seen before the freeze:

- **Settings were fixed first.** Every model setting and the whole search
  space were written to `config.yaml` before any windows 4-6 output appeared
  in Phase 3. The only later config edit added the SARIMAX time-check
  settings that the Phase 3 spec prescribes (5 series, 1 hour, 730 days).
- **Seen early:** the seasonal-naive results for windows 4-6 (shown by design
  since Phase 2, and shown again when `make baseline` was rerun in Phase 3).
  Also the average daily sales of all series in each of windows 4-6 and in
  the weeks repeated into them (the "Why the bias" diagnostic in
  `baseline_report.md`).
- **Not seen:** no other model was scored on real windows 4-6 before the
  freeze. The comparison code ran on windows 4-6 only on synthetic test data,
  inside pytest. Its first failure there (a categorical column losing its type
  in permutation importance) and a rounding issue in the stored tuning scores
  were fixed before training was rerun and frozen. Neither touched model
  fitting, features, settings or selection.

## Leakage tests

- Every launched sale after a window's origin is replaced with random values.
  Features on that window's test rows and on all training rows, plus the
  training target, must not change. Forecasts must not change either. For this
  check each model is rebuilt and refit on the perturbed panel through the
  normal backtest path. Its builder also receives the perturbed panel, so a
  model that reads data it was not handed would be caught. Phase 3 runs this
  on every model before freezing.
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
- **Sales are not demand.** Sales may understate demand when stockouts occur
  (see `docs/data.md`); the forecasts are forecasts of units sold.
