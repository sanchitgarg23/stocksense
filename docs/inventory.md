# Uncertainty, inventory decisions and website data (Phase 4)

Every setting below lives in `config.yaml` (`rolling`, `uncertainty`,
`shift_warning`, `inventory`, `export`). Numbers from runs are in
`artifacts/reports/calibration_report.md` and `inventory_report.md`, not here.

**Sales are not demand.** The target is units sold. Sales may understate
demand when stockouts occur, and M5 has no stock records, so neither the
forecasts nor the simulation can see demand that went unmet. **All stock,
order and cost values are simulated.**

## Order of work and the freeze

1. `make calibrate` uses windows 1-3 only. It times one origin and stops if
   the whole Phase 4 run would exceed 2 hours. It then makes weekly forecasts,
   runs the leakage check, and computes the error quantiles and the
   shift-warning threshold. Everything goes into `frozen/phase4_rules.json`,
   together with every setting that decides intervals, orders and the
   simulation, and the SHA-256 of the Phase 3 selection.
2. That file, the code and this document are committed and tagged
   `phase4-frozen`.
3. `make inventory` refuses to run if any of these is true:
   - the tag is missing;
   - the rules file differs from the tagged version;
   - a setting in `config.yaml` differs from the recorded one;
   - the Phase 3 selection has changed.

   Only after these checks does it forecast windows 4-6 and score intervals,
   the shift warning and the simulation. Nothing is adjusted after that.
4. `make export` writes the website JSON under the same checks.

## Weekly forecasts

The frozen Phase 3 settings are used for every model. Each model is refitted
at every origin on sales up to that origin, and predicts the next 28 days from
known calendar, event, SNAP and price columns.

- **Origins.** There is one origin every 7 days inside each backtest window,
  starting at the window's origin. That gives 12 origins in windows 1-3
  (2015-12-06 to 2016-02-21) and 12 in windows 4-6 (2016-02-28 to 2016-05-15).
- **Days past 2016-05-22.** Forecasts that run past the last sales date use
  calendar and price rows from the M5 files, with no sales
  (`stocksense.data.future`).
- **Same code as Phase 3.** Origins that are also window origins reproduce
  the Phase 3 forecasts exactly; this is checked.
- **Leakage check.** At origins 2 (windows 1-3) and 14 (windows 4-6), every
  sale after the origin is replaced with random values. No forecast of any
  model may change.

## Prediction intervals

- **Scale.** Computed per series and origin from the last 91 observed days up
  to the origin: the root mean squared day-to-day change. Closure and
  pre-launch days are missing. The scale is floored at 0.5 units.
- **Calibration errors.** Taken from the windows 1-3 forecasts, on days up to
  2016-02-28 only: `actual − forecast`, divided by the scale.
- **Daily intervals (80% and 95%).** The forecast plus the scale times the
  2.5/10/90/97.5% quantiles of the scaled daily error. Quantiles are pooled by
  model and category. Closure days are left out of calibration, and their
  interval is [0, 0]. Bounds are clipped at 0.
- **Cumulative quantiles.** For h = 1..28, the scaled sum of the errors over
  days 1..h of the same forecast, pooled by model, category and h. Only
  forecasts whose days 1..h all fall on or before 2016-02-28 count, so h = 28
  uses 9 of the 12 origins. Daily bounds are never added up.
- **Coverage.** Coverage and width on windows 4-6 are reported overall and by
  category, store and bucket, as they come out. Nothing is tuned to improve
  coverage.

## Demand-shift warning

The warning compares two means of observed sales:

- **recent** = the mean of the last 28 days up to the origin;
- **reference** = the mean of the 91 days before those.

A series is flagged when |log((recent + 1) / (reference + 1))| exceeds a
threshold. The threshold is the 90% quantile of that statistic over all
series at the 12 windows 1-3 origins, so by construction it fires on about
10% of them. The flag is shown beside the forecast and never changes a
forecast or an order. On windows 4-6 the report gives how often it fires, and
compares the error of flagged and unflagged series-origins (bootstrap over
series). The error measure is mean |actual − forecast| / scale.

## Reorder policy

There is a review every 7 days. The defaults are a 7-day lead time and a 95%
service level. For one series at a review:

```
P     = lead time + 7                          (protection period, at most 28 days)
F_P   = forecast summed over the next P days
Q_P   = cumulative scaled-error quantile at the service level, P days
S     = max(0, F_P + scale × Q_P)              order-up-to level
order = 0 if S − on hand − on order ≤ 1e-9, else ceil(S − on hand − on order − 1e-9)
```

- **Days of stock left.** The number of whole days, from tomorrow, whose
  summed forecast the stock on hand covers. Stock on order is not counted.
  The maximum is 28, meaning the stock lasts at least the whole horizon.
- **Projected stockout date.** The origin + days left + 1. It is empty when
  the stock covers the whole horizon.
- **Tolerance.** The 1e-9 stops floating-point noise (1.2 × 2.5 =
  3.0000000000000004) from adding a unit.
- **Browser formulas.** The browser runs the same formulas
  (`web/src/lib/reorder.ts`). Both versions are tested against
  `web/src/lib/reorder_cases.json`, whose inputs and expected outputs are
  computed by hand.

## Simulation (windows 4-6, 2016-02-29 to 2016-05-22, 84 days)

- **Demand.** Actual units sold. Demand that cannot be met is lost (no back
  orders).
- **Starting stock.** The same for every model:
  ceil(14 × mean daily sales of 2016-02-01 to 2016-02-28). Nothing is on order
  at the start.
- **Reviews.** On the day after each of the 12 reporting origins (days 1, 8,
  …, 78), using the forecast made at that origin.
- **Order of events within each day:**
  1. Review, on review days: place the order, which arrives at the start of
     day t + lead time.
  2. Receive every order due today. With a lead time of 0, this includes the
     order just placed.
  3. Sell min(on hand, demand); the rest is lost.
  4. At the end of the day, cost the stock left at 25% of price per year
     (/365 per day), and each lost unit at 30% of price. A day with any lost
     sale is a stockout day.
- **Price.** The day's price from the panel (published weekly, forward-filled).
- **Comparisons.**
  - Every model at service levels of 80, 85, 90, 95 and 98% (lead time 7).
  - Lead times of 3, 7 and 14 days (95% service level).
  - Lost-sale costs of 15, 30 and 50%. These change only the cost accounting:
    the policy has no cost input, so the orders are the same.
- **Cost bootstrap.** The per-series total-cost difference between the
  selected model and the best baseline, with 10,000 resamples of the 90 series
  and a 95% interval. It treats series as independent, so the interval may be
  too narrow.

## Website data (`make export`)

The selected model is refitted on every sale up to 2016-05-22 and forecasts
2016-05-23 to 2016-06-19. Intervals and the default order use the frozen
quantiles. Current stock is the simulated stock at the end of the windows 4-6
simulation, for the selected model under the default policy. Orders still due
after 2016-05-22 are listed as on order.

The files in `web/public/data/` are compact JSON. Each carries `schema_version`
and `data_version` (the schema version plus the git commit):

| File | Contents |
|---|---|
| `metadata.json` | dataset credit, caveats, dates, policy settings, the cumulative quantile tables (selected model, by category and service level) |
| `overview.json` | one row per series: sales level, 28-day forecast, simulated stock, default order, days of stock, shift flag |
| `series/<series_id>.json` | 56 days of history; the daily forecast with 80%/95% bounds and the cumulative forecast; the scale; the price; simulated stock and pipeline; the default recommendation; the shift warning; windows 4-6 accuracy |
| `model_comparison.json` | Phase 3 metrics (windows 1-3 and 4-6), the bootstrap, win counts, interval coverage, the shift-warning results |
| `inventory.json` | simulation results, trade-offs, lost-sale cost sensitivity, the cost bootstrap |

`schema.json` is the contract. `make export` refuses to write files that do not
match it, and the TypeScript types in `web/src/lib/types.ts` mirror it.

The browser can recalculate orders for any lead time from 1 to 21 days and any
stored service level. It needs these from the files:

- `forecast.cumulative[P − 1]` and `forecast.daily`;
- `scale`;
- the category's quantile table in `metadata.json`;
- the simulated stock.

Each series file stores the default recommendation computed from these same
rounded numbers, and `bun test web/src` checks that the browser reproduces it.

Items keep their real M5 IDs. M5 publishes no product names, and none are
invented.

## Changes after the phase4-frozen tag

- The fill-rate/stock chart rounded its y-axis to whole percents (three ticks
  read "98%") and its line-end labels collided, hiding the selected model and
  the baseline. The chart code was fixed and the chart redrawn from the saved
  `inventory_metrics.json` (`python -m stocksense.inventory.run --chart-only`).
  No forecast, rule, simulation or number changed.

## Limits

- **Sales, not demand.** Days with lost sales in the real data are invisible,
  so the simulation's "actual demand" is itself understated.
- **Small calibration sample.** Cumulative quantiles at long horizons rest on
  9 origins × 30 series per category, so their tails are uncertain.
  Calibration days include the holiday season (December-February), which may
  not match spring.
- **Correlated errors.** The 12 calibration origins overlap: each 28-day
  forecast shares 21 days with the next. Their errors are correlated, so the
  effective sample is smaller than the row count.
- **Cycle service level is not fill rate.** The quantile sets the chance of
  covering demand over the protection period, which is not the share of units
  sold. The simulation reports the fill rate separately.
- **One run of history.** The simulation covers 84 days with one starting
  stock. Results depend on that start and on the lead-time assumption.
