# Phase 7: the published forecast against actual sales

The site's forecast covers 23 May to 19 June 2016 (M5 days d_1942 to d_1969),
from origin 22 May 2016. This page records how it was scored against the actual
sales, released later by the M5 organizers. Results are in the README and on
the Results page; the full report is written to
`artifacts/reports/live_check_report.md` (git-ignored).

## Actual sales

- File: `sales_test_evaluation.csv` from the M5 organizers' Google Drive folder
  "Dataset", linked from <https://github.com/Mcompetitions/M5-methods>.
- Pinned in `config.yaml` (`data.m5.actuals`): 3,260,569 bytes, SHA-256
  `73773250dd7f7464f7a1bf3a54874dc7fc8cbb49885cd0bf1efe09bf48fd930d`.
  `make download` deletes and refuses any file that does not match.
- Never committed (`data/raw/` is git-ignored). No licence of its own; it falls
  under the M5 competition rules (non-commercial use, including education; no
  redistribution). Only summary numbers are published.
- Checked by `stocksense.data.actuals.check_actuals` before use: the 30,490
  IDs match `sales_train_evaluation.csv` exactly, exactly 28 day columns
  (d_1942 to d_1969), every value a whole number of 0 or more. All passed.

## The two forecasts

- **XGBoost**, scored exactly as published in `web/public/data/series/*.json`
  (daily forecast, 80% and 95% ranges, default recommendation). Published
  before the actuals were seen.
- **Weekday-mean-4** was never published. `make live-baseline`
  (`stocksense.evaluation.live_baseline`) built it after the actuals were
  downloaded, with the actuals file moved off `data/raw/`, from the panel up
  to 22 May and the frozen Phase 3 selection and Phase 4 rules only. It uses
  the same code path as `make export` (checked: run for XGBoost, it reproduces
  all 90 published series exactly) and the same published starting stock and
  stock on order. The module does not import or read the actuals (a test
  checks this).
- The output, `frozen/phase7_baseline.json`, was committed with its SHA-256 in
  `config.yaml` (`live_check.baseline_sha256`) and tagged
  `phase7-baseline-frozen` (commit cc29fd7), pushed to GitHub before any
  scoring code existed. `make live-check` refuses it if the hash or the tagged
  copy differs.

## Scoring (`make live-check`, `stocksense.evaluation.live_check`)

Same rules for both models, 90 products, 28 days:

- **WAPE and bias** over all product-days; **RMSSE** is the mean over products
  of each product's RMSSE, scaled by its own sales up to 22 May after launch,
  with closures left out (the backtest definition, `metrics.rmsse_scales`).
- **Coverage**: share of product-days with the actual inside the 80% and 95%
  ranges.
- **Stockouts (simulated stock)**: starting from the published on-hand stock,
  stock on order arrives on its day and the model's recommended order on its
  arrival day (day 8), both at the start of the day. Actual sales are met
  while stock lasts over the 14 days the order is meant to cover (lead time 7
  plus review period 7). A product "ran out" if any day's sales were not fully
  met. Real M5 sales were themselves limited by Walmart's actual shelves.
- **Secondary check**: the same metrics without 19 June 2016 (Father's Day and
  NBA Finals end in the M5 calendar), labelled as secondary.
- **Paired bootstrap** of the per-product RMSSE difference (XGBoost minus
  weekday-mean-4), 10,000 resamples of the 90 products with the project seed.
  It treats products as independent.

`web/public/data/live_check.json` holds summary numbers only; its schema
(`$defs.live_check`) has no field for daily or per-product values.

## Weaknesses

- One 28-day period from one origin; it cannot separate model skill from what
  happened in those four weeks.
- Both models under-forecast by about 10%; the cause has not been investigated.
- The baseline was computed after the actuals were downloaded. The freeze
  (actuals file absent, hash, tag pushed before scoring) limits but cannot
  fully prove the absence of influence.
- The stockout replay starts from simulated stock and replays sales that were
  themselves capped by real shelves.
