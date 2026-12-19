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

## Why both forecasts were about 10% low (`make live-context`)

Read-only (`stocksense.evaluation.live_context`); no model, rule or frozen file
changed. "Change" is total units sold in the four forecast weeks against the 28
days just before, in the same products. Earlier years use the same
weekday-aligned weeks 52 and 104 weeks back. All 90 products had observed
sales on every day of both periods in all three years.

**The 90 forecast products:**

| Category | 2016 (23 May-19 Jun vs 25 Apr-22 May) | 2015 (same weeks) | 2014 (same weeks) |
|---|---:|---:|---:|
| FOODS | +13.1% | −1.1% | −2.2% |
| HOBBIES | +5.7% | −2.7% | +4.6% |
| HOUSEHOLD | +11.3% | +2.4% | −15.3% |
| All | **+11.6%** | −0.6% | −3.0% |

**All 30,490 M5 series (10 stores), for comparison:**

| Category | 2016 | 2015 | 2014 |
|---|---:|---:|---:|
| FOODS | −0.6% | +6.5% | +4.4% |
| HOBBIES | −0.5% | −0.5% | +3.8% |
| HOUSEHOLD | +1.2% | +4.2% | +4.0% |
| All | −0.2% | +5.2% | +4.3% |

**What the forecasts assumed** (forecast total against the 2016 prior 28 days,
same products): XGBoost +0.2% (FOODS −0.5%, HOBBIES −4.5%, HOUSEHOLD +7.3%);
weekday-mean-4 0.0% in every category, by construction.

**2016 detail for the 90 products:**

| Category | Products that rose | Median change | Zero-sale days, prior → forecast weeks | Shelf-price change (mean) | Prices down / up |
|---|---:|---:|---:|---:|---:|
| FOODS | 23 of 30 | +17.1% | 61 → 55 | +0.1% | 0 / 2 |
| HOBBIES | 19 of 30 | +5.8% | 183 → 188 | +0.0% | 0 / 0 |
| HOUSEHOLD | 19 of 30 | +11.9% | 113 → 99 | +0.0% | 0 / 0 |
| All | 61 of 90 | +15.2% | 357 → 342 | +0.0% | 0 / 2 |

| Store | The 30 forecast products | All 3,049 series in the store |
|---|---:|---:|
| CA_1 | +3.9% | −0.0% |
| TX_1 | +16.5% | +3.1% |
| WI_1 | +15.4% | −1.0% |

**Evidence** (measured above):

- Sales of the 90 products rose 11.6% from the four weeks before the forecast
  to the forecast weeks, while both forecasts stayed at the earlier level
  (+0.2% and 0.0%). That gap is the bias: forecast 30,269 units against 33,727
  sold is −10.3%.
- It was not a regular seasonal rise. In the same weeks of 2015 and 2014 these
  products did not rise (−0.6%, −3.0%), so a yearly pattern in the training
  data could not have shown it.
- It was not store-wide or M5-wide. All M5 sales were flat in 2016 (−0.2%;
  they rose 4–5% in the same weeks of 2014 and 2015), and all series in
  TX_1 and in WI_1 moved +3.1% and −1.0%.
- It was broad within the 90: 61 rose, median +15.2%, concentrated in TX_1
  and WI_1 (+16.5%, +15.4%) and in FOODS and HOUSEHOLD.
- Shelf prices did not explain it: no product's average price fell between
  the two periods (2 rose slightly).
- Zero-sale days barely changed (357 → 342), so there is no sign in the data
  that empty shelves held the earlier weeks down. Zero-sale days are a weak
  proxy for stockouts; M5 has no stock records.

**Guess** (not tested; M5 has no promotion, display or stock data): something
specific to these best sellers at TX_1 and WI_1, such as promotions,
in-store displays or restocking, lifted their sales in those weeks. It could
also be chance. A guess like this cannot be checked with M5 alone.

## Weaknesses

- One 28-day period from one origin; it cannot separate model skill from what
  happened in those four weeks.
- Both models under-forecast by about 10%. The data shows when and where (an unusual rise in these
  products at TX_1 and WI_1, not seasonal, not price-driven), but not why.
- The baseline was computed after the actuals were downloaded. The freeze
  (actuals file absent, hash, tag pushed before scoring) limits but cannot
  fully prove the absence of influence.
- The stockout replay starts from simulated stock and replays sales that were
  themselves capped by real shelves.
