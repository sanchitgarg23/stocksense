# StockSense

[![CI](https://github.com/sanchitgarg23/stocksense/actions/workflows/ci.yml/badge.svg)](https://github.com/sanchitgarg23/stocksense/actions/workflows/ci.yml)

**Live site: https://sanchitgarg23.github.io/stocksense/**

Forecasts 28 days of daily demand for 90 Walmart products and turns the
forecasts into weekly reorder recommendations: how much to order, how long
stock will last, and which products need attention first.

**Historical demo: data to 22 May 2016.** Built on the public M5 dataset.
Stock, orders and costs are simulated, because M5 has no inventory records.

This is a non-commercial, educational project. The M5 data is not included in
this repository.

**Two tests against the weekday-mean-4 baseline, with mixed results:**

- **Backtest** (29 Feb to 22 May 2016, simulated stock): XGBoost's orders kept
  about 15% less stock than the baseline's, at the same 99.4% fill rate. This
  comes from one simulated replay and is not proven.
- **Live check** (23 May to 19 Jun 2016, actual sales released after the
  forecast was published, simulated stock): XGBoost had lower forecast error
  than the baseline (RMSSE 0.696 against 0.724), but more products ran out
  under its orders (11 against 9 of 90). Both differences are small.

[![The Overview: 15 of 90 products need attention, ranked by urgency](docs/overview-still.jpg)](docs/flow.gif)

*Click the image for a 30-second walkthrough (GIF, 3.9 MB): the ranked
Overview, a product's order and its reasoning, and the Simulator changing
stock, lead time and service level.* More screenshots, every
page at 375, 768 and 1440 px in light and dark mode: [docs/screenshots](docs/screenshots).

## What it does

- **Forecasts** daily unit sales for the next 28 days with XGBoost, chosen from
  six models (two simple baselines, SARIMAX, Random Forest, XGBoost and an
  equal-weight ensemble), with 80% and 95% ranges from past forecast errors.
- **Recommends orders** with a periodic-review policy: orders every 7 days,
  arriving after the lead time, topped up to the forecast for those days plus
  a safety margin sized for the chosen service level.
- **Ranks products** as Critical, At risk, Order or Healthy, and shows each
  one's *stock runway*: how many days the stock lasts, and when an order placed
  now would arrive.

At the defaults (7-day lead time, 95% service level): **2 Critical, 13 At
risk, 71 Order, 4 Healthy.** "15 of 90 products need attention" counts only
Critical and At risk; the rest is routine weekly ordering.

The website has five pages: the ranked Overview, a page per product (order
reasoning in plain English, forecast chart, past accuracy), a Simulator to
change stock, lead time (1–21 days) and service level, Results and Method.

## Use it with your own data

The **Your data** page takes two CSV files, daily sales and current stock, for
as many as 10,000 products at once, and returns an order list you can download.
The files stay in your browser. It uses the simple weekday-average method, not
XGBoost, and has not been tested on anyone's data: the results below do not
apply to it. Details: [docs/bulk_upload.md](docs/bulk_upload.md).

## Results

All results below are from the final test windows 4–6 (29 Feb to 22 May 2016),
scored once after the model choice and every inventory rule had been frozen
and tagged in git.

**Inventory replay.** Each model ordered weekly for 84 days against actual
sales, from the same simulated starting stock (7-day lead time, 95% service
level, unmet demand lost):

| | Average stock (units) | Fill rate | Stockout days | Total cost |
|---|---:|---:|---:|---:|
| **XGBoost** (selected) | **10,502** | **99.4%** | **60** | **$1,226** |
| Weekday-mean-4 (best baseline) | 12,376 | 99.4% | 67 | $1,376 |

In this simulated replay, XGBoost's orders held **15% less stock at the same
fill rate.** That is one replay, not a proven saving, and the live check below
went the other way on stockouts. Costs are simulated: holding stock costs 25% of its price per year, and a lost sale costs
30% of its price.

Three results limit that headline:

- **Costlier lost sales shrink the gap.** XGBoost saves money mainly by holding
  less stock, so it loses more sales ($221 of lost-sale cost against $148). Its
  saving per product falls from $2.07 when a lost sale costs 15% of the price,
  to $1.67 at 30%, to $1.13 at 50%.
- **At 50%, the result is unclear.** The 95% bootstrap interval for the cost
  difference per product is −$3.07 to +$1.00, which includes zero.
- **The ensemble was slightly more accurate** on the final windows. XGBoost was
  chosen on windows 1–3, where the two tied on RMSSE (0.674 and 0.673) and
  XGBoost had the lower WAPE (47.3% against 48.0%). The choice stayed frozen.

**Forecast accuracy, windows 4–6** (lower is better; bias is forecast total
minus sales, as a share of sales):

| Model | WAPE | RMSSE | Bias |
|---|---:|---:|---:|
| Seasonal naive | 50.5% | 0.823 | −0.3% |
| Weekday-mean-4 (baseline) | 42.6% | 0.692 | −0.2% |
| SARIMAX | 42.2% | 0.666 | +3.0% |
| Random Forest | 41.0% | 0.654 | +3.0% |
| **XGBoost (selected)** | **40.9%** | **0.652** | **+0.9%** |
| Ensemble | 40.4% | 0.646 | +2.3% |

Per product, XGBoost's RMSSE averaged 0.040 below the baseline's (95%
bootstrap interval −0.051 to −0.029, over 90 products). Its 80% and 95% daily ranges, set on windows 1–3
and not adjusted, held on 80.2% and 96.2% of days.

**A 95% service level is not a 95% fill rate.** The service level is the chance
that stock covers *all* demand until the next delivery; the fill rate is the
share of units sold. A shortfall usually touches a few units on a few days, so
fill rates were near 99%.

**An experiment that did not work.** A demand-shift warning flagged products
whose last 28 days differed sharply from the 91 before. On windows 1–3,
flagged XGBoost forecasts had 1.28 times the error of unflagged ones
(interval 1.04–1.55). On windows 4–6 the ratio was 1.01 (0.82–1.22): no real
difference. The warning never changes a forecast or an order.

## Live check: the published forecast against actual sales

The site forecasts 23 May to 19 June 2016. The M5 organizers later released
the actual sales for those days (`sales_test_evaluation.csv`, linked from
[M5-methods](https://github.com/Mcompetitions/M5-methods); size and SHA-256
pinned in `config.yaml`; not included in this repository). Both forecasts were
scored once with `make live-check`, and nothing was changed afterwards:

- **XGBoost** exactly as published on the site, **before the actual sales
  were seen**.
- **Weekday-mean-4** was never published. It was **computed afterwards**, from
  sales up to 22 May 2016 and the frozen Phase 3 and 4 settings only, with the
  actuals file off the machine. It was committed with its SHA-256 and **tagged
  `phase7-baseline-frozen` before scoring**; the scorer refuses it if the hash
  or the tag does not match.

| Model | Period | WAPE | RMSSE | Bias | 80% range held | 95% range held |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | Backtest, windows 4–6 | 40.9% | 0.652 | +0.9% | 80.2% | 96.2% |
| XGBoost | **Live, 28 days** | **40.9%** | **0.696** | **−10.3%** | **78.9%** | **95.6%** |
| XGBoost | Live, without 19 Jun (secondary check) | 41.1% | 0.692 | −10.0% | 79.2% | 95.8% |
| Weekday-mean-4 | Backtest, windows 4–6 | 42.6% | 0.692 | −0.2% | 82.2% | 95.9% |
| Weekday-mean-4 | **Live, 28 days** | **41.6%** | **0.724** | **−10.4%** | **81.9%** | **96.3%** |
| Weekday-mean-4 | Live, without 19 Jun (secondary check) | 42.0% | 0.721 | −10.3% | 82.2% | 96.5% |

- **Both models forecast about 10% too little** in total, where the backtest
  was within 1%, and both had a worse RMSSE than in the backtest. The 90
  products sold 11.6% more than in the four weeks before, while both forecasts
  stayed at that earlier level. Evidence (`make live-context`): the same weeks
  of 2015 and 2014 showed no such rise (−0.6%, −3.0%), all M5 sales were flat
  (−0.2%), shelf prices did not fall, and the rise was concentrated in TX_1
  and WI_1. The cause is a guess (promotions, displays or restocking, or
  chance); M5 cannot show it. Details: [docs/live_check.md](docs/live_check.md).
- **XGBoost was still more accurate than the baseline.** Per product, its RMSSE
  averaged 0.028 below the baseline's (95% bootstrap interval −0.047 to
  −0.009, over 90 products), a smaller gap than in the backtest (−0.040). The
  bootstrap treats products as independent, so the interval may be too narrow.
- **The ranges still held about as often as their names say** (78.9% and
  95.6% for XGBoost), despite the low bias.
- **Secondary check:** 19 June is Father's Day (and the end of the NBA Finals)
  in the M5 calendar. Leaving it out changes little.

By category, live period:

| Model | Category | WAPE | RMSSE | Bias | 80% held | 95% held |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | FOODS | 30.9% | 0.766 | −12.0% | 75.0% | 96.0% |
| XGBoost | HOBBIES | 76.5% | 0.649 | −9.6% | 79.2% | 94.6% |
| XGBoost | HOUSEHOLD | 49.9% | 0.673 | −3.6% | 82.6% | 96.3% |
| Weekday-mean-4 | FOODS | 30.4% | 0.786 | −11.5% | 85.6% | 97.5% |
| Weekday-mean-4 | HOBBIES | 83.2% | 0.699 | −5.4% | 77.1% | 95.0% |
| Weekday-mean-4 | HOUSEHOLD | 50.5% | 0.687 | −10.2% | 83.0% | 96.5% |

**Products that ran out (simulated stock).** Each model's recommended order
from 22 May, with the same published starting stock and stock on order, was
replayed against actual sales over the 14 days the order is meant to cover
(7-day lead time plus a 7-day review period):

| Model | Products that ran out | Product-days short | Share of sales met |
|---|---:|---:|---:|
| XGBoost | 11 of 90 (FOODS 5, HOBBIES 5, HOUSEHOLD 1) | 17 | 98.7% |
| Weekday-mean-4 | 9 of 90 (FOODS 3, HOBBIES 5, HOUSEHOLD 1) | 13 | 99.1% |

XGBoost's leaner orders ran out slightly more often here, the opposite of the
backtest replay, where the two had the same fill rate. The stock is simulated,
and the real sales were themselves limited by Walmart's actual shelves, which
this replay does not know.

## How it avoids fooling itself

- **Locked backtest.** Six back-to-back 28-day windows end on the last sales
  date. Windows 1–3 (7 Dec 2015 to 28 Feb 2016) were used for every choice;
  windows 4–6 only for the final report. Each model is refitted at the start of
  a window on data up to the day before.
- **Two freezes.** The model choice is frozen in `frozen/phase3_selection.json`
  (tag `phase3-frozen`); forecast ranges and every inventory setting in
  `frozen/phase4_rules.json` (tag `phase4-frozen`). The pipeline refuses to
  run if a file, tag or matching setting changes.
- **No data leakage.** One model per horizon bucket (days 1–7, 8–14, 15–21,
  22–28), and every sales lag is at least the bucket's last day; the config
  loader rejects anything shorter. `make features` and `make baseline` replace
  all sales after each forecast date with random values and check that no
  feature or forecast changes; a deliberately leaky lag-1 feature must be
  caught. Products were chosen only on sales before window 1.
- **Every number comes from a run.** The website reads only the JSON the
  pipeline exports; nothing on it is typed in. Python and the browser share 18
  hand-computed reorder cases, so both compute the same orders.

The window 4–6 results are not untouched: the baseline's results on them were
seen during development, and model accuracy on them was seen before the
inventory rules were frozen. Details: [docs/modelling.md](docs/modelling.md),
[docs/inventory.md](docs/inventory.md).

## Limitations

- **Sales are not demand.** When a shelf was empty, the lost demand is
  invisible, so forecasts and the simulation both understate it.
- **Stock is simulated** from one starting point; there is no real inventory
  data for these products.
- **No holiday season was tested:** the final windows run from late February
  to May.
- **Only fast sellers.** The 90 products are the 10 best sellers in each
  category (FOODS, HOBBIES, HOUSEHOLD) at three stores (CA_1, TX_1, WI_1).
  Results say nothing about slow, intermittent products.
- **Intervals may be too narrow.** The bootstraps treat products as independent,
  but products in one store share shocks.
- **One live check.** The comparison with actual sales covers a single
  28-day period from one forecast origin; the weekday-mean-4 side of it was
  computed after the actuals were downloaded (from frozen rules, then tagged).

## Run it

Needs Python 3.11, Node 20, [bun](https://bun.sh) and Google Chrome (for the
browser tests and Lighthouse).

```bash
make setup        # .venv with Python dependencies
make test         # Python test suite
make web          # build the static site for /stocksense
make web-serve    # http://localhost:4173/stocksense/
make web-test     # web unit tests, browser tests and accessibility checks
```

The exported JSON is committed, so the website builds without the data. To
rerun the pipeline from the raw data:

```bash
make all-data     # download M5 from Zenodo (MD5-checked) and the evaluation-period
                  # actuals (SHA-256-checked), build and check the panel
make features     # feature tables + leakage checks
make baseline     # seasonal-naive baseline on all six windows
make train        # tune on windows 1-3, select, write frozen/phase3_selection.json
make compare      # every frozen model on all six windows
make calibrate    # windows 1-3 forecast errors -> frozen/phase4_rules.json
make inventory    # windows 4-6 coverage, shift warning, stock simulation
make export       # refit on all data, write web/public/data/*.json
make live-baseline  # weekday-mean-4 for 23 May-19 Jun from frozen rules (already frozen and tagged)
make bulk-config  # settings and reference cases for the "Your data" page
make live-check   # score both forecasts against the actuals; summary numbers only
make live-context # read-only: sales in the forecast weeks vs the 4 weeks before, 2014-2016
```

`compare`, `inventory` and `export` refuse to run if a frozen file differs
from its tagged version. `make help` lists every target.

**CI** ([workflow](.github/workflows/ci.yml)) runs on every push: ruff lint
and the Python tests on synthetic M5-shaped fixtures (it fails if any real data
file is present), then the web type check, unit tests, static build and
Playwright browser tests. Lighthouse runs locally only. A second workflow
([pages.yml](.github/workflows/pages.yml)) builds the site from `main` with the
committed JSON in `web/public/data` and deploys it to GitHub Pages; CI never
reruns the pipeline or touches the M5 data.

**Checks, run on 19 Dec 2026 (17:16–17:20 IST) at commit 3c307cf** with `make checks`. Each
check's full output is in [docs/verification](docs/verification):

| Check | Result |
|---|---|
| Python tests (`pytest`) | 356 passed |
| Web unit tests (`bun test`) | 27 passed |
| Browser tests (Playwright, Chrome) | 30 passed, 3 skipped (phone-only tests in the desktop run) |
| Accessibility (axe, WCAG 2.1 A/AA, inside the browser tests) | no violations on 6 pages, light and dark |
| Static build under `/stocksense` | 97 pages, no errors |

Lighthouse 13.9 ([docs/lighthouse.json](docs/lighthouse.json), measured on a
local static server, not the live site):

| Page | Performance, mobile | Performance, desktop | Accessibility | Best practices | SEO |
|---|---:|---:|---:|---:|---:|
| Overview | 93 | 100 | 100 | 100 | 100 |
| Product | 100 | 100 | 100 | 100 | 100 |
| Simulator | 100 | 100 | 100 | 100 | 100 |
| Results | 98 | 100 | 100 | 100 | 100 |
| Method | 100 | 100 | 100 | 100 | 100 |

Accessibility, best practices and SEO were the same on mobile and desktop.

## Layout

```
config.yaml            every setting (horizons, lags, windows, hyperparameters, service levels)
src/stocksense/        data, features, models, evaluation, inventory, export
tests/                 pytest suite
frozen/                Phase 3 selection and Phase 4 rules (tagged)
docs/                  data, modelling and inventory write-ups; screenshots
web/                   Next.js static site (TypeScript, Tailwind, Recharts)
```

## Data and licences

**Code:** MIT ([LICENSE](LICENSE)).

**Data:** [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
(Walmart unit sales). The M5 data is subject to the rules of that Kaggle
competition, not to this repository's licence. The raw M5 files are **not
included**: `make download` fetches them from a Zenodo mirror
(doi:10.5281/zenodo.12636070, which lists CC-BY-4.0, as stated by its
uploader), and you use them under Kaggle's terms. The actual sales for the
forecast period (`sales_test_evaluation.csv`, from the M5 organizers' Drive
folder linked in [M5-methods](https://github.com/Mcompetitions/M5-methods)) are
also fetched by `make download` and never committed; the site shows only
summary scores computed from them, no daily actual sales.

This is a non-commercial, educational project, in line with the M5
competition rules on use of the data.

The website's JSON in `web/public/data` does include values derived from M5,
which the static site needs: for each of the 90 products, the last 56 days of
daily unit sales, its current price, and the names and dates of calendar
events, alongside the model's forecasts and the simulated stock. Products are
shown by their M5 IDs; M5 publishes no product names.
