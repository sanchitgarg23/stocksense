# Interview pack

Every number here comes from a pipeline run: the frozen final test windows 4–6
(29 Feb to 22 May 2016) in `web/public/data/model_comparison.json` and
`inventory.json`, the live check in `web/public/data/live_check.json` and
`make live-context`, and the logged checks in `docs/verification/`. Stock and
costs are simulated.

## Resume bullets

- Built a 28-day demand forecasting and reorder system for 90 Walmart products
  (M5 data). On three held-out 28-day windows, XGBoost cut per-product RMSSE by
  0.040 against the best simple baseline (95% bootstrap interval −0.051 to
  −0.029); WAPE 40.9% against 42.6%.
- Replayed 84 days of weekly ordering on actual sales: in that one simulated
  replay the forecast-driven policy held 15% less stock (10,502 against 12,376
  units) at the same 99.4% fill rate, for $1,226 against $1,376 of simulated cost. Reported that the
  saving is not statistically clear when a lost sale costs 50% of the price.
- Guarded the evaluation against leakage and hindsight: config-enforced lag
  minimums per forecast horizon, a test that randomises all future sales and
  must catch a planted lag-1 leak, and git-tagged freezes of the model choice
  and inventory rules before final scoring. Shipped a static Next.js site with
  CI: 321 Python, 27 web unit and 27 browser tests; Lighthouse
  95–100 performance and 100 accessibility.

## Likely questions

### 1. Walk me through the project.

M5 has daily Walmart unit sales. I took the 10 best sellers per category at
three stores (90 products, ranked only on sales before the first test window)
and forecast 28 days ahead with six models: a seasonal naive, a mean of the
same weekday over 4 weeks, SARIMAX, Random Forest, XGBoost and an equal-weight
ensemble. Six back-to-back 28-day windows end on the last sales date: windows
1–3 for every choice, windows 4–6 scored once at the end. The forecasts feed a
periodic-review reorder policy, and a simulation replays 84 days of ordering on
actual sales. A static website ranks products by urgency, explains each order
in plain English and lets you change the inputs.

### 2. The ensemble was more accurate on the final windows. Why keep XGBoost?

Because the choice was made, and frozen, before the final windows were scored.
The rule, written down in advance: lowest mean RMSSE on windows 1–3; models
within 1% of the best are tied and the lower WAPE wins. XGBoost (RMSSE 0.674)
and the ensemble (0.673) tied, and XGBoost had the lower WAPE (47.3% against
48.0%). On windows 4–6 the ensemble did come out slightly ahead (RMSSE 0.646
against 0.652, WAPE 40.4% against 40.9%). Switching after seeing that would
turn the test set into a tuning set, and the result would no longer be an
honest estimate. The gap is also small, and it doesn't carry over to the
decision: in the inventory replay XGBoost's orders cost less ($1,226 against
$1,254) and kept a higher fill rate (99.4% against 99.2%). The ensemble held
less stock ($936 of holding cost against $1,005) but lost more sales ($317
against $221).

### 3. What do the freezes prove, and what don't they?

Two files are committed and tagged before the final scoring:
`frozen/phase3_selection.json` (model choice and settings, tag
`phase3-frozen`) and `frozen/phase4_rules.json` (interval quantiles, the shift
threshold and every inventory setting, tag `phase4-frozen`). The pipeline
refuses to run if a file changed, its tag is missing, or the config disagrees
with it. That proves nothing was retuned after the final windows were scored:
the history shows the order, and the code enforces it.

They don't prove the test set was untouched. The seasonal-naive results on
windows 4–6 were seen during development, and model accuracy on those windows
was seen before the inventory rules were frozen. Nor do they show that results
generalise: the test period is one spring, with no holiday season, and only
fast sellers.

### 4. How did you prevent data leakage?

Four layers:
- **Design:** one model per horizon bucket (days 1–7, 8–14, 15–21, 22–28), and
  every sales lag and rolling window in a bucket is at least the bucket's last
  day. The config loader rejects anything shorter.
- **Fitted on training data only:** scaling, category codes, XGBoost early
  stopping (the last 28 days of training data) and the RMSSE scale.
- **Tests:** replace every sale after the forecast date with random values,
  then check that no feature and no forecast changes. Planted leaks must be
  caught: a lag-1 feature, an unshifted rolling mean, a lag one day too short
  per bucket, and a model that copies future sales.
- **Selection:** products ranked only on sales before window 1.

The perturbation test also caught something that wasn't a leak: Random
Forest's multi-threaded prediction summed trees in varying order, so identical
runs differed in the last digits. It now predicts on one thread.

### 5. Why direct per-bucket models rather than recursive forecasting?

Recursive models feed their own forecasts back in as lags, so errors compound
over 28 days and the leakage boundary is harder to audit. Direct models never
see a forecast as an input, and the lag rule per bucket is easy to enforce and
test. The cost is that days 1–7 can't use yesterday's sales (minimum lag 7),
and there are four models per method to train.

### 6. Why WAPE and RMSSE?

WAPE (total absolute error ÷ total sales) is easy to explain to a store
manager and isn't distorted by days with zero sales. RMSSE scales each
product's squared error by that product's typical day-to-day change in its own
training data, so fast and slow sellers count equally and a value can be read
against a naive benchmark. It was the M5 competition's base metric. Bias and
MAE are secondary. The scale uses training data only, after launch.

### 7. Why did the demand-shift warning fail?

It flagged a product when its last 28 days of sales differed sharply from the
91 before, with the threshold set on windows 1–3 to fire about one time in
ten. On those windows, flagged XGBoost forecasts had 1.28 times the error of
unflagged ones (95% interval 1.04–1.55). On windows 4–6 it fired 7.3% of the
time and the ratio was 1.01 (0.82–1.22): no difference.

The measured result ends there. Why it failed is not tested; what follows is
a hypothesis.

**Untested hypothesis:** the threshold and the evidence came from the same
windows, which include Christmas and New Year, when level shifts and large
errors go together. In spring, shifts were milder, and the models already
react to recent levels through their 28-day rolling features. Testing it
would need more seasons or a check on windows 2–3 without the holidays; I
have not run either, so in an interview I present it as a guess, not a
finding.

The rule never changed a forecast or an order, so its failure cost nothing.
The site reports it as a failed experiment rather than hiding it.

### 8. Why is the cost win unclear at a 50% lost-sale cost?

XGBoost saves money by holding less stock: about $222 less holding cost than
the baseline. But it runs out a little more, with $221 against $148 of
lost-sale cost at the default 30% rate. Lost-sale cost grows with that rate
while holding cost doesn't, so the saving per product shrinks: $2.07 at 15%,
$1.67 at 30%, $1.13 at 50%. At 50%, the 95% bootstrap interval runs from
−$3.07 to +$1.00 and includes zero.

Two caveats. The orders don't use the cost at all (they follow the service
level), so a cost-aware policy might do differently. And the bootstrap treats
products as independent, so the intervals may be too narrow.

### 9. You set a 95% service level but got a 99.4% fill rate. Why?

They measure different things. The service level here is the chance that
stock covers all demand until the next delivery arrives. The fill rate is the
share of units actually sold. A shortfall usually misses a few units on a few
days, so even when 5% of order cycles run short, few units are lost. Across
models, a 95% service level gave fill rates of 99.1–99.4%.

### 10. How is an order calculated, and how is a product's status set?

Orders are placed every 7 days and arrive after the lead time, so stock must
last lead time + 7 days. The target is the forecast for those days plus a
safety margin: the product's error scale times a quantile of past cumulative
forecast errors at the chosen service level. The order is the target minus
stock on hand and on order, rounded up, never below zero.

For example, HOBBIES_1_370_TX_1 at a 7-day lead time: forecast 46.0 units
over 14 days, plus a 22.6-unit margin, makes 68.6. Minus 12 on hand and 6 on
order gives 50.6, so order 51.

Status checks, in order:
- **Critical:** stock runs out at forecast demand before an order placed now
  can arrive.
- **At risk:** not Critical, but demand at the 95% upper bound would run it
  out before that delivery.
- **Order:** neither, but the order is above zero.
- **Healthy:** no order needed.

Python and the browser implement the same formulas and are tested against the
same 18 hand-computed cases.

### 11. Sales aren't demand. How does that affect your results?

When a shelf is empty, sales are zero or low and the lost demand is invisible.
M5 has no stock data, so I can't tell a stockout from a quiet day. The
forecasts learn censored history and understate demand where stockouts were
common. The simulation replays sales, not true demand, so its fill rates are
probably too optimistic. The site and README say so wherever forecasts or
orders appear. With inventory records I would treat zero-sales days under a
stockout as missing, or model demand as censored.

### 12. What would you do next?

- Test on a holiday season and on slow, intermittent products: the current
  results cover neither.
- Make the policy cost-aware (choose the service level per product from
  holding and lost-sale costs) and see whether the 50% result becomes clear.
- Use a block bootstrap by store, so that correlated products give honest
  intervals.
- Retrain on a schedule and monitor forecast error against the frozen
  windows' error ranges, instead of a fixed shift threshold.

### 13. What did the live test show, and what would you change?

The site's forecast from 22 May 2016 was published before the actual sales
for 23 May to 19 June were released, so it was a real out-of-sample test;
the weekday-mean-4 baseline was computed afterwards from frozen rules and
tagged before scoring. XGBoost still beat the baseline (RMSSE 0.696 against
0.724, per-product difference −0.028, interval −0.047 to −0.009), and its
80% and 95% ranges held on 78.9% and 95.6% of days. But both forecasts were
about 10% low, both were less accurate than in the backtest, and under the
recommended orders 11 products ran out against the baseline's 9 (simulated
stock), so the backtest's stock saving did not carry over as a clear win.
The miss has a measurable shape: the 90 products sold 11.6% more than in the
four weeks before, mostly at TX_1 and WI_1, with no price cuts, while the same
weeks in 2015 and 2014 were flat and all M5 sales were flat. That is
evidence the rise was unusual rather than seasonal; its cause (promotions,
displays, restocking or chance) is a guess, because M5 has no promotion or
stock data. What I would change next, none of it tested yet: re-forecast
every week from the latest sales instead of trusting one 28-day forecast, so
a level shift is caught after a week; track running bias against the frozen
error ranges and widen the order quantity when it drifts; add promotion or
display data if it exists; and judge the stock policy on several live
periods, with a store-level bootstrap, before claiming any saving.
