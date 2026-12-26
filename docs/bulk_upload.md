# The "Your data" page: bulk upload

Upload daily sales and current stock for many products at once and get an order
list. Everything runs in the browser; the files are not sent anywhere (a browser
test checks that no request is made after choosing them).

## Files

| File | Columns | Rows |
|---|---|---|
| Sales | `product_id, date, units_sold` | one per product per day, date as `YYYY-MM-DD` |
| Stock | `product_id, on_hand, on_order, arrives` | one per product; the last two may be empty |

A wrong date format, a negative number or two rows for one product and day is
reported with its row number, and nothing is calculated. A missing day counts as
unknown, not as zero; the page says how many there are.

## Method

- **Forecast:** weekday-mean-4, the mean of the last 4 known sales on the same
  weekday. XGBoost needs a server to train and run, so it is not used here.
- **Safety margin:** the method forecasts from up to 12 past dates, a week
  apart, and the errors of its summed forecasts (scaled by each product's usual
  day-to-day change) are pooled over all uploaded products. This mirrors the
  site's own method, except that the site pools by category.
- **Order and status:** the same formulas as the rest of the site
  (`docs/inventory.md`), orders every 7 days.
- No store closures are assumed.

Settings are in `config.yaml` (`bulk_upload`). `make bulk-config` writes
`web/public/data/bulk.json` and `web/src/lib/bulk_cases.json`, reference cases
computed by the Python model that the browser code must reproduce.

## Limits

- **Not tested on anyone's data.** The accuracy figures on the Results page are
  for XGBoost and 90 fast-selling Walmart products, not for this page. The
  safety margin's coverage has not been measured at all.
- Sales may understate demand when stockouts occur.
- Each product needs 84 days of history and data in the last 28 days.
- Products that sell rarely, are new, or follow holidays or promotions will be
  forecast poorly by a four-week weekday average.
- Up to 10,000 products and 40 MB per file.
