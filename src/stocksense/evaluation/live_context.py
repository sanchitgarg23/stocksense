"""Read-only context for the Phase 7 live check (`make live-context`).

Both forecasts were about 10% below actual sales in 23 May - 19 Jun 2016. This
asks one question: did sales in those four weeks rise above the four weeks
before, and did the same happen in the same weeks of earlier years?

For each year (2016, and the weekday-aligned weeks `live_check.context_lag_weeks`
earlier) it compares total units sold in the forecast weeks with the 28 days
before, by category:

- for the 90 products the site forecasts (panel sales up to 22 May 2016, the
  M5 actuals after it), using only products with observed sales on every day of
  both periods that year;
- for all 30,490 M5 series (training file plus actuals; M5 records zeros before
  launch, so a product launched between the two periods adds to the rise).

It also sums the two forecasts per category against the 2016 prior four weeks.
Nothing here feeds back into a model, rule or frozen file.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config, ConfigError, load_config
from stocksense.data.actuals import ActualsError, load_actuals
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.freeze import FrozenSelectionError
from stocksense.evaluation.live_check import LiveCheckError, day_dates, load_verified_baseline, published_forecasts

ALL = "all"


def periods(start: pd.Timestamp, days: int, lag_weeks: int) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(prior, window) dates: the `days` before the window and the window, shifted back `lag_weeks` whole weeks."""
    s = start - pd.Timedelta(weeks=lag_weeks)
    return pd.date_range(s - pd.Timedelta(days=days), periods=days), pd.date_range(s, periods=days)


def lift_rows(daily: pd.DataFrame, prior: pd.DatetimeIndex, window: pd.DatetimeIndex) -> list[dict[str, Any]]:
    """Totals per category (and all) in the two periods. `daily`: index date, one column per category."""
    missing = [d for d in prior.append(window) if d not in daily.index]
    if missing:
        raise LiveCheckError(f"No sales for {len(missing)} days, first {missing[0].date()}")
    rows = []
    for cat in [*daily.columns, ALL]:
        col = daily.sum(axis=1) if cat == ALL else daily[cat]
        p, w = float(col.loc[prior].sum()), float(col.loc[window].sum())
        rows.append({"cat_id": cat, "prior_units": p, "window_units": w, "change": w / p - 1 if p > 0 else None})
    return rows


def complete_products(units: pd.DataFrame, dates: pd.DatetimeIndex) -> list[str]:
    """Products with observed sales (not NaN: launched, not a closure) on every one of `dates`."""
    sub = units.loc[:, units.columns.isin(dates)]
    if sub.shape[1] != len(dates):
        return []
    return sorted(sub.index[sub.notna().all(axis=1)])


def selected_daily(cfg: Config, actual: pd.DataFrame, dates: list[pd.Timestamp]) -> tuple[pd.DataFrame, pd.Series]:
    """Units per product x date for the 90 products: panel history plus actuals. Returns (units, category)."""
    panel = load_panel(cfg)
    hist = panel.pivot(index="series_id", columns="date", values="units_sold")
    act = actual.loc[hist.index].copy()
    act.columns = pd.DatetimeIndex(dates)
    cats = panel.drop_duplicates("series_id").set_index("series_id")["cat_id"]
    return pd.concat([hist, act.astype(float)], axis=1), cats.loc[hist.index]


def all_m5_daily(cfg: Config, actual: pd.DataFrame, dates: list[pd.Timestamp], need: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily total units per category over all M5 series, for the dates in `need`."""
    raw = cfg.paths.raw_dir
    cal = pd.read_csv(raw / cfg.data.m5.calendar_file, usecols=["date", "d"])
    cal["date"] = pd.to_datetime(cal["date"])
    d_of = dict(zip(cal["date"], cal["d"]))
    train_file = next(raw / f for f in cfg.data.m5.sales_files if (raw / f).is_file())
    cols = set(pd.read_csv(train_file, nrows=0).columns)
    want = [d_of[d] for d in need if d in d_of and d_of[d] in cols]
    train = pd.read_csv(train_file, usecols=["item_id", "store_id", "cat_id", *want])
    train.index = train["item_id"] + "_" + train["store_id"]
    cat = train["cat_id"]
    hist = train[want].groupby(cat).sum().T
    hist.index = pd.DatetimeIndex([cal.set_index("d").loc[d, "date"] for d in hist.index])
    act = actual.copy()
    act.columns = pd.DatetimeIndex(dates)
    live = act.groupby(cat.reindex(act.index).to_numpy()).sum().T
    return pd.concat([hist, live]).sort_index()


def forecast_rows(series: dict[str, dict[str, Any]], cats: pd.Series, prior_daily: pd.DataFrame,
                  prior: pd.DatetimeIndex) -> list[dict[str, Any]]:
    tot: dict[str, float] = {}
    for sid, s in series.items():
        c = str(cats[sid])
        tot[c] = tot.get(c, 0.0) + float(np.sum(s["daily"]))
    tot[ALL] = sum(tot.values())
    rows = []
    for cat in [*sorted(k for k in tot if k != ALL), ALL]:
        col = prior_daily.sum(axis=1) if cat == ALL else prior_daily[cat]
        p = float(col.loc[prior].sum())
        rows.append({"cat_id": cat, "prior_units": p, "window_units": tot[cat], "change": tot[cat] / p - 1})
    return rows


def product_detail(cfg: Config, units: pd.DataFrame, cats: pd.Series, prior: pd.DatetimeIndex,
                   window: pd.DatetimeIndex) -> list[dict[str, Any]]:
    """Per category: how many products rose, median change, zero-sale days, and average shelf-price change."""
    raw = cfg.paths.raw_dir
    cal = pd.read_csv(raw / cfg.data.m5.calendar_file, usecols=["date", "wm_yr_wk"])
    cal["date"] = pd.to_datetime(cal["date"])
    wk = cal.set_index("date")["wm_yr_wk"]
    prices = pd.read_csv(raw / cfg.data.m5.prices_file)
    prices.index = prices["item_id"] + "_" + prices["store_id"]
    prices = prices[prices.index.isin(units.index)]

    def avg_price(dates: pd.DatetimeIndex) -> pd.Series:
        weeks = wk.loc[dates].value_counts()  # days per M5 week in the period
        sub = prices[prices["wm_yr_wk"].isin(weeks.index)].copy()
        sub["days"] = sub["wm_yr_wk"].map(weeks)
        return (sub["sell_price"] * sub["days"]).groupby(level=0).sum() / sub["days"].groupby(level=0).sum()

    p_prior, p_win = avg_price(prior), avg_price(window)
    u_prior, u_win = units[prior].sum(axis=1), units[window].sum(axis=1)
    z_prior, z_win = (units[prior] == 0).sum(axis=1), (units[window] == 0).sum(axis=1)
    rows = []
    for cat in [*sorted(cats.unique()), ALL]:
        ids = cats.index if cat == ALL else cats.index[cats == cat]
        ch = u_win[ids] / u_prior[ids] - 1
        pc = (p_win.reindex(ids) / p_prior.reindex(ids) - 1).dropna()
        rows.append({"cat_id": cat, "n_products": int(len(ids)), "n_rose": int((ch > 0).sum()), "median_change": float(ch.median()),
                     "zero_days_prior": int(z_prior[ids].sum()), "zero_days_window": int(z_win[ids].sum()),
                     "n_price_known": int(len(pc)), "mean_price_change": float(pc.mean()),
                     "n_price_down": int((pc < 0).sum()), "n_price_up": int((pc > 0).sum())})
    return rows


def store_rows(cfg: Config, sel_units: pd.DataFrame, actual: pd.DataFrame, dates: list[pd.Timestamp],
               prior: pd.DatetimeIndex, window: pd.DatetimeIndex) -> list[dict[str, Any]]:
    """2016 change by store: the forecast products, and every M5 series in the same store."""
    raw = cfg.paths.raw_dir
    cal = pd.read_csv(raw / cfg.data.m5.calendar_file, usecols=["date", "d"])
    cal["date"] = pd.to_datetime(cal["date"])
    d_of = dict(zip(cal["date"], cal["d"]))
    train_file = next(raw / f for f in cfg.data.m5.sales_files if (raw / f).is_file())
    train = pd.read_csv(train_file, usecols=["item_id", "store_id", *[d_of[d] for d in prior]])
    train.index = train["item_id"] + "_" + train["store_id"]
    act = actual.copy()
    act.columns = pd.DatetimeIndex(dates)
    store_of = train["store_id"]
    rows = []
    for store in sorted({sid.rsplit("_", 2)[-2] + "_" + sid.rsplit("_", 1)[-1] for sid in sel_units.index}):
        sel = [sid for sid in sel_units.index if sid.endswith("_" + store)]
        p, w = float(sel_units.loc[sel, prior].sum().sum()), float(sel_units.loc[sel, window].sum().sum())
        every = store_of.index[store_of == store]
        pa = float(train.loc[every, [d_of[d] for d in prior]].sum().sum())
        wa = float(act.loc[every, window].sum().sum())
        rows.append({"store_id": store, "selected_change": w / p - 1, "n_selected": len(sel),
                     "all_change": wa / pa - 1, "n_all": int(len(every))})
    return rows


def run(cfg: Config) -> dict[str, Any]:
    meta, xgb = published_forecasts(cfg)
    baseline = load_verified_baseline(cfg)
    units, check = load_actuals(cfg)
    dates = day_dates(cfg, check.day_columns)
    start, days = dates[0], len(dates)
    if start != pd.Timestamp(meta["forecast"]["start"]):
        raise LiveCheckError("Actuals do not start on the published forecast start")
    lags = (0, *cfg.live_check.context_lag_weeks)

    sel_units, cats = selected_daily(cfg, units, dates)
    out: dict[str, Any] = {"start": start.date().isoformat(), "days": days, "years": []}
    need = pd.DatetimeIndex([])
    for lag in lags:
        prior, window = periods(start, days, lag)
        need = need.append(prior).append(window)
        ids = complete_products(sel_units, prior.append(window))
        sub = sel_units.loc[ids]
        daily = sub.groupby(cats.loc[ids].to_numpy()).sum().T
        out["years"].append({"lag_weeks": lag, "prior": [prior[0].date().isoformat(), prior[-1].date().isoformat()],
                             "window": [window[0].date().isoformat(), window[-1].date().isoformat()],
                             "selected": {"n_products": len(ids), "rows": lift_rows(daily, prior, window)}})
    allm5 = all_m5_daily(cfg, units, dates, need)
    for y in out["years"]:
        prior, window = periods(start, days, y["lag_weeks"])
        y["all_m5"] = {"n_series": int(len(units)), "rows": lift_rows(allm5, prior, window)}

    prior0, window0 = periods(start, days, 0)
    out["detail_2016"] = product_detail(cfg, sel_units, cats, prior0, window0)
    out["stores_2016"] = store_rows(cfg, sel_units, units, dates, prior0, window0)
    ids0 = complete_products(sel_units, prior0)
    daily0 = sel_units.loc[ids0].groupby(cats.loc[ids0].to_numpy()).sum().T
    out["forecasts"] = {
        meta["forecast"]["model"]: forecast_rows({k: v for k, v in xgb.items() if k in ids0}, cats, daily0, prior0),
        baseline["model"]: forecast_rows({k: v for k, v in baseline["series"].items() if k in ids0}, cats, daily0, prior0),
    }
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}%"


def build_report(res: dict[str, Any]) -> str:
    lines = ["# Phase 7 context: sales in the forecast weeks against the 4 weeks before", "",
             "Read-only. Change = total units in the forecast weeks / total in the 28 days before - 1.", ""]
    for scope, label in (("selected", "The 90 forecast products"), ("all_m5", "All M5 series (30,490)")):
        lines += [f"## {label}", "", "| Weeks | Prior 28 days | Category | Prior units | Forecast-week units | Change |", "|---|---|---|---:|---:|---:|"]
        for y in res["years"]:
            for r in y[scope]["rows"]:
                lines.append(f"| {y['window'][0]} to {y['window'][1]} | {y['prior'][0]} to {y['prior'][1]} | {r['cat_id']} | "
                             f"{r['prior_units']:,.0f} | {r['window_units']:,.0f} | {_pct(r['change'])} |")
        if scope == "selected":
            lines += ["", "Products with observed sales on all 56 days: " + ", ".join(f"{y['window'][0][:4]}: {y['selected']['n_products']}" for y in res["years"])]
        lines.append("")
    lines += ["## The 90 products in 2016: spread, zero-sale days and shelf prices", "",
              "| Category | Products that rose | Median change | Zero-sale days, prior | Zero-sale days, forecast weeks | Mean price change | Price down / up |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in res["detail_2016"]:
        lines.append(f"| {r['cat_id']} | {r['n_rose']} of {r['n_products']} | {_pct(r['median_change'])} | {r['zero_days_prior']} | "
                     f"{r['zero_days_window']} | {_pct(r['mean_price_change'])} | {r['n_price_down']} / {r['n_price_up']} of {r['n_price_known']} |")
    lines.append("")
    lines += ["## 2016 by store", "", "| Store | Forecast products | Change | All M5 series in the store | Change |", "|---|---:|---:|---:|---:|"]
    for r in res["stores_2016"]:
        lines.append(f"| {r['store_id']} | {r['n_selected']} | {_pct(r['selected_change'])} | {r['n_all']:,} | {_pct(r['all_change'])} |")
    lines.append("")
    lines += ["## What the forecasts assumed (2016, same products)", "", "| Model | Category | Prior 28 days actual | Forecast total | Change |", "|---|---|---:|---:|---:|"]
    for m, rows in res["forecasts"].items():
        for r in rows:
            lines.append(f"| {m} | {r['cat_id']} | {r['prior_units']:,.0f} | {r['window_units']:,.0f} | {_pct(r['change'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
        res = run(cfg)
    except (ConfigError, LiveCheckError, FrozenSelectionError, ActualsError, FileNotFoundError) as exc:
        print(f"live-context failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    rep = cfg.paths.reports_dir
    rep.mkdir(parents=True, exist_ok=True)
    report = build_report(res)
    path = rep / cfg.live_check.outputs["context"]
    path.write_text(report, encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(report)
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
