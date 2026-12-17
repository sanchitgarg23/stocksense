"""Diagnostics that explain baseline behaviour, computed from the panel."""

from __future__ import annotations

import pandas as pd

from stocksense.evaluation.folds import Window
from stocksense.features.closures import observed_sales


def repeated_week_levels(panel: pd.DataFrame, windows: list[Window], season: int,
                         closures: tuple[str, ...]) -> pd.DataFrame:
    """Per window: mean daily units (all series) in the week the seasonal naive repeats vs in the window.

    The repeated week is the `season` days ending on the origin. Closure days
    are left out of both means. `level_gap` < 0 means the repeated week was
    lower than the window, which pushes the seasonal naive to under-forecast.
    """
    y = observed_sales(panel, closures)
    daily = y.groupby(panel["date"]).sum(min_count=1).dropna()
    rows = []
    for w in windows:
        rep_start = w.origin - pd.Timedelta(days=season - 1)
        rep = daily[rep_start:w.origin]
        test = daily[w.test_start:w.test_end]
        rows.append({
            "window": w.number,
            "repeated_week": f"{rep_start.date()} to {w.origin.date()}",
            "repeated_week_mean": float(rep.mean()),
            "window_mean": float(test.mean()),
            "level_gap": float(rep.mean() / test.mean() - 1),
            "lowest_repeated_day": f"{rep.idxmin().date()} ({rep.min():.0f})",
        })
    return pd.DataFrame(rows)


def series_diagnostics(panel: pd.DataFrame, scored: pd.DataFrame, first_origin: pd.Timestamp,
                       closures: tuple[str, ...], level_days: int = 28) -> pd.DataFrame:
    """Facts per series over the scored windows, to explain its error.

    - wape, bias: over all scored days; bias = (sum forecast - sum actual) / sum actual.
    - level_change: mean actual in the scored windows / mean observed sales in
      the `level_days` days up to `first_origin` (the first scored window's
      origin), minus 1.
    - zero_share: share of scored days with zero sales.
    - price_changes / price_weeks: Walmart weeks overlapping the scored days
      whose price differs from the week before, out of those weeks.
    - cv_before: coefficient of variation of daily sales in the 90 days up to
      first_origin (noise level).
    """
    import numpy as np

    y = observed_sales(panel, closures)
    df = panel.assign(y=y.to_numpy(), series_id=panel["series_id"].astype(str))
    before = df[(df["date"] <= first_origin) & (df["date"] > first_origin - pd.Timedelta(days=level_days))]
    before90 = df[(df["date"] <= first_origin) & (df["date"] > first_origin - pd.Timedelta(days=90))]
    span = df[(df["date"] > first_origin) & (df["date"] <= scored["date"].max())]
    weeks = sorted(span["wm_yr_wk"].unique())
    prev_week = df.loc[df["wm_yr_wk"] < weeks[0], "wm_yr_wk"].max() if len(weeks) else None
    with_prev = df[df["wm_yr_wk"].isin(weeks + ([prev_week] if pd.notna(prev_week) else []))]
    weekly_price = with_prev.groupby(["series_id", "wm_yr_wk"])["sell_price"].first()
    price_changes = weekly_price.groupby(level=0).apply(lambda s: int((s.diff().abs() > 1e-9).sum()))
    g = scored.assign(series_id=scored["series_id"].astype(str)).groupby("series_id")
    out = pd.DataFrame({
        "actual_mean": g["actual"].mean(),
        "zero_share": g["actual"].apply(lambda s: float((s == 0).mean())),
        "wape": g.apply(lambda d: (d["actual"] - d["forecast"]).abs().sum() / d["actual"].sum() if d["actual"].sum() > 0 else np.nan,
                        include_groups=False),
        "bias": g.apply(lambda d: (d["forecast"].sum() - d["actual"].sum()) / d["actual"].sum() if d["actual"].sum() > 0 else np.nan,
                        include_groups=False),
    })
    out["level_before"] = before.groupby("series_id")["y"].mean().reindex(out.index)
    out["level_change"] = out["actual_mean"] / out["level_before"] - 1
    sd = before90.groupby("series_id")["y"].agg(["mean", "std"])
    out["cv_before"] = (sd["std"] / sd["mean"]).reindex(out.index)
    out["price_changes"] = price_changes.reindex(out.index).fillna(0).astype(int)
    out["price_weeks"] = len(weeks)
    return out


def mark_scale_driven(diag: pd.DataFrame) -> pd.Series:
    """True where RMSSE is at or below the median of all series, but the RMSSE on the
    recent scale (`rmsse_recent`) is above that measure's median: the series looks
    good only because its older history moved much more than it does now."""
    return (diag["rmsse"] <= diag["rmsse"].median()) & (diag["rmsse_recent"] > diag["rmsse_recent"].median())


def _causes(row: pd.Series) -> list[str]:
    causes = []
    if abs(row["level_change"]) >= 0.25:
        causes.append("a level shift (promotion, display, assortment or stock change); M5 has no data to tell which")
    if row["zero_share"] >= 0.2:
        causes.append("intermittent sales or stockouts; M5 cannot separate the two")
    if row["price_changes"] > 0 and abs(row["level_change"]) >= 0.25:
        causes.append("a response to the price changes in the window")
    if row["cv_before"] >= 0.8:
        causes.append("high day-to-day noise that no model here can predict")
    return causes


def explain(row: pd.Series, group: str, recent_days: int) -> tuple[list[str], list[str]]:
    """Evidence (computed facts) and speculation (possible causes the data cannot confirm) for one series.

    `group` is "best" or "worst". Causes of error are offered only for the worst
    series; a best series is called easy to forecast only when its level is
    stable and its noise low, and never when its low RMSSE is scale-driven.
    """
    ev = []
    if bool(row.get("scale_driven", False)):
        ev.append(f"low RMSSE only from a large historical scale: on the scale of the last {recent_days} days before "
                  f"each window its RMSSE is {row['rmsse_recent']:.2f}")
    ev += [
        f"WAPE {row['wape']:.0%}",
        f"bias {row['bias']:+.0%}",
        f"sales {row['level_change']:+.0%} versus the 28 days before the first window",
        f"{row['zero_share']:.0%} zero-sales days",
        f"daily-sales CV {row['cv_before']:.2f} in the 90 days before",
        f"price changed in {int(row['price_changes'])} of the {int(row['price_weeks'])} Walmart weeks "
        "overlapping these windows (each compared with the week before)",
    ]
    causes = _causes(row)
    if group == "worst":
        spec = causes or ["none clear from the computed facts"]
    elif bool(row.get("scale_driven", False)):
        spec = causes or ["none clear from the computed facts"]
    elif not causes and abs(row["level_change"]) < 0.1:
        spec = ["stable level and low noise make the weekly pattern easy to repeat"]
    else:
        spec = ["none clear from the computed facts"]
    return ev, spec
