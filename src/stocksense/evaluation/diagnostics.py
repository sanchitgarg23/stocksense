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

    - level_change: mean actual in the scored windows / mean observed sales in
      the `level_days` days up to `first_origin` (the first scored window's
      origin), minus 1.
    - zero_share: share of scored days with zero sales.
    - bias: (sum forecast - sum actual) / sum actual.
    - price_weeks_changed: weeks in the scored windows whose price differs
      from the week before.
    - cv_before: coefficient of variation of daily sales in the 90 days up to
      first_origin (noise level).
    """
    import numpy as np

    y = observed_sales(panel, closures)
    df = panel.assign(y=y.to_numpy())
    before = df[(df["date"] <= first_origin) & (df["date"] > first_origin - pd.Timedelta(days=level_days))]
    before90 = df[(df["date"] <= first_origin) & (df["date"] > first_origin - pd.Timedelta(days=90))]
    span = df[(df["date"] > first_origin) & (df["date"] <= scored["date"].max())]
    weekly_price = span.groupby(["series_id", "wm_yr_wk"])["sell_price"].first()
    price_changes = weekly_price.groupby(level=0).apply(lambda s: int((s.diff().abs() > 1e-9).sum()))
    g = scored.groupby("series_id")
    out = pd.DataFrame({
        "actual_mean": g["actual"].mean(),
        "zero_share": g["actual"].apply(lambda s: float((s == 0).mean())),
        "bias": g.apply(lambda d: (d["forecast"].sum() - d["actual"].sum()) / d["actual"].sum() if d["actual"].sum() > 0 else np.nan,
                        include_groups=False),
    })
    out["level_before"] = before.groupby("series_id")["y"].mean().reindex(out.index)
    out["level_change"] = out["actual_mean"] / out["level_before"] - 1
    sd = before90.groupby("series_id")["y"].agg(["mean", "std"])
    out["cv_before"] = (sd["std"] / sd["mean"]).reindex(out.index)
    out["price_weeks_changed"] = price_changes.reindex(out.index).fillna(0).astype(int)
    return out


def explain(row: pd.Series, n_weeks: int) -> tuple[list[str], list[str]]:
    """Evidence (computed facts) and speculation (possible causes the data cannot confirm) for one series."""
    ev = [
        f"bias {row['bias']:+.0%}",
        f"sales {row['level_change']:+.0%} versus the 28 days before the first window",
        f"{row['zero_share']:.0%} zero-sales days",
        f"daily-sales CV {row['cv_before']:.2f} in the 90 days before",
        f"price changed in {row['price_weeks_changed']} of {n_weeks} weeks",
    ]
    spec = []
    if abs(row["level_change"]) >= 0.25:
        spec.append("a level shift (promotion, display, assortment or stock change); M5 has no data to tell which")
    if row["zero_share"] >= 0.2:
        spec.append("intermittent sales or stockouts; M5 cannot separate the two")
    if row["price_weeks_changed"] > 0 and abs(row["level_change"]) >= 0.25:
        spec.append("a response to the price changes in the window")
    if row["cv_before"] >= 0.8:
        spec.append("high day-to-day noise that no model here can predict")
    if not spec:
        spec.append("stable level and low noise make the weekly pattern easy to repeat" if abs(row["level_change"]) < 0.1
                    else "none clear from the computed facts")
    return ev, spec
