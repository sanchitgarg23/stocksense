"""Forecast metrics.

Definitions (actuals y, forecasts f, over the rows being scored):
- WAPE = sum|y - f| / sum y
- MAE  = mean |y - f|
- Bias = (sum f - sum y) / sum y   (relative; positive = over-forecast)
- RMSSE, per series and window = sqrt( mean (y - f)^2 / scale ), where
  scale = mean of squared lag-k differences of the series' training data
  (dates <= the window's origin, after launch, closure days treated as
  missing; a difference touching a missing day is dropped).
  A group's RMSSE is the unweighted mean over its (series, window) pairs.
  Pairs whose scale is 0 or missing are left out and counted.

Not-launched days are never scored. Closure days are scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stocksense.features.closures import observed_sales


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    y, f = np.asarray(actual, float), np.asarray(forecast, float)
    denom = y.sum()
    return float(np.abs(y - f).sum() / denom) if denom > 0 else float("nan")


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    y, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(y - f).mean()) if len(y) else float("nan")


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    y, f = np.asarray(actual, float), np.asarray(forecast, float)
    denom = y.sum()
    return float((f.sum() - y.sum()) / denom) if denom > 0 else float("nan")


def rmsse_scale(history: np.ndarray, lag: int = 1) -> float:
    """Mean squared lag-`lag` difference over consecutive days; NaN days drop their differences."""
    v = np.asarray(history, float)
    if len(v) <= lag:
        return float("nan")
    d = v[lag:] - v[:-lag]
    d = d[np.isfinite(d)]
    return float(np.mean(d**2)) if len(d) else float("nan")


def rmsse(actual: np.ndarray, forecast: np.ndarray, scale: float) -> float:
    y, f = np.asarray(actual, float), np.asarray(forecast, float)
    if not np.isfinite(scale) or scale <= 0 or not len(y):
        return float("nan")
    return float(np.sqrt(np.mean((y - f) ** 2) / scale))


def rmsse_scales(
    panel: pd.DataFrame,
    origins: dict[int, pd.Timestamp],
    lag: int,
    closure_month_days: tuple[str, ...],
    days: int | None = None,
) -> pd.DataFrame:
    """Scale per (series_id, window) from that window's training data only.

    With `days`, only the last `days` days up to the origin are used (a recent scale).
    """
    df = panel.sort_values(["series_id", "date"])
    y = observed_sales(df, closure_month_days)  # NaN before launch and on closures
    rows = []
    for window, origin in origins.items():
        mask = (df["date"] <= origin).to_numpy()
        if days is not None:
            mask &= (df["date"] > origin - pd.Timedelta(days=days)).to_numpy()
        for sid, vals in y[mask].groupby(df.loc[mask, "series_id"].to_numpy(), sort=False):
            rows.append((str(sid), window, rmsse_scale(vals.to_numpy(), lag)))
    return pd.DataFrame(rows, columns=["series_id", "window", "scale"])


def summarize(
    scored: pd.DataFrame,
    scales: pd.DataFrame,
    by: list[str],
    bias_flag_threshold: float,
) -> pd.DataFrame:
    """Metrics for each group of `by` (empty list = one overall row).

    `scored` needs series_id, window, actual, forecast and the `by` columns.
    """
    df = scored.copy()
    df["abs_err"] = (df["actual"] - df["forecast"]).abs()
    df["sq_err"] = (df["actual"] - df["forecast"]) ** 2
    keys = by if by else ["_all"]
    if not by:
        df["_all"] = "all"

    sums = df.groupby(keys, observed=True).agg(
        actual=("actual", "sum"), forecast=("forecast", "sum"), abs_err=("abs_err", "sum"),
        n_rows=("actual", "size"),
    )
    pair_keys = keys + [c for c in ("series_id", "window") if c not in keys]
    pair = (
        df.groupby(pair_keys, observed=True)["sq_err"].mean().rename("mse").reset_index()
        .merge(scales, on=["series_id", "window"], how="left")
    )
    valid = np.isfinite(pair["scale"]) & (pair["scale"] > 0)
    pair["rmsse"] = np.where(valid, np.sqrt(pair["mse"] / pair["scale"].where(valid, 1.0)), np.nan)
    per_group = pair.groupby(keys, observed=True).agg(
        rmsse=("rmsse", "mean"), n_pairs=("rmsse", "count"), n_pairs_no_scale=("rmsse", lambda s: int(s.isna().sum()))
    )
    out = sums.join(per_group)
    out["wape"] = out["abs_err"] / out["actual"]
    out["mae"] = out["abs_err"] / out["n_rows"]
    out["bias"] = (out["forecast"] - out["actual"]) / out["actual"]
    out["bias_flag"] = out["bias"].abs() > bias_flag_threshold
    out = out.reset_index()
    if not by:
        out = out.drop(columns="_all")
    return out[by + ["wape", "rmsse", "mae", "bias", "bias_flag", "n_rows", "n_pairs", "n_pairs_no_scale", "actual", "forecast"]]


def pair_rmsse(scored: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """RMSSE per (series_id, window); NaN where the scale is 0 or missing."""
    df = scored.assign(sq_err=(scored["actual"] - scored["forecast"]) ** 2)
    pair = df.groupby(["series_id", "window"], observed=True)["sq_err"].mean().rename("mse").reset_index()
    pair = pair.merge(scales, on=["series_id", "window"], how="left")
    valid = np.isfinite(pair["scale"]) & (pair["scale"] > 0)
    pair["rmsse"] = np.where(valid, np.sqrt(pair["mse"] / pair["scale"].where(valid, 1.0)), np.nan)
    return pair[["series_id", "window", "rmsse"]]


def paired_bootstrap(diff: np.ndarray, n_resamples: int, confidence: float, rng: np.random.Generator) -> dict[str, float]:
    """Bootstrap the mean of per-series differences by resampling series with replacement."""
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return {"n_series": int(len(d)), "mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "share_resamples_below_0": float((means < 0).mean())}
