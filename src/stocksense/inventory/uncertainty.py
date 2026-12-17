"""Prediction intervals from scaled backtest errors (windows 1-3 only).

1. Scale, per series and origin, from data up to that origin only:
   root mean squared lag-1 difference of the last `scale_days` observed days
   (closure and pre-launch days missing), floored at `min_scale`.
2. Calibration errors: e = actual - forecast for each rolling forecast made at
   an origin in windows 1-3, on days up to `calibration_end` (2016-02-28,
   the end of window 3). Scaled error = e / scale(series, origin).
3. Daily quantiles of the scaled error, pooled by model and category, over
   every horizon day except closure days (their forecast and interval are 0).
4. Cumulative quantiles, separately: for h = 1..28 the scaled sum of errors
   over days 1..h of the same forecast, pooled by model, category and h.
   Only forecasts whose days 1..h are all on or before calibration_end count.
   Daily bounds are never added up.

Interval for a forecast f with scale s: [max(0, f + s*q_lo), max(0, f + s*q_hi)],
and [0, 0] on closure days. Cumulative bound at probability p over h days:
max(0, F_h + s*Q_h(p)), where F_h is the summed forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stocksense.config import Config
from stocksense.features.closures import is_closure, observed_sales


def error_scales(panel: pd.DataFrame, origins: dict[int, pd.Timestamp], cfg: Config) -> pd.DataFrame:
    """One row per (series_id, origin_index): scale from the last scale_days days up to the origin."""
    u = cfg.uncertainty
    df = panel.sort_values(["series_id", "date"])
    y = observed_sales(df, cfg.closures.month_days).to_numpy(dtype=float)
    dates = df["date"].to_numpy()
    sids = df["series_id"].astype(str).to_numpy()
    rows = []
    for idx, origin in origins.items():
        start = origin - pd.Timedelta(days=u.scale_days - 1)
        mask = (dates >= np.datetime64(start)) & (dates <= np.datetime64(origin))
        for sid in pd.unique(sids[mask]):
            v = y[mask & (sids == sid)]
            d = v[u.scale_lag_days:] - v[:-u.scale_lag_days] if len(v) > u.scale_lag_days else np.array([])
            d = d[np.isfinite(d)]
            raw = float(np.sqrt(np.mean(d**2))) if len(d) else float("nan")
            scale = max(raw, u.min_scale) if np.isfinite(raw) else u.min_scale
            rows.append({"series_id": str(sid), "origin_index": idx, "scale_raw": raw, "scale": scale,
                         "floored": not np.isfinite(raw) or raw < u.min_scale})
    return pd.DataFrame(rows)


def calibration_errors(forecasts: pd.DataFrame, scales: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Scaled signed errors of tuning-origin forecasts on days up to calibration_end."""
    end = pd.Timestamp(cfg.uncertainty.calibration_end)
    df = forecasts[(forecasts["role"] == "tuning") & (forecasts["date"] <= end) & forecasts["actual"].notna()].copy()
    if (df["date"] > end).any():  # pragma: no cover - guarded above
        raise AssertionError("calibration used a day after calibration_end")
    df = df.merge(scales[["series_id", "origin_index", "scale"]], on=["series_id", "origin_index"], how="left",
                  validate="many_to_one")
    if df["scale"].isna().any():
        raise ValueError("Missing scale for some calibration rows")
    df["error"] = df["actual"] - df["forecast"]
    df["scaled_error"] = df["error"] / df["scale"]
    df["is_closure"] = is_closure(df["date"], cfg.closures.month_days)
    return df[["model", "series_id", "cat_id", "store_id", "origin_index", "date", "horizon_day", "bucket",
               "actual", "forecast", "error", "scale", "scaled_error", "is_closure"]].reset_index(drop=True)


def daily_quantiles(errors: pd.DataFrame, probs: tuple[float, ...], pool_by: str) -> pd.DataFrame:
    """Quantiles of the daily scaled error per (model, pool) over non-closure days."""
    e = errors[~errors["is_closure"]]
    rows = []
    for (m, g), part in e.groupby(["model", pool_by], observed=True):
        qs = np.quantile(part["scaled_error"].to_numpy(), probs)
        rows += [{"model": m, pool_by: g, "prob": p, "q": float(q), "n": len(part)} for p, q in zip(probs, qs)]
    return pd.DataFrame(rows)


def cumulative_errors(errors: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Scaled cumulative error for each forecast and h, only over complete runs of days 1..h."""
    e = errors.sort_values(["model", "series_id", "origin_index", "horizon_day"])
    keys = ["model", "series_id", "origin_index"]
    g = e.groupby(keys, sort=False)
    # A run is complete up to h only if days 1..h are all present.
    e = e.assign(position=g.cumcount() + 1)
    e = e[e["position"] == e["horizon_day"]]
    e = e.assign(cum_scaled_error=e.groupby(keys, sort=False)["scaled_error"].cumsum())
    return e[e["horizon_day"] <= horizon][keys + ["cat_id", "horizon_day", "cum_scaled_error"]].reset_index(drop=True)


def cumulative_quantiles(cum: pd.DataFrame, probs: tuple[float, ...], pool_by: str, horizon: int) -> pd.DataFrame:
    rows = []
    for (m, g, h), part in cum.groupby(["model", pool_by, "horizon_day"], observed=True):
        qs = np.quantile(part["cum_scaled_error"].to_numpy(), probs)
        rows += [{"model": m, pool_by: g, "horizon_day": int(h), "prob": p, "q": float(q), "n": len(part)}
                 for p, q in zip(probs, qs)]
    out = pd.DataFrame(rows)
    full = out.groupby(["model", pool_by, "prob"])["horizon_day"].nunique()
    if len(full) and (full != horizon).any():
        raise ValueError("Some (model, category) pools lack cumulative errors for every horizon 1..28")
    return out


def add_daily_intervals(fc: pd.DataFrame, scales: pd.DataFrame, dq: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add lower_XX / upper_XX for each interval level (clipped at 0; 0 on closure days)."""
    pool = cfg.uncertainty.pool_by
    out = fc.merge(scales[["series_id", "origin_index", "scale"]], on=["series_id", "origin_index"], how="left",
                   validate="many_to_one")
    closure = is_closure(out["date"], cfg.closures.month_days)
    for level, (plo, phi) in cfg.uncertainty.interval_probs().items():
        tag = f"{round(level * 100):d}"
        for name, p in (("lower", plo), ("upper", phi)):
            q = dq[np.isclose(dq["prob"], p)].set_index(["model", pool])["q"]
            qv = pd.MultiIndex.from_frame(out[["model", pool]]).map(q.to_dict()).to_numpy(dtype=float)
            bound = np.clip(out["forecast"].to_numpy() + out["scale"].to_numpy() * qv, 0, None)
            out[f"{name}_{tag}"] = np.where(closure, 0.0, bound)
    return out


def cumulative_table(fc: pd.DataFrame, scales: pd.DataFrame, cq: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per forecast and h: summed forecast, summed actual (if every day is known) and bounds at each grid prob."""
    pool = cfg.uncertainty.pool_by
    f = fc.sort_values(["model", "series_id", "origin_index", "horizon_day"]).copy()
    keys = ["model", "series_id", "origin_index"]
    f["cum_forecast"] = f.groupby(keys, sort=False)["forecast"].cumsum()
    f["cum_actual"] = f.groupby(keys, sort=False)["actual"].cumsum()  # NaN once a day is unknown
    known = f["actual"].notna().astype(int).groupby([f[k] for k in keys], sort=False).cummin()
    f["cum_actual"] = f["cum_actual"].where(known.astype(bool))
    f = f.merge(scales[["series_id", "origin_index", "scale"]], on=["series_id", "origin_index"], how="left")
    wide = cq.pivot_table(index=["model", pool, "horizon_day"], columns="prob", values="q")
    j = f.join(wide, on=["model", pool, "horizon_day"])
    for p in cfg.uncertainty.quantile_grid:
        j[f"bound_{p:g}"] = np.clip(j["cum_forecast"] + j["scale"] * j[p], 0, None)
    return j.drop(columns=list(wide.columns))


def _cover_stats(df: pd.DataFrame, by: list[str], cfg: Config) -> pd.DataFrame:
    rows = []
    groups = df.groupby(by, observed=True) if by else [((), df)]
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["days"] = len(part)
        mean_actual = part["actual"].mean()
        for level in cfg.uncertainty.interval_levels:
            tag = f"{round(level * 100):d}"
            lo, hi = part[f"lower_{tag}"], part[f"upper_{tag}"]
            row[f"coverage_{tag}"] = float(((part["actual"] >= lo) & (part["actual"] <= hi)).mean())
            row[f"below_{tag}"] = float((part["actual"] < lo).mean())
            row[f"above_{tag}"] = float((part["actual"] > hi).mean())
            row[f"width_{tag}"] = float((hi - lo).mean())
            row[f"relative_width_{tag}"] = float((hi - lo).mean() / mean_actual) if mean_actual > 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_tables(intervals: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """Daily interval coverage and width on rows with a known actual: overall, by category, store, bucket."""
    d = intervals[intervals["actual"].notna()]
    out = {}
    for key, by in (("overall", []), ("category", ["cat_id"]), ("store", ["store_id"]), ("bucket", ["bucket"])):
        out[key] = _cover_stats(d, ["model"] + by, cfg)
    return out


def cumulative_coverage(cum: pd.DataFrame, cfg: Config, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Two-sided cumulative interval coverage and one-sided service-level hit rates at selected horizons."""
    d = cum[cum["cum_actual"].notna() & cum["horizon_day"].isin(horizons)]
    rows = []
    for (m, h), part in d.groupby(["model", "horizon_day"]):
        row = {"model": m, "horizon_day": int(h), "forecasts": len(part)}
        for level, (plo, phi) in cfg.uncertainty.interval_probs().items():
            tag = f"{round(level * 100):d}"
            lo, hi = part[f"bound_{plo:g}"], part[f"bound_{phi:g}"]
            row[f"coverage_{tag}"] = float(((part["cum_actual"] >= lo) & (part["cum_actual"] <= hi)).mean())
            row[f"relative_width_{tag}"] = float((hi - lo).mean() / part["cum_actual"].mean())
        for p in cfg.inventory.service_levels_compared:
            row[f"at_or_below_{p:g}"] = float((part["cum_actual"] <= part[f"bound_{p:g}"]).mean())
        rows.append(row)
    return pd.DataFrame(rows)
