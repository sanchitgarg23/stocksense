"""Demand-shift warning: recent sales far from the series' earlier level.

At an origin, with observed sales (closure and pre-launch days missing):

    recent    = mean of the `recent_days` days up to the origin
    reference = mean of the `reference_days` days before those
    statistic = log((recent + c) / (reference + c)),   c = smoothing_units

The series is flagged when |statistic| exceeds a threshold fixed from the
windows 1-3 origins only: the (1 - target_fire_rate) quantile of |statistic|
over every series at those origins. The flag is a warning shown beside the
forecast; it never changes a forecast or an order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stocksense.config import Config
from stocksense.features.closures import observed_sales


def shift_stats(panel: pd.DataFrame, origins: dict[int, pd.Timestamp], cfg: Config) -> pd.DataFrame:
    sw = cfg.shift_warning
    df = panel[["series_id", "date"]].assign(y=observed_sales(panel, cfg.closures.month_days).to_numpy())
    df["series_id"] = df["series_id"].astype(str)
    rows = []
    for idx, origin in origins.items():
        r0 = origin - pd.Timedelta(days=sw.recent_days)
        b0 = r0 - pd.Timedelta(days=sw.reference_days)
        recent = df[(df["date"] > r0) & (df["date"] <= origin)].groupby("series_id")["y"].mean()
        ref = df[(df["date"] > b0) & (df["date"] <= r0)].groupby("series_id")["y"].mean()
        part = pd.DataFrame({"recent_mean": recent, "reference_mean": ref})
        part["log_ratio"] = np.log((part["recent_mean"] + sw.smoothing_units) / (part["reference_mean"] + sw.smoothing_units))
        rows.append(part.reset_index().rename(columns={"index": "series_id"}).assign(origin_index=idx, origin=origin))
    return pd.concat(rows, ignore_index=True)


def fit_threshold(stats: pd.DataFrame, target_fire_rate: float) -> float:
    v = stats["log_ratio"].abs().dropna().to_numpy()
    if not len(v):
        raise ValueError("No shift statistics to set the threshold from")
    return float(np.quantile(v, 1 - target_fire_rate))


def apply_flag(stats: pd.DataFrame, threshold: float) -> pd.DataFrame:
    return stats.assign(flagged=stats["log_ratio"].abs() > threshold)


def scaled_abs_errors(forecasts: pd.DataFrame, scales: pd.DataFrame, last_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per (model, series, origin): mean |actual - forecast| / scale over known days (up to last_date)."""
    f = forecasts[forecasts["actual"].notna()]
    if last_date is not None:
        f = f[f["date"] <= last_date]
    f = f.merge(scales[["series_id", "origin_index", "scale"]], on=["series_id", "origin_index"], how="left")
    f = f.assign(abs_scaled=(f["actual"] - f["forecast"]).abs() / f["scale"])
    return f.groupby(["model", "series_id", "origin_index"], as_index=False)["abs_scaled"].mean().rename(
        columns={"abs_scaled": "scaled_mae"})


def compare_flagged(flags: pd.DataFrame, errors: pd.DataFrame, n_resamples: int, confidence: float,
                    rng: np.random.Generator) -> dict[str, float]:
    """Flagged vs unflagged scaled MAE, with a bootstrap over series (pairs of one series move together)."""
    d = errors.merge(flags[["series_id", "origin_index", "flagged"]], on=["series_id", "origin_index"], how="inner")
    out: dict[str, float] = {
        "pairs": int(len(d)), "flagged": int(d["flagged"].sum()), "fire_rate": float(d["flagged"].mean()) if len(d) else float("nan"),
        "series_ever_flagged": int(d.loc[d["flagged"], "series_id"].nunique()),
        "mean_flagged": float(d.loc[d["flagged"], "scaled_mae"].mean()),
        "mean_unflagged": float(d.loc[~d["flagged"], "scaled_mae"].mean()),
        "median_flagged": float(d.loc[d["flagged"], "scaled_mae"].median()),
        "median_unflagged": float(d.loc[~d["flagged"], "scaled_mae"].median()),
    }
    out["ratio_of_means"] = out["mean_flagged"] / out["mean_unflagged"] if out["mean_unflagged"] > 0 else float("nan")
    # Per-series sums and counts; a resample of series sums them with multiplicities.
    agg = d.assign(f=d["flagged"].astype(int), fe=d["scaled_mae"] * d["flagged"], ue=d["scaled_mae"] * ~d["flagged"]) \
        .groupby("series_id").agg(nf=("f", "sum"), n=("f", "size"), sf=("fe", "sum"), su=("ue", "sum"))
    sums = agg[["nf", "n", "sf", "su"]].to_numpy(float)
    idx = rng.integers(0, len(sums), size=(n_resamples, len(sums)))
    tot = sums[idx].sum(axis=1)  # (n_resamples, 4)
    nf, n, sf, su = tot.T
    nu = n - nf
    ok = (nf > 0) & (nu > 0) & (su > 0)
    ratios = ((sf[ok] / nf[ok]) / (su[ok] / nu[ok])).tolist()
    a = (1 - confidence) / 2
    out["ratio_ci_low"], out["ratio_ci_high"] = (float(x) for x in np.quantile(ratios, [a, 1 - a])) if ratios else (float("nan"),) * 2
    out["resamples_used"] = len(ratios)
    return out
