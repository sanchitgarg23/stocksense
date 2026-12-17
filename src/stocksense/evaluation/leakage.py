"""Perturbation tests for leakage.

Replace every launched sale after a window's origin with random values. If
features or forecasts for that window change, they read the future.

- Features: for each bucket, compare the bucket's feature columns on the
  window's test rows (origin + first_day .. origin + last_day) and on all
  training rows (dates <= origin), plus the training target.
- Forecasts: give the model the *full* perturbed panel (not a truncated one)
  so the test checks the model itself, not the backtest's truncation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config
from stocksense.evaluation.folds import Window
from stocksense.features.build import ExtraFeatures, build_all, feature_names


def perturb_sales_after(panel: pd.DataFrame, origin: pd.Timestamp, seed: int) -> pd.DataFrame:
    out = panel.copy()
    mask = (out["date"] > origin) & out["is_launched"]
    rng = np.random.default_rng(seed)
    out.loc[mask, "units_sold"] = rng.integers(0, 10_000, size=int(mask.sum())).astype(float)
    return out


def _differs(a: pd.Series, b: pd.Series) -> bool:
    a = a.astype(object) if isinstance(a.dtype, pd.CategoricalDtype) else a
    b = b.astype(object) if isinstance(b.dtype, pd.CategoricalDtype) else b
    a_na, b_na = a.isna().to_numpy(), b.isna().to_numpy()
    if (a_na != b_na).any():
        return True
    keep = ~a_na
    av, bv = a.to_numpy()[keep], b.to_numpy()[keep]
    if av.dtype.kind in "fc" or bv.dtype.kind in "fc":
        return not np.allclose(av.astype(float), bv.astype(float), rtol=0, atol=0)
    return bool((av != bv).any())


def feature_leakage_check(
    panel: pd.DataFrame,
    cfg: Config,
    event_dates: pd.DatetimeIndex,
    windows: list[Window],
    seed: int,
    extra: ExtraFeatures | None = None,
) -> list[dict[str, Any]]:
    """One result per (window, bucket): rows compared and the columns that changed."""
    before = build_all(panel, cfg, event_dates, extra)
    results = []
    for w in windows:
        after = build_all(perturb_sales_after(panel, w.origin, seed + w.number), cfg, event_dates, extra)
        for b in cfg.forecast.buckets:
            a, z = before[b.name], after[b.name]
            cols = feature_names(b, cfg) + [c for c in a.columns if c.startswith("LEAKY_")]
            train = (a["date"] <= w.origin).to_numpy()
            test = (
                (a["date"] >= w.origin + pd.Timedelta(days=b.first_day))
                & (a["date"] <= w.origin + pd.Timedelta(days=b.last_day))
            ).to_numpy()
            rows = train | test
            changed = [c for c in cols if _differs(a.loc[rows, c], z.loc[rows, c])]
            if _differs(a.loc[train, "target"], z.loc[train, "target"]):
                changed.append("target (training rows)")
            results.append(
                {
                    "window": w.number,
                    "bucket": b.name,
                    "test_rows": int(test.sum()),
                    "train_rows": int(train.sum()),
                    "columns_checked": len(cols) + 1,
                    "changed": changed,
                }
            )
    return results


def forecast_leakage_check(model: Any, panel: pd.DataFrame, cfg: Config, windows: list[Window], seed: int) -> list[dict[str, Any]]:
    """One result per window: did any forecast change when the future was perturbed?"""
    H = cfg.forecast.horizon_days
    results = []
    for w in windows:
        a = model.forecast(panel, w.origin, H).sort_values(["series_id", "date"]).reset_index(drop=True)
        z = model.forecast(perturb_sales_after(panel, w.origin, seed + w.number), w.origin, H)
        z = z.sort_values(["series_id", "date"]).reset_index(drop=True)
        n_changed = int((~np.isclose(a["forecast"].to_numpy(), z["forecast"].to_numpy(), rtol=0, atol=0)).sum())
        results.append({"window": w.number, "forecasts": len(a), "changed": n_changed})
    return results
