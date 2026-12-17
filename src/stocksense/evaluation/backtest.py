"""Run a forecaster through the backtest windows and score it.

- Window dates come only from stocksense.evaluation.folds.
- The model receives history up to the window's origin only.
- Closure-day forecasts are forced to 0 for every model.
- Not-launched days are dropped before scoring; closure days are kept.
- Reporting windows are refused for models not listed in
  evaluation.reporting_windows_open_for (Phase 3 selection is not final).
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from stocksense.config import Config
from stocksense.evaluation.folds import ROLE_REPORTING, Window
from stocksense.evaluation.metrics import rmsse_scales, summarize
from stocksense.features.closures import is_closure, zero_on_closures


class Forecaster(Protocol):
    name: str

    def forecast(self, history: pd.DataFrame, origin: pd.Timestamp, horizon_days: int) -> pd.DataFrame: ...


class ReportingWindowLocked(RuntimeError):
    """A model asked for a reporting window before it is allowed to see one."""


def check_reporting_access(model_name: str, windows: list[Window], cfg: Config) -> None:
    locked = [w.number for w in windows if w.role == ROLE_REPORTING]
    if locked and model_name not in cfg.evaluation.reporting_windows_open_for:
        raise ReportingWindowLocked(
            f"Model '{model_name}' may not be scored on reporting windows {locked} until model selection "
            f"is final (evaluation.reporting_windows_open_for = {list(cfg.evaluation.reporting_windows_open_for)})."
        )


def run_backtest(model: Forecaster, panel: pd.DataFrame, cfg: Config, windows: list[Window]) -> pd.DataFrame:
    """Scored rows: one per launched series-day in each window."""
    check_reporting_access(model.name, windows, cfg)
    H = cfg.forecast.horizon_days
    md = cfg.closures.month_days
    ids = panel[["series_id", "store_id", "cat_id"]].drop_duplicates().astype(str)
    parts = []
    for w in windows:
        history = panel[panel["date"] <= w.origin]
        fc = model.forecast(history, w.origin, H)
        expected = len(ids) * H
        if len(fc) != expected or fc["date"].min() != w.test_start or fc["date"].max() != w.test_end:
            raise ValueError(f"{model.name}: forecast for window {w.number} does not cover the window for every series")
        fc = zero_on_closures(fc, md)
        actual = panel.loc[
            (panel["date"] >= w.test_start) & (panel["date"] <= w.test_end),
            ["series_id", "date", "units_sold", "is_launched"],
        ].astype({"series_id": str})
        rows = fc.merge(actual, on=["series_id", "date"], how="left", validate="one_to_one").merge(ids, on="series_id")
        rows = rows[rows["is_launched"]].rename(columns={"units_sold": "actual"})
        rows["window"] = w.number
        rows["role"] = w.role
        rows["horizon_day"] = (rows["date"] - w.origin).dt.days
        rows["bucket"] = [cfg.forecast.bucket_for(int(d)).name for d in rows["horizon_day"]]
        rows["is_closure"] = is_closure(rows["date"], md)
        rows["model"] = model.name
        parts.append(rows.drop(columns="is_launched"))
    return pd.concat(parts, ignore_index=True)


def window_scales(panel: pd.DataFrame, cfg: Config, windows: list[Window]) -> pd.DataFrame:
    return rmsse_scales(
        panel, {w.number: w.origin for w in windows}, cfg.metrics.rmsse_scale_lag_days, cfg.closures.month_days
    )


PERIODS: dict[str, tuple[int, ...]] = {
    "tuning (W1-3)": (1, 2, 3),
    "tuning excl. W1 (W2-3)": (2, 3),
    "reporting (W4-6)": (4, 5, 6),
}


def metric_tables(scored: pd.DataFrame, scales: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """By window, and per period: overall, by category, store and bucket."""
    thr = cfg.evaluation.bias_flag_threshold
    tables = {"by_window": summarize(scored, scales, ["window", "role"], thr)}
    present = set(scored["window"].unique())
    for period, wins in PERIODS.items():
        if not set(wins) <= present:
            continue
        sub = scored[scored["window"].isin(wins)]
        for by, key in (([], "overall"), (["cat_id"], "category"), (["store_id"], "store"), (["bucket"], "bucket")):
            t = summarize(sub, scales, by, thr)
            t.insert(0, "period", period)
            tables.setdefault(key, []).append(t)  # type: ignore[arg-type]
    for key in ("overall", "category", "store", "bucket"):
        if key in tables:
            tables[key] = pd.concat(tables[key], ignore_index=True)  # type: ignore[arg-type]
    return tables
