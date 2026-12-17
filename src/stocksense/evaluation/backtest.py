"""Run a model through the backtest windows and score it.

- Window dates come only from stocksense.evaluation.folds.
- A fresh model is built and fit before every window, on panel rows dated
  <= that window's origin; predict gets only the known-in-advance columns of
  the window's days (no sales).
- Forecasts are clipped at 0 and set to 0 on closure days, for every model.
- Not-launched days are dropped before scoring; closure days are kept.
- Reporting windows (4-6) are refused unless the model is listed in
  evaluation.reporting_windows_open_for, or a verified frozen selection
  (see stocksense.evaluation.freeze) lists it with exactly these settings.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from stocksense.config import Config
from stocksense.evaluation.folds import ROLE_REPORTING, Window
from stocksense.evaluation.metrics import rmsse_scales, summarize
from stocksense.features.closures import is_closure
from stocksense.models.base import Forecaster, finalize, known_future


class ReportingWindowLocked(RuntimeError):
    """A model asked for a reporting window before it is allowed to see one."""


def _canonical(settings: dict[str, Any]) -> str:
    return json.dumps(settings, sort_keys=True, default=str)


def check_reporting_access(model: Forecaster | str, windows: list[Window], cfg: Config,
                           frozen: dict[str, Any] | None = None) -> None:
    name = model if isinstance(model, str) else model.name
    locked = [w.number for w in windows if w.role == ROLE_REPORTING]
    if not locked or name in cfg.evaluation.reporting_windows_open_for:
        return
    if frozen is not None and not isinstance(model, str):
        entry = frozen.get("models", {}).get(name)
        if entry is not None and _canonical(entry["settings"]) == _canonical(model.settings):
            return
        if entry is not None:
            raise ReportingWindowLocked(
                f"Model '{name}' has settings that differ from the frozen selection; reporting windows {locked} stay locked."
            )
    raise ReportingWindowLocked(
        f"Model '{name}' may not be scored on reporting windows {locked} until model selection is frozen "
        f"(evaluation.reporting_windows_open_for = {list(cfg.evaluation.reporting_windows_open_for)}; "
        f"frozen selection {'given' if frozen is not None else 'not given'})."
    )


@dataclass
class BacktestResult:
    scored: pd.DataFrame                       # one row per launched series-day per window
    timings: pd.DataFrame                      # window, fit_seconds, predict_seconds
    fit_logs: list[pd.DataFrame] = field(default_factory=list)  # per-window logs some models keep
    models: dict[int, Any] = field(default_factory=dict)        # fitted models, if kept


def run_one_window(model: Forecaster, panel: pd.DataFrame, cfg: Config, w: Window) -> tuple[pd.DataFrame, float, float]:
    """Fit on rows <= origin, predict the window. Returns finalized forecasts and run times."""
    H = cfg.forecast.horizon_days
    train = panel[panel["date"] <= w.origin]
    future = known_future(panel[(panel["date"] >= w.test_start) & (panel["date"] <= w.test_end)])
    t0 = time.perf_counter()
    model.fit(train)
    t1 = time.perf_counter()
    fc = model.predict(H, future)
    t2 = time.perf_counter()
    n_series = panel["series_id"].nunique()
    if len(fc) != n_series * H or fc["date"].min() != w.test_start or fc["date"].max() != w.test_end:
        raise ValueError(f"{model.name}: forecast for window {w.number} does not cover the window for every series")
    if fc.duplicated(["series_id", "date"]).any():
        raise ValueError(f"{model.name}: duplicate forecast rows in window {w.number}")
    return finalize(fc, cfg.closures.month_days), t1 - t0, t2 - t1


def score_rows(fc: pd.DataFrame, panel: pd.DataFrame, cfg: Config, w: Window, model_name: str) -> pd.DataFrame:
    ids = panel[["series_id", "store_id", "cat_id"]].drop_duplicates().astype(str)
    actual = panel.loc[
        (panel["date"] >= w.test_start) & (panel["date"] <= w.test_end),
        ["series_id", "date", "units_sold", "is_launched"],
    ].astype({"series_id": str})
    rows = fc.astype({"series_id": str}).merge(actual, on=["series_id", "date"], how="left", validate="one_to_one")
    rows = rows.merge(ids, on="series_id")
    rows = rows[rows["is_launched"]].rename(columns={"units_sold": "actual"})
    rows["window"] = w.number
    rows["role"] = w.role
    rows["horizon_day"] = (rows["date"] - w.origin).dt.days
    rows["bucket"] = [cfg.forecast.bucket_for(int(d)).name for d in rows["horizon_day"]]
    rows["is_closure"] = is_closure(rows["date"], cfg.closures.month_days)
    rows["model"] = model_name
    return rows.drop(columns="is_launched").reset_index(drop=True)


def run_backtest(
    factory: Callable[[], Forecaster],
    panel: pd.DataFrame,
    cfg: Config,
    windows: list[Window],
    frozen: dict[str, Any] | None = None,
    keep_windows: set[int] | None = None,
) -> BacktestResult:
    """Build, fit and score a fresh model for every window."""
    check_reporting_access(factory(), windows, cfg, frozen)
    parts, times, logs, kept = [], [], [], {}
    for w in windows:
        model = factory()
        fc, fit_s, pred_s = run_one_window(model, panel, cfg, w)
        parts.append(score_rows(fc, panel, cfg, w, model.name))
        times.append({"model": model.name, "window": w.number, "fit_seconds": fit_s, "predict_seconds": pred_s})
        log = getattr(model, "fit_log", None)
        if isinstance(log, pd.DataFrame) and len(log):
            logs.append(log.assign(window=w.number))
        if keep_windows is not None and w.number in keep_windows:
            kept[w.number] = model
    return BacktestResult(pd.concat(parts, ignore_index=True), pd.DataFrame(times), logs, kept)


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
