"""Weekly rolling 28-day forecasts with the frozen Phase 3 settings (Phase 4).

Origins: every `rolling.step_days` inside each backtest window, starting at
the window's origin, so 4 per window: origins 1-12 lie in windows 1-3 and
13-24 in windows 4-6. A fresh model is fitted at every origin on panel rows
dated <= the origin, exactly as in the backtest (`run_one_window`); predict
gets only the known-in-advance columns of the next 28 days. Forecasts whose
28 days run past the last sales date use calendar and price rows built by
`stocksense.data.future` (no sales).

Every model is built from its frozen Phase 3 settings. Origins in windows
4-6 run only after the Phase 4 rules are frozen and tagged
(`stocksense.inventory.freeze`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config
from stocksense.evaluation.backtest import run_one_window
from stocksense.evaluation.folds import ROLE_REPORTING, Window
from stocksense.evaluation.leakage import forecast_leakage_check
from stocksense.models.ensemble import combine
from stocksense.models.registry import factory
from stocksense.seed import set_global_seed

BASE_MODELS = ("seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost")
ALL_MODELS = BASE_MODELS + ("ensemble",)


class ReportingOriginsLocked(RuntimeError):
    """Origins in windows 4-6 were requested before the Phase 4 rules were frozen."""


@dataclass(frozen=True)
class Origin:
    index: int            # 1-based, oldest first
    origin: pd.Timestamp  # last day of training data
    window: int           # backtest window the origin lies in
    role: str             # tuning | reporting

    def as_window(self, horizon: int) -> Window:
        start = self.origin + pd.Timedelta(days=1)
        return Window(self.index, self.role, self.origin, start, start + pd.Timedelta(days=horizon - 1))


def rolling_origins(cfg: Config, windows: list[Window]) -> list[Origin]:
    step, days = cfg.rolling.step_days, cfg.backtest.window_days
    if days % step:
        raise ValueError(f"backtest.window_days ({days}) must be a multiple of rolling.step_days ({step})")
    out: list[Origin] = []
    for w in windows:
        for k in range(days // step):
            out.append(Origin(len(out) + 1, w.origin + pd.Timedelta(days=k * step), w.number, w.role))
    return out


def _attach(fc: pd.DataFrame, panel: pd.DataFrame, cfg: Config, o: Origin, model: str) -> pd.DataFrame:
    ids = panel[["series_id", "store_id", "cat_id"]].drop_duplicates().astype(str)
    actual = panel.loc[(panel["date"] > o.origin), ["series_id", "date", "units_sold", "is_launched"]].astype({"series_id": str})
    out = fc.astype({"series_id": str}).merge(actual, on=["series_id", "date"], how="left").merge(ids, on="series_id")
    out = out.rename(columns={"units_sold": "actual"})
    out["actual"] = out["actual"].where(out["is_launched"].fillna(False).astype(bool))
    out["horizon_day"] = (out["date"] - o.origin).dt.days
    out["bucket"] = [cfg.forecast.bucket_for(int(h)).name for h in out["horizon_day"]]
    return out.drop(columns="is_launched").assign(model=model, origin_index=o.index, origin=o.origin, window=o.window, role=o.role)


def run_origins(
    cfg: Config,
    panel: pd.DataFrame,
    frozen: dict[str, Any],
    events: pd.DatetimeIndex,
    origins: list[Origin],
    rules_verified: bool,
    on_origin_done: Any = None,
) -> dict[str, pd.DataFrame]:
    """Fit every frozen model at every origin; the ensemble is the mean of its members.

    `panel` must already extend 28 days past the last origin (see
    stocksense.data.future.extend_panel); `actual` is missing where no sale
    is known. Returns forecasts, timings and the SARIMAX fit log.
    """
    if any(o.role == ROLE_REPORTING for o in origins) and not rules_verified:
        raise ReportingOriginsLocked("Origins in windows 4-6 run only after the Phase 4 rules are frozen and tagged.")
    H = cfg.forecast.horizon_days
    members = list(frozen["models"]["ensemble"]["settings"]["members"])
    builders = {m: factory(m, cfg, events, frozen["models"][m]["settings"]) for m in BASE_MODELS}
    parts, times, logs = [], [], []
    for o in origins:
        by_model: dict[str, pd.DataFrame] = {}
        for m in BASE_MODELS:
            set_global_seed(cfg.project.seed)
            model = builders[m]()
            fc, fit_s, pred_s = run_one_window(model, panel, cfg, o.as_window(H))
            by_model[m] = fc
            times.append({"model": m, "origin_index": o.index, "fit_seconds": fit_s, "predict_seconds": pred_s})
            log = getattr(model, "fit_log", None) if m == "sarimax" else None
            if isinstance(log, pd.DataFrame) and len(log):
                logs.append(log.assign(origin_index=o.index))
        by_model["ensemble"] = combine([by_model[m][["series_id", "date", "forecast"]] for m in members])
        parts += [_attach(fc, panel, cfg, o, m) for m, fc in by_model.items()]
        if on_origin_done is not None:
            on_origin_done(o, times[-len(BASE_MODELS):])
    t = pd.DataFrame(times)
    if len(t):
        ens = t[t["model"].isin(members)].groupby("origin_index")[["fit_seconds", "predict_seconds"]].sum().reset_index()
        t = pd.concat([t, ens.assign(model="ensemble")], ignore_index=True)
    return {
        "forecasts": pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(),
        "timings": t,
        "sarimax_log": pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(),
    }


def time_one_origin(cfg: Config, panel: pd.DataFrame, frozen: dict[str, Any], events: pd.DatetimeIndex,
                    origin: Origin) -> tuple[dict[str, pd.DataFrame], float]:
    """Run the first origin (its forecasts are kept) and return its wall time in seconds."""
    t0 = time.perf_counter()
    res = run_origins(cfg, panel, frozen, events, [origin], rules_verified=False)
    return res, time.perf_counter() - t0


def estimate_seconds(seconds_per_origin: float, n_origins: int, n_leakage_origins: int) -> float:
    """Every origin once, plus two runs (original and perturbed) per leakage-check origin."""
    return seconds_per_origin * (n_origins + 2 * n_leakage_origins)


def leakage_checks(cfg: Config, panel: pd.DataFrame, frozen: dict[str, Any], events: pd.DatetimeIndex,
                   origins: list[Origin], rules_verified: bool) -> pd.DataFrame:
    """Future-sales perturbation check for every model at the given origins.

    Base models go through `forecast_leakage_check` (the builder receives the
    perturbed panel). The ensemble is checked on the mean of its members'
    original and perturbed forecasts, which is how its forecasts are made.
    """
    if any(o.role == ROLE_REPORTING for o in origins) and not rules_verified:
        raise ReportingOriginsLocked("Origins in windows 4-6 run only after the Phase 4 rules are frozen and tagged.")
    H = cfg.forecast.horizon_days
    members = list(frozen["models"]["ensemble"]["settings"]["members"])
    rows = []
    for o in origins:
        kept: dict[str, dict[str, Any]] = {}
        for m in BASE_MODELS:
            set_global_seed(cfg.project.seed)
            settings = frozen["models"][m]["settings"]
            res = forecast_leakage_check(lambda p, m=m, s=settings: factory(m, cfg, events, s), panel, cfg,
                                         [o.as_window(H)], cfg.project.seed, return_forecasts=True)[0]
            kept[m] = res
            rows.append({"model": m, "origin_index": o.index, "origin": o.origin, "forecasts": res["forecasts"], "changed": res["changed"]})
        a = combine([kept[m]["original"][["series_id", "date", "forecast"]] for m in members]).sort_values(["series_id", "date"])
        z = combine([kept[m]["perturbed"][["series_id", "date", "forecast"]] for m in members]).sort_values(["series_id", "date"])
        changed = int((a["forecast"].to_numpy() != z["forecast"].to_numpy()).sum())
        rows.append({"model": "ensemble", "origin_index": o.index, "origin": o.origin, "forecasts": len(a), "changed": changed})
    return pd.DataFrame(rows)


def reproduces_phase3(forecasts: pd.DataFrame, phase3: pd.DataFrame, origins: list[Origin], cfg: Config) -> pd.DataFrame:
    """At origins that are window origins, compare with the Phase 3 forecasts of the same window."""
    rows = []
    starts = {o.index: o for o in origins if (o.index - 1) % (cfg.backtest.window_days // cfg.rolling.step_days) == 0}
    for idx, o in starts.items():
        for m in sorted(forecasts["model"].unique()):
            a = forecasts[(forecasts["origin_index"] == idx) & (forecasts["model"] == m)]
            b = phase3[(phase3["window"] == o.window) & (phase3["model"] == m)]
            j = a[["series_id", "date", "forecast"]].merge(b[["series_id", "date", "forecast"]], on=["series_id", "date"],
                                                         suffixes=("", "_phase3"))
            rows.append({"origin_index": idx, "window": o.window, "model": m, "rows": len(j), "phase3_rows": len(b),
                         "max_abs_diff": float(np.abs(j["forecast"] - j["forecast_phase3"]).max()) if len(j) else float("nan")})
    return pd.DataFrame(rows)
