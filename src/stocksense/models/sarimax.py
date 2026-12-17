"""SARIMAX, one model per series, with weekly seasonality and regressors.

- The order of each series is chosen by AIC among the configured candidates,
  fitted only on data up to the window-1 origin (`select_orders`). It is then
  kept, and the parameters are refit before every window.
- Regressors: is_event, snap and log(price / trailing mean price). Values for
  forecast days come from the known-future frame (assumed known in advance).
  A regressor that is constant in a series' training sample is dropped for it.
- Closure days are missing in the target (the Kalman filter skips them).
  Training starts at the series' launch, or `train_days` before the origin.
- A series falls back to the configured baseline if its fit raises, does not
  converge, or its forecast is not finite or exceeds implausible_ratio x its
  training maximum. Every fallback is logged with its reason.
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from stocksense.config import Config, SarimaxCandidate, SarimaxConfig
from stocksense.features.closures import observed_sales
from stocksense.models.base import horizon_dates, origin_of, with_unknown_sales
from stocksense.models.baseline import SeasonalNaive, WeekdayMean


def candidate_key(c: SarimaxCandidate) -> str:
    return f"{tuple(c.order)}x{tuple(c.seasonal_order)}"


def _design(panel: pd.DataFrame, exog: tuple[str, ...], price_trailing_days: int, closures: tuple[str, ...]) -> pd.DataFrame:
    """Per-row target and regressors, sorted by series and date."""
    df = panel.sort_values(["series_id", "date"]).reset_index(drop=True)
    out = pd.DataFrame({"series_id": df["series_id"].astype(str), "date": df["date"], "is_launched": df["is_launched"].astype(bool)})
    out["y"] = observed_sales(df, closures).to_numpy()
    out["is_event"] = df["is_event"].astype(float).to_numpy()
    out["snap"] = df["snap"].astype(float).to_numpy()
    price = df["sell_price"].astype(float)
    trailing = price.groupby(df["series_id"]).transform(lambda s: s.shift(1).rolling(price_trailing_days, min_periods=1).mean())
    out["log_price_ratio"] = np.log(price / trailing).fillna(0.0).to_numpy()
    return out[["series_id", "date", "is_launched", "y", *exog]]


def _series_sample(d: pd.DataFrame, origin: pd.Timestamp, train_days: int | None) -> pd.DataFrame:
    s = d[(d["date"] <= origin) & d["is_launched"]]
    if train_days is not None:
        s = s[s["date"] > origin - pd.Timedelta(days=train_days)]
    return s


def _fit_one(endog: np.ndarray, exog: np.ndarray | None, cand: SarimaxCandidate, sx: SarimaxConfig) -> dict[str, Any]:
    """Fit one SARIMAX. Never raises: failures are returned with a reason."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    t0 = time.perf_counter()
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mod = SARIMAX(
                endog, exog=exog, order=cand.order, seasonal_order=cand.seasonal_order, trend=sx.trend,
                enforce_stationarity=sx.enforce_stationarity, enforce_invertibility=sx.enforce_invertibility,
            )
            res = mod.fit(disp=False, maxiter=sx.maxiter)
            converged = bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True
            ok = converged and np.all(np.isfinite(res.params)) and np.isfinite(res.aic)
            reason = None if ok else ("did not converge" if not converged else "non-finite parameters or AIC")
            return {"ok": ok, "params": np.asarray(res.params), "aic": float(res.aic), "reason": reason,
                    "seconds": time.perf_counter() - t0}
        except Exception as exc:  # noqa: BLE001 - every failure must fall back, with its reason logged
            return {"ok": False, "params": None, "aic": np.nan, "reason": f"{type(exc).__name__}: {exc}"[:200],
                    "seconds": time.perf_counter() - t0}


def _usable_exog(sample: pd.DataFrame, exog: tuple[str, ...]) -> list[str]:
    return [c for c in exog if sample[c].nunique() > 1]


def _select_series(sid: str, sample: pd.DataFrame, sx: SarimaxConfig) -> list[dict[str, Any]]:
    cols = _usable_exog(sample, sx.exog)
    endog = sample["y"].to_numpy(dtype=float)
    ex = sample[cols].to_numpy(dtype=float) if cols else None
    rows = []
    for cand in sx.candidates:
        r = _fit_one(endog, ex, cand, sx)
        rows.append({"series_id": sid, "candidate": candidate_key(cand), "ok": r["ok"], "aic": r["aic"],
                     "reason": r["reason"], "fit_seconds": r["seconds"], "n_obs": len(endog), "exog": ",".join(cols)})
    return rows


def select_orders(train: pd.DataFrame, cfg: Config, train_days: int | None, n_jobs: int | None = None,
                  series: list[str] | None = None) -> tuple[dict[str, SarimaxCandidate | None], pd.DataFrame]:
    """Lowest-AIC candidate per series, using only `train` (data up to the window-1 origin)."""
    sx = cfg.models.sarimax
    origin = origin_of(train)
    d = _design(train, sx.exog, cfg.features.price_trailing_days, cfg.closures.month_days)
    sids = series if series is not None else sorted(d["series_id"].unique())
    groups = {sid: _series_sample(g, origin, train_days) for sid, g in d.groupby("series_id") if sid in set(sids)}
    out = Parallel(n_jobs=n_jobs if n_jobs is not None else sx.n_jobs)(
        delayed(_select_series)(sid, groups[sid], sx) for sid in sids
    )
    log = pd.DataFrame([r for rows in out for r in rows])
    by_key = {candidate_key(c): c for c in sx.candidates}
    orders: dict[str, SarimaxCandidate | None] = {}
    for sid in sids:
        ok = log[(log["series_id"] == sid) & log["ok"]]
        orders[sid] = by_key[ok.sort_values(["aic", "candidate"]).iloc[0]["candidate"]] if len(ok) else None
    log["chosen"] = [orders[s] is not None and candidate_key(orders[s]) == c for s, c in zip(log["series_id"], log["candidate"])]
    return orders, log


def estimate_full_run(train: pd.DataFrame, cfg: Config, n_windows: int) -> dict[str, Any]:
    """Time order selection plus one refit, sequentially, on the first n series; extrapolate to all series."""
    sx = cfg.models.sarimax
    sids = sorted(train["series_id"].astype(str).unique())
    sample = sids[: sx.time_check_series]
    t0 = time.perf_counter()
    orders, log = select_orders(train, cfg, sx.train_days, n_jobs=1, series=sample)
    select_s = time.perf_counter() - t0
    refit_s = float(log[log["chosen"]]["fit_seconds"].sum())  # a refit costs about one fit of the chosen order
    per_series = (select_s + n_windows * refit_s) / len(sample)
    workers = (os.cpu_count() or 1) if sx.n_jobs == -1 else sx.n_jobs
    estimate = per_series * len(sids) / workers
    return {"series_timed": sample, "select_seconds": select_s, "refit_seconds": refit_s,
            "per_series_seconds": per_series, "workers": workers, "estimated_full_run_seconds": estimate,
            "budget_seconds": sx.time_budget_seconds, "over_budget": estimate > sx.time_budget_seconds}


def _fit_series(sid: str, sample: pd.DataFrame, cand: SarimaxCandidate | None, sx: SarimaxConfig) -> dict[str, Any]:
    if cand is None:
        return {"series_id": sid, "ok": False, "reason": "no usable order from order selection", "params": None,
                "exog": [], "seconds": 0.0}
    cols = _usable_exog(sample, sx.exog)
    ex = sample[cols].to_numpy(dtype=float) if cols else None
    r = _fit_one(sample["y"].to_numpy(dtype=float), ex, cand, sx)
    return {"series_id": sid, "ok": r["ok"], "reason": r["reason"], "params": r["params"], "exog": cols, "seconds": r["seconds"]}


def _forecast_series(sample: pd.DataFrame, future: pd.DataFrame, cand: SarimaxCandidate, fit: dict[str, Any],
                     sx: SarimaxConfig, horizon: int) -> tuple[np.ndarray | None, str | None]:
    """Filter the fitted parameters through the training sample and forecast. Returns (forecast, failure reason)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    cols = fit["exog"]
    endog = sample["y"].to_numpy(dtype=float)
    ex = sample[cols].to_numpy(dtype=float) if cols else None
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mod = SARIMAX(endog, exog=ex, order=cand.order, seasonal_order=cand.seasonal_order, trend=sx.trend,
                          enforce_stationarity=sx.enforce_stationarity, enforce_invertibility=sx.enforce_invertibility)
            res = mod.filter(fit["params"])
            fex = future[cols].to_numpy(dtype=float) if cols else None
            fc = np.asarray(res.forecast(steps=horizon, exog=fex), dtype=float)
        except Exception as exc:  # noqa: BLE001
            return None, f"forecast failed: {type(exc).__name__}: {exc}"[:200]
    if not np.all(np.isfinite(fc)):
        return None, "non-finite forecast"
    cap = sx.implausible_ratio * max(float(np.nanmax(endog)) if np.isfinite(endog).any() else 0.0, 1.0)
    if fc.max() > cap:
        return None, f"implausible: max forecast {fc.max():.1f} > {cap:.1f}"
    return fc, None


class SarimaxModel:
    """Per-series SARIMAX with frozen orders; parameters refit at every fit()."""

    name = "sarimax"

    def __init__(self, cfg: Config, orders: dict[str, SarimaxCandidate | None], train_days: int | None, seed: int,
                 n_jobs: int | None = None) -> None:
        self.cfg = cfg
        self.sx = cfg.models.sarimax
        self.orders = orders
        self.train_days = train_days
        self.seed = seed  # SARIMAX fitting is deterministic; kept for the shared interface
        self.n_jobs = n_jobs if n_jobs is not None else self.sx.n_jobs
        self.fit_log = pd.DataFrame()

    @property
    def settings(self) -> dict[str, Any]:
        return {
            "candidates": [candidate_key(c) for c in self.sx.candidates], "trend": self.sx.trend, "exog": list(self.sx.exog),
            "maxiter": self.sx.maxiter, "train_days": self.train_days, "implausible_ratio": self.sx.implausible_ratio,
            "fallback": self.sx.fallback,
            "orders": {s: (candidate_key(c) if c is not None else None) for s, c in sorted(self.orders.items())},
        }

    def _fallback_model(self) -> SeasonalNaive | WeekdayMean:
        return WeekdayMean.from_config(self.cfg) if self.sx.fallback == "weekday_mean_4" else SeasonalNaive.from_config(self.cfg)

    def _samples(self, design: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {sid: _series_sample(g, self._origin, self.train_days) for sid, g in design.groupby("series_id")}

    def fit(self, train: pd.DataFrame) -> "SarimaxModel":
        self._train = train
        self._origin = origin_of(train)
        self._fallback = self._fallback_model().fit(train)
        design = _design(train, self.sx.exog, self.cfg.features.price_trailing_days, self.cfg.closures.month_days)
        samples = self._samples(design)
        fits = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_series)(sid, samples[sid], self.orders.get(sid), self.sx) for sid in sorted(samples)
        )
        self._fits = {f["series_id"]: f for f in fits}
        return self

    def predict(self, horizon: int, future: pd.DataFrame) -> pd.DataFrame:
        # Regressors for the training rows are backward-looking, so they match what fit() used.
        full = _design(with_unknown_sales(self._train, future), self.sx.exog, self.cfg.features.price_trailing_days,
                       self.cfg.closures.month_days)
        dates = horizon_dates(self._origin, horizon)
        samples = self._samples(full)
        fb = self._fallback.predict(horizon, future).set_index(["series_id", "date"])["forecast"]
        frames, log = [], []
        for sid in sorted(samples):
            fit, cand = self._fits.get(sid), self.orders.get(sid)
            fc, reason = (None, fit["reason"]) if fit is None or not fit["ok"] else (None, None)
            if fit is not None and fit["ok"] and cand is not None:
                fut = full[(full["series_id"] == sid) & full["date"].isin(dates)].sort_values("date")
                fc, reason = _forecast_series(samples[sid], fut, cand, fit, self.sx, horizon)
            if fc is None:
                fc = fb.loc[sid].reindex(dates).to_numpy()
            frames.append(pd.DataFrame({"series_id": sid, "date": dates, "forecast": fc}))
            log.append({"series_id": sid, "order": candidate_key(cand) if cand is not None else None,
                        "fallback": reason is not None, "reason": reason,
                        "fit_seconds": fit["seconds"] if fit is not None else 0.0})
        self.fit_log = pd.DataFrame(log)
        return pd.concat(frames, ignore_index=True)
