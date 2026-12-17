"""Global tree models (Random Forest, XGBoost): one model per horizon bucket.

- Features are the Phase 2 per-bucket features, rebuilt inside the model from
  the data it is handed: training rows at fit(), training rows plus the
  known-future rows (sales missing) at predict().
- Training rows: dates <= origin with an observed target (launched, not a
  closure day).
- Scaling "series_mean": the target and every sales lag/rolling feature are
  divided by a per-series scale = mean observed sales over the last
  `series_scale_days` training days (from training data only). Predictions
  are multiplied back. "none" uses raw values.
- Categories: Random Forest gets integer codes learned from the training rows
  (unseen or missing = -1); XGBoost gets pandas categoricals with the training
  categories and uses native categorical splits. Missing numeric values are
  left as NaN: scikit-learn's forests and XGBoost both route them natively.
- XGBoost early stopping uses the last `early_stopping_days` of the training
  data, never the test window; the model is then refit on all training rows
  with the best number of rounds.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Bucket, Config
from stocksense.features.build import CATEGORICAL, bucket_table, feature_names, prepare
from stocksense.models.base import origin_of, with_unknown_sales

SCALED_PREFIXES = ("sales_lag_", "sales_roll_")


def series_scales(train: pd.DataFrame, cfg: Config) -> pd.Series:
    """Per-series scale from training data only: mean observed sales over the last N days.

    Falls back to the mean over all training days, then to 1.0, so it is never 0 or missing.
    """
    from stocksense.features.closures import observed_sales

    origin = origin_of(train)
    y = observed_sales(train, cfg.closures.month_days)
    df = pd.DataFrame({"series_id": train["series_id"].astype(str).to_numpy(), "date": train["date"].to_numpy(), "y": y.to_numpy()})
    recent = df[df["date"] > origin - pd.Timedelta(days=cfg.features.series_scale_days)].groupby("series_id")["y"].mean()
    overall = df.groupby("series_id")["y"].mean()
    scale = recent.reindex(overall.index).where(lambda s: s > 0, overall)
    return scale.where(scale > 0, 1.0).fillna(1.0)


def scaled_columns(columns: list[str]) -> list[str]:
    return [c for c in columns if c.startswith(SCALED_PREFIXES)]


def apply_scale(table: pd.DataFrame, columns: list[str], scales: pd.Series, inverse: bool = False) -> pd.DataFrame:
    """Divide (or, with inverse, multiply) the sales columns and target by each row's series scale."""
    out = table.copy()
    s = out["series_id"].astype(str).map(scales).to_numpy(dtype=float)
    for c in scaled_columns(columns) + [c for c in ("target",) if c in out.columns]:
        out[c] = out[c].to_numpy(dtype=float) * s if inverse else out[c].to_numpy(dtype=float) / s
    return out


class _TreeBase:
    name = "tree"

    def __init__(self, cfg: Config, params: dict[str, Any], event_dates: pd.DatetimeIndex, seed: int, n_jobs: int) -> None:
        self.cfg = cfg
        self.params = dict(params)
        self.events = event_dates
        self.seed = seed
        self.n_jobs = n_jobs
        self.fit_log = pd.DataFrame()
        self.estimators: dict[str, Any] = {}
        self.last_inputs: dict[str, tuple[pd.DataFrame, pd.DataFrame, np.ndarray]] = {}

    @property
    def settings(self) -> dict[str, Any]:
        return dict(self.params)

    # --- features -------------------------------------------------------------
    def _table(self, base: pd.DataFrame, b: Bucket) -> tuple[pd.DataFrame, list[str]]:
        names = feature_names(b, self.cfg)
        t = bucket_table(base, b, self.cfg)
        if self.params["scaling"] == "series_mean":
            t = apply_scale(t, names, self._scales)
        return t, names

    def _scale_for(self, rows: pd.DataFrame) -> np.ndarray:
        if self.params["scaling"] != "series_mean":
            return np.ones(len(rows))
        return rows["series_id"].astype(str).map(self._scales).to_numpy(dtype=float)

    def _encode_fit(self, X: pd.DataFrame) -> None:
        self._categories = {c: sorted(X[c].dropna().astype(str).unique()) for c in CATEGORICAL if c in X.columns}

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    # --- interface --------------------------------------------------------------
    def fit(self, train: pd.DataFrame) -> "_TreeBase":
        self._train = train
        self._origin = origin_of(train)
        self._scales = series_scales(train, self.cfg)
        base = prepare(train, self.cfg, self.events)
        log = []
        for b in self.cfg.forecast.buckets:
            t, names = self._table(base, b)
            rows = t[t["target"].notna()]
            if b is self.cfg.forecast.buckets[0]:
                self._encode_fit(rows[names])
            X, y = self._encode(rows[names]), rows["target"].to_numpy(dtype=float)
            t0 = time.perf_counter()
            info = self._fit_bucket(b, X, y, rows["date"])
            log.append({"bucket": b.name, "train_rows": len(rows), "fit_seconds": time.perf_counter() - t0, **info})
        self.fit_log = pd.DataFrame(log)
        return self

    def predict(self, horizon: int, future: pd.DataFrame) -> pd.DataFrame:
        base = prepare(with_unknown_sales(self._train, future), self.cfg, self.events)
        parts = []
        for b in self.cfg.forecast.buckets:
            if b.first_day > horizon:
                continue
            t, names = self._table(base, b)
            first = self._origin + pd.Timedelta(days=b.first_day)
            last = self._origin + pd.Timedelta(days=min(b.last_day, horizon))
            rows = t[(t["date"] >= first) & (t["date"] <= last)]
            X = self._encode(rows[names])
            scale = self._scale_for(rows)
            pred = self.estimators[b.name].predict(X) * scale
            self.last_inputs[b.name] = (rows[["series_id", "date"]].reset_index(drop=True), X.reset_index(drop=True), scale)
            parts.append(pd.DataFrame({"series_id": rows["series_id"].astype(str).to_numpy(), "date": rows["date"].to_numpy(), "forecast": pred}))
        return pd.concat(parts, ignore_index=True)

    def _fit_bucket(self, b: Bucket, X: pd.DataFrame, y: np.ndarray, dates: pd.Series) -> dict[str, Any]:
        raise NotImplementedError

    def predict_encoded(self, bucket: str, X: pd.DataFrame, scale: np.ndarray) -> np.ndarray:
        return self.estimators[bucket].predict(X) * scale


class RandomForestModel(_TreeBase):
    name = "random_forest"

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c, cats in self._categories.items():
            out[c] = pd.Categorical(out[c].astype(object).where(out[c].notna(), None), categories=cats).codes.astype("int32")
        return out.astype("float32")

    def _fit_bucket(self, b: Bucket, X: pd.DataFrame, y: np.ndarray, dates: pd.Series) -> dict[str, Any]:
        from sklearn.ensemble import RandomForestRegressor

        p = self.params
        est = RandomForestRegressor(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], max_samples=p["max_samples"], bootstrap=True,
            random_state=self.seed, n_jobs=self.n_jobs,
        )
        est.fit(X, y)
        # Multi-threaded forest prediction sums tree outputs in thread-completion order, so the
        # last bits vary run to run. Predicting on one thread keeps forecasts exactly reproducible.
        est.set_params(n_jobs=1)
        self.estimators[b.name] = est
        return {}


class XGBoostModel(_TreeBase):
    name = "xgboost"

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c, cats in self._categories.items():
            out[c] = pd.Categorical(out[c].astype(object).where(out[c].notna(), None), categories=cats)
        num = [c for c in out.columns if c not in self._categories]
        out[num] = out[num].astype("float32")
        return out

    def _estimator(self, n_rounds: int, early_stopping: int | None) -> Any:
        from xgboost import XGBRegressor

        p = self.params
        xg = self.cfg.models.xgboost
        kw: dict[str, Any] = dict(
            n_estimators=n_rounds, max_depth=p["max_depth"], learning_rate=p["learning_rate"],
            min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
            objective=p["objective"], tree_method="hist", enable_categorical=True, random_state=self.seed,
            n_jobs=self.n_jobs, early_stopping_rounds=early_stopping,
        )
        if p["objective"] == "reg:tweedie":
            kw["tweedie_variance_power"] = xg.tweedie_variance_power
        return XGBRegressor(**kw)

    def _fit_bucket(self, b: Bucket, X: pd.DataFrame, y: np.ndarray, dates: pd.Series) -> dict[str, Any]:
        xg = self.cfg.models.xgboost
        cutoff = self._origin - pd.Timedelta(days=xg.early_stopping_days)
        stop = (dates > cutoff).to_numpy()  # last N days of the training data; never the test window
        es = self._estimator(self.params["max_rounds"], xg.early_stopping_rounds)
        es.fit(X[~stop], y[~stop], eval_set=[(X[stop], y[stop])], verbose=False)
        best = int(es.best_iteration) + 1
        final = self._estimator(best, None)
        final.fit(X, y, verbose=False)
        self.estimators[b.name] = final
        return {"best_rounds": best, "early_stopping_rows": int(stop.sum())}
