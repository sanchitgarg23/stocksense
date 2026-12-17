"""Build any model from the config plus its settings, the same way in training and comparison."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from stocksense.config import Config
from stocksense.models.base import Forecaster
from stocksense.models.baseline import SeasonalNaive, WeekdayMean
from stocksense.models.ensemble import EnsembleModel
from stocksense.models.sarimax import SarimaxModel, candidate_key
from stocksense.models.trees import RandomForestModel, XGBoostModel

Factory = Callable[[], Forecaster]


def sarimax_orders_from_keys(cfg: Config, keys: dict[str, str | None]) -> dict[str, Any]:
    by_key = {candidate_key(c): c for c in cfg.models.sarimax.candidates}
    unknown = {k for k in keys.values() if k is not None and k not in by_key}
    if unknown:
        raise ValueError(f"Frozen SARIMAX orders {sorted(unknown)} are not candidates in config.yaml")
    return {s: (by_key[k] if k is not None else None) for s, k in keys.items()}


def factory(name: str, cfg: Config, events: pd.DatetimeIndex, settings: dict[str, Any] | None = None) -> Factory:
    """A zero-argument builder of a fresh, unfitted model. Seeds come from project.seed."""
    seed = cfg.project.seed
    if name == "seasonal_naive":
        return lambda: SeasonalNaive.from_config(cfg)
    if name == "weekday_mean_4":
        return lambda: WeekdayMean.from_config(cfg)
    if settings is None:
        raise ValueError(f"Model '{name}' needs its settings")
    if name == "sarimax":
        orders = sarimax_orders_from_keys(cfg, settings["orders"])
        return lambda: SarimaxModel(cfg, orders, settings["train_days"], seed)
    if name == "random_forest":
        return lambda: RandomForestModel(cfg, settings, events, seed, cfg.models.random_forest.n_jobs)
    if name == "xgboost":
        return lambda: XGBoostModel(cfg, settings, events, seed, cfg.models.xgboost.n_jobs)
    if name == "ensemble":
        members = [factory(m, cfg, events, s) for m, s in settings["members"].items()]
        return lambda: EnsembleModel([f() for f in members], cfg.closures.month_days)
    raise ValueError(f"Unknown model '{name}'")
