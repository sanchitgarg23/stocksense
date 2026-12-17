"""Baselines: seasonal naive and weekday-mean-4.

Both read only the training data (dates <= origin). "Known" means launched
and not a closure day.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config
from stocksense.features.closures import observed_sales
from stocksense.models.base import horizon_dates, origin_of


def _weekly_grid(train: pd.DataFrame, season: int, weeks: int, closures: tuple[str, ...]) -> tuple[pd.Index, np.ndarray, pd.Timestamp]:
    """Observed sales for the last `weeks` seasons, shaped (series, weeks, season), oldest week first.

    Slot k of a week is the weekday of origin - (season - 1) + k.
    """
    origin = origin_of(train)
    start = origin - pd.Timedelta(days=season * weeks - 1)
    h = train[train["date"] >= start]
    y = observed_sales(h, closures)
    wide = (
        pd.DataFrame({"series_id": h["series_id"].astype(str).to_numpy(), "date": h["date"].to_numpy(), "y": y.to_numpy()})
        .pivot(index="series_id", columns="date", values="y")
        .reindex(columns=pd.date_range(start, origin, freq="D"))
    )
    return wide.index, wide.to_numpy(dtype=float).reshape(len(wide), weeks, season), origin


def _to_frame(series: pd.Index, slots: np.ndarray, origin: pd.Timestamp, horizon: int, season: int) -> pd.DataFrame:
    days = np.arange(1, horizon + 1)
    values = slots[:, (days - 1) % season]
    dates = horizon_dates(origin, horizon)
    return pd.DataFrame(
        {
            "series_id": np.repeat(series.to_numpy(), horizon),
            "date": np.tile(dates.to_numpy(), len(series)),
            "forecast": values.reshape(-1),
        }
    )


class SeasonalNaive:
    """Forecast for origin + h = the latest known value on the same weekday.

    If the last week's day is missing, the same weekday one season earlier is
    tried, up to `max_lookback_weeks` back; if none is known, the forecast is 0.
    """

    name = "seasonal_naive"

    def __init__(self, season_length_days: int, max_lookback_weeks: int, closure_month_days: tuple[str, ...], seed: int = 0) -> None:
        self.season = season_length_days
        self.lookback = max_lookback_weeks
        self.closures = closure_month_days
        self.seed = seed  # unused: the model is deterministic
        self._slots: np.ndarray | None = None

    @classmethod
    def from_config(cls, cfg: Config) -> "SeasonalNaive":
        m = cfg.models.seasonal_naive
        return cls(m.season_length_days, m.max_lookback_weeks, cfg.closures.month_days, cfg.project.seed)

    @property
    def settings(self) -> dict[str, Any]:
        return {"season_length_days": self.season, "max_lookback_weeks": self.lookback}

    def fit(self, train: pd.DataFrame) -> "SeasonalNaive":
        self._series, arr, self._origin = _weekly_grid(train, self.season, self.lookback, self.closures)
        known = np.isfinite(arr)
        last_known = self.lookback - 1 - np.argmax(known[:, ::-1, :], axis=1)  # most recent known week per slot
        slots = np.take_along_axis(arr, last_known[:, None, :], axis=1)[:, 0, :]
        self._slots = np.where(known.any(axis=1), slots, 0.0)
        return self

    def predict(self, horizon: int, future: pd.DataFrame | None = None) -> pd.DataFrame:
        if self._slots is None:
            raise RuntimeError("fit() first")
        return _to_frame(self._series, self._slots, self._origin, horizon, self.season)


class WeekdayMean:
    """Forecast for origin + h = mean of the last `weeks` known values on the same weekday.

    Closure and pre-launch days are skipped (the search goes further back, up
    to `max_lookback_weeks`). Fewer known values: their mean. None: 0.
    """

    name = "weekday_mean_4"

    def __init__(self, weeks: int, max_lookback_weeks: int, closure_month_days: tuple[str, ...], season_length_days: int = 7, seed: int = 0) -> None:
        self.weeks = weeks
        self.lookback = max_lookback_weeks
        self.closures = closure_month_days
        self.season = season_length_days
        self.seed = seed  # unused: the model is deterministic
        self._slots: np.ndarray | None = None

    @classmethod
    def from_config(cls, cfg: Config) -> "WeekdayMean":
        m = cfg.models.weekday_mean_4
        return cls(m.weeks, m.max_lookback_weeks, cfg.closures.month_days, cfg.models.seasonal_naive.season_length_days, cfg.project.seed)

    @property
    def settings(self) -> dict[str, Any]:
        return {"weeks": self.weeks, "max_lookback_weeks": self.lookback}

    def fit(self, train: pd.DataFrame) -> "WeekdayMean":
        self._series, arr, self._origin = _weekly_grid(train, self.season, self.lookback, self.closures)
        newest_first = arr[:, ::-1, :]
        known = np.isfinite(newest_first)
        rank = np.cumsum(known, axis=1)  # 1 for the most recent known week, 2 for the next, ...
        use = known & (rank <= self.weeks)
        total = np.where(use, newest_first, 0.0).sum(axis=1)
        count = use.sum(axis=1)
        self._slots = np.where(count > 0, total / np.maximum(count, 1), 0.0)
        return self

    def predict(self, horizon: int, future: pd.DataFrame | None = None) -> pd.DataFrame:
        if self._slots is None:
            raise RuntimeError("fit() first")
        return _to_frame(self._series, self._slots, self._origin, horizon, self.season)
