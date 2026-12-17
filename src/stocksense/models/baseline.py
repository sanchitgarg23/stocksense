"""Seasonal-naive baseline: repeat the last 7 known days across the horizon."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stocksense.config import Config
from stocksense.features.closures import observed_sales


class SeasonalNaive:
    """Forecast for origin + h = the latest known value on the same weekday.

    "Known" means on or before the origin, launched and not a closure day. If
    the slot's day is missing, the same weekday one season earlier is tried,
    up to `max_lookback_weeks` seasons back; if none is known, the forecast is 0.
    """

    name = "seasonal_naive"

    def __init__(self, season_length_days: int, max_lookback_weeks: int, closure_month_days: tuple[str, ...]) -> None:
        self.season = season_length_days
        self.lookback = max_lookback_weeks
        self.closures = closure_month_days

    @classmethod
    def from_config(cls, cfg: Config) -> "SeasonalNaive":
        m = cfg.models.seasonal_naive
        return cls(m.season_length_days, m.max_lookback_weeks, cfg.closures.month_days)

    def forecast(self, history: pd.DataFrame, origin: pd.Timestamp, horizon_days: int) -> pd.DataFrame:
        """Return series_id, date, forecast for origin+1 .. origin+horizon_days."""
        origin = pd.Timestamp(origin)
        span = self.season * self.lookback
        start = origin - pd.Timedelta(days=span - 1)
        h = history[(history["date"] <= origin) & (history["date"] >= start)]  # never reads after origin
        y = observed_sales(h, self.closures)
        wide = (
            pd.DataFrame({"series_id": h["series_id"].astype(str).to_numpy(), "date": h["date"].to_numpy(), "y": y.to_numpy()})
            .pivot(index="series_id", columns="date", values="y")
            .reindex(columns=pd.date_range(start, origin, freq="D"))
        )
        arr = wide.to_numpy(dtype=float).reshape(len(wide), self.lookback, self.season)  # oldest season first
        known = np.isfinite(arr)
        # Index of the most recent season with a known value, per slot.
        last_known = self.lookback - 1 - np.argmax(known[:, ::-1, :], axis=1)
        has_any = known.any(axis=1)
        slots = np.take_along_axis(arr, last_known[:, None, :], axis=1)[:, 0, :]
        slots = np.where(has_any, slots, 0.0)  # slot k = weekday of origin - (season - 1) + k

        days = np.arange(1, horizon_days + 1)
        values = slots[:, (days - 1) % self.season]
        dates = origin + pd.to_timedelta(days, unit="D")
        return pd.DataFrame(
            {
                "series_id": np.repeat(wide.index.to_numpy(), horizon_days),
                "date": np.tile(dates.to_numpy(), len(wide)),
                "forecast": values.reshape(-1),
            }
        )
