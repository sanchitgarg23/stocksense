"""The one interface every model follows, and the rules applied to every forecast.

    model.fit(train)                    train = panel rows dated <= the origin
    model.predict(horizon, future)      future = the horizon days' known-in-advance
                                        columns (calendar, events, SNAP, prices,
                                        launch status); sales columns removed

`predict` returns one row per series per horizon day: series_id, date, forecast.
`finalize` then clips negatives to 0 and sets closure days to 0, for every model.

`future` exists because prices, events and SNAP for the forecast days are
assumed known in advance (docs/modelling.md). It never carries sales: see
`known_future`.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd

from stocksense.features.closures import zero_on_closures

# Panel columns derived from sales. They are removed from `future` so no model
# can see sales after the origin.
SALES_DERIVED_COLUMNS: tuple[str, ...] = ("units_sold", "status", "first_sale_date", "store_zero_day")


class Forecaster(Protocol):
    name: str

    @property
    def settings(self) -> dict[str, Any]: ...

    def fit(self, train: pd.DataFrame) -> "Forecaster": ...

    def predict(self, horizon: int, future: pd.DataFrame) -> pd.DataFrame: ...


def known_future(panel_rows: pd.DataFrame) -> pd.DataFrame:
    """Forecast-day rows with every sales-derived column removed."""
    return panel_rows.drop(columns=[c for c in SALES_DERIVED_COLUMNS if c in panel_rows.columns]).copy()


def with_unknown_sales(train: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Train rows followed by future rows whose sales are missing, as one panel."""
    fut = future.copy()
    fut["units_sold"] = np.nan
    cols = [c for c in train.columns if c in fut.columns]
    return pd.concat([train[cols], fut[cols]], ignore_index=True).sort_values(["series_id", "date"]).reset_index(drop=True)


def origin_of(train: pd.DataFrame) -> pd.Timestamp:
    return pd.Timestamp(train["date"].max())


def horizon_dates(origin: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")


def finalize(forecasts: pd.DataFrame, closure_month_days: tuple[str, ...]) -> pd.DataFrame:
    """Clip negatives (and non-finite values) to 0, then force closure days to 0."""
    out = forecasts.copy()
    vals = out["forecast"].to_numpy(dtype=float)
    out["forecast"] = np.where(np.isfinite(vals), np.clip(vals, 0.0, None), 0.0)
    return zero_on_closures(out, closure_month_days)
