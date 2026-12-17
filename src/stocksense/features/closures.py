"""Known store closures (e.g. 25 December), applied without changing the panel.

- Training targets: closure days are excluded.
- Lags and rolling features: closure-day sales count as missing.
- Forecasts: every model's forecast is forced to 0 on closure days.
- Scoring: closure days stay in, with their recorded sales as the actual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def is_closure(dates: pd.Series | pd.DatetimeIndex, month_days: tuple[str, ...]) -> np.ndarray:
    """Boolean array: True where the date's MM-DD is a configured closure."""
    md = pd.DatetimeIndex(dates).strftime("%m-%d")
    return np.asarray(md.isin(list(month_days)))


def observed_sales(panel: pd.DataFrame, month_days: tuple[str, ...]) -> pd.Series:
    """units_sold usable as model input: NaN before launch and on closure days."""
    return panel["units_sold"].where(~is_closure(panel["date"], month_days))


def zero_on_closures(forecasts: pd.DataFrame, month_days: tuple[str, ...]) -> pd.DataFrame:
    """Return a copy with `forecast` set to 0 on closure days."""
    out = forecasts.copy()
    out.loc[is_closure(out["date"], month_days), "forecast"] = 0.0
    return out
