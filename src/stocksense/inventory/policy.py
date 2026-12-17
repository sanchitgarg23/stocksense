"""Periodic-review order-up-to policy. The browser implements the same formulas
(web/src/lib/reorder.ts) and both are checked against web/src/lib/reorder_cases.json.

At a review (once every `review_period_days`), for one series:

    P   = lead time + review period              (protection period, at most 28 days)
    F_P = forecast summed over the next P days
    Q_P = quantile at the service level of the scaled cumulative error over P days
    S   = max(0, F_P + scale * Q_P)              (order-up-to level)
    x   = S - stock on hand - stock on order
    order = 0 if x <= tolerance, else ceil(x - tolerance)

Days of stock left = the number of whole days, from tomorrow, whose summed
forecast the stock on hand covers (stock on order is not counted; 28 means
"at least the whole horizon"). Projected stockout date = origin + days left + 1,
or none when the stock covers the whole horizon.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd


def protection_days(lead_time: int, review_period: int, max_days: int) -> int:
    if lead_time < 0 or review_period <= 0:
        raise ValueError("lead_time must be >= 0 and review_period > 0")
    p = lead_time + review_period
    if p > max_days:
        raise ValueError(f"Protection period {p} days exceeds the {max_days}-day limit")
    return p


def order_up_to(cum_forecast_p: float, scale: float, quantile: float) -> float:
    return max(0.0, cum_forecast_p + scale * quantile)


def order_quantity(order_up_to_level: float, on_hand: float, on_order: float, tolerance: float) -> int:
    x = order_up_to_level - on_hand - on_order
    return 0 if x <= tolerance else int(math.ceil(x - tolerance))


def order_quantities(levels: np.ndarray, on_hand: np.ndarray, on_order: np.ndarray, tolerance: float) -> np.ndarray:
    """Vectorised order_quantity."""
    x = np.asarray(levels, float) - np.asarray(on_hand, float) - np.asarray(on_order, float)
    return np.where(x <= tolerance, 0, np.ceil(x - tolerance)).astype(np.int64)


def days_of_stock(on_hand: float, daily_forecast: Sequence[float], tolerance: float) -> int:
    covered = 0
    total = 0.0
    for f in daily_forecast:
        total += float(f)
        if total > on_hand + tolerance:
            break
        covered += 1
    return covered


def stockout_date(origin: pd.Timestamp, days_left: int, horizon: int) -> pd.Timestamp | None:
    return None if days_left >= horizon else pd.Timestamp(origin) + pd.Timedelta(days=days_left + 1)


def cumulative_quantile(table: dict[str, Sequence[float]], service_level: float, days: int) -> float:
    """Q_P from a {service level: [Q_1..Q_28]} table; keys are written like 0.95 (Python '{:g}', JS String())."""
    key = f"{service_level:g}"
    if key not in table:
        raise ValueError(f"No cumulative quantile for service level {key}")
    values = table[key]
    if not 1 <= days <= len(values):
        raise ValueError(f"No cumulative quantile for {days} days")
    return float(values[days - 1])


def recommend(daily_forecast: Sequence[float], cumulative_forecast: Sequence[float], cum_quantiles: dict[str, Sequence[float]],
              service_level: float, scale: float, on_hand: float, on_order: float, lead_time: int, review_period: int,
              max_days: int, tolerance: float) -> dict[str, float | int]:
    """Everything the website shows for one series at one lead time and service level.

    F_P is read from `cumulative_forecast[P - 1]` (not re-summed), so Python and
    the browser use the same number.
    """
    p = protection_days(lead_time, review_period, max_days)
    if len(cumulative_forecast) < p:
        raise ValueError(f"Need {p} forecast days, got {len(cumulative_forecast)}")
    f_p = float(cumulative_forecast[p - 1])
    q = cumulative_quantile(cum_quantiles, service_level, p)
    s = order_up_to(f_p, scale, q)
    return {"protection_days": p, "cum_forecast": f_p, "cum_quantile": q, "order_up_to": s,
            "order_quantity": order_quantity(s, on_hand, on_order, tolerance),
            "days_of_stock": days_of_stock(on_hand, daily_forecast, tolerance)}
