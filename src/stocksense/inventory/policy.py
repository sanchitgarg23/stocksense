"""Periodic-review order-up-to policy. The browser implements the same formulas
(web/src/lib/reorder.ts) and both are checked against web/src/lib/reorder_cases.json.

At a review (once every `review_period_days`), for one series:

    P   = lead time + review period              (protection period, at most 28 days)
    F_P = forecast summed over the next P days
    Q_P = quantile at the service level of the scaled cumulative error over P days
    S   = max(0, F_P + scale * Q_P)              (order-up-to level)
    x   = S - stock on hand - stock on order
    order = 0 if x <= tolerance, else ceil(x - tolerance)

Timing (the same order of events as the simulation): day 1 is the first
forecast day. An order placed now arrives at the start of day lead time + 1,
before that day's sales. Stock on order arrives at the start of its own
arrival day and counts from then on.

Days of stock left (the runway) = the number of consecutive days, from day 1,
whose cumulative forecast is covered by stock on hand plus the stock on order
that has arrived by that day (28 means "at least the whole horizon").
Projected stockout date = origin + days left + 1, or none.

Status, one per product (lead time L):
    critical  the forecast runway is shorter than L: forecast demand uses up
              the stock before an order placed now would arrive
    at_risk   not critical, but the runway under the cumulative demand bound
              at `bound_level` (cumulative forecast + scale x Q_d) is shorter than L
    order     neither, but the recommended order is above 0
    healthy   no order needed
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


def days_of_stock(on_hand: float, cumulative: Sequence[float], tolerance: float,
                  arrivals: Sequence[tuple[int, float]] = ()) -> int:
    """Consecutive days from day 1 whose cumulative demand the stock covers.

    `arrivals` are (day, quantity) pairs; a quantity counts from its arrival day on.
    """
    covered = 0
    for day, total in enumerate(cumulative, start=1):
        available = on_hand + sum(q for d, q in arrivals if d <= day)
        if float(total) > available + tolerance:
            break
        covered += 1
    return covered


def demand_bound(cumulative: Sequence[float], scale: float, quantiles: Sequence[float]) -> list[float]:
    """Cumulative demand bound for 1..n days: max(0, cumulative forecast + scale x Q_d)."""
    return [max(0.0, float(c) + scale * float(q)) for c, q in zip(cumulative, quantiles)]


def arrival_day(lead_time: int) -> int:
    """Day on which an order placed now arrives (day 1 is the first forecast day)."""
    return lead_time + 1


def arrival_days(origin: pd.Timestamp, on_order: Sequence[dict]) -> list[tuple[int, float]]:
    """(day, quantity) for stock on order given as {"quantity", "arrives": ISO date}."""
    out = []
    for o in on_order:
        day = (pd.Timestamp(o["arrives"]) - pd.Timestamp(origin)).days
        if day < 1:
            raise ValueError(f"Stock on order arriving {o['arrives']} is not after the data date {pd.Timestamp(origin).date()}")
        out.append((day, float(o["quantity"])))
    return out


def stock_status(days_forecast: int, days_bound: int, lead_time: int, order_qty: int) -> str:
    if days_forecast < lead_time:
        return "critical"
    if days_bound < lead_time:
        return "at_risk"
    return "order" if order_qty > 0 else "healthy"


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


def recommend(cumulative_forecast: Sequence[float], cum_quantiles: dict[str, Sequence[float]], service_level: float,
              scale: float, on_hand: float, arrivals: Sequence[tuple[int, float]], lead_time: int, review_period: int,
              max_days: int, tolerance: float, bound_level: float) -> dict[str, float | int | str]:
    """Everything the website shows for one series at one lead time and service level.

    Every value is read from `cumulative_forecast` (not re-summed from daily values),
    so Python and the browser use the same numbers.
    """
    p = protection_days(lead_time, review_period, max_days)
    if len(cumulative_forecast) < p:
        raise ValueError(f"Need {p} forecast days, got {len(cumulative_forecast)}")
    f_p = float(cumulative_forecast[p - 1])
    q = cumulative_quantile(cum_quantiles, service_level, p)
    s = order_up_to(f_p, scale, q)
    on_order = float(sum(qty for _, qty in arrivals))
    n = len(cumulative_forecast)
    bound = demand_bound(cumulative_forecast, scale, [cumulative_quantile(cum_quantiles, bound_level, d) for d in range(1, n + 1)])
    days = days_of_stock(on_hand, cumulative_forecast, tolerance, arrivals)
    days_b = days_of_stock(on_hand, bound, tolerance, arrivals)
    qty = order_quantity(s, on_hand, on_order, tolerance)
    return {"protection_days": p, "cum_forecast": f_p, "cum_quantile": q, "order_up_to": s, "on_order": on_order,
            "order_quantity": qty, "days_of_stock": days, "days_of_stock_bound": days_b,
            "arrival_day": arrival_day(lead_time), "status": stock_status(days, days_b, lead_time, qty)}
