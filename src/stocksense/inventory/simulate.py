"""Inventory simulation over windows 4-6 (84 days), one run per model and setting.

Demand is the actual units sold. Sales may understate demand when stockouts
occur, and unmet demand in the simulation is lost, not back-ordered.

Every series starts with the same stock for every model:
ceil(initial_stock_days x mean daily sales of the last initial_stock_lookback_days
known days before the first simulated day). Nothing is on order at the start.

Order of events within each simulated day t:
  1. Review (on the day after each rolling origin, i.e. once every 7 days):
     using the forecast made at that origin, order
     max(0, ceil(S - on hand - on order)); it arrives at the start of day t + L.
  2. Receive every order due on day t (with L = 0, the order just placed).
  3. Sell min(on hand, demand); the rest of the demand is lost.
  4. End of day: holding cost on the stock left
     (holding_cost_rate_per_year / 365 x price per unit), lost-sale cost
     (lost_sale_cost_rate x price per unit lost). A day with lost sales is a
     stockout day.
All stock and cost values are simulated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stocksense.inventory.policy import order_quantities


@dataclass
class SimResult:
    on_hand_end: np.ndarray   # (n_series, T)
    sold: np.ndarray
    lost: np.ndarray
    received: np.ndarray
    ordered: np.ndarray       # placed on day t (0 if not a review day)
    on_order_end: np.ndarray
    holding_cost: np.ndarray
    lost_cost: np.ndarray
    pipeline: list[list[tuple[int, int]]]  # per series: (arrival day index, quantity) still due after the last day


def initial_stock(history: np.ndarray, days: int) -> np.ndarray:
    """ceil(days x mean of the given (n_series, lookback) observed sales; NaN days ignored)."""
    mean = np.nanmean(np.asarray(history, float), axis=1)
    return np.ceil(np.nan_to_num(mean, nan=0.0) * days - 1e-9).clip(min=0).astype(np.int64)


def simulate(demand: np.ndarray, price: np.ndarray, start_stock: np.ndarray, review_days: list[int],
             levels: np.ndarray, lead_time: int, tolerance: float, holding_rate_per_year: float,
             lost_rate: float) -> SimResult:
    """`levels[r, i]` is the order-up-to level of series i at review r (on day review_days[r])."""
    n, T = demand.shape
    if levels.shape != (len(review_days), n):
        raise ValueError("levels must have one row per review day and one column per series")
    on_hand = np.asarray(start_stock, np.int64).copy()
    due: dict[int, np.ndarray] = {}
    out = {k: np.zeros((n, T)) for k in ("on_hand_end", "sold", "lost", "received", "ordered", "on_order_end")}
    review_at = {d: r for r, d in enumerate(review_days)}
    for t in range(T):
        if t in review_at:
            on_order = sum((q for day, q in due.items() if day >= t), np.zeros(n, np.int64))
            q = order_quantities(levels[review_at[t]], on_hand, on_order, tolerance)
            out["ordered"][:, t] = q
            due[t + lead_time] = due.get(t + lead_time, np.zeros(n, np.int64)) + q
        arriving = due.pop(t, np.zeros(n, np.int64))
        on_hand = on_hand + arriving
        out["received"][:, t] = arriving
        d = np.nan_to_num(demand[:, t], nan=0.0)
        sold = np.minimum(on_hand, d)
        on_hand = on_hand - sold.astype(np.int64)
        out["sold"][:, t], out["lost"][:, t], out["on_hand_end"][:, t] = sold, d - sold, on_hand
        out["on_order_end"][:, t] = sum((q for day, q in due.items() if day > t), np.zeros(n, np.int64))
    pipeline = [[(day, int(q[i])) for day, q in sorted(due.items()) if q[i] > 0] for i in range(n)]
    holding = out["on_hand_end"] * price * holding_rate_per_year / 365.0
    lost_cost = out["lost"] * price * lost_rate
    return SimResult(holding_cost=holding, lost_cost=lost_cost, pipeline=pipeline, **out)


def series_summary(res: SimResult, demand: np.ndarray, price: np.ndarray, series: pd.DataFrame,
                   lost_rate: float | None = None, base_lost_rate: float | None = None) -> pd.DataFrame:
    """Per series totals. With lost_rate, the lost-sale cost is recomputed at that rate (policy unchanged)."""
    lost_cost = res.lost_cost if lost_rate is None else res.lost_cost * (lost_rate / base_lost_rate)
    d = np.nan_to_num(demand, nan=0.0)
    out = series.copy()
    out["demand"] = d.sum(axis=1)
    out["sold"] = res.sold.sum(axis=1)
    out["lost"] = res.lost.sum(axis=1)
    out["stockout_days"] = (res.lost > 0).sum(axis=1)
    out["avg_stock_units"] = res.on_hand_end.mean(axis=1)
    out["avg_stock_value"] = (res.on_hand_end * price).mean(axis=1)
    out["orders"] = (res.ordered > 0).sum(axis=1)
    out["units_ordered"] = res.ordered.sum(axis=1)
    out["holding_cost"] = res.holding_cost.sum(axis=1)
    out["lost_sale_cost"] = lost_cost.sum(axis=1)
    out["total_cost"] = out["holding_cost"] + out["lost_sale_cost"]
    out["end_on_hand"] = res.on_hand_end[:, -1]
    out["end_on_order"] = res.on_order_end[:, -1]
    return out


def aggregate(per_series: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = per_series.groupby(by, observed=True) if by else per_series.assign(_all="all").groupby("_all")
    out = g.agg(series=("series_id", "nunique"), demand=("demand", "sum"), sold=("sold", "sum"), lost=("lost", "sum"),
                stockout_days=("stockout_days", "sum"), avg_stock_units=("avg_stock_units", "sum"),
                avg_stock_value=("avg_stock_value", "sum"), holding_cost=("holding_cost", "sum"),
                lost_sale_cost=("lost_sale_cost", "sum"), total_cost=("total_cost", "sum"))
    out["fill_rate"] = out["sold"] / out["demand"]
    out = out.reset_index()
    return out.drop(columns="_all") if not by else out
