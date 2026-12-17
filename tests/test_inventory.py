"""Phase 4 units: reorder policy, shared browser cases, simulation, intervals, shift warning, future rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stocksense.data.future import future_rows
from stocksense.evaluation.leakage import perturb_sales_after
from stocksense.inventory import policy
from stocksense.inventory.shift import apply_flag, fit_threshold, shift_stats
from stocksense.inventory.simulate import initial_stock, simulate
from stocksense.inventory.uncertainty import (
    add_daily_intervals, calibration_errors, cumulative_errors, cumulative_quantiles, error_scales)
from stocksense.models.base import known_future

CASES = Path(__file__).resolve().parents[1] / "web" / "src" / "lib" / "reorder_cases.json"
TOL = 1e-9


# --- Reorder policy ---------------------------------------------------------------

def test_protection_period_is_lead_time_plus_review_and_capped() -> None:
    assert policy.protection_days(7, 7, 28) == 14
    assert policy.protection_days(0, 7, 28) == 7          # zero lead time
    assert policy.protection_days(21, 7, 28) == 28
    with pytest.raises(ValueError, match="exceeds"):
        policy.protection_days(22, 7, 28)
    with pytest.raises(ValueError):
        policy.protection_days(-1, 7, 28)


@pytest.mark.parametrize(("level", "on_hand", "on_order", "expected"), [
    (14.2, 0, 0, 15),                 # a fraction is rounded up
    (14.0, 0, 0, 14),                 # a whole number stays
    (1.2 * 2.5, 0, 0, 3),             # 3.0000000000000004 is within the tolerance of 3
    (14 + 1e-12, 0, 0, 14),
    (46, 10, 30, 6),                  # stock on order counts
    (46, 10, 40, 0),                  # never negative
    (0.0, 0, 0, 0),                   # zero demand
    (5.5, 5, 0, 1),
])
def test_order_quantity_rounding(level: float, on_hand: int, on_order: int, expected: int) -> None:
    assert policy.order_quantity(level, on_hand, on_order, TOL) == expected
    assert policy.order_quantities(np.array([level]), np.array([on_hand]), np.array([on_order]), TOL)[0] == expected


def test_order_up_to_is_clipped_at_zero() -> None:
    assert policy.order_up_to(1.4, 2.0, -1.0) == 0.0
    assert policy.order_up_to(42.0, 2.0, 2.0) == 46.0


def test_days_of_stock_and_stockout_date() -> None:
    origin = pd.Timestamp("2016-05-22")
    cum = [2.0 * d for d in range(1, 29)]
    assert policy.days_of_stock(5, cum, TOL) == 2
    assert policy.days_of_stock(6, cum, TOL) == 3          # exactly covered days count
    assert policy.days_of_stock(0, [0.0] * 28, TOL) == 28  # zero demand: never runs out
    assert policy.days_of_stock(1, cum, TOL, [(2, 10)]) == 0     # stock on order arriving day 2 is too late for day 1
    assert policy.days_of_stock(2, cum, TOL, [(2, 10)]) == 6     # 2 covers day 1, 12 covers to day 6
    assert policy.stockout_date(origin, 2, 28) == pd.Timestamp("2016-05-25")
    assert policy.stockout_date(origin, 28, 28) is None


def test_arrival_days_from_dates() -> None:
    origin = pd.Timestamp("2016-05-22")
    assert policy.arrival_days(origin, [{"quantity": 4, "arrives": "2016-05-23"}]) == [(1, 4.0)]
    with pytest.raises(ValueError, match="not after"):
        policy.arrival_days(origin, [{"quantity": 4, "arrives": "2016-05-22"}])


@pytest.mark.parametrize(("days", "bound", "lead", "qty", "status"), [
    (6, 6, 7, 0, "critical"), (7, 6, 7, 0, "at_risk"), (7, 7, 7, 3, "order"), (7, 7, 7, 0, "healthy"),
    (0, 0, 0, 5, "order"),   # zero lead time: an order arrives on day 1, nothing runs out first
])
def test_stock_status_rules(days: int, bound: int, lead: int, qty: int, status: str) -> None:
    assert policy.stock_status(days, bound, lead, qty) == status


def test_cumulative_quantile_lookup() -> None:
    table = {"0.9": [round(0.1 * h, 6) for h in range(1, 29)]}
    assert policy.cumulative_quantile(table, 0.9, 10) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="service level"):
        policy.cumulative_quantile(table, 0.95, 10)
    with pytest.raises(ValueError):
        policy.cumulative_quantile(table, 0.9, 29)


def _run_case(i: dict) -> dict:
    rec = policy.recommend(i["cumulative_forecast"], i["cum_quantiles"], i["service_level"], i["scale"], i["on_hand"],
                           [(o["arrival_day"], o["quantity"]) for o in i["on_order"]], i["lead_time_days"],
                           i["review_period_days"], i["max_protection_days"], i["tolerance"], i["bound_level"])
    so = policy.stockout_date(pd.Timestamp(i["origin"]), int(rec["days_of_stock"]), len(i["cumulative_forecast"]))
    return {**rec, "stockout_date": so.date().isoformat() if so is not None else None}


@pytest.mark.parametrize("case", json.loads(CASES.read_text())["cases"], ids=lambda c: c["name"])
def test_shared_browser_cases(case: dict) -> None:
    """The same inputs and hand-computed outputs are checked by web/src/lib/reorder.test.ts."""
    if "error" in case["expected"]:
        with pytest.raises(ValueError, match=case["expected"]["error"]):
            _run_case(case["inputs"])
        return
    got = _run_case(case["inputs"])
    assert set(got) == set(case["expected"])
    for k in ("protection_days", "order_quantity", "days_of_stock", "days_of_stock_bound", "arrival_day", "status",
              "stockout_date"):
        assert got[k] == case["expected"][k], k
    for k in ("cum_forecast", "cum_quantile", "order_up_to", "on_order"):
        assert got[k] == pytest.approx(case["expected"][k], abs=1e-9), k


# --- Simulation ---------------------------------------------------------------------

def _sim(demand: list[list[float]], start: list[int], levels: list[list[float]], lead: int, review_days: list[int] | None = None):
    d = np.array(demand, float)
    return simulate(d, np.ones_like(d), np.array(start), review_days or [0], np.array(levels, float), lead, TOL, 0.365, 0.3)


def test_order_placed_at_review_arrives_after_the_lead_time() -> None:
    r = _sim([[2, 2, 2, 2, 2]], [3], [[10]], lead=2)
    assert r.ordered[0, 0] == 7                       # 10 - 3 on hand - 0 on order
    assert list(r.received[0]) == [0, 0, 7, 0, 0]
    assert list(r.sold[0]) == [2, 1, 2, 2, 2]         # day 2: only 1 left before the order lands
    assert list(r.lost[0]) == [0, 1, 0, 0, 0]
    assert list(r.on_hand_end[0]) == [1, 0, 5, 3, 1]


def test_zero_lead_time_order_is_sold_the_same_day() -> None:
    r = _sim([[4, 0]], [0], [[4]], lead=0)
    assert r.received[0, 0] == 4 and r.sold[0, 0] == 4 and r.lost[0, 0] == 0


def test_stock_on_order_reduces_the_next_order() -> None:
    r = _sim([[0] * 6], [0], [[10], [10]], lead=4, review_days=[0, 2])
    assert r.ordered[0, 0] == 10
    assert r.ordered[0, 2] == 0                        # 10 already on order
    assert r.on_order_end[0, 1] == 10


def test_zero_demand_costs_only_holding() -> None:
    r = _sim([[0, 0, 0]], [5], [[5]], lead=1)
    assert r.ordered.sum() == 0 and r.lost.sum() == 0
    # holding: 5 units x price 1 x 0.365 / 365 per day, 3 days
    assert r.holding_cost.sum() == pytest.approx(3 * 5 * 0.001)
    assert r.lost_cost.sum() == 0


def test_lost_sales_are_costed_at_the_rate() -> None:
    r = _sim([[3]], [1], [[0]], lead=1)
    assert r.lost[0, 0] == 2 and r.lost_cost[0, 0] == pytest.approx(0.6)


def test_orders_still_due_after_the_last_day_are_kept() -> None:
    r = _sim([[0, 0]], [0], [[6]], lead=5)
    assert r.pipeline == [[(5, 6)]]


def test_initial_stock_is_rounded_up_and_ignores_missing_days() -> None:
    assert list(initial_stock(np.array([[1.0, 2.0, np.nan], [0.0, 0.0, 0.0]]), 14)) == [21, 0]


# --- Intervals ----------------------------------------------------------------------

def test_error_scale_uses_only_data_up_to_the_origin(panel: pd.DataFrame, fx_cfg, fx_windows) -> None:
    origin = fx_windows[0].origin
    a = error_scales(panel, {1: origin}, fx_cfg)
    b = error_scales(perturb_sales_after(panel, origin, 7), {1: origin}, fx_cfg)
    pd.testing.assert_frame_equal(a, b)
    assert (a["scale"] >= fx_cfg.uncertainty.min_scale).all()


def _fake_forecasts(n_origins: int = 3, horizon: int = 28) -> pd.DataFrame:
    rows = []
    for o in range(1, n_origins + 1):
        origin = pd.Timestamp("2016-01-31") + pd.Timedelta(days=7 * (o - 1))
        for h in range(1, horizon + 1):
            rows.append({"model": "m", "series_id": "A", "cat_id": "FOODS", "store_id": "CA_1", "origin_index": o,
                         "role": "tuning", "date": origin + pd.Timedelta(days=h), "horizon_day": h, "bucket": "b",
                         "forecast": 2.0, "actual": 3.0})
    return pd.DataFrame(rows)


def test_calibration_stops_at_calibration_end(fx_cfg) -> None:
    fc = _fake_forecasts()
    scales = pd.DataFrame({"series_id": "A", "origin_index": [1, 2, 3], "scale": 1.0})
    cfg = fx_cfg.__class__(**{**fx_cfg.__dict__, "uncertainty": fx_cfg.uncertainty.__class__(
        **{**fx_cfg.uncertainty.__dict__, "calibration_end": "2016-02-28"})})
    err = calibration_errors(fc, scales, cfg)
    assert err["date"].max() == pd.Timestamp("2016-02-28")
    assert (err["scaled_error"] == 1.0).all()
    # A reporting-origin forecast is never used.
    rep = fc.assign(role="reporting")
    assert calibration_errors(rep, scales, cfg).empty


def test_cumulative_quantiles_come_from_summed_errors_not_summed_daily_bounds() -> None:
    # Errors that alternate +1/-1 within each forecast: daily 95% bound ~ +1, but the sum over 2 days is 0.
    rows = []
    for o in range(1, 41):
        for h in range(1, 29):
            rows.append({"model": "m", "series_id": "A", "cat_id": "FOODS", "origin_index": o, "horizon_day": h,
                         "scaled_error": 1.0 if h % 2 else -1.0})
    errs = pd.DataFrame(rows)
    cum = cumulative_errors(errs, 28)
    cq = cumulative_quantiles(cum, (0.95,), "cat_id", 28)
    q2 = cq[(cq["horizon_day"] == 2)]["q"].iloc[0]
    q1 = cq[(cq["horizon_day"] == 1)]["q"].iloc[0]
    assert q1 == pytest.approx(1.0) and q2 == pytest.approx(0.0)  # not 2 x q1


def test_cumulative_errors_need_every_day_from_day_one() -> None:
    errs = pd.DataFrame({"model": "m", "series_id": "A", "cat_id": "FOODS", "origin_index": 1,
                         "horizon_day": [1, 2, 4, 5], "scaled_error": 1.0})
    cum = cumulative_errors(errs, 28)
    assert list(cum["horizon_day"]) == [1, 2]   # the gap at day 3 ends the run


def test_daily_intervals_clip_at_zero_and_are_zero_on_closures(fx_cfg) -> None:
    fc = pd.DataFrame({"model": "m", "series_id": "A", "cat_id": "FOODS", "origin_index": 1,
                       "date": pd.to_datetime(["2015-12-24", "2015-12-25"]), "forecast": [1.0, 0.0]})
    scales = pd.DataFrame({"series_id": ["A"], "origin_index": [1], "scale": [2.0]})
    dq = pd.DataFrame([{"model": "m", "cat_id": "FOODS", "prob": p, "q": q}
                       for p, q in ((0.025, -3.0), (0.1, -1.0), (0.9, 1.0), (0.975, 3.0))])
    out = add_daily_intervals(fc, scales, dq, fx_cfg)
    assert out.loc[0, "lower_95"] == 0.0 and out.loc[0, "upper_95"] == 7.0
    assert out.loc[0, "lower_80"] == 0.0 and out.loc[0, "upper_80"] == 3.0
    assert (out.loc[1, ["lower_80", "upper_80", "lower_95", "upper_95"]] == 0).all()


# --- Shift warning --------------------------------------------------------------------

def test_shift_statistic_uses_only_data_up_to_the_origin(panel: pd.DataFrame, fx_cfg, fx_windows) -> None:
    origin = fx_windows[1].origin
    a = shift_stats(panel, {1: origin}, fx_cfg)
    b = shift_stats(perturb_sales_after(panel, origin, 3), {1: origin}, fx_cfg)
    pd.testing.assert_frame_equal(a, b)


def test_shift_threshold_fires_at_the_target_rate_on_its_own_data() -> None:
    stats = pd.DataFrame({"series_id": [f"s{i}" for i in range(100)], "origin_index": 1,
                          "log_ratio": np.linspace(-1, 1, 100)})
    thr = fit_threshold(stats, 0.10)
    assert apply_flag(stats, thr)["flagged"].mean() == pytest.approx(0.10, abs=0.011)


def test_a_series_whose_recent_sales_jump_is_flagged(panel: pd.DataFrame, fx_cfg, fx_windows) -> None:
    origin = fx_windows[1].origin
    sid = str(panel["series_id"].iloc[0])
    jumped = panel.copy()
    recent = (jumped["series_id"] == sid) & (jumped["date"] > origin - pd.Timedelta(days=fx_cfg.shift_warning.recent_days)) \
        & (jumped["date"] <= origin)
    jumped.loc[recent, "units_sold"] *= 5
    s = shift_stats(jumped, {1: origin}, fx_cfg).set_index("series_id")["log_ratio"]
    assert s[sid] > 1.0 and s[sid] == s.abs().max()


# --- Future rows --------------------------------------------------------------------

def test_future_rows_match_the_panel_known_columns(panel: pd.DataFrame, synthetic_tables) -> None:
    cut = panel["date"].max() - pd.Timedelta(days=28)
    built = future_rows(panel[panel["date"] <= cut], synthetic_tables["calendar.csv"], synthetic_tables["sell_prices.csv"],
                        panel["date"].max())
    a = known_future(panel[panel["date"] > cut]).sort_values(["series_id", "date"]).reset_index(drop=True)
    b = known_future(built).sort_values(["series_id", "date"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a.drop(columns=["launch_date", "first_price_date"]),
                                  b.drop(columns=["launch_date", "first_price_date"]), check_dtype=True)
    assert built["units_sold"].isna().all()


def test_future_rows_refuse_days_the_calendar_lacks(panel: pd.DataFrame, synthetic_tables) -> None:
    with pytest.raises(ValueError, match="calendar does not cover"):
        future_rows(panel, synthetic_tables["calendar.csv"], synthetic_tables["sell_prices.csv"],
                    panel["date"].max() + pd.Timedelta(days=5))
