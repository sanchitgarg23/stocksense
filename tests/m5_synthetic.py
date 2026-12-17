"""Small synthetic dataset in the exact M5 file format, with planted cases.

Planted cases (all deterministic, seed 0):
- CA_2 is an extra store that must be filtered out.
- SPIKER sells almost nothing before the first backtest window and a lot
  inside it. Ranking on full history would pick it; ranking before the
  window must not.
- LATE_LAUNCH has no price and no sales before LAUNCH_INDEX in CA_1.
- PRICE_GAP has no price rows for GAP_WEEKS in TX_1, after launch.
- SALE_BEFORE_PRICE sells from day 1 in WI_1 but is priced only from week 10.
- Christmas: every store sells nothing (closure).
- Effects: weekends x1.4, SuperBowl x1.8, SNAP x1.2 for FOODS,
  discount weeks (price x0.8) x1.5.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2011-01-29")  # a Saturday, as in M5
N_DAYS = 800
# With 6 consecutive 28-day windows ending on the last day, window 1 starts here.
FIRST_WINDOW_INDEX = N_DAYS - 6 * 28

STORES: dict[str, str] = {"CA_1": "CA", "TX_1": "TX", "WI_1": "WI", "CA_2": "CA"}
CATEGORIES: dict[str, str] = {"FOODS": "FOODS_1", "HOBBIES": "HOBBIES_1", "HOUSEHOLD": "HOUSEHOLD_1"}
BASE_RATE: dict[int, float] = {1: 20.0, 2: 10.0, 3: 3.0}

SPIKER = "HOBBIES_1_003"
LATE_LAUNCH = ("CA_1", "FOODS_1_002")
LAUNCH_INDEX = 200
PRICE_GAP = ("TX_1", "HOUSEHOLD_1_001")
GAP_WEEKS = (50, 51)  # week index from START
SALE_BEFORE_PRICE = ("WI_1", "FOODS_1_001")
FIRST_PRICED_WEEK = 10
SUPERBOWL_DATES = ("2011-02-06", "2012-02-05", "2013-02-03")
EASTER_DATES = ("2011-04-24", "2012-04-08")
DISCOUNT = 0.8


def _snap_days(state: str) -> range:
    return {"CA": range(1, 11), "TX": range(3, 13), "WI": range(5, 15)}[state]


def make_calendar(future_days: int = 0) -> pd.DataFrame:
    """Calendar for the sales days, plus `future_days` more (M5's calendar runs 28 days past its sales)."""
    n = N_DAYS + future_days
    dates = pd.date_range(START, periods=n, freq="D")
    week_index = np.arange(n) // 7
    cal = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11101 + week_index,
            "weekday": dates.day_name(),
            "wday": ((dates.dayofweek + 2) % 7) + 1,  # Saturday = 1
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(n)],
            "event_name_1": pd.Series([None] * n, dtype=object),
            "event_type_1": pd.Series([None] * n, dtype=object),
            "event_name_2": pd.Series([None] * n, dtype=object),
            "event_type_2": pd.Series([None] * n, dtype=object),
        }
    )
    md = dates.strftime("%m-%d")
    for name, kind, mask in (
        ("SuperBowl", "Sporting", dates.isin(pd.to_datetime(SUPERBOWL_DATES))),
        ("ValentinesDay", "Cultural", md == "02-14"),
        ("Christmas", "National", md == "12-25"),
        ("Easter", "Cultural", dates.isin(pd.to_datetime(EASTER_DATES))),
    ):
        cal.loc[mask, "event_name_1"] = name
        cal.loc[mask, "event_type_1"] = kind
    # A second event on the same day, as M5 has for a few dates.
    easter = dates.isin(pd.to_datetime(EASTER_DATES))
    cal.loc[easter, "event_name_2"] = "OrthodoxEaster"
    cal.loc[easter, "event_type_2"] = "Religious"
    for state in ("CA", "TX", "WI"):
        cal[f"snap_{state}"] = dates.day.isin(_snap_days(state)).astype(int)
    return cal


def _items() -> list[tuple[str, str, str]]:
    return [(cat, dept, f"{dept}_{i:03d}") for cat, dept in CATEGORIES.items() for i in BASE_RATE]


def base_price(item_id: str) -> float:
    return 1.0 + int(item_id[-3:]) + 0.5 * list(CATEGORIES.values()).index(item_id.rsplit("_", 1)[0])


def is_discount_week(week_index: int) -> bool:
    return week_index % 10 == 5


def make_tables(seed: int = 0, future_days: int = 0) -> dict[str, pd.DataFrame]:
    """Sales for N_DAYS days; calendar and prices for `future_days` more."""
    rng = np.random.default_rng(seed)
    full_cal = make_calendar(future_days)
    cal = full_cal.iloc[:N_DAYS]
    dates = pd.to_datetime(cal["date"])
    week_index = np.arange(N_DAYS) // 7
    weekend = dates.dt.dayofweek.isin([5, 6]).to_numpy()
    superbowl = (cal["event_name_1"] == "SuperBowl").to_numpy()
    christmas = (cal["event_name_1"] == "Christmas").to_numpy()
    discount = np.array([is_discount_week(w) for w in week_index])
    day_idx = np.arange(N_DAYS)

    sales_rows: list[dict[str, object]] = []
    price_rows: list[dict[str, object]] = []
    for store, state in STORES.items():
        snap = cal[f"snap_{state}"].to_numpy().astype(bool)
        for cat, dept, item in _items():
            rate = np.full(N_DAYS, BASE_RATE[int(item[-3:])])
            if item == SPIKER:
                rate = np.where(day_idx >= FIRST_WINDOW_INDEX, 200.0, 0.5)
            rate = rate * np.where(weekend, 1.4, 1.0) * np.where(superbowl, 1.8, 1.0)
            rate = rate * np.where(discount, 1.5, 1.0)
            if cat == "FOODS":
                rate = rate * np.where(snap, 1.2, 1.0)
            if (store, item) == LATE_LAUNCH:
                rate = np.where(day_idx >= LAUNCH_INDEX, 15.0 * np.where(weekend, 1.4, 1.0), 0.0)
            rate = np.where(christmas, 0.0, rate)
            units = rng.poisson(rate)
            if (store, item) == SALE_BEFORE_PRICE:
                units[0] = max(int(units[0]), 1)

            row: dict[str, object] = {
                "id": f"{item}_{store}_evaluation",
                "item_id": item,
                "dept_id": dept,
                "cat_id": cat,
                "store_id": store,
                "state_id": state,
            }
            row.update({f"d_{i + 1}": int(u) for i, u in enumerate(units)})
            sales_rows.append(row)

            for w in range((N_DAYS + future_days - 1) // 7 + 1):
                if (store, item) == LATE_LAUNCH and w < LAUNCH_INDEX // 7:
                    continue
                if (store, item) == PRICE_GAP and w in GAP_WEEKS:
                    continue
                if (store, item) == SALE_BEFORE_PRICE and w < FIRST_PRICED_WEEK:
                    continue
                price = base_price(item) * (DISCOUNT if is_discount_week(w) else 1.0)
                price_rows.append({"store_id": store, "item_id": item, "wm_yr_wk": 11101 + w, "sell_price": round(price, 2)})

    return {
        "sales_train_evaluation.csv": pd.DataFrame(sales_rows),
        "calendar.csv": full_cal,
        "sell_prices.csv": pd.DataFrame(price_rows),
    }


def write_csvs(raw_dir: Path, tables: dict[str, pd.DataFrame] | None = None) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (tables or make_tables()).items():
        frame.to_csv(raw_dir / name, index=False)
    return raw_dir
