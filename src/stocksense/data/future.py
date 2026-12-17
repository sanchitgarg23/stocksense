"""Rows for days after the last sales date: known calendar, events, SNAP and prices; no sales.

Rolling forecasts whose 28 days run past the last sales date, and the final
forecast exported to the website, need the known-in-advance columns of those
days. M5's calendar and price files cover 28 days beyond the sales file.
These rows are built with the same joins as the panel; `units_sold` and every
other sales-derived column are missing, so no model can read a sale from them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stocksense.config import Config
from stocksense.data.m5 import PANEL_COLUMNS, TEXT_COLUMNS, join_calendar, join_prices

SERIES_COLUMNS = ("series_id", "item_id", "dept_id", "cat_id", "store_id", "state_id")
CARRIED_COLUMNS = ("launch_date", "first_price_date", "first_sale_date")


def future_rows(panel: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """Panel-shaped rows for every series from the day after the panel's last date to `until`."""
    last = pd.Timestamp(panel["date"].max())
    until = pd.Timestamp(until)
    if until <= last:
        return panel.iloc[0:0].copy()
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    days = cal[(cal["date"] > last) & (cal["date"] <= until)]
    needed = pd.date_range(last + pd.Timedelta(days=1), until, freq="D")
    if len(days) != len(needed):
        raise ValueError(f"The calendar does not cover {needed[0].date()} to {until.date()} (has {len(days)} of {len(needed)} days)")
    series = panel.sort_values("date").groupby("series_id", observed=True).tail(1)
    long = series[list(SERIES_COLUMNS) + list(CARRIED_COLUMNS) + ["price"]].merge(days[["d"]], how="cross")
    for col in SERIES_COLUMNS:
        long[col] = long[col].astype(str)
    out = join_prices(join_calendar(long.rename(columns={"price": "last_price"}), cal.drop(columns="date").assign(
        date=pd.to_datetime(cal["date"]))), prices)
    out = out.sort_values(["series_id", "date"]).reset_index(drop=True)
    # Price: the published price, else the last earlier price (same forward fill as the panel).
    filled = out["sell_price"].groupby(out["series_id"]).ffill()
    out["price"] = filled.fillna(out["last_price"])
    out["price_was_filled"] = out["sell_price"].isna() & out["price"].notna()
    out["units_sold"] = np.nan
    out["status"] = pd.NA
    out["is_launched"] = True
    out["store_zero_day"] = False
    out = out[list(PANEL_COLUMNS)]
    for col in TEXT_COLUMNS:
        out[col] = out[col].astype("string")
    # Same dtypes as the panel, so models see identical inputs.
    return out.astype({c: panel[c].dtype for c in PANEL_COLUMNS if c not in TEXT_COLUMNS and c != "units_sold"})


def load_calendar_and_prices(cfg: Config, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m5 = cfg.data.m5
    calendar = pd.read_csv(cfg.paths.raw_dir / m5.calendar_file)
    prices = pd.read_csv(cfg.paths.raw_dir / m5.prices_file)
    keys = panel[["store_id", "item_id"]].drop_duplicates().astype(str)
    prices = prices.merge(keys, on=["store_id", "item_id"], how="inner")
    return calendar, prices


def extend_panel(panel: pd.DataFrame, cfg: Config, until: pd.Timestamp) -> pd.DataFrame:
    """The panel plus sales-free rows up to `until` (the panel itself is not changed)."""
    if pd.Timestamp(until) <= panel["date"].max():
        return panel
    calendar, prices = load_calendar_and_prices(cfg, panel)
    extra = future_rows(panel, calendar, prices, until)
    return pd.concat([panel, extra], ignore_index=True).sort_values(["series_id", "date"]).reset_index(drop=True)
