"""Load the Kaggle M5 files, choose series, and build a long daily panel.

Panel columns (one row per series per day):

- ids: series_id, item_id, dept_id, cat_id, store_id, state_id
- calendar: date, d, wm_yr_wk, weekday, wday, month, year,
  event_name_1, event_type_1, event_name_2, event_type_2, is_event, snap
- prices: sell_price (as published, NaN when absent), price (sell_price
  forward-filled within the series after launch, past values only),
  price_was_filled (True where price came from forward-filling)
- target: units_sold (NaN before launch), status
  ('not_launched' | 'zero_sales' | 'sold'), is_launched, launch_date
- store_zero_day: every launched series in the store sold zero that day
  (usually a closure such as Christmas, not zero demand)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SALES_ID_COLS: tuple[str, ...] = ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id")
CALENDAR_KEEP_COLS: tuple[str, ...] = (
    "date",
    "d",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
)
PRICE_KEY_COLS: tuple[str, ...] = ("store_id", "item_id", "wm_yr_wk")
STATUS_NOT_LAUNCHED = "not_launched"
STATUS_ZERO = "zero_sales"
STATUS_SOLD = "sold"
_SALES_CHUNK_ROWS = 5_000  # wide rows (~1,950 columns each)
_PRICE_CHUNK_ROWS = 1_000_000


@dataclass(frozen=True)
class M5Raw:
    """Raw M5 tables, already restricted to the configured stores."""

    sales: pd.DataFrame  # wide: id columns + d_1..d_N
    calendar: pd.DataFrame
    prices: pd.DataFrame
    sales_file: Path

    @property
    def day_cols(self) -> list[str]:
        return [c for c in self.sales.columns if c.startswith("d_")]


def find_sales_file(raw_dir: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        path = raw_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No M5 sales file found in {raw_dir}. Expected one of: {', '.join(candidates)}. "
        "Download the Kaggle 'M5 Forecasting - Accuracy' data and unzip it there."
    )


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing M5 file: {path}")
    return path


def _read_filtered(
    path: Path,
    column: str,
    keep: tuple[str, ...],
    chunk_rows: int,
    dtype: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Read a large CSV in chunks, keeping rows whose `column` is in `keep`."""
    parts = [chunk[chunk[column].isin(keep)] for chunk in pd.read_csv(path, chunksize=chunk_rows, dtype=dtype)]
    return pd.concat(parts, ignore_index=True)


def load_raw(raw_dir: Path, sales_files: tuple[str, ...], calendar_file: str, prices_file: str, stores: tuple[str, ...]) -> M5Raw:
    """Load sales, calendar and prices, keeping only the given stores."""
    sales_path = find_sales_file(raw_dir, sales_files)
    header = pd.read_csv(sales_path, nrows=0).columns
    missing_ids = [c for c in SALES_ID_COLS if c not in header]
    if missing_ids:
        raise ValueError(f"{sales_path.name} is missing columns: {missing_ids}")
    # float32 holds integer counts exactly and lets NaN through for validation.
    sales_dtype = {c: "float32" for c in header if c.startswith("d_")}
    sales_dtype.update({c: "string" for c in SALES_ID_COLS})
    sales = _read_filtered(sales_path, "store_id", stores, _SALES_CHUNK_ROWS, dtype=sales_dtype)

    calendar = pd.read_csv(_require_file(raw_dir / calendar_file), parse_dates=["date"])
    missing_cal = [c for c in CALENDAR_KEEP_COLS if c not in calendar.columns]
    if missing_cal:
        raise ValueError(f"{calendar_file} is missing columns: {missing_cal}")

    prices = _read_filtered(
        _require_file(raw_dir / prices_file),
        "store_id",
        stores,
        _PRICE_CHUNK_ROWS,
        dtype={"store_id": "string", "item_id": "string", "wm_yr_wk": "int64", "sell_price": "float64"},
    )
    for frame in (sales, prices):
        for col in frame.columns:
            if str(frame[col].dtype) == "string":
                frame[col] = frame[col].astype(object)
    return M5Raw(sales=sales, calendar=calendar, prices=prices, sales_file=sales_path)


def day_to_date(calendar: pd.DataFrame) -> pd.Series:
    """Map M5 day labels (d_1, d_2, ...) to dates."""
    return pd.Series(calendar["date"].to_numpy(), index=calendar["d"].to_numpy())


def sales_date_range(raw: M5Raw) -> tuple[pd.Timestamp, pd.Timestamp]:
    dates = day_to_date(raw.calendar).reindex(raw.day_cols)
    if dates.isna().any():
        missing = dates[dates.isna()].index.tolist()[:5]
        raise ValueError(f"Sales day columns not found in calendar, e.g. {missing}")
    return pd.Timestamp(dates.iloc[0]), pd.Timestamp(dates.iloc[-1])


def select_series(
    raw: M5Raw,
    stores: tuple[str, ...],
    categories: tuple[str, ...],
    top_n: int,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Top `top_n` items by units sold per store and category, using days <= cutoff only.

    Ties break on item_id so the result is deterministic. Returns columns
    store_id, cat_id, item_id, rank, units_before_cutoff, ranking_cutoff.
    """
    dates = day_to_date(raw.calendar).reindex(raw.day_cols)
    rank_cols = [d for d, dt in dates.items() if dt <= cutoff]
    if not rank_cols:
        raise ValueError(f"No sales days on or before ranking cutoff {cutoff.date()}")

    sales = raw.sales[raw.sales["store_id"].isin(stores) & raw.sales["cat_id"].isin(categories)]
    volume = sales[["store_id", "cat_id", "item_id"]].copy()
    volume["units_before_cutoff"] = sales[rank_cols].astype("float64").sum(axis=1).to_numpy()
    volume = volume[volume["units_before_cutoff"] > 0]
    volume = volume.sort_values(
        ["store_id", "cat_id", "units_before_cutoff", "item_id"], ascending=[True, True, False, True]
    )
    volume["rank"] = volume.groupby(["store_id", "cat_id"]).cumcount() + 1
    selected = volume[volume["rank"] <= top_n].reset_index(drop=True)

    counts = selected.groupby(["store_id", "cat_id"]).size()
    short = [
        f"{s}/{c}: {int(counts.get((s, c), 0))}"
        for s in stores
        for c in categories
        if counts.get((s, c), 0) < top_n
    ]
    if short:
        raise ValueError(f"Fewer than {top_n} items with sales before the cutoff for: {', '.join(short)}")
    selected["ranking_cutoff"] = cutoff
    return selected[["store_id", "cat_id", "item_id", "rank", "units_before_cutoff", "ranking_cutoff"]]


def to_long(raw: M5Raw, selection: pd.DataFrame) -> pd.DataFrame:
    """Melt the selected wide sales rows into one row per series per day."""
    keys = selection[["store_id", "item_id"]]
    wide = raw.sales.merge(keys, on=["store_id", "item_id"], how="inner")
    long = wide.melt(id_vars=list(SALES_ID_COLS), value_vars=raw.day_cols, var_name="d", value_name="units_sold")
    long["units_sold"] = long["units_sold"].astype("float64")
    long["series_id"] = long["item_id"] + "_" + long["store_id"]
    return long.drop(columns=["id"])


def join_calendar(long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Add dates, Walmart week, calendar fields, events and the state's SNAP flag."""
    states = sorted(long["state_id"].unique())
    snap_cols = [f"snap_{s}" for s in states]
    missing = [c for c in snap_cols if c not in calendar.columns]
    if missing:
        raise ValueError(f"Calendar is missing SNAP columns: {missing}")
    cal = calendar[list(CALENDAR_KEEP_COLS) + snap_cols]
    out = long.merge(cal, on="d", how="left", validate="many_to_one")
    if out["date"].isna().any():
        raise ValueError("Some sales days have no calendar row")

    snap = np.zeros(len(out), dtype=bool)
    for state in states:
        mask = (out["state_id"] == state).to_numpy()
        snap[mask] = out.loc[mask, f"snap_{state}"].astype(bool).to_numpy()
    out["snap"] = snap
    out["is_event"] = out["event_name_1"].notna() | out["event_name_2"].notna()
    return out.drop(columns=snap_cols)


def join_prices(panel: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Add the weekly sell price. Absent prices stay NaN here."""
    out = panel.merge(
        prices[list(PRICE_KEY_COLS) + ["sell_price"]],
        on=list(PRICE_KEY_COLS),
        how="left",
        validate="many_to_one",
    )
    if len(out) != len(panel):
        raise ValueError("Price join changed the number of rows")
    return out


def add_launch_status(panel: pd.DataFrame) -> pd.DataFrame:
    """Separate 'not yet launched' from 'zero sales'.

    A series launches on the earlier of its first priced day and its first
    day with sales. In M5 an item has no price row before it is stocked, so
    the leading zeros before launch are not observations of zero demand.
    Their units_sold is set to NaN.
    """
    out = panel.sort_values(["series_id", "date"]).reset_index(drop=True)
    first_price = out["date"].where(out["sell_price"].notna()).groupby(out["series_id"]).transform("min")
    first_sale = out["date"].where(out["units_sold"] > 0).groupby(out["series_id"]).transform("min")
    out["launch_date"] = pd.concat([first_price, first_sale], axis=1).min(axis=1)
    out["is_launched"] = out["launch_date"].notna() & (out["date"] >= out["launch_date"])
    out["first_price_date"] = first_price
    out["first_sale_date"] = first_sale

    out["status"] = np.where(
        ~out["is_launched"],
        STATUS_NOT_LAUNCHED,
        np.where(out["units_sold"] > 0, STATUS_SOLD, STATUS_ZERO),
    )
    out.loc[~out["is_launched"], "units_sold"] = np.nan

    # Forward-fill uses only earlier days of the same series: no leakage.
    launched_price = out["sell_price"].where(out["is_launched"])
    out["price"] = launched_price.groupby(out["series_id"]).ffill()
    out["price_was_filled"] = out["is_launched"] & out["sell_price"].isna() & out["price"].notna()
    return out


def price_gap_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Per series: longest run of consecutive launched days with no published price.

    Columns: series_id, longest_gap_days, missing_price_days, filled_days.
    A gap counts whether or not it could be forward-filled (a gap at the start
    of a series has no earlier price to fill from).
    """
    df = panel[["series_id", "date", "is_launched", "sell_price", "price_was_filled"]].sort_values(["series_id", "date"])
    missing = df["is_launched"] & df["sell_price"].isna()
    run_id = (missing != missing.groupby(df["series_id"]).shift()).cumsum()
    run_lengths = missing[missing].groupby([df.loc[missing, "series_id"], run_id[missing]]).size()
    longest = run_lengths.groupby(level=0).max() if len(run_lengths) else pd.Series(dtype="int64")
    out = pd.DataFrame(
        {
            "missing_price_days": missing.groupby(df["series_id"]).sum(),
            "filled_days": df["price_was_filled"].groupby(df["series_id"]).sum(),
        }
    )
    out["longest_gap_days"] = longest.reindex(out.index).fillna(0)
    out = out.astype("int64").reset_index().rename(columns={"index": "series_id"})
    return out[["series_id", "longest_gap_days", "missing_price_days", "filled_days"]]


def flag_store_zero_days(panel: pd.DataFrame) -> pd.DataFrame:
    """Mark days on which every launched series in a store sold nothing."""
    launched = panel[panel["is_launched"]]
    store_day = launched.groupby(["store_id", "date"])["units_sold"].sum()
    zero_days = store_day[store_day == 0].index
    flags = pd.Series(True, index=zero_days, name="store_zero_day")
    out = panel.join(flags, on=["store_id", "date"])
    out["store_zero_day"] = out["store_zero_day"].eq(True)
    return out


PANEL_COLUMNS: tuple[str, ...] = (
    "series_id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "date",
    "d",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "is_event",
    "snap",
    "sell_price",
    "price",
    "price_was_filled",
    "units_sold",
    "status",
    "is_launched",
    "launch_date",
    "first_price_date",
    "first_sale_date",
    "store_zero_day",
)


TEXT_COLUMNS: tuple[str, ...] = (
    "series_id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "d",
    "weekday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "status",
)


def build_long_panel(raw: M5Raw, selection: pd.DataFrame) -> pd.DataFrame:
    """Selected series -> long format -> calendar -> prices -> launch status -> store zero days."""
    panel = to_long(raw, selection)
    panel = join_calendar(panel, raw.calendar)
    panel = join_prices(panel, raw.prices)
    panel = add_launch_status(panel)
    panel = flag_store_zero_days(panel)
    panel = panel[list(PANEL_COLUMNS)].sort_values(["series_id", "date"]).reset_index(drop=True)
    # One text dtype with one missing marker (pd.NA), so parquet round-trips exactly.
    for col in TEXT_COLUMNS:
        panel[col] = panel[col].astype("string")
    return panel
