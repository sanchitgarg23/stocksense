"""Per-bucket feature tables for the direct, bucketed forecasting strategy.

One table per horizon bucket, one row per series per day. A row's features
describe its *target date* t. For bucket b with minimum lag m (m >= the
bucket's last day), every sales-derived feature reads only days <= t - m.
For a forecast made at origin o for t = o + h with h in the bucket, that is
<= o, so the same table serves training (t <= o) and forecasting (t > o)
without leakage.

Sales inputs treat closure days and pre-launch days as missing. Price,
calendar, event and SNAP features use values dated t itself: future prices
and events are assumed known in advance (documented in docs/modelling.md).
Prices never use a full-history statistic. `price_was_filled` is not used.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from stocksense.config import Bucket, Config, bucket_rolling_shift, bucket_sales_lags
from stocksense.features.closures import is_closure, observed_sales

KEY_COLS: tuple[str, ...] = ("series_id", "date")
META_COLS: tuple[str, ...] = ("store_id", "cat_id", "is_launched", "is_closure", "target", "actual")
CALENDAR_FEATURES: tuple[str, ...] = ("day_of_week", "day_of_month", "week_of_year", "month")
EVENT_FEATURES: tuple[str, ...] = (
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "is_event", "days_to_next_event", "days_since_last_event",
)
PRICE_FEATURES_FMT: tuple[str, ...] = ("price", "price_change_wow", "price_rel_trailing_{n}d")
ID_FEATURES: tuple[str, ...] = ("item_id", "store_id", "cat_id", "days_since_launch", "launched_at_data_start")
CATEGORICAL: tuple[str, ...] = (
    "item_id", "store_id", "cat_id", "event_name_1", "event_type_1", "event_name_2", "event_type_2",
)

ExtraFeatures = Callable[[pd.DataFrame, Bucket], pd.DataFrame]


def sales_lag_names(bucket: Bucket, cfg: Config) -> list[str]:
    return [f"sales_lag_{lag}" for lag in bucket_sales_lags(bucket, cfg.features)]


def rolling_names(bucket: Bucket, cfg: Config) -> list[str]:
    s = bucket_rolling_shift(bucket)
    return [f"sales_roll_{stat}_{w}d_shift{s}" for w in cfg.features.rolling.windows_days for stat in cfg.features.rolling.stats]


def price_names(cfg: Config) -> list[str]:
    return [n.format(n=cfg.features.price_trailing_days) for n in PRICE_FEATURES_FMT]


def feature_names(bucket: Bucket, cfg: Config) -> list[str]:
    """Model input columns for a bucket, in a fixed order."""
    return (
        sales_lag_names(bucket, cfg)
        + rolling_names(bucket, cfg)
        + list(CALENDAR_FEATURES)
        + list(EVENT_FEATURES)
        + ["snap"]
        + price_names(cfg)
        + list(ID_FEATURES)
    )


def event_dates_from_calendar(calendar: pd.DataFrame) -> pd.DatetimeIndex:
    has_event = calendar["event_name_1"].notna() | calendar["event_name_2"].notna()
    return pd.DatetimeIndex(pd.to_datetime(calendar.loc[has_event, "date"])).sort_values().unique()


def load_event_dates(cfg: Config) -> pd.DatetimeIndex:
    """Event dates from the raw calendar, which runs past the last sales date."""
    cal = pd.read_csv(cfg.paths.raw_dir / cfg.data.m5.calendar_file, usecols=["date", "event_name_1", "event_name_2"])
    return event_dates_from_calendar(cal)


def _event_distances(dates: pd.Series, event_dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    uniq = pd.DatetimeIndex(dates.unique()).sort_values()
    ev = event_dates.values
    nxt = np.searchsorted(ev, uniq.values, side="left")
    prv = np.searchsorted(ev, uniq.values, side="right") - 1
    day = np.timedelta64(1, "D")
    to_next = np.where(nxt < len(ev), (ev[np.minimum(nxt, len(ev) - 1)] - uniq.values) / day, np.nan)
    since_last = np.where(prv >= 0, (uniq.values - ev[np.maximum(prv, 0)]) / day, np.nan)
    to_map = pd.Series(to_next, index=uniq)
    since_map = pd.Series(since_last, index=uniq)
    return dates.map(to_map).to_numpy(), dates.map(since_map).to_numpy()


def _check_grid(panel: pd.DataFrame) -> None:
    counts = panel.groupby("series_id")["date"].agg(["min", "max", "count"])
    span = (counts["max"] - counts["min"]).dt.days + 1
    if not (span == counts["count"]).all() or counts["min"].nunique() != 1 or counts["max"].nunique() != 1:
        raise ValueError("Panel must be a complete daily grid with the same dates for every series")


def prepare(panel: pd.DataFrame, cfg: Config, event_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Bucket-independent columns: sorted keys, meta, observed sales, calendar, events, prices, ids.

    Does not modify `panel`.
    """
    _check_grid(panel)
    df = panel.sort_values(["series_id", "date"]).reset_index(drop=True)
    md = cfg.closures.month_days
    base = pd.DataFrame(
        {
            "series_id": df["series_id"].astype(str),
            "date": df["date"],
            "store_id": df["store_id"].astype(str),
            "cat_id": df["cat_id"].astype(str),
            "is_launched": df["is_launched"].astype(bool),
            "is_closure": is_closure(df["date"], md),
        }
    )
    y_obs = observed_sales(df, md)
    base["y_obs"] = y_obs.to_numpy()
    base["target"] = base["y_obs"]  # NaN on closure and pre-launch days
    base["actual"] = df["units_sold"].to_numpy()  # recorded sales; NaN before launch

    dates = df["date"]
    base["day_of_week"] = dates.dt.dayofweek.astype("int8")
    base["day_of_month"] = dates.dt.day.astype("int8")
    base["week_of_year"] = dates.dt.isocalendar().week.astype("int8").to_numpy()
    base["month"] = dates.dt.month.astype("int8")

    for col in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        base[col] = df[col].astype(object).where(df[col].notna(), None)
    base["is_event"] = df["is_event"].astype("int8")
    base["days_to_next_event"], base["days_since_last_event"] = _event_distances(dates, event_dates)
    base["snap"] = df["snap"].astype("int8")

    g = base.groupby("series_id", sort=False)
    sell = df["sell_price"].astype("float64")
    base["price"] = sell.to_numpy()
    base["price_change_wow"] = (sell / sell.groupby(df["series_id"]).shift(7) - 1).to_numpy()
    n = cfg.features.price_trailing_days
    trailing = sell.groupby(df["series_id"]).transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
    base[f"price_rel_trailing_{n}d"] = (sell / trailing).to_numpy()

    base["item_id"] = df["item_id"].astype(str)
    launch = df["launch_date"]
    base["days_since_launch"] = np.where(base["is_launched"], (dates - launch).dt.days, np.nan)
    data_start = dates.min()
    base["launched_at_data_start"] = (launch == data_start).astype("int8").to_numpy()

    # Unshifted rolling stats of observed sales (window ends on t); buckets shift them.
    r = cfg.features.rolling
    for w in r.windows_days:
        for stat in r.stats:
            base[f"_roll_{stat}_{w}"] = g["y_obs"].transform(
                lambda s, w=w, stat=stat: getattr(s.rolling(w, min_periods=r.min_periods[stat]), stat)()
            )
    return base


def bucket_table(base: pd.DataFrame, bucket: Bucket, cfg: Config, extra: ExtraFeatures | None = None) -> pd.DataFrame:
    """Feature table for one bucket from `prepare()` output."""
    g = base.groupby("series_id", sort=False)
    out = base[list(KEY_COLS) + list(META_COLS)].copy()
    for lag, name in zip(bucket_sales_lags(bucket, cfg.features), sales_lag_names(bucket, cfg)):
        out[name] = g["y_obs"].shift(lag)
    s = bucket_rolling_shift(bucket)
    names = iter(rolling_names(bucket, cfg))
    for w in cfg.features.rolling.windows_days:
        for stat in cfg.features.rolling.stats:
            out[next(names)] = g[f"_roll_{stat}_{w}"].shift(s)
    for col in list(CALENDAR_FEATURES) + list(EVENT_FEATURES) + ["snap"] + price_names(cfg) + list(ID_FEATURES):
        if col not in out.columns:  # store_id and cat_id are already there as meta columns
            out[col] = base[col]
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col], categories=sorted(base[col].dropna().unique()))
    if extra is not None:
        added = extra(base, bucket)
        for col in added.columns:
            out[col] = added[col].to_numpy()
    return out


def build_all(
    panel: pd.DataFrame,
    cfg: Config,
    event_dates: pd.DatetimeIndex,
    extra: ExtraFeatures | None = None,
) -> dict[str, pd.DataFrame]:
    """Feature tables for every bucket, keyed by bucket name."""
    base = prepare(panel, cfg, event_dates)
    return {b.name: bucket_table(base, b, cfg, extra) for b in cfg.forecast.buckets}


def missing_share(table: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Share of missing values per column over launched, non-closure rows (the training rows)."""
    rows = table[table["is_launched"] & ~table["is_closure"]]
    return {c: float(rows[c].isna().mean()) for c in columns}
