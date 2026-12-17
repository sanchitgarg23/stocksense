"""Per-bucket features: names, values, bucket boundaries, closures and launch handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import m5_synthetic as syn
from stocksense.config import Config
from stocksense.features.build import build_all, feature_names, missing_share

SERIES = "FOODS_1_001_CA_1"
LATE = f"{syn.LATE_LAUNCH[1]}_{syn.LATE_LAUNCH[0]}"


def _series(table: pd.DataFrame, sid: str = SERIES) -> pd.DataFrame:
    return table[table["series_id"] == sid].set_index("date")


def _y_obs(panel: pd.DataFrame, sid: str = SERIES) -> pd.Series:
    s = panel[panel["series_id"] == sid].set_index("date")["units_sold"].astype(float)
    return s.where(s.index.strftime("%m-%d") != "12-25")


def test_feature_list_per_bucket(fx_cfg: Config) -> None:
    names = {b.name: feature_names(b, fx_cfg) for b in fx_cfg.forecast.buckets}
    assert names["d01_07"][:11] == [
        "sales_lag_7", "sales_lag_14", "sales_lag_21", "sales_lag_28", "sales_lag_364",
        "sales_roll_mean_7d_shift7", "sales_roll_std_7d_shift7",
        "sales_roll_mean_28d_shift7", "sales_roll_std_28d_shift7",
        "sales_roll_mean_90d_shift7", "sales_roll_std_90d_shift7",
    ]
    assert names["d22_28"][:5] == ["sales_lag_28", "sales_lag_35", "sales_lag_42", "sales_lag_49", "sales_lag_364"]
    shared = names["d01_07"][11:]
    assert shared == [
        "day_of_week", "day_of_month", "week_of_year", "month",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2", "is_event",
        "days_to_next_event", "days_since_last_event", "snap",
        "price", "price_change_wow", "price_rel_trailing_90d",
        "item_id", "store_id", "cat_id", "days_since_launch", "launched_at_data_start",
    ]
    assert all(len(v) == 31 for v in names.values())
    assert all("price_was_filled" not in v and "sell_price" not in v for v in names.values())


def test_lags_read_the_right_day(panel: pd.DataFrame, fx_features: dict[str, pd.DataFrame]) -> None:
    t = _series(fx_features["d08_14"])
    y = _y_obs(panel)
    for d in pd.to_datetime(["2012-03-15", "2012-07-01", "2013-02-20"]):
        assert t.loc[d, "sales_lag_14"] == y[d - pd.Timedelta(days=14)]
        assert t.loc[d, "sales_lag_35"] == y[d - pd.Timedelta(days=35)]
        assert t.loc[d, "sales_lag_364"] == y[d - pd.Timedelta(days=364)]


def test_rolling_window_ends_min_lag_days_before_target(panel: pd.DataFrame, fx_features: dict[str, pd.DataFrame]) -> None:
    t = _series(fx_features["d15_21"])
    y = _y_obs(panel)
    d = pd.Timestamp("2012-09-10")
    window = y[d - pd.Timedelta(days=21 + 27): d - pd.Timedelta(days=21)]
    assert len(window) == 28
    assert t.loc[d, "sales_roll_mean_28d_shift21"] == pytest.approx(window.mean())
    assert t.loc[d, "sales_roll_std_28d_shift21"] == pytest.approx(window.std())


@pytest.mark.parametrize(("day", "bucket"), [(1, "d01_07"), (7, "d01_07"), (8, "d08_14"), (14, "d08_14"),
                                             (15, "d15_21"), (21, "d15_21"), (22, "d22_28"), (28, "d22_28")])
def test_bucket_boundaries(fx_cfg: Config, day: int, bucket: str) -> None:
    assert fx_cfg.forecast.bucket_for(day).name == bucket


@pytest.mark.parametrize("day", [0, 29])
def test_days_outside_horizon_have_no_bucket(fx_cfg: Config, day: int) -> None:
    with pytest.raises(ValueError):
        fx_cfg.forecast.bucket_for(day)


def test_last_day_of_each_bucket_reads_exactly_the_origin(panel: pd.DataFrame, fx_cfg: Config,
                                                           fx_features: dict[str, pd.DataFrame], fx_windows) -> None:
    """The tightest case: day last_day of a bucket uses the origin's own sales, never later."""
    origin = fx_windows[0].origin
    y = _y_obs(panel)
    for b in fx_cfg.forecast.buckets:
        t = _series(fx_features[b.name])
        target = origin + pd.Timedelta(days=b.last_day)
        assert t.loc[target, f"sales_lag_{b.min_lag_days}"] == y[origin]
        one_past = origin + pd.Timedelta(days=b.last_day + 1)  # would be the next bucket's day
        assert t.loc[one_past, f"sales_lag_{b.min_lag_days}"] == y[origin + pd.Timedelta(days=1)]


def test_closure_days_are_missing_in_inputs_and_targets(panel: pd.DataFrame, fx_features: dict[str, pd.DataFrame]) -> None:
    xmas = pd.Timestamp("2011-12-25")
    t1 = _series(fx_features["d01_07"])
    assert bool(t1.loc[xmas, "is_closure"]) and np.isnan(t1.loc[xmas, "target"])
    assert t1.loc[xmas, "actual"] == 0  # recorded sales kept for scoring
    assert np.isnan(t1.loc[xmas + pd.Timedelta(days=7), "sales_lag_7"])
    assert np.isnan(t1.loc[xmas + pd.Timedelta(days=364), "sales_lag_364"])
    # A 7-day window containing Christmas averages the other 6 days only.
    d = xmas + pd.Timedelta(days=10)
    y = panel[panel["series_id"] == SERIES].set_index("date")["units_sold"]
    others = y[d - pd.Timedelta(days=13): d - pd.Timedelta(days=7)].drop(xmas)
    assert len(others) == 6
    assert t1.loc[d, "sales_roll_mean_7d_shift7"] == pytest.approx(others.mean())


def test_panel_is_not_modified(panel: pd.DataFrame, fx_cfg: Config, fx_events: pd.DatetimeIndex) -> None:
    before = panel.copy()
    build_all(panel, fx_cfg, fx_events)
    pd.testing.assert_frame_equal(panel, before)
    assert (panel.loc[panel["date"] == pd.Timestamp("2011-12-25"), "units_sold"] == 0).all()


def test_launch_handling(fx_features: dict[str, pd.DataFrame]) -> None:
    t = _series(fx_features["d01_07"], LATE)
    launch = syn.START + pd.Timedelta(days=7 * (syn.LAUNCH_INDEX // 7))
    pre = t[t.index < launch]
    assert pre["target"].isna().all() and pre["days_since_launch"].isna().all() and not pre["is_launched"].any()
    assert t.loc[launch, "days_since_launch"] == 0
    assert t.loc[launch + pd.Timedelta(days=30), "days_since_launch"] == 30
    assert np.isnan(t.loc[launch + pd.Timedelta(days=3), "sales_lag_7"])  # lag reads a pre-launch day
    assert (t["launched_at_data_start"] == 0).all()
    assert (_series(fx_features["d01_07"])["launched_at_data_start"] == 1).all()


def test_price_features_use_only_current_and_past_prices(fx_features: dict[str, pd.DataFrame]) -> None:
    t = _series(fx_features["d01_07"])
    base = syn.base_price("FOODS_1_001")
    first_discount_day = syn.START + pd.Timedelta(days=7 * 5)  # week index 5 is discounted
    assert t.loc[first_discount_day, "price"] == pytest.approx(round(base * syn.DISCOUNT, 2))
    assert t.loc[first_discount_day, "price_change_wow"] == pytest.approx(round(base * syn.DISCOUNT, 2) / base - 1)
    assert np.isnan(t.iloc[0]["price_rel_trailing_90d"])  # no trailing prices on the first day
    assert t.iloc[1]["price_rel_trailing_90d"] == pytest.approx(1.0)


def test_event_distances(fx_features: dict[str, pd.DataFrame]) -> None:
    t = _series(fx_features["d01_07"])
    sb = pd.Timestamp(syn.SUPERBOWL_DATES[1])
    assert t.loc[sb, "days_to_next_event"] == 0 and t.loc[sb, "days_since_last_event"] == 0
    assert t.loc[sb - pd.Timedelta(days=1), "days_to_next_event"] == 1
    assert t.loc[sb + pd.Timedelta(days=2), "days_since_last_event"] == 2
    assert t.loc[sb, "event_name_1"] == "SuperBowl"


def test_missing_share_reported_for_every_feature(fx_cfg: Config, fx_features: dict[str, pd.DataFrame]) -> None:
    for b in fx_cfg.forecast.buckets:
        shares = missing_share(fx_features[b.name], feature_names(b, fx_cfg))
        assert set(shares) == set(feature_names(b, fx_cfg))
        assert all(0.0 <= v <= 1.0 for v in shares.values())
        assert shares["day_of_week"] == 0.0
