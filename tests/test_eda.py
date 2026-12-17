"""EDA functions recover the effects planted in the synthetic fixture."""

from __future__ import annotations

import pandas as pd

from stocksense import eda


def test_trend_covers_each_store(panel: pd.DataFrame) -> None:
    res = eda.trend(panel)
    assert set(res.table["store_id"]) == {"CA_1", "TX_1", "WI_1"}
    assert all(s in res.finding for s in ("CA_1", "TX_1", "WI_1"))


def test_weekly_seasonality_finds_weekend_peak(panel: pd.DataFrame) -> None:
    res = eda.weekly_seasonality(panel)
    for _, g in res.table.groupby("cat_id"):
        idx = g.set_index("weekday")["index"]
        assert min(idx["Saturday"], idx["Sunday"]) > max(idx[d] for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"))
    assert "peaks on S" in res.finding


def test_yearly_seasonality_uses_complete_years_only(panel: pd.DataFrame) -> None:
    res = eda.yearly_seasonality(panel)
    assert len(res.table) == 3 * 12  # only 2012 is complete in the fixture
    assert "2012" in res.finding


def test_event_effects_detect_superbowl(panel: pd.DataFrame) -> None:
    res = eda.event_effects(panel)
    lifts = res.table.set_index("event_name")["mean_lift"]
    assert lifts["SuperBowl"] > 0.4
    assert abs(lifts["ValentinesDay"]) < 0.25
    assert "Christmas" not in lifts.index  # closure days are excluded
    assert "SuperBowl" in res.finding


def test_snap_effect_strongest_for_foods(panel: pd.DataFrame) -> None:
    res = eda.snap_effect(panel)
    assert res.table.iloc[0]["cat_id"] == "FOODS"
    assert res.table.iloc[0]["snap_lift"] > 0.1


def test_price_effects_show_discount_lift(panel: pd.DataFrame) -> None:
    res = eda.price_effects(panel)
    t = res.table.set_index(["cat_id", "price_bin"])["units_index"]
    for cat in ("FOODS", "HOBBIES", "HOUSEHOLD"):
        assert t[(cat, "<-10%")] > t[(cat, "within 2%")]
    assert "correlation" in res.finding


def test_zero_share_excludes_not_launched_days(panel: pd.DataFrame) -> None:
    res = eda.zero_sales_share(panel)
    late = res.table.set_index("series_id").loc["FOODS_1_002_CA_1"]
    assert late["not_launched_share"] > 0
    assert late["zero_share"] < 0.1  # pre-launch zeros are not counted
    assert "pre-launch" in res.finding


def test_store_zero_days_point_to_christmas(panel: pd.DataFrame) -> None:
    res = eda.store_zero_days(panel)
    assert set(res.table["date"].dt.strftime("%m-%d")) == {"12-25"}
    assert "12-25" in res.finding
