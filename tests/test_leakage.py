"""Changing every sale after the forecast date must not change features or forecasts,
and a deliberately leaky feature or model must be caught."""

from __future__ import annotations

import pandas as pd

from stocksense.config import Bucket, Config
from stocksense.evaluation.leakage import feature_leakage_check, forecast_leakage_check, perturb_sales_after
from stocksense.features.run import leaky_lag_1
from stocksense.models.baseline import SeasonalNaive


def test_perturbation_only_touches_launched_days_after_origin(panel: pd.DataFrame, fx_windows) -> None:
    origin = fx_windows[0].origin
    p = perturb_sales_after(panel, origin, seed=0)
    before = panel["date"] <= origin
    pd.testing.assert_series_equal(p.loc[before, "units_sold"], panel.loc[before, "units_sold"])
    after = ~before & panel["is_launched"]
    assert (p.loc[after, "units_sold"] != panel.loc[after, "units_sold"]).mean() > 0.99


def test_real_features_do_not_change_when_future_sales_change(panel, fx_cfg: Config, fx_events, fx_windows) -> None:
    results = feature_leakage_check(panel, fx_cfg, fx_events, fx_windows, seed=7)
    assert len(results) == len(fx_windows) * len(fx_cfg.forecast.buckets)
    assert all(r["test_rows"] > 0 and r["train_rows"] > 0 for r in results)
    assert [r for r in results if r["changed"]] == []


def test_leaky_lag_1_is_caught_in_every_window_and_bucket(panel, fx_cfg: Config, fx_events, fx_windows) -> None:
    results = feature_leakage_check(panel, fx_cfg, fx_events, fx_windows, seed=7, extra=leaky_lag_1)
    assert all(r["changed"] == ["LEAKY_sales_lag_1"] for r in results)


def test_unshifted_rolling_mean_is_caught(panel, fx_cfg: Config, fx_events, fx_windows) -> None:
    def leaky_roll(base: pd.DataFrame, bucket: Bucket) -> pd.DataFrame:
        g = base.groupby("series_id", sort=False)["y_obs"]
        return pd.DataFrame({"LEAKY_roll_mean_7_noshift": g.transform(lambda s: s.rolling(7, min_periods=1).mean())})

    results = feature_leakage_check(panel, fx_cfg, fx_events, fx_windows[:1], seed=7, extra=leaky_roll)
    assert all("LEAKY_roll_mean_7_noshift" in r["changed"] for r in results)


def test_lag_one_day_too_short_is_caught_only_in_its_bucket(panel, fx_cfg: Config, fx_events, fx_windows) -> None:
    """A lag of last_day - 1 leaks exactly one day per bucket: the check must still see it."""
    def lag_last_minus_one(base: pd.DataFrame, bucket: Bucket) -> pd.DataFrame:
        g = base.groupby("series_id", sort=False)["y_obs"]
        return pd.DataFrame({"LEAKY_lag_last_minus_1": g.shift(bucket.last_day - 1)})

    results = feature_leakage_check(panel, fx_cfg, fx_events, fx_windows[:1], seed=7, extra=lag_last_minus_one)
    assert all(r["changed"] == ["LEAKY_lag_last_minus_1"] for r in results)


def test_seasonal_naive_forecasts_do_not_change(panel, fx_cfg: Config, fx_windows) -> None:
    results = forecast_leakage_check(lambda _p: lambda: SeasonalNaive.from_config(fx_cfg), panel, fx_cfg, fx_windows, seed=3)
    assert all(r["changed"] == 0 and r["forecasts"] > 0 for r in results)


class _PeekingModel:
    """Deliberately leaky: built with the full panel, it forecasts the actual future sales."""

    name = "seasonal_naive"
    settings: dict = {}

    def __init__(self, full_panel: pd.DataFrame) -> None:
        self.full = full_panel

    def fit(self, train: pd.DataFrame) -> "_PeekingModel":
        self.origin = train["date"].max()
        return self

    def predict(self, horizon: int, future: pd.DataFrame) -> pd.DataFrame:
        dates = pd.date_range(self.origin + pd.Timedelta(days=1), periods=horizon)
        h = self.full[self.full["date"].isin(dates)][["series_id", "date", "units_sold"]]
        return h.fillna(0).rename(columns={"units_sold": "forecast"}).reset_index(drop=True)


def test_peeking_model_is_caught(panel, fx_cfg: Config, fx_windows) -> None:
    results = forecast_leakage_check(lambda p: lambda: _PeekingModel(p), panel, fx_cfg, fx_windows[:2], seed=3)
    assert all(r["changed"] > 0 for r in results)


def test_future_frame_has_no_sales(panel, fx_cfg: Config, fx_windows) -> None:
    from stocksense.models.base import SALES_DERIVED_COLUMNS, known_future

    w = fx_windows[0]
    fut = known_future(panel[(panel["date"] >= w.test_start) & (panel["date"] <= w.test_end)])
    assert not set(SALES_DERIVED_COLUMNS) & set(fut.columns)
