"""Changing every sale after the forecast date must not change features or forecasts,
and a deliberately leaky feature or model must be caught."""

from __future__ import annotations

import pandas as pd

from stocksense.config import Bucket, Config
from stocksense.evaluation.backtest import run_backtest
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
    results = forecast_leakage_check(SeasonalNaive.from_config(fx_cfg), panel, fx_cfg, fx_windows, seed=3)
    assert all(r["changed"] == 0 and r["forecasts"] > 0 for r in results)


class _PeekingModel:
    """Deliberately leaky: forecasts tomorrow's actual sales if it can see them."""

    name = "seasonal_naive"

    def forecast(self, history: pd.DataFrame, origin: pd.Timestamp, horizon_days: int) -> pd.DataFrame:
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon_days)
        h = history[history["date"].isin(dates)][["series_id", "date", "units_sold"]]
        grid = pd.MultiIndex.from_product([sorted(history["series_id"].unique()), dates], names=["series_id", "date"])
        out = h.set_index(["series_id", "date"]).reindex(grid).fillna(0).reset_index()
        return out.rename(columns={"units_sold": "forecast"})


def test_peeking_model_is_caught(panel, fx_cfg: Config, fx_windows) -> None:
    results = forecast_leakage_check(_PeekingModel(), panel, fx_cfg, fx_windows[:2], seed=3)
    assert all(r["changed"] > 0 for r in results)


def test_backtest_only_hands_the_model_history_up_to_origin(panel, fx_cfg: Config, fx_windows) -> None:
    scored = run_backtest(_PeekingModel(), panel, fx_cfg, fx_windows[:1])
    assert (scored["forecast"] == 0).all()  # it saw nothing to copy
