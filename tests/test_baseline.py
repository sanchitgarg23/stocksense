"""Seasonal-naive forecasts, closure and launch handling in the backtest, the
reporting-window lock, and the selection rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stocksense.config import Config
from stocksense.evaluation.backtest import ReportingWindowLocked, metric_tables, run_backtest, window_scales
from stocksense.evaluation.folds import ROLE_REPORTING, ROLE_TUNING, Window
from stocksense.evaluation.selection import select_model
from stocksense.models.baseline import SeasonalNaive

ORIGIN = pd.Timestamp("2015-12-20")


def _tiny_panel() -> pd.DataFrame:
    """A: launched throughout, units = day number. B: launches 2015-12-30."""
    dates = pd.date_range("2015-10-01", "2016-01-31")
    frames = []
    for sid, launch in (("A", dates[0]), ("B", pd.Timestamp("2015-12-30"))):
        n = np.arange(1, len(dates) + 1, dtype=float)
        launched = dates >= launch
        frames.append(pd.DataFrame({
            "series_id": sid, "store_id": "S", "cat_id": "C", "date": dates,
            "units_sold": np.where(launched, n, np.nan), "is_launched": launched,
        }))
    return pd.concat(frames, ignore_index=True)


def _window(number: int, role: str, origin: pd.Timestamp = ORIGIN) -> Window:
    return Window(number, role, origin, origin + pd.Timedelta(days=1), origin + pd.Timedelta(days=28))


def test_repeats_last_seven_known_days(fx_cfg: Config) -> None:
    p = _tiny_panel()
    fc = SeasonalNaive(7, 52, ()).fit(p[p["date"] <= ORIGIN]).predict(28)
    a = fc[fc.series_id == "A"].set_index("date")["forecast"]
    y = p[p.series_id == "A"].set_index("date")["units_sold"]
    last7 = y[ORIGIN - pd.Timedelta(days=6): ORIGIN].to_numpy()
    assert np.array_equal(a.to_numpy(), np.tile(last7, 4))
    assert len(fc) == 2 * 28


def test_missing_day_falls_back_to_same_weekday_a_week_earlier() -> None:
    p = _tiny_panel()
    origin = pd.Timestamp("2015-12-27")  # 12-25 (closure) is in the last 7 days
    fc = SeasonalNaive(7, 52, ("12-25",)).fit(p[p["date"] <= origin]).predict(7).set_index(["series_id", "date"])["forecast"]
    y = p[p.series_id == "A"].set_index("date")["units_sold"]
    # Slot for 12-25 maps to forecast day 2016-01-01; it uses 12-18 instead.
    assert fc[("A", pd.Timestamp("2016-01-01"))] == y[pd.Timestamp("2015-12-18")]
    assert fc[("A", pd.Timestamp("2015-12-31"))] == y[pd.Timestamp("2015-12-24")]


def test_no_known_history_forecasts_zero() -> None:
    p = _tiny_panel()
    fc = SeasonalNaive(7, 52, ()).fit(p[p["date"] <= ORIGIN]).predict(28)
    assert (fc.loc[fc.series_id == "B", "forecast"] == 0).all()  # B not launched by the origin


def test_backtest_forces_zero_on_closure_and_still_scores_it(fx_cfg: Config) -> None:
    p = _tiny_panel()
    scored = run_backtest(lambda: SeasonalNaive(7, 52, fx_cfg.closures.month_days), p, fx_cfg, [_window(1, ROLE_TUNING)]).scored
    xmas = scored[scored["date"] == pd.Timestamp("2015-12-25")]
    assert len(xmas) == 1 and xmas["is_closure"].all()  # A only: B not launched yet
    assert (xmas["forecast"] == 0).all() and (xmas["actual"] > 0).all()


def test_backtest_excludes_not_launched_days(fx_cfg: Config) -> None:
    scored = run_backtest(lambda: SeasonalNaive(7, 52, ()), _tiny_panel(), fx_cfg, [_window(1, ROLE_TUNING)]).scored
    b = scored[scored.series_id == "B"]
    assert b["date"].min() == pd.Timestamp("2015-12-30")
    assert len(scored[scored.series_id == "A"]) == 28
    assert scored["actual"].notna().all()


def test_backtest_adds_horizon_day_and_bucket(fx_cfg: Config) -> None:
    scored = run_backtest(lambda: SeasonalNaive(7, 52, ()), _tiny_panel(), fx_cfg, [_window(1, ROLE_TUNING)]).scored
    a = scored[scored.series_id == "A"].set_index("horizon_day")
    assert a.loc[1, "bucket"] == "d01_07" and a.loc[7, "bucket"] == "d01_07"
    assert a.loc[8, "bucket"] == "d08_14" and a.loc[28, "bucket"] == "d22_28"


def test_reporting_windows_locked_for_other_models(fx_cfg: Config) -> None:
    class Other(SeasonalNaive):
        name = "xgboost"

    with pytest.raises(ReportingWindowLocked, match="reporting windows \\[4\\]"):
        run_backtest(lambda: Other(7, 52, ()), _tiny_panel(), fx_cfg, [_window(4, ROLE_REPORTING)])
    run_backtest(lambda: Other(7, 52, ()), _tiny_panel(), fx_cfg, [_window(1, ROLE_TUNING)])  # tuning windows are fine


def test_metric_tables_have_periods_with_and_without_window_1(panel, fx_cfg: Config, fx_windows) -> None:
    scored = run_backtest(lambda: SeasonalNaive.from_config(fx_cfg), panel, fx_cfg, fx_windows).scored
    tables = metric_tables(scored, window_scales(panel, fx_cfg, fx_windows), fx_cfg)
    assert list(tables["by_window"]["window"]) == [1, 2, 3, 4, 5, 6]
    assert list(tables["overall"]["period"]) == ["tuning (W1-3)", "tuning excl. W1 (W2-3)", "reporting (W4-6)"]
    assert set(tables["bucket"]["bucket"]) == {"d01_07", "d08_14", "d15_21", "d22_28"}
    assert set(tables["category"]["cat_id"]) == {"FOODS", "HOBBIES", "HOUSEHOLD"}
    assert tables["by_window"]["n_pairs_no_scale"].sum() == 0


def _cands(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["model", "mean_rmsse", "wape", "bias"])


def test_selection_lowest_rmsse(fx_cfg: Config) -> None:
    r = select_model(_cands([("a", 0.90, 0.30, 0.0), ("b", 0.80, 0.40, 0.0)]), fx_cfg.evaluation.selection, 0.05)
    assert r.chosen == "b"


def test_selection_within_one_percent_goes_to_lower_wape(fx_cfg: Config) -> None:
    rows = [("a", 1.000, 0.40, 0.0), ("b", 1.009, 0.30, 0.0), ("c", 1.011, 0.10, 0.0)]
    r = select_model(_cands(rows), fx_cfg.evaluation.selection, 0.05)
    assert r.chosen == "b"  # within 1% of a with lower WAPE; c is outside 1%
    assert list(r.table.set_index("model")["within_tolerance"]) == [True, True, False]


def test_selection_flags_bias_above_five_percent(fx_cfg: Config) -> None:
    r = select_model(_cands([("a", 1.0, 0.3, -0.051), ("b", 1.2, 0.3, 0.05)]), fx_cfg.evaluation.selection, 0.05)
    flags = r.table.set_index("model")["bias_flag"]
    assert bool(flags["a"]) and not bool(flags["b"])
    assert r.chosen == "a"  # flagged, not excluded
