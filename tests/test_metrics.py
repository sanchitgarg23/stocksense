"""Every metric against a small hand-calculated example."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stocksense.evaluation.metrics import bias, mae, rmsse, rmsse_scale, rmsse_scales, summarize

# Example: actual [2, 0, 4], forecast [1, 1, 5]
# errors f - y: -1, +1, +1   |e|: 1, 1, 1   e^2: 1, 1, 1
# WAPE = 3 / 6 = 0.5        MAE = 3 / 3 = 1.0
# Bias = (7 - 6) / 6 = 1/6
# Training history [1, 3, 2, 4]: lag-1 diffs 2, -1, 2 -> squares 4, 1, 4 -> scale 3
# RMSSE = sqrt(mean(1, 1, 1) / 3) = sqrt(1/3)
Y = np.array([2.0, 0.0, 4.0])
F = np.array([1.0, 1.0, 5.0])
HIST = np.array([1.0, 3.0, 2.0, 4.0])


def test_wape() -> None:
    from stocksense.evaluation.metrics import wape

    assert wape(Y, F) == pytest.approx(0.5)


def test_mae() -> None:
    assert mae(Y, F) == pytest.approx(1.0)


def test_bias() -> None:
    assert bias(Y, F) == pytest.approx(1 / 6)
    assert bias(Y, Y) == 0


def test_rmsse_scale_and_rmsse() -> None:
    assert rmsse_scale(HIST, lag=1) == pytest.approx(3.0)
    assert rmsse(Y, F, 3.0) == pytest.approx(np.sqrt(1 / 3))


def test_rmsse_scale_drops_differences_touching_missing_days() -> None:
    # [1, 3, NaN, 4, 6]: valid diffs only 3-1=2 and 6-4=2 -> scale 4
    assert rmsse_scale(np.array([1, 3, np.nan, 4, 6]), lag=1) == pytest.approx(4.0)
    assert rmsse_scale(np.array([5.0]), lag=1) != rmsse_scale(np.array([5.0]), lag=1)  # NaN


def test_rmsse_undefined_for_zero_scale() -> None:
    assert np.isnan(rmsse(Y, F, 0.0))


def test_zero_actuals_give_nan_wape_and_bias() -> None:
    from stocksense.evaluation.metrics import wape

    assert np.isnan(wape([0, 0], [1, 1])) and np.isnan(bias([0, 0], [1, 1]))


def test_scales_use_training_data_only_after_launch_without_closures() -> None:
    dates = pd.date_range("2015-12-20", periods=10)
    units = [np.nan, np.nan, 1, 3, 2, 0, 4, 100, 200, 300]  # launch on 12-22; 12-25 is a closure
    panel = pd.DataFrame({"series_id": "A", "date": dates, "units_sold": units})
    s = rmsse_scales(panel, {1: pd.Timestamp("2015-12-26")}, lag=1, closure_month_days=("12-25",))
    # Training values: [1, 3, 2, (closure), 4] -> diffs 2, -1 -> scale (4 + 1) / 2 = 2.5; 12-27.. ignored
    assert s.loc[0, "scale"] == pytest.approx(2.5)


def test_summarize_groups_and_pairs_by_hand() -> None:
    scored = pd.DataFrame(
        {
            "series_id": ["A", "A", "A", "B", "B", "B"],
            "window": [1] * 6,
            "cat_id": ["X", "X", "X", "Y", "Y", "Y"],
            "actual": [2.0, 0.0, 4.0, 10.0, 10.0, 10.0],
            "forecast": [1.0, 1.0, 5.0, 12.0, 12.0, 12.0],
        }
    )
    scales = pd.DataFrame({"series_id": ["A", "B"], "window": [1, 1], "scale": [3.0, 4.0]})
    out = summarize(scored, scales, [], bias_flag_threshold=0.05).iloc[0]
    # Pooled: |e| = 1+1+1+2+2+2 = 9, sum y = 36, sum f = 43
    assert out["wape"] == pytest.approx(9 / 36)
    assert out["mae"] == pytest.approx(9 / 6)
    assert out["bias"] == pytest.approx(7 / 36)
    assert bool(out["bias_flag"])
    # RMSSE: A = sqrt(1/3), B = sqrt(4/4) = 1 -> mean
    assert out["rmsse"] == pytest.approx((np.sqrt(1 / 3) + 1.0) / 2)

    by_cat = summarize(scored, scales, ["cat_id"], 0.05).set_index("cat_id")
    assert by_cat.loc["X", "wape"] == pytest.approx(0.5)
    assert by_cat.loc["Y", "rmsse"] == pytest.approx(1.0)
    assert by_cat.loc["Y", "bias"] == pytest.approx(0.2)
    assert not bool(summarize(scored[scored.series_id == "A"].assign(forecast=Y), scales, [], 0.05).iloc[0]["bias_flag"])


def test_summarize_by_window_column() -> None:
    scored = pd.DataFrame({"series_id": ["A", "A"], "window": [1, 2], "actual": [2.0, 4.0], "forecast": [1.0, 4.0]})
    scales = pd.DataFrame({"series_id": ["A", "A"], "window": [1, 2], "scale": [1.0, 1.0]})
    out = summarize(scored, scales, ["window"], 0.05).set_index("window")
    assert out.loc[1, "rmsse"] == pytest.approx(1.0) and out.loc[2, "rmsse"] == pytest.approx(0.0)
