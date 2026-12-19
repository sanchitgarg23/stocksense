"""Phase 7: the baseline builder never touches the actuals; the scorer's pieces on hand-made data."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_config
from stocksense.evaluation import live_baseline, live_check
from stocksense.evaluation.live_check import LiveCheckError, load_verified_baseline, metrics, replay, web_document

SRC = Path(live_baseline.__file__)
SCHEMA = Path(__file__).resolve().parents[1] / "web" / "public" / "data" / "schema.json"


def test_baseline_builder_does_not_import_or_name_the_actuals() -> None:
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert "stocksense.data.actuals" not in imported
    assert "stocksense.evaluation.live_check" not in imported
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "actuals" not in names  # never reads cfg.data.m5.actuals


def test_replay_meets_sales_while_stock_lasts() -> None:
    # 5 on hand, 10 arriving at the start of day 3; demand 3 a day for 5 days.
    r = replay(np.array([3, 3, 3, 3, 3]), 5, [(3, 10)])
    # day1 5->2, day2 2->0 (1 short), day3 +10 -> 7, day4 4, day5 1
    assert r["ran_out"] and r["stockout_days"] == 1 and r["lost_units"] == 1 and r["first_stockout_day"] == 2
    ok = replay(np.array([1, 1]), 2, [])
    assert not ok["ran_out"] and ok["lost_units"] == 0 and ok["first_stockout_day"] is None


def test_replay_order_arriving_same_day_counts_that_day() -> None:
    r = replay(np.array([0, 4]), 0, [(2, 4)])
    assert not r["ran_out"]


def _frame() -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    for model, f in (("xgboost", [2.0, 2.0]), ("weekday_mean_4", [1.0, 3.0])):
        for i, (y, d) in enumerate(zip([2.0, 4.0], pd.date_range("2016-05-23", periods=2))):
            rows.append((model, "A_1_001_CA_1", "FOODS", d, y, f[i], f[i] - 1, f[i] + 1, f[i] - 3, f[i] + 3))
    cols = ["model", "series_id", "cat_id", "date", "actual", "forecast", "lower_80", "upper_80", "lower_95", "upper_95"]
    return pd.DataFrame(rows, columns=cols), pd.Series({"A_1_001_CA_1": 4.0})


def test_metrics_by_hand() -> None:
    df, scales = _frame()
    out = {r["model"]: r for r in metrics(df, scales, [])}
    x = out["xgboost"]  # errors 0, 2 on actuals 2, 4
    assert x["wape"] == pytest.approx(2 / 6) and x["bias"] == pytest.approx(-2 / 6)
    assert x["rmsse"] == pytest.approx(np.sqrt((0 + 4) / 2 / 4))
    assert x["coverage_80"] == pytest.approx(0.5) and x["coverage_95"] == pytest.approx(1.0)
    assert x["n_series"] == 1 and x["n_days"] == 2


def test_unpinned_or_changed_baseline_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "project" / "frozen" / "phase7_baseline.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"model": "weekday_mean_4"}\n')
    good = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(LiveCheckError, match="not set"):
        load_verified_baseline(synthetic_config(tmp_path / "project", **{"live_check.baseline_sha256": None}))
    with pytest.raises(LiveCheckError, match="expected"):
        load_verified_baseline(synthetic_config(tmp_path / "project", **{"live_check.baseline_sha256": "0" * 64}))
    # Right hash but not inside a tagged git commit: refused by the tag check.
    with pytest.raises(Exception, match="git|tag"):
        load_verified_baseline(synthetic_config(tmp_path / "project", **{"live_check.baseline_sha256": good}))


def _result() -> dict:
    view = {"overall": [{"model": "xgboost", "wape": 0.4, "rmsse": 0.6, "bias": 0.01, "coverage_80": 0.8, "coverage_95": 0.95,
                         "n_series": 90, "n_days": 28}],
            "by_category": [{"model": "xgboost", "cat_id": "FOODS", "wape": 0.3, "rmsse": 0.5, "bias": 0.0, "coverage_80": 0.8,
                             "coverage_95": 0.9, "n_series": 30, "n_days": 28}],
            "bootstrap_rmsse_diff": {"model": "xgboost", "baseline": "weekday_mean_4", "n_series": 90, "mean_diff": -0.01,
                                     "ci_low": -0.02, "ci_high": 0.0, "share_resamples_below_0": 0.97}}
    so = {"model": "xgboost", "products_ran_out": 3, "n_products": 90, "stockout_days": 5, "fill_rate": 0.99, "days": 14}
    return {"models": ["xgboost", "weekday_mean_4"], "views": {"all 28 days": view, "excluding 2016-06-19": view},
            "stockouts": {"overall": [so], "by_category": [{**so, "cat_id": "FOODS"}]},
            "backtest_w4_6": [{"model": "xgboost", "wape": 0.409, "rmsse": 0.652, "bias": 0.009, "coverage_80": 0.802, "coverage_95": 0.962}],
            "meta": {"origin": "2016-05-22", "start": "2016-05-23", "end": "2016-06-19", "days": 28, "n_series": 90,
                     "actuals": {"file": "f.csv", "sha256": "a" * 64, "source": "https://x"},
                     "baseline": {"file": "b.json", "sha256": "b" * 64, "tag": "phase7-baseline-frozen"},
                     "secondary_exclude_dates": ["2016-06-19"], "bootstrap": {"n_resamples": 10, "confidence": 0.95, "seed": 1},
                     "data_version": "1.1.0+abc", "schema_version": "1.1.0"}}


def test_web_document_matches_schema_and_holds_no_daily_series() -> None:
    doc = web_document(_result(), 3)
    live_check.validate_web(doc, SCHEMA)

    def lists(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from lists(v)
        elif isinstance(o, list):
            yield o
            for v in o:
                yield from lists(v)

    for arr in lists(doc):  # no list of plain numbers anywhere (daily values would be one)
        assert not any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in arr)
    assert doc["actuals_source"]["included"] is False


def test_schema_rejects_daily_values_in_web_document() -> None:
    from jsonschema import ValidationError

    doc = web_document(_result(), 3)
    doc["primary"]["daily_actuals"] = [1, 2, 3]
    with pytest.raises(ValidationError):
        live_check.validate_web(doc, SCHEMA)


def test_repo_live_check_config_is_pinned() -> None:
    from stocksense.config import load_config

    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    assert cfg.live_check.frozen_tag == "phase7-baseline-frozen"
    assert cfg.live_check.baseline_sha256 == "a486b6eec2fe39840db468908d93ef2052ed6fdbe2c6d3596aabfe005c3382e4"
    assert cfg.live_check.secondary_exclude_dates == ("2016-06-19",)
    tracked = cfg.live_check.baseline_file
    assert tracked.is_file() and hashlib.sha256(tracked.read_bytes()).hexdigest() == cfg.live_check.baseline_sha256
    doc = json.loads(tracked.read_text())
    assert doc["model"] == "weekday_mean_4" and doc["computed_after_actuals_downloaded"] is True and len(doc["series"]) == 90


def test_committed_web_file_matches_schema() -> None:
    doc = json.loads((SCHEMA.parent / "live_check.json").read_text())
    live_check.validate_web(doc, SCHEMA)
    assert doc["n_products"] == 90 and doc["period"] == {"origin": "2016-05-22", "start": "2016-05-23", "end": "2016-06-19", "days": 28}


def test_context_periods_are_weekday_aligned_and_adjacent() -> None:
    from stocksense.evaluation.live_context import periods

    start = pd.Timestamp("2016-05-23")
    for lag in (0, 52, 104):
        prior, window = periods(start, 28, lag)
        assert len(prior) == len(window) == 28
        assert prior[-1] + pd.Timedelta(days=1) == window[0]
        assert window[0].dayofweek == start.dayofweek
    assert periods(start, 28, 52)[1][0] == pd.Timestamp("2015-05-25")
    assert periods(start, 28, 104)[1][0] == pd.Timestamp("2014-05-26")


def test_context_lift_and_complete_products_by_hand() -> None:
    from stocksense.evaluation.live_context import complete_products, lift_rows

    prior, window = pd.date_range("2016-01-01", periods=2), pd.date_range("2016-01-03", periods=2)
    daily = pd.DataFrame({"FOODS": [1.0, 1.0, 2.0, 2.0], "HOBBIES": [3.0, 1.0, 1.0, 1.0]}, index=prior.append(window))
    rows = {r["cat_id"]: r for r in lift_rows(daily, prior, window)}
    assert rows["FOODS"]["change"] == pytest.approx(1.0) and rows["HOBBIES"]["change"] == pytest.approx(-0.5)
    assert rows["all"]["prior_units"] == 6 and rows["all"]["window_units"] == 6 and rows["all"]["change"] == pytest.approx(0.0)
    with pytest.raises(LiveCheckError):
        lift_rows(daily, prior, pd.date_range("2016-02-01", periods=2))
    units = pd.DataFrame([[1.0, 2.0, 0.0, 1.0], [np.nan, 1.0, 1.0, 1.0]], index=["A", "B"], columns=prior.append(window))
    assert complete_products(units, prior.append(window)) == ["A"]
    assert complete_products(units, window) == ["A", "B"]


def test_context_config_rejects_bad_lags(tmp_path: Path) -> None:
    from stocksense.config import ConfigError

    for bad in ([0], [52, 52], []):
        with pytest.raises(ConfigError):
            synthetic_config(tmp_path, **{"live_check.context_lag_weeks": bad})
