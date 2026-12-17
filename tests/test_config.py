"""Tests for config loading and the leakage guards it enforces."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from stocksense.config import (
    Config,
    ConfigError,
    bucket_rolling_shift,
    bucket_sales_lags,
    load_config,
    main,
    parse_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


@pytest.fixture()
def raw() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_repo_config_loads() -> None:
    cfg = load_config(CONFIG_PATH)
    assert isinstance(cfg, Config)
    assert cfg.forecast.horizon_days == 28
    assert cfg.forecast.strategy == "direct_buckets"
    assert isinstance(cfg.project.seed, int)
    assert cfg.closures.month_days == ("12-25",)


def test_paths_resolve_against_config_folder() -> None:
    cfg = load_config(CONFIG_PATH)
    assert cfg.paths.raw_dir == REPO_ROOT / "data" / "raw"
    assert cfg.paths.web_data_dir == REPO_ROOT / "web" / "public" / "data"


def test_four_buckets_with_minimum_lags() -> None:
    b = load_config(CONFIG_PATH).forecast.buckets
    assert [(x.first_day, x.last_day, x.min_lag_days) for x in b] == [(1, 7, 7), (8, 14, 14), (15, 21, 21), (22, 28, 28)]


def test_bucket_lags_are_min_lag_three_weekly_and_364() -> None:
    cfg = load_config(CONFIG_PATH)
    lags = [bucket_sales_lags(b, cfg.features) for b in cfg.forecast.buckets]
    assert lags == [(7, 14, 21, 28, 364), (14, 21, 28, 35, 364), (21, 28, 35, 42, 364), (28, 35, 42, 49, 364)]


def test_repo_config_has_no_leaky_features() -> None:
    cfg = load_config(CONFIG_PATH)
    for b in cfg.forecast.buckets:
        assert min(bucket_sales_lags(b, cfg.features)) >= b.last_day
        assert bucket_rolling_shift(b) >= b.last_day


def test_bucket_lag_shorter_than_last_day_is_rejected(raw: dict[str, Any]) -> None:
    bad = copy.deepcopy(raw)
    bad["forecast"]["buckets"][1]["min_lag_days"] = 13  # bucket 8-14 would read day 14 - 13 = after origin
    with pytest.raises(ConfigError, match="Leakage: bucket 'd08_14'"):
        parse_config(bad)


def test_rolling_shift_follows_min_lag_and_is_checked(raw: dict[str, Any]) -> None:
    bad = copy.deepcopy(raw)
    bad["forecast"]["buckets"][0]["min_lag_days"] = 6
    with pytest.raises(ConfigError, match="Leakage: bucket 'd01_07'"):
        parse_config(bad)


def test_short_annual_lag_is_caught_per_bucket(raw: dict[str, Any]) -> None:
    bad = copy.deepcopy(raw)
    bad["features"]["annual_lag_days"] = 20  # fine for buckets 1-2, leaky for 15-21 and 22-28
    with pytest.raises(ConfigError, match="Leakage: bucket 'd15_21'.*\\[20\\]"):
        parse_config(bad)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda b: b.pop(), "end on day 21"),
        (lambda b: b[1].update(first_day=9), "contiguous"),
        (lambda b: b[3].update(last_day=29), "end on day 29"),
        (lambda b: b[2].update(name="d01_07"), "unique"),
        (lambda b: b[0].update(extra=1), "Unknown keys"),
    ],
)
def test_invalid_buckets_rejected(raw: dict[str, Any], change, match: str) -> None:
    bad = copy.deepcopy(raw)
    change(bad["forecast"]["buckets"])
    with pytest.raises(ConfigError, match=match):
        parse_config(bad)


@pytest.mark.parametrize("value", [["12/25"], ["13-01"], ["02-30"], ["1225"]])
def test_invalid_closure_dates_rejected(raw: dict[str, Any], value: list[str]) -> None:
    bad = copy.deepcopy(raw)
    bad["closures"]["month_days"] = value
    with pytest.raises(ConfigError, match="MM-DD"):
        parse_config(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [("tie_tolerance", 1.0), ("tie_tolerance", -0.1), ("metric", "mase"), ("tiebreak_metric", "rmsse")],
)
def test_invalid_selection_rejected(raw: dict[str, Any], key: str, value: Any) -> None:
    bad = copy.deepcopy(raw)
    bad["evaluation"]["selection"][key] = value
    with pytest.raises(ConfigError):
        parse_config(bad)


def test_reporting_window_allowlist_must_name_real_models(raw: dict[str, Any]) -> None:
    bad = copy.deepcopy(raw)
    bad["evaluation"]["reporting_windows_open_for"] = ["seasonal_naive", "lstm"]
    with pytest.raises(ConfigError, match="unknown models"):
        parse_config(bad)


@pytest.mark.parametrize("section", ["project", "forecast", "features", "inventory"])
def test_missing_section_is_rejected(raw: dict[str, Any], section: str) -> None:
    bad = copy.deepcopy(raw)
    del bad[section]
    with pytest.raises(ConfigError, match=section):
        parse_config(bad)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("forecast", "horizon_days", 0),
        ("forecast", "horizon_days", True),
        ("forecast", "strategy", "recursive"),
        ("project", "seed", -1),
        ("data", "freq", "W"),
        ("inventory", "service_level", 1.0),
        ("inventory", "service_level", 0.2),
        ("backtest", "n_windows", 0),
        ("metrics", "primary", ["mape"]),
        ("metrics", "primary", []),
        ("inventory", "uncertainty_source", "assumed_cv"),
    ],
)
def test_invalid_values_are_rejected(raw: dict[str, Any], section: str, key: str, value: Any) -> None:
    bad = copy.deepcopy(raw)
    bad[section][key] = value
    with pytest.raises(ConfigError):
        parse_config(bad)


def test_min_train_days_must_cover_longest_lag(raw: dict[str, Any]) -> None:
    bad = copy.deepcopy(raw)
    bad["backtest"]["min_train_days"] = 364
    with pytest.raises(ConfigError, match="min_train_days"):
        parse_config(bad)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_cli_reports_ok_and_failure(tmp_path: Path, raw: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(CONFIG_PATH)]) == 0
    assert "OK" in capsys.readouterr().out

    bad = copy.deepcopy(raw)
    bad["forecast"]["buckets"][3]["min_lag_days"] = 1
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    assert main([str(bad_path)]) == 1
    assert "Leakage" in capsys.readouterr().err


def test_m5_section_loads() -> None:
    m5 = load_config(CONFIG_PATH).data.m5
    assert m5.stores == ("CA_1", "TX_1", "WI_1")
    assert m5.categories == ("FOODS", "HOBBIES", "HOUSEHOLD")
    assert m5.top_n_per_category == 10


@pytest.mark.parametrize(
    ("key", "value"),
    [("top_n_per_category", 0), ("stores", []), ("stores", ["CA_1", "CA_1"]), ("categories", "FOODS")],
)
def test_invalid_m5_settings_rejected(raw: dict[str, Any], key: str, value: Any) -> None:
    bad = copy.deepcopy(raw)
    bad["data"]["m5"][key] = value
    with pytest.raises(ConfigError):
        parse_config(bad)


# --- backtest -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"window_days": 14}, "must equal forecast.horizon_days"),
        ({"tuning_windows": [1, 2, 3, 4]}, "both tuning and reporting"),
        ({"tuning_windows": [1, 2]}, "exactly 1..6"),
        ({"tuning_windows": [1, 2, 4], "reporting_windows": [3, 5, 6]}, "before every reporting"),
        ({"step_days": 28}, "Unknown keys"),
    ],
)
def test_invalid_backtest_rejected(raw: dict[str, Any], changes: dict[str, Any], match: str) -> None:
    bad = copy.deepcopy(raw)
    bad["backtest"].update(changes)
    with pytest.raises(ConfigError, match=match):
        parse_config(bad)


# --- models ----------------------------------------------------------------------


def test_models_are_exactly_the_four_chosen() -> None:
    m = load_config(CONFIG_PATH).models
    assert m.seasonal_naive.season_length_days == 7
    assert m.sarimax.order == (1, 0, 1) and m.sarimax.seasonal_order == (1, 0, 1, 7)
    assert m.random_forest.n_estimators > 0
    assert m.xgboost.objective == "reg:tweedie"


@pytest.mark.parametrize("name", ["ets", "naive", "moving_average"])
def test_unknown_model_rejected(raw: dict[str, Any], name: str) -> None:
    bad = copy.deepcopy(raw)
    bad["models"][name] = {}
    with pytest.raises(ConfigError, match="Unknown keys in 'models'"):
        parse_config(bad)


@pytest.mark.parametrize("name", ["seasonal_naive", "sarimax", "random_forest", "xgboost"])
def test_missing_model_rejected(raw: dict[str, Any], name: str) -> None:
    bad = copy.deepcopy(raw)
    del bad["models"][name]
    with pytest.raises(ConfigError, match="Missing keys in 'models'"):
        parse_config(bad)


@pytest.mark.parametrize(
    ("model", "key", "value"),
    [
        ("seasonal_naive", "season_length_days", 0),
        ("sarimax", "order", [1, 0]),
        ("sarimax", "order", [1, -1, 1]),
        ("sarimax", "seasonal_order", [1, 0, 1, 1]),
        ("sarimax", "trend", "quadratic"),
        ("sarimax", "enforce_stationarity", "no"),
        ("sarimax", "maxiter", 0),
        ("random_forest", "n_estimators", 0),
        ("random_forest", "max_depth", 0),
        ("random_forest", "max_features", 1.5),
        ("random_forest", "max_features", "all"),
        ("random_forest", "n_jobs", 0),
        ("xgboost", "learning_rate", 0),
        ("xgboost", "subsample", 1.2),
        ("xgboost", "objective", "reg:absoluteerror"),
        ("xgboost", "tweedie_variance_power", 2.0),
        ("xgboost", "early_stopping_rounds", 500),
        ("xgboost", "max_leaves", 31),  # unknown key = likely typo
    ],
)
def test_invalid_model_settings_rejected(raw: dict[str, Any], model: str, key: str, value: Any) -> None:
    bad = copy.deepcopy(raw)
    bad["models"][model][key] = value
    with pytest.raises(ConfigError):
        parse_config(bad)


def test_random_forest_accepts_null_depth_and_named_max_features(raw: dict[str, Any]) -> None:
    ok = copy.deepcopy(raw)
    ok["models"]["random_forest"].update({"max_depth": None, "max_features": "sqrt"})
    rf = parse_config(ok).models.random_forest
    assert rf.max_depth is None and rf.max_features == "sqrt"


# --- metrics and inventory ------------------------------------------------------------


def test_primary_metrics_are_wape_and_rmsse() -> None:
    m = load_config(CONFIG_PATH).metrics
    assert m.primary == ("wape", "rmsse")
    assert m.secondary == ("mae", "bias")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("primary", ["wape", "mase"]),
        ("secondary", ["mae", "rmse"]),
        ("secondary", ["mae", "wape"]),
        ("rmsse_scale_lag_days", 0),
        ("rmsse_aggregation", "median"),
    ],
)
def test_invalid_metrics_rejected(raw: dict[str, Any], key: str, value: Any) -> None:
    bad = copy.deepcopy(raw)
    bad["metrics"][key] = value
    with pytest.raises(ConfigError):
        parse_config(bad)


def test_uncertainty_source_is_validated(raw: dict[str, Any]) -> None:
    assert load_config(CONFIG_PATH).inventory.uncertainty_source == "backtest_residuals"
    bad = copy.deepcopy(raw)
    bad["inventory"]["uncertainty_source"] = "backtest_residual"  # typo
    with pytest.raises(ConfigError, match="uncertainty_source"):
        parse_config(bad)


def test_evaluation_outputs_must_have_exact_keys(raw: dict[str, Any]) -> None:
    bad = copy.deepcopy(raw)
    del bad["evaluation"]["outputs"]["baseline_report"]
    with pytest.raises(ConfigError, match="baseline_report"):
        parse_config(bad)
