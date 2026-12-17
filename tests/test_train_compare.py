"""End to end on the synthetic fixture: train (windows 1-3) -> freeze -> tag -> compare (all windows)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import m5_synthetic
from conftest import synthetic_config
from stocksense.data.pipeline import run as build_panel
from stocksense.evaluation import compare, train
from stocksense.evaluation.freeze import FrozenSelectionError, write_frozen
from test_models import SMALL

TINY = {
    **SMALL,
    "models.random_forest.search.scaling": ["series_mean"],
    "models.xgboost.search.scaling": ["none"],
    "models.xgboost.search.objective": ["reg:tweedie", "reg:squarederror"],
}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory, synthetic_tables):
    root = tmp_path_factory.mktemp("e2e")
    m5_synthetic.write_csvs(root / "data" / "raw", synthetic_tables)
    cfg = synthetic_config(root, **TINY)
    build_panel(cfg)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "test")
    result = train.run(cfg, root / "config.yaml")
    return root, cfg, result


def test_training_touches_only_tuning_windows(trained) -> None:
    _, cfg, result = trained
    assert set(result["forecasts"]["window"]) == {1, 2, 3}
    log = result["log"]
    assert set(log["window"]) == {1, 2, 3}
    assert {"fit_seconds", "predict_seconds", "rmsse", "wape"} <= set(log.columns)
    n_configs = 3 + len(cfg.models.random_forest.configs) + len(cfg.models.xgboost.configs)
    assert len(result["summary"]) == n_configs and len(log) == 3 * n_configs


def test_every_selected_model_passed_the_leakage_check(trained) -> None:
    _, _, result = trained
    assert set(result["leakage"]) == {"seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost", "ensemble"}
    assert all(r["changed"] == 0 for rows in result["leakage"].values() for r in rows)


def test_frozen_file_records_the_selection(trained) -> None:
    _, cfg, result = trained
    frozen = json.loads(cfg.evaluation.frozen_selection_file.read_text())
    assert frozen["selected_model"] == result["final"].chosen
    assert frozen["best_baseline"] in ("seasonal_naive", "weekday_mean_4")
    assert set(frozen["models"]["sarimax"]["settings"]["orders"]) == set(result["orders"])
    assert set(frozen["models"]["ensemble"]["settings"]["members"]) == {"sarimax", "random_forest", "xgboost"}


def test_compare_refuses_before_the_tag(trained) -> None:
    _, cfg, _ = trained
    with pytest.raises(FrozenSelectionError):
        compare.run(cfg)


@pytest.fixture(scope="module")
def compared(trained):
    root, cfg, _ = trained
    _git(root, "add", str(cfg.evaluation.frozen_selection_file))
    _git(root, "commit", "-q", "-m", "freeze")
    _git(root, "tag", cfg.evaluation.frozen_tag)
    res = compare.run(cfg)
    report = compare.write_outputs(cfg, res)
    return cfg, res, report


def test_compare_scores_every_model_on_all_windows(compared) -> None:
    cfg, res, _ = compared
    models = {"seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost", "ensemble"}
    saved = pd.read_parquet(cfg.paths.reports_dir / cfg.evaluation.outputs["model_forecasts"])
    assert set(saved["model"]) == models
    assert saved.groupby("model")["window"].nunique().eq(6).all()
    assert set(res["tables"]["overall"]["period"]) == {"tuning (W1-3)", "tuning excl. W1 (W2-3)", "reporting (W4-6)"}


def test_windows_1_to_3_reproduce_the_frozen_scores(compared) -> None:
    _, res, _ = compared
    assert max(r["abs_diff"] for r in res["repro"].values()) < 1e-9


def test_analysis_outputs(compared) -> None:
    cfg, res, report = compared
    boot = res["bootstrap"]["reporting (W4-6)"]
    assert set(boot) == {"sarimax", "random_forest", "xgboost", "ensemble"}
    assert all(b["ci_low"] <= b["mean_diff"] <= b["ci_high"] for b in boot.values())
    n_series = res["scored"]["series_id"].nunique()
    assert all(sum(w.values()) == n_series for w in res["wins"].values())
    assert set(res["importance"]["model"]) == {"random_forest", "xgboost"}
    assert set(res["importance"]["window"]) == {1, 2, 3}
    assert len([e for e in res["extremes"] if e["group"] == "best"]) == 5
    assert all(e["evidence"] and e["speculation"] for e in res["extremes"])
    assert "Paired bootstrap" in report and "SARIMAX fallbacks" in report


def test_changed_frozen_file_is_refused_after_the_tag(compared) -> None:
    cfg, _, _ = compared
    path = cfg.evaluation.frozen_selection_file
    original = path.read_bytes()
    frozen = json.loads(original)
    frozen["selected_model"] = "seasonal_naive"
    write_frozen(cfg, frozen)
    try:
        with pytest.raises(FrozenSelectionError, match="differs"):
            compare.run(cfg)
    finally:
        path.write_bytes(original)
