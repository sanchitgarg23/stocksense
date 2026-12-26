""""Your data" page: the settings file and reference cases the browser code is checked against."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import synthetic_config
from stocksense.config import ConfigError, load_config
from stocksense.export import bulk

ROOT = Path(__file__).resolve().parents[1]


def test_committed_files_match_what_the_code_produces() -> None:
    cfg = load_config(ROOT / "config.yaml")
    assert json.loads((cfg.export.dir / cfg.bulk_upload.web_file).read_text()) == bulk.settings_document(cfg)
    committed = json.loads(cfg.bulk_upload.cases_file.read_text())
    fresh = bulk.reference_case(cfg)
    assert committed["settings"] == fresh["settings"] and committed["samples"] == fresh["samples"]
    for sid, s in fresh["series"].items():
        assert committed["series"][sid]["rows"] == s["rows"]
        assert committed["series"][sid]["forecast"] == pytest.approx(s["forecast"])
        assert committed["series"][sid]["scale"] == pytest.approx(s["scale"])
    for p, q in fresh["cum_quantiles"].items():
        assert committed["cum_quantiles"][p] == pytest.approx(q)


def test_history_must_cover_training_plus_one_horizon(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="min_history_days"):
        synthetic_config(tmp_path, **{"bulk_upload.min_history_days": 40})
    with pytest.raises(ConfigError):
        synthetic_config(tmp_path, **{"bulk_upload.max_origins": 0})
