"""The real-output checks pass on a spec-shaped panel and report mismatches otherwise."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import REPO_CONFIG, TEST_TOP_N
from stocksense.data import acceptance as acc
from stocksense.data.pipeline import PipelineOutput

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_real_output.py"


@pytest.fixture(scope="module")
def spec_panel() -> pd.DataFrame:
    """Minimal panel with exactly the shape the specification describes."""
    dates = pd.date_range("2011-01-29", "2016-05-22", freq="D")
    frames = []
    for store in acc.EXPECTED_STORES:
        for cat in acc.EXPECTED_CATEGORIES:
            for i in range(10):
                frames.append(
                    pd.DataFrame(
                        {
                            "series_id": f"{cat}_1_{i:03d}_{store}",
                            "store_id": store,
                            "cat_id": cat,
                            "date": dates,
                            "status": "sold",
                            "store_zero_day": dates.strftime("%m-%d") == "12-25",
                        }
                    )
                )
    return pd.concat(frames, ignore_index=True)


def test_spec_shaped_panel_passes_every_check(spec_panel: pd.DataFrame) -> None:
    checks = acc.run_checks(spec_panel)
    assert [c.name for c in checks if not c.passed] == []
    assert len(spec_panel) == 174_690


def test_store_zero_days_listed_by_date(spec_panel: pd.DataFrame) -> None:
    zero = acc.store_zero_days_by_date(spec_panel)
    assert list(zero["date"].dt.year) == [2011, 2012, 2013, 2014, 2015]
    assert (zero["stores"] == "CA_1, TX_1, WI_1").all()
    text = acc.format_report(acc.run_checks(spec_panel), zero, spec_panel)
    assert "2015-12-25 (Friday): CA_1, TX_1, WI_1" in text


@pytest.mark.parametrize(
    ("mutate", "failing"),
    [
        (lambda p: p[p["series_id"] != "FOODS_1_000_CA_1"], {"series", "series in CA_1", "series in CA_1/FOODS", "rows (pre-launch rows kept)"}),
        (lambda p: p[p["date"] < "2016-05-22"], {"last date", "rows (pre-launch rows kept)"}),
        (lambda p: p[p["date"] > "2011-01-29"], {"first date", "rows (pre-launch rows kept)"}),
        (lambda p: p.assign(store_id=p["store_id"].replace("WI_1", "WI_2")), {"stores", "series in WI_1", "store/category pairs", "series in WI_1/FOODS", "series in WI_1/HOBBIES", "series in WI_1/HOUSEHOLD"}),
    ],
    ids=["missing-series", "short-end", "late-start", "wrong-store"],
)
def test_mismatches_are_reported(spec_panel: pd.DataFrame, mutate, failing: set[str]) -> None:
    checks = acc.run_checks(mutate(spec_panel))
    assert {c.name for c in checks if not c.passed} == failing


def test_script_reports_mismatch_on_synthetic_fixture(pipeline_output: PipelineOutput, tmp_path: Path) -> None:
    root = pipeline_output.panel_path.parents[2]
    raw = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    raw["data"]["m5"]["top_n_per_category"] = TEST_TOP_N
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    proc = subprocess.run([sys.executable, str(SCRIPT), str(cfg_path)], capture_output=True, text=True)
    assert proc.returncode == 1, proc.stderr
    assert "[FAIL] series: expected 90, got 18" in proc.stdout
    assert "2011-12-25 (Sunday): CA_1, TX_1, WI_1" in proc.stdout
    report = json.loads((root / "artifacts" / "reports" / "real_output_check.json").read_text())
    assert report["passed"] is False


def test_script_without_panel_says_run_make_data(tmp_path: Path) -> None:
    raw = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(SCRIPT), str(cfg_path)], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "make data" in proc.stderr
