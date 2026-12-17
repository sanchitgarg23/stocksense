"""The independent verifier passes on the synthetic fixture and catches tampering."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

import m5_synthetic as syn
from conftest import REPO_CONFIG, TEST_TOP_N, synthetic_config
from stocksense.data.pipeline import run

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_real_data.py"
FIXTURE_CUTOFF = (syn.START + pd.Timedelta(days=syn.FIRST_WINDOW_INDEX - 1)).date().isoformat()


@pytest.fixture()
def fixture_project(tmp_path: Path) -> Path:
    syn.write_csvs(tmp_path / "data" / "raw")
    run(synthetic_config(tmp_path))
    raw = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    raw["data"]["m5"]["top_n_per_category"] = TEST_TOP_N
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    return tmp_path


def _verify(project: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(project / "config.yaml"), "--cutoff", FIXTURE_CUTOFF,
         "--top-n", str(TEST_TOP_N), "--samples", "50"],
        capture_output=True, text=True,
    )


def test_verifier_passes_on_untouched_panel(fixture_project: Path) -> None:
    proc = _verify(fixture_project)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "RESULT: PASS" in proc.stdout
    assert "18 compared, 0 mismatches" in proc.stdout


def test_verifier_catches_changed_sales(fixture_project: Path) -> None:
    path = fixture_project / "data" / "processed" / "m5_panel.parquet"
    panel = pd.read_parquet(path)
    row = panel.index[(panel["series_id"] == "FOODS_1_001_CA_1") & panel["units_sold"].notna()][100]
    panel.loc[row, "units_sold"] += 5
    panel.to_parquet(path, index=False)
    proc = _verify(fixture_project)
    assert proc.returncode == 1
    assert "FOODS_1_001_CA_1: raw" in proc.stdout and "FAIL (totals" in proc.stdout


def test_verifier_catches_wrong_selection(fixture_project: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(fixture_project / "config.yaml"), "--cutoff", "2013-04-07",
         "--top-n", str(TEST_TOP_N)],
        capture_output=True, text=True,
    )
    # Ranking on full history picks the planted spiker, which the panel correctly excludes.
    assert proc.returncode == 1
    assert syn.SPIKER in proc.stdout and "FAIL (selection" in proc.stdout


def test_verifier_reports_rather_than_crashes_when_selection_differs(fixture_project: Path) -> None:
    """Regression: a selection mismatch used to raise KeyError in the totals/sample step."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(fixture_project / "config.yaml"), "--cutoff", "2013-04-07",
         "--top-n", str(TEST_TOP_N)],
        capture_output=True, text=True,
    )
    assert "Traceback" not in proc.stderr
    assert "2. Total units per series: 18 compared, 0 mismatches" in proc.stdout
