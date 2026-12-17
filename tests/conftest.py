"""Shared fixtures: a config pointing at a synthetic M5 dataset."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pytest
import yaml

import m5_synthetic
from stocksense.config import Config, parse_config
from stocksense.data.pipeline import PipelineOutput, run

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
TEST_TOP_N = 2


def synthetic_config(root: Path, **overrides: Any) -> Config:
    """Repo config with top_n=2 and every path under `root`."""
    raw = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    raw = copy.deepcopy(raw)
    raw["data"]["m5"]["top_n_per_category"] = TEST_TOP_N
    for dotted, value in overrides.items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return parse_config(raw, root=root)


@pytest.fixture(scope="session")
def synthetic_tables() -> dict[str, pd.DataFrame]:
    return m5_synthetic.make_tables()


@pytest.fixture()
def make_dataset(tmp_path: Path, synthetic_tables: dict[str, pd.DataFrame]) -> Callable[..., Config]:
    """Write (optionally modified) synthetic CSVs and return a config for them."""

    def _make(modify: Callable[[dict[str, pd.DataFrame]], None] | None = None, **overrides: Any) -> Config:
        tables = {k: v.copy() for k, v in synthetic_tables.items()}
        if modify is not None:
            modify(tables)
        m5_synthetic.write_csvs(tmp_path / "data" / "raw", tables)
        return synthetic_config(tmp_path, **overrides)

    return _make


@pytest.fixture(scope="session")
def pipeline_output(tmp_path_factory: pytest.TempPathFactory, synthetic_tables: dict[str, pd.DataFrame]) -> PipelineOutput:
    root = tmp_path_factory.mktemp("m5")
    m5_synthetic.write_csvs(root / "data" / "raw", synthetic_tables)
    return run(synthetic_config(root))


@pytest.fixture(scope="session")
def panel(pipeline_output: PipelineOutput) -> pd.DataFrame:
    return pipeline_output.panel


@pytest.fixture(scope="session")
def fx_cfg(tmp_path_factory: pytest.TempPathFactory) -> Config:
    """Synthetic-fixture config for in-memory work (paths unused)."""
    return synthetic_config(tmp_path_factory.mktemp("cfg"))


@pytest.fixture(scope="session")
def fx_events() -> pd.DatetimeIndex:
    from stocksense.features.build import event_dates_from_calendar

    return event_dates_from_calendar(m5_synthetic.make_calendar())


@pytest.fixture(scope="session")
def fx_windows(panel: pd.DataFrame, fx_cfg: Config):
    from stocksense.evaluation.folds import windows_from_config

    return windows_from_config(fx_cfg, panel["date"].min(), panel["date"].max())


@pytest.fixture(scope="session")
def fx_features(panel: pd.DataFrame, fx_cfg: Config, fx_events: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    from stocksense.features.build import build_all

    return build_all(panel, fx_cfg, fx_events)
