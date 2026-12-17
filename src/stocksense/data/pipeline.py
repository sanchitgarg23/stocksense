"""M5 data pipeline: raw CSVs -> validated long panel (parquet) + report.

Run with `python -m stocksense.data.pipeline [config.yaml]` or `make data`.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stocksense.config import Config, load_config
from stocksense.data.m5 import build_long_panel, load_raw, sales_date_range, select_series
from stocksense.data.validate import DataValidationError, validate_panel, validate_raw
from stocksense.evaluation.folds import windows_from_config


@dataclass(frozen=True)
class PipelineOutput:
    panel: pd.DataFrame
    selection: pd.DataFrame
    report: dict[str, Any]
    panel_path: Path
    selection_path: Path
    report_path: Path


def build(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build panel, selection table and validation report without writing files.

    Raises DataValidationError if any hard check fails.
    """
    m5 = cfg.data.m5
    raw = load_raw(cfg.paths.raw_dir, m5.sales_files, m5.calendar_file, m5.prices_file, m5.stores)

    result = validate_raw(raw, m5.stores)
    result.raise_if_errors()  # do not reshape data that is already broken

    first_date, last_date = sales_date_range(raw)
    windows = windows_from_config(cfg, first_date, last_date)
    cutoff = windows[0].origin
    selection = select_series(raw, m5.stores, m5.categories, m5.top_n_per_category, cutoff)
    panel = build_long_panel(raw, selection)

    validate_panel(panel, selection, result)
    result.report["ranking_cutoff"] = cutoff.date().isoformat()
    result.report["backtest_windows"] = [
        {
            "window": w.number,
            "role": w.role,
            "origin": w.origin.date().isoformat(),
            "test_start": w.test_start.date().isoformat(),
            "test_end": w.test_end.date().isoformat(),
        }
        for w in windows
    ]
    result.report["errors"] = list(result.errors)
    result.raise_if_errors()
    return panel, selection, result.report


def _write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(cfg: Config) -> PipelineOutput:
    """Build everything and write the panel, selection and report."""
    m5 = cfg.data.m5
    report_path = cfg.paths.reports_dir / m5.validation_report_file
    try:
        panel, selection, report = build(cfg)
    except DataValidationError as exc:
        _write_report({**exc.report, "errors": exc.errors}, report_path)
        raise

    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    panel_path = cfg.paths.processed_dir / m5.panel_file
    selection_path = cfg.paths.processed_dir / m5.selection_file
    panel.to_parquet(panel_path, index=False)
    selection.to_csv(selection_path, index=False)
    _write_report(report, report_path)
    return PipelineOutput(panel, selection, report, panel_path, selection_path, report_path)


def load_panel(cfg: Config) -> pd.DataFrame:
    """Read the processed panel written by `run`."""
    return pd.read_parquet(cfg.paths.processed_dir / cfg.data.m5.panel_file)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
        out = run(cfg)
    except (DataValidationError, FileNotFoundError, ValueError) as exc:
        print(f"Data pipeline failed: {exc}", file=sys.stderr)
        return 1
    r = out.report
    print(f"Panel: {out.panel_path} ({r['n_series']} series, {r['n_rows']} rows, {r['date_min']}..{r['date_max']})")
    print(f"Selection: {out.selection_path} (ranked on data up to {r['ranking_cutoff']})")
    print(f"Report: {out.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
