"""Check the real M5 panel after `make data`.

Usage: python scripts/check_real_output.py [config.yaml]   (or: make check-data)

Prints every check with PASS/FAIL, lists store-wide zero-sales days by date,
writes artifacts/reports/real_output_check.json, and exits 1 on any mismatch.
The expected values live in stocksense.data.acceptance and must not be edited
to make a run pass.
"""

from __future__ import annotations

import json
import sys

from stocksense.config import ConfigError, load_config
from stocksense.data.acceptance import format_report, run_checks, store_zero_days_by_date, to_json
from stocksense.data.pipeline import load_panel

REPORT_FILE = "real_output_check.json"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
    except ConfigError as exc:
        print(f"Invalid config: {exc}", file=sys.stderr)
        return 2
    panel_path = cfg.paths.processed_dir / cfg.data.m5.panel_file
    if not panel_path.is_file():
        print(f"No panel at {panel_path}. Run `make data` first.", file=sys.stderr)
        return 2

    panel = load_panel(cfg)
    checks = run_checks(panel)
    zero_days = store_zero_days_by_date(panel)
    print(format_report(checks, zero_days, panel))

    cfg.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.paths.reports_dir / REPORT_FILE
    out.write_text(json.dumps(to_json(checks, zero_days), indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")
    return 0 if all(c.passed for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
