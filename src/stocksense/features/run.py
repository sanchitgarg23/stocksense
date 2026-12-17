"""Build per-bucket feature tables on the processed panel and check them for leakage.

Run with `python -m stocksense.features.run [config.yaml]` or `make features`.
Writes one parquet per bucket to paths.features_dir and a JSON report with the
feature list per bucket, missing-value share per feature, and the leakage
results (real features, plus a deliberately leaky control that must be caught).
"""

from __future__ import annotations

import json
import sys
from typing import Any

import pandas as pd

from stocksense.config import Bucket, Config, ConfigError, load_config
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.folds import windows_from_config
from stocksense.evaluation.leakage import feature_leakage_check
from stocksense.features.build import build_all, feature_names, load_event_dates, missing_share


def leaky_lag_1(base: pd.DataFrame, bucket: Bucket) -> pd.DataFrame:
    """Deliberately leaky control: yesterday's sales, which is after the origin for h >= 2."""
    return pd.DataFrame({"LEAKY_sales_lag_1": base.groupby("series_id", sort=False)["y_obs"].shift(1)})


def run(cfg: Config) -> dict[str, Any]:
    panel = load_panel(cfg)
    events = load_event_dates(cfg)
    tables = build_all(panel, cfg, events)
    cfg.paths.features_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"buckets": {}}
    for b in cfg.forecast.buckets:
        t = tables[b.name]
        names = feature_names(b, cfg)
        path = cfg.paths.features_dir / f"features_{b.name}.parquet"
        t.to_parquet(path, index=False)
        training_rows = t[t["is_launched"] & ~t["is_closure"]]
        report["buckets"][b.name] = {
            "days": [b.first_day, b.last_day],
            "min_lag_days": b.min_lag_days,
            "file": str(path),
            "rows": int(len(t)),
            "training_rows": int(len(training_rows)),
            "features": names,
            "missing_share": missing_share(t, names),
        }

    first, last = panel["date"].min(), panel["date"].max()
    windows = windows_from_config(cfg, first, last)
    seed = cfg.project.seed
    real = feature_leakage_check(panel, cfg, events, windows, seed)
    leaky = feature_leakage_check(panel, cfg, events, windows, seed, extra=leaky_lag_1)
    report["leakage"] = {
        "method": "replace every launched sale after each window's origin with random values; "
        "compare features on that window's test rows and all training rows",
        "real_features": real,
        "real_features_passed": all(not r["changed"] for r in real),
        "leaky_control": leaky,
        "leaky_control_caught": all("LEAKY_sales_lag_1" in r["changed"] for r in leaky),
    }

    out = cfg.paths.reports_dir / cfg.evaluation.outputs["features_report"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    report["report_path"] = str(out)
    return report


def print_report(report: dict[str, Any]) -> None:
    for name, b in report["buckets"].items():
        print(f"Bucket {name} (days {b['days'][0]}-{b['days'][1]}, min lag {b['min_lag_days']}): "
              f"{len(b['features'])} features, {b['rows']:,} rows ({b['training_rows']:,} training rows)")
    lk = report["leakage"]
    print(f"Leakage, real features: {'PASS' if lk['real_features_passed'] else 'FAIL'} "
          f"({len(lk['real_features'])} window x bucket checks)")
    print(f"Leakage, deliberately leaky control: {'CAUGHT' if lk['leaky_control_caught'] else 'MISSED'}")
    print(f"Report: {report['report_path']}")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
        report = run(cfg)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"Feature build failed: {exc}", file=sys.stderr)
        return 1
    print_report(report)
    ok = report["leakage"]["real_features_passed"] and report["leakage"]["leaky_control_caught"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
