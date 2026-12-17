"""Seasonal-naive baseline through all 6 backtest windows.

Run with `python -m stocksense.evaluation.run_baseline [config.yaml]` or
`make baseline`. Writes forecasts (parquet), metrics (JSON) and a Markdown
report to reports_dir, and prints the report.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import pandas as pd

from stocksense.config import Config, ConfigError, load_config
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.backtest import PERIODS, metric_tables, run_backtest, window_scales
from stocksense.evaluation.diagnostics import repeated_week_levels
from stocksense.evaluation.folds import Window, windows_from_config
from stocksense.evaluation.leakage import forecast_leakage_check
from stocksense.evaluation.selection import candidates_from_tables, select_model
from stocksense.models.baseline import SeasonalNaive


def _fmt_table(df: pd.DataFrame, label_cols: list[str]) -> str:
    cols = label_cols + ["WAPE", "RMSSE", "MAE", "Bias", "Flag", "Rows"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        d = r._asdict()
        vals = [str(d[c]) for c in label_cols] + [
            f"{d['wape']:.1%}", f"{d['rmsse']:.3f}", f"{d['mae']:.2f}", f"{d['bias']:+.1%}",
            "bias > 5%" if d["bias_flag"] else "", f"{d['n_rows']:,}",
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_report(cfg: Config, windows: list[Window], tables: dict[str, pd.DataFrame], selection: dict[str, Any],
                 leakage: list[dict[str, Any]], scored: pd.DataFrame, levels: pd.DataFrame | None = None) -> str:
    out = ["# Seasonal-naive baseline", ""]
    out.append(
        "Forecast = the last 7 known days repeated across the 28-day horizon (missing days fall back to the "
        "same weekday in earlier weeks). Closure days (25 Dec) are forced to 0 and scored. Not-launched days "
        "are excluded. RMSSE scale: each window's training data only, after launch, lag 1."
    )
    out += ["", "## Windows", "", "| Window | Role | Test dates |", "|---|---|---|"]
    out += [f"| {w.number} | {w.role} | {w.test_start.date()} to {w.test_end.date()} |" for w in windows]
    out += ["", "## By window", "", _fmt_table(tables["by_window"], ["window", "role"])]
    out += ["", "## Overall by period", "", _fmt_table(tables["overall"], ["period"])]
    for key, label in (("category", "cat_id"), ("store", "store_id"), ("bucket", "bucket")):
        out += ["", f"## By {key}", "", _fmt_table(tables[key], ["period", label])]
    if levels is not None:
        out += ["", "## Why the bias: the repeated week versus the window", "",
                "Mean daily units, all series, closure days left out. A negative gap means the repeated week was "
                "lower than the window, so repeating it under-forecasts.", "",
                "| Window | Repeated week | Repeated-week mean | Window mean | Gap | Lowest repeated day |", "|---|---|---|---|---|---|"]
        out += [f"| {r.window} | {r.repeated_week} | {r.repeated_week_mean:.0f} | {r.window_mean:.0f} | "
                f"{r.level_gap:+.1%} | {r.lowest_repeated_day} |" for r in levels.itertuples()]
    out += ["", "## Model selection on tuning windows", ""]
    for name, s in selection.items():
        out.append(f"- **{name}**: chose `{s['chosen']}`: {s['reason']}. Mean RMSSE {s['mean_rmsse']:.3f}, "
                   f"WAPE {s['wape']:.1%}, bias {s['bias']:+.1%}{' (FLAG: |bias| > 5%)' if s['bias_flag'] else ''}.")
    closure_rows = scored[scored["is_closure"]]
    out += ["", "## Checks", "",
            f"- Closure rows scored: {len(closure_rows)} (all forecast 0: {bool((closure_rows['forecast'] == 0).all())}); "
            f"their recorded sales sum to {closure_rows['actual'].sum():.0f}.",
            f"- Forecast leakage check (future sales replaced with random values; model rebuilt and refit on the altered panel): "
            f"{sum(r['changed'] for r in leakage)} of {sum(r['forecasts'] for r in leakage):,} forecasts changed.",
            "- Reporting windows 4-6 are shown for the baseline only. Other models stay locked out of them "
            "until Phase 3 selection is final."]
    return "\n".join(out) + "\n"


def run(cfg: Config) -> dict[str, Any]:
    panel = load_panel(cfg)
    windows = windows_from_config(cfg, panel["date"].min(), panel["date"].max())
    model = SeasonalNaive.from_config(cfg)
    scored = run_backtest(lambda: SeasonalNaive.from_config(cfg), panel, cfg, windows).scored
    scales = window_scales(panel, cfg, windows)
    tables = metric_tables(scored, scales, cfg)

    selection: dict[str, Any] = {}
    for period in ("tuning (W1-3)", "tuning excl. W1 (W2-3)"):
        pooled = tables["overall"][tables["overall"]["period"] == period]
        cand = pd.DataFrame([candidates_from_tables(tables["by_window"], pooled, model.name, PERIODS[period])])
        res = select_model(cand, cfg.evaluation.selection, cfg.evaluation.bias_flag_threshold)
        row = res.table.iloc[0]
        selection[period] = {"chosen": res.chosen, "reason": res.reason, "mean_rmsse": float(row["mean_rmsse"]),
                             "wape": float(row["wape"]), "bias": float(row["bias"]), "bias_flag": bool(row["bias_flag"])}

    leakage = forecast_leakage_check(lambda _p: lambda: SeasonalNaive.from_config(cfg), panel, cfg, windows, cfg.project.seed)
    levels = repeated_week_levels(panel, windows, cfg.models.seasonal_naive.season_length_days, cfg.closures.month_days)
    report_md = build_report(cfg, windows, tables, selection, leakage, scored, levels)

    o = cfg.evaluation.outputs
    cfg.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(cfg.paths.reports_dir / o["baseline_forecasts"], index=False)
    metrics = {k: v.to_dict(orient="records") for k, v in tables.items()}
    metrics["selection"] = selection
    metrics["forecast_leakage"] = leakage
    metrics["repeated_week_levels"] = levels.to_dict(orient="records")
    (cfg.paths.reports_dir / o["baseline_metrics"]).write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    (cfg.paths.reports_dir / o["baseline_report"]).write_text(report_md)
    return {"report": report_md, "leakage": leakage, "tables": tables}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
        result = run(cfg)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"Baseline failed: {exc}", file=sys.stderr)
        return 1
    print(result["report"])
    return 0 if all(r["changed"] == 0 for r in result["leakage"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
