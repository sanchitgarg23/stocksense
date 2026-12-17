"""Phase 4 calibration on windows 1-3: `make calibrate`.

1. Time one rolling origin for every frozen model and estimate the whole Phase 4
   run (24 origins plus the leakage re-runs). Stop if it exceeds the budget.
2. Weekly 28-day forecasts at the 12 origins in windows 1-3.
3. Future-sales leakage check at the configured origins in windows 1-3.
4. Check that window-start origins reproduce the Phase 3 forecasts.
5. Scaled errors on days up to 2016-02-28 -> daily and cumulative quantiles,
   and the shift-warning threshold.
6. Write frozen/phase4_rules.json (to be committed and tagged) and a report.

Nothing here reads a sale after 2016-02-28 except the forecasts' own future,
which no model is given (checked by the leakage test).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stocksense.config import Config, ConfigError, load_config
from stocksense.data.future import extend_panel
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.folds import ROLE_TUNING, Window, windows_from_config
from stocksense.evaluation.freeze import FrozenSelectionError, load_verified_frozen
from stocksense.evaluation.rolling import (
    Origin, estimate_seconds, leakage_checks, reproduces_phase3, rolling_origins, run_origins, time_one_origin)
from stocksense.features.build import load_event_dates
from stocksense.inventory.freeze import file_sha256, frozen_settings, write_rules
from stocksense.inventory.shift import fit_threshold, shift_stats
from stocksense.inventory.uncertainty import (
    calibration_errors, cumulative_errors, cumulative_quantiles, daily_quantiles, error_scales)
from stocksense.seed import set_global_seed


class TimeBudgetExceeded(RuntimeError):
    """The estimated Phase 4 run time is above rolling.time_budget_seconds."""


class CalibrationCheckFailed(RuntimeError):
    """A leakage or reproducibility check failed; no rules were written."""


@dataclass
class Context:
    cfg: Config
    frozen: dict[str, Any]
    panel: pd.DataFrame
    windows: list[Window]
    events: pd.DatetimeIndex
    origins: list[Origin]


def load_context(cfg: Config) -> Context:
    frozen = load_verified_frozen(cfg)
    set_global_seed(cfg.project.seed)
    panel = load_panel(cfg)
    windows = windows_from_config(cfg, panel["date"].min(), panel["date"].max())
    end = pd.Timestamp(cfg.uncertainty.calibration_end)
    last_tuning = max(w.test_end for w in windows if w.role == ROLE_TUNING)
    if end != last_tuning:
        raise ConfigError(f"uncertainty.calibration_end ({end.date()}) must be the last day of window 3 ({last_tuning.date()})")
    origins = rolling_origins(cfg, windows)
    bad = [i for i in cfg.rolling.leakage_check_origins if not 1 <= i <= len(origins)]
    if bad:
        raise ConfigError(f"rolling.leakage_check_origins {bad} are outside 1..{len(origins)}")
    return Context(cfg, frozen, panel, windows, load_event_dates(cfg), origins)


def nested_quantiles(df: pd.DataFrame, pool: str, cumulative: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    q: dict[str, Any] = {}
    n: dict[str, Any] = {}
    for (m, g), part in df.groupby(["model", pool]):
        if cumulative:
            part = part.sort_values("horizon_day")
            q.setdefault(m, {})[g] = {f"{p:g}": pp["q"].tolist() for p, pp in part.groupby("prob")}
            n.setdefault(m, {})[g] = part.drop_duplicates("horizon_day")["n"].astype(int).tolist()
        else:
            q.setdefault(m, {})[g] = {f"{p:g}": float(v) for p, v in zip(part["prob"], part["q"])}
            n.setdefault(m, {})[g] = int(part["n"].iloc[0])
    return q, n


def run(cfg: Config, progress: Any = print) -> dict[str, Any]:
    ctx = load_context(cfg)
    H = cfg.forecast.horizon_days
    tuning = [o for o in ctx.origins if o.role == ROLE_TUNING]
    panel = extend_panel(ctx.panel, cfg, max(o.origin for o in tuning) + pd.Timedelta(days=H))

    # 1. Time one origin, estimate everything, stop if over budget.
    first, secs = time_one_origin(cfg, panel, ctx.frozen, ctx.events, tuning[0])
    n_leak = len(cfg.rolling.leakage_check_origins)
    estimate = estimate_seconds(secs, len(ctx.origins) + 1, n_leak)  # +1: the final forecast for the website
    progress(f"Origin 1 took {secs:.0f}s for all models; estimated Phase 4 total {estimate / 60:.0f} min "
             f"({len(ctx.origins)} origins + {n_leak} leakage re-runs x2 + export); budget {cfg.rolling.time_budget_seconds / 60:.0f} min")
    if estimate > cfg.rolling.time_budget_seconds:
        raise TimeBudgetExceeded(f"Estimated {estimate / 3600:.2f} h exceeds the {cfg.rolling.time_budget_seconds / 3600:.2f} h budget")

    # 2. Remaining tuning origins.
    def tick(o: Origin, t: list[dict[str, Any]]) -> None:
        progress(f"origin {o.index} ({o.origin.date()}): " + ", ".join(f"{r['model']} {r['fit_seconds'] + r['predict_seconds']:.0f}s" for r in t))

    rest = run_origins(cfg, panel, ctx.frozen, ctx.events, tuning[1:], rules_verified=False, on_origin_done=tick)
    fc = pd.concat([first["forecasts"], rest["forecasts"]], ignore_index=True)
    timings = pd.concat([first["timings"], rest["timings"]], ignore_index=True)
    sx_log = pd.concat([first["sarimax_log"], rest["sarimax_log"]], ignore_index=True)

    # 3-4. Leakage and reproducibility.
    leak_origins = [ctx.origins[i - 1] for i in cfg.rolling.leakage_check_origins if ctx.origins[i - 1].role == ROLE_TUNING]
    leak = leakage_checks(cfg, panel, ctx.frozen, ctx.events, leak_origins, rules_verified=False)
    progress("Leakage: " + ", ".join(f"{r.model}@{r.origin_index} {r.changed} changed" for r in leak.itertuples()))
    p3_path = cfg.paths.reports_dir / cfg.evaluation.outputs["model_forecasts"]
    repro = reproduces_phase3(fc, pd.read_parquet(p3_path), tuning, cfg) if p3_path.exists() else pd.DataFrame()

    # 5. Calibration.
    origin_map = {o.index: o.origin for o in tuning}
    scales = error_scales(ctx.panel, origin_map, cfg)
    errors = calibration_errors(fc, scales, cfg)
    u = cfg.uncertainty
    dq = daily_quantiles(errors, u.quantile_grid, u.pool_by)
    cq = cumulative_quantiles(cumulative_errors(errors, H), u.quantile_grid, u.pool_by, H)
    stats = shift_stats(ctx.panel, origin_map, cfg)
    threshold = fit_threshold(stats, cfg.shift_warning.target_fire_rate)
    fire_rate = float((stats["log_ratio"].abs() > threshold).mean())

    dq_nested, dq_n = nested_quantiles(dq, u.pool_by, cumulative=False)
    cq_nested, cq_n = nested_quantiles(cq, u.pool_by, cumulative=True)
    rules = {
        "phase": 4,
        "description": "Frozen before windows 4-6: interval quantiles and shift threshold from windows 1-3 only, "
                       "plus every setting that decides intervals, orders and the simulation.",
        "settings": frozen_settings(cfg),
        "phase3_selection_sha256": file_sha256(cfg.evaluation.frozen_selection_file),
        "calibration": {"last_actual_used": u.calibration_end,
                        "origins": [{"index": o.index, "origin": o.origin.date().isoformat(), "window": o.window} for o in tuning],
                        "error_rows": int(len(errors)), "max_date_used": errors["date"].max().date().isoformat()},
        "daily_quantiles": dq_nested, "daily_counts": dq_n,
        "cumulative_quantiles": cq_nested, "cumulative_counts": cq_n,
        "shift_warning": {"threshold": threshold, "fire_rate_on_tuning_origins": fire_rate, "pairs": int(len(stats))},
    }
    failures = []
    if (leak["changed"] > 0).any():
        failures.append("leakage check changed forecasts")
    if len(repro) and not (repro["max_abs_diff"] <= 1e-9).all():
        failures.append("window-start origins do not reproduce the Phase 3 forecasts")
    return {"forecasts": fc, "timings": timings, "sarimax_log": sx_log, "leakage": leak, "repro": repro, "scales": scales,
            "errors": errors, "daily_q": dq, "cum_q": cq, "shift_stats": stats, "rules": rules, "seconds_first_origin": secs,
            "estimate_seconds": estimate, "failures": failures}


def build_report(cfg: Config, res: dict[str, Any]) -> str:
    rules, t = res["rules"], res["timings"]
    pool = cfg.uncertainty.pool_by
    out = ["# Phase 4 calibration (windows 1-3 only)", "",
           f"Rolling origins: {len(rules['calibration']['origins'])} (every {cfg.rolling.step_days} days in windows 1-3). "
           f"Last actual used: {rules['calibration']['max_date_used']}.", "",
           "Sales may understate demand when stockouts occur; the intervals describe units sold.", "",
           "## Run time", "",
           f"First origin, all models: {res['seconds_first_origin']:.0f}s. Estimated total for Phase 4: "
           f"{res['estimate_seconds'] / 60:.0f} min (budget {cfg.rolling.time_budget_seconds / 60:.0f} min).", "",
           "| Model | Fit s per origin | Predict s per origin |", "|---|---|---|"]
    rt = t.groupby("model")[["fit_seconds", "predict_seconds"]].mean()
    out += [f"| {m} | {r.fit_seconds:.1f} | {r.predict_seconds:.1f} |" for m, r in rt.iterrows()]
    sx = res["sarimax_log"]
    if len(sx):
        out += ["", f"SARIMAX fell back to weekday-mean-4 on {int(sx['fallback'].sum())} of {len(sx)} series-origins."]
    out += ["", "## Leakage check (sales after the origin replaced by random values)", "", "| Model | Origin | Forecasts | Changed |", "|---|---|---|---|"]
    out += [f"| {r.model} | {r.origin_index} | {r.forecasts} | {r.changed} |" for r in res["leakage"].itertuples()]
    if len(res["repro"]):
        out += ["", "## Window-start origins versus the Phase 3 forecasts", "", "| Origin | Window | Model | Rows | Max abs difference |", "|---|---|---|---|---|"]
        out += [f"| {r.origin_index} | {r.window} | {r.model} | {r.rows} | {r.max_abs_diff:.2e} |" for r in res["repro"].itertuples()]
    out += ["", "## Daily scaled-error quantiles (80% and 95% bounds)", "", f"| Model | {pool} | n | q0.025 | q0.1 | q0.9 | q0.975 |", "|---|---|---|---|---|---|---|"]
    for m, cats in rules["daily_quantiles"].items():
        for g, q in cats.items():
            out.append(f"| {m} | {g} | {rules['daily_counts'][m][g]:,} | {q['0.025']:+.3f} | {q['0.1']:+.3f} | {q['0.9']:+.3f} | {q['0.975']:+.3f} |")
    sl = f"{cfg.inventory.service_level:g}"
    out += ["", f"## Cumulative scaled-error quantile at the {cfg.inventory.service_level:.0%} service level", "",
            f"| Model | {pool} | h=7 | h=14 | h=21 | h=28 | samples at h=28 |", "|---|---|---|---|---|---|---|"]
    for m, cats in rules["cumulative_quantiles"].items():
        for g, q in cats.items():
            v = q[sl]
            out.append(f"| {m} | {g} | {v[6]:+.2f} | {v[13]:+.2f} | {v[20]:+.2f} | {v[27]:+.2f} | {rules['cumulative_counts'][m][g][27]} |")
    sw = rules["shift_warning"]
    out += ["", "## Shift warning", "",
            f"Threshold on |log((recent + {cfg.shift_warning.smoothing_units:g}) / (reference + {cfg.shift_warning.smoothing_units:g}))|: "
            f"{sw['threshold']:.4f} (the {1 - cfg.shift_warning.target_fire_rate:.0%} quantile over {sw['pairs']} series-origins "
            f"in windows 1-3; fires on {sw['fire_rate_on_tuning_origins']:.1%} of them)."]
    if res["failures"]:
        out += ["", "## FAILED", ""] + [f"- {f}" for f in res["failures"]]
    return "\n".join(out) + "\n"


def write_outputs(cfg: Config, res: dict[str, Any]) -> str:
    o, rd = cfg.inventory.outputs, cfg.paths.reports_dir
    rd.mkdir(parents=True, exist_ok=True)
    res["forecasts"].to_parquet(rd / o["calibration_forecasts"], index=False)
    res["errors"].to_parquet(rd / o["calibration_errors"], index=False)
    report = build_report(cfg, res)
    (rd / o["calibration_report"]).write_text(report, encoding="utf-8")
    if res["failures"]:
        raise CalibrationCheckFailed("; ".join(res["failures"]) + ". No rules file written.")
    write_rules(cfg, res["rules"])
    return report


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(Path(args[0] if args else "config.yaml"))
        res = run(cfg, progress=lambda s: print(s, flush=True))
        report = write_outputs(cfg, res)
    except (ConfigError, FileNotFoundError, ValueError, FrozenSelectionError, TimeBudgetExceeded, CalibrationCheckFailed) as exc:
        print(f"Calibration stopped: {exc}", file=sys.stderr)
        return 1
    print(report)
    print(f"Rules written to {cfg.uncertainty.frozen_rules_file}. Commit them and tag '{cfg.uncertainty.frozen_tag}' "
          "before `make inventory`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

