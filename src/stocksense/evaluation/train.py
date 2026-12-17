"""Phase 3 training: tune on windows 1-3 only, select, and write the frozen selection.

Run with `python -m stocksense.evaluation.train [config.yaml]` or `make train`.

1. SARIMAX: time a few series; if the full run would exceed the budget, use
   the reduced training length. Choose each series' order by AIC on data up to
   the window-1 origin.
2. Run every configuration (2 baselines, SARIMAX, every Random Forest and
   XGBoost configuration) on windows 1-3, refitting before each window. Log
   each configuration's per-window scores and run times.
3. Pick the best configuration per model family with the selection rule, add
   the equal-weight ensemble of the three tuned families, then apply the rule
   across all models. The better baseline is the one to beat.
4. Run the future-sales leakage check on every selected model.
5. Write the frozen selection file (to be committed and tagged) and a report.

Reporting windows 4-6 are never touched here.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from stocksense.config import BASELINE_NAMES, Config, ConfigError, load_config
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.backtest import run_backtest, window_scales
from stocksense.evaluation.folds import ROLE_TUNING, Window, windows_from_config
from stocksense.evaluation.freeze import write_frozen
from stocksense.evaluation.leakage import forecast_leakage_check
from stocksense.evaluation.metrics import summarize
from stocksense.evaluation.selection import select_model
from stocksense.features.build import load_event_dates
from stocksense.models.ensemble import combine
from stocksense.models.registry import factory
from stocksense.models.sarimax import candidate_key, estimate_full_run, select_orders
from stocksense.seed import set_global_seed

FAMILIES = ("seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost")


def score_config(scored: pd.DataFrame, scales: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict[str, float]]:
    """Per-window metrics and the candidate summary (mean window RMSSE, pooled WAPE and bias)."""
    thr = cfg.evaluation.bias_flag_threshold
    per = summarize(scored, scales, ["window"], thr)
    pooled = summarize(scored, scales, [], thr).iloc[0]
    return per, {"mean_rmsse": float(per["rmsse"].mean()), "wape": float(pooled["wape"]),
                 "bias": float(pooled["bias"]), "mae": float(pooled["mae"])}


def _git_state(path: Path) -> dict[str, Any]:
    def run(args: list[str]) -> str:
        r = subprocess.run(["git", *args], cwd=path, capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""
    return {"head": run(["rev-parse", "HEAD"]), "branch": run(["branch", "--show-current"]),
            "uncommitted_changes": bool(run(["status", "--porcelain"]))}


def tune(cfg: Config, panel: pd.DataFrame, windows: list[Window], events: pd.DatetimeIndex,
         log: Any = print) -> dict[str, Any]:
    """Everything in the module docstring except writing files. Uses tuning windows only."""
    tuning = [w for w in windows if w.role == ROLE_TUNING]
    scales = window_scales(panel, cfg, tuning)
    w1_train = panel[panel["date"] <= tuning[0].origin]
    sx = cfg.models.sarimax

    # SARIMAX: time check, then order selection on data before window 1.
    t0 = time.perf_counter()
    timing = estimate_full_run(w1_train, cfg, cfg.backtest.n_windows)
    train_days = sx.reduced_train_days if timing["over_budget"] else sx.train_days
    timing["train_days_used"] = train_days
    log(f"SARIMAX time check: {timing['estimated_full_run_seconds']:.0f}s estimated "
        f"(budget {timing['budget_seconds']:.0f}s) -> train_days = {train_days}")
    orders, order_log = select_orders(w1_train, cfg, train_days)
    order_seconds = time.perf_counter() - t0
    log(f"SARIMAX orders chosen by AIC for {sum(o is not None for o in orders.values())}/{len(orders)} series "
        f"in {order_seconds:.0f}s")

    configs: list[tuple[str, str, dict[str, Any] | None]] = [
        ("seasonal_naive", "sn", None),
        ("weekday_mean_4", "wm4", None),
        ("sarimax", "sx", {"orders": {s: (candidate_key(c) if c else None) for s, c in orders.items()}, "train_days": train_days}),
    ]
    configs += [("random_forest", c["config_id"], c) for c in cfg.models.random_forest.configs]
    configs += [("xgboost", c["config_id"], c) for c in cfg.models.xgboost.configs]

    log_rows, summary_rows, forecasts, fallback_logs, settings_by_id = [], [], [], [], {}
    for family, cid, params in configs:
        set_global_seed(cfg.project.seed)
        make = factory(family, cfg, events, params)
        settings_by_id[cid] = make().settings
        t = time.perf_counter()
        res = run_backtest(make, panel, cfg, tuning)
        wall = time.perf_counter() - t
        per, summ = score_config(res.scored, scales, cfg)
        for r in per.itertuples():
            tm = res.timings[res.timings["window"] == r.window].iloc[0]
            log_rows.append({"model": family, "config_id": cid, "params": json.dumps(params, default=str) if family not in ("sarimax",) else json.dumps({"train_days": train_days}),
                             "window": r.window, "wape": r.wape, "rmsse": r.rmsse, "mae": r.mae, "bias": r.bias,
                             "fit_seconds": tm["fit_seconds"], "predict_seconds": tm["predict_seconds"]})
        summary_rows.append({"model": family, "config_id": cid, **summ, "fit_seconds": float(res.timings["fit_seconds"].sum()),
                             "predict_seconds": float(res.timings["predict_seconds"].sum()), "wall_seconds": wall})
        forecasts.append(res.scored.assign(config_id=cid))
        fallback_logs += res.fit_logs if family == "sarimax" else []
        log(f"{cid:>5} {family:<15} mean RMSSE {summ['mean_rmsse']:.4f}  WAPE {summ['wape']:.1%}  "
            f"bias {summ['bias']:+.1%}  ({wall:.0f}s)")

    summary = pd.DataFrame(summary_rows)
    # Best configuration per family, by the selection rule.
    chosen: dict[str, dict[str, Any]] = {}
    for family in FAMILIES:
        fam = summary[summary["model"] == family].rename(columns={"model": "family", "config_id": "model"})
        res = select_model(fam[["model", "mean_rmsse", "wape", "bias"]], cfg.evaluation.selection, cfg.evaluation.bias_flag_threshold)
        row = fam[fam["model"] == res.chosen].iloc[0]
        chosen[family] = {"config_id": res.chosen, "settings": settings_by_id[res.chosen], "reason": res.reason,
                          "mean_rmsse": row["mean_rmsse"], "wape": row["wape"], "bias": row["bias"], "mae": row["mae"]}

    # Equal-weight ensemble of the chosen tuned families (no weights tuned).
    all_fc = pd.concat(forecasts, ignore_index=True)
    members = list(cfg.models.ensemble.members)
    member_fc = [all_fc[all_fc["config_id"] == chosen[m]["config_id"]] for m in members]
    keys = ["series_id", "date"]
    ens = combine([f[keys + ["forecast"]] for f in member_fc])
    ens_scored = member_fc[0].drop(columns=["forecast", "model", "config_id"]).merge(ens, on=keys)
    ens_scored["model"], ens_scored["config_id"] = "ensemble", "ens"
    _, ens_summ = score_config(ens_scored, scales, cfg)
    chosen["ensemble"] = {"config_id": "ens", "settings": {"weights": "equal", "members": {m: chosen[m]["settings"] for m in members}},
                          "reason": "equal-weight mean of the chosen " + ", ".join(members), **ens_summ}
    all_fc = pd.concat([all_fc, ens_scored], ignore_index=True)

    table = pd.DataFrame([{"model": m, **{k: c[k] for k in ("mean_rmsse", "wape", "bias", "mae")}} for m, c in chosen.items()])
    final = select_model(table[["model", "mean_rmsse", "wape", "bias"]], cfg.evaluation.selection, cfg.evaluation.bias_flag_threshold)
    base_tbl = table[table["model"].isin(BASELINE_NAMES)]
    best_baseline = select_model(base_tbl[["model", "mean_rmsse", "wape", "bias"]], cfg.evaluation.selection,
                                 cfg.evaluation.bias_flag_threshold)
    log(f"Selected: {final.chosen} ({final.reason}); best baseline: {best_baseline.chosen}")

    # Leakage check on every selected model; the ensemble combines its members' checked forecasts.
    leak: dict[str, list[dict[str, Any]]] = {}
    check_windows = [w for w in tuning if w.number in cfg.evaluation.leakage_check_windows]
    for family in FAMILIES:
        s = chosen[family]["settings"] if family not in BASELINE_NAMES else None
        leak[family] = forecast_leakage_check(lambda _p, f=family, s=s: factory(f, cfg, events, s), panel, cfg,
                                              check_windows, cfg.project.seed, return_forecasts=True)
        log(f"Leakage check {family}: {sum(r['changed'] for r in leak[family])} forecasts changed")
    leak["ensemble"] = []
    for i, w in enumerate(check_windows):
        a = combine([leak[m][i]["original"] for m in members])
        z = combine([leak[m][i]["perturbed"] for m in members])
        leak["ensemble"].append({"window": w.number, "forecasts": len(a), "changed": int((a["forecast"] != z["forecast"]).sum())})
    leak_summary = {m: [{k: v for k, v in r.items() if k not in ("original", "perturbed")} for r in rows] for m, rows in leak.items()}

    return {
        "summary": summary, "log": pd.DataFrame(log_rows), "chosen": chosen, "final": final, "best_baseline": best_baseline,
        "table": final.table, "forecasts": all_fc, "order_log": order_log, "orders": orders, "timing": timing,
        "order_seconds": order_seconds, "fallback_log": pd.concat(fallback_logs, ignore_index=True) if fallback_logs else pd.DataFrame(),
        "leakage": leak_summary,
    }


def frozen_payload(cfg: Config, result: dict[str, Any], repo_dir: Path) -> dict[str, Any]:
    chosen = result["chosen"]
    return {
        "phase": 3,
        "rule": {"metric": cfg.evaluation.selection.metric, "tie_tolerance": cfg.evaluation.selection.tie_tolerance,
                 "tiebreak_metric": cfg.evaluation.selection.tiebreak_metric, "windows": list(cfg.backtest.tuning_windows)},
        "selected_model": result["final"].chosen,
        "selection_reason": result["final"].reason,
        "best_baseline": result["best_baseline"].chosen,
        "models": {m: {"config_id": c["config_id"], "settings": c["settings"]} for m, c in chosen.items()},
        # Full precision, so `make compare` can check that its rerun of windows 1-3 reproduces these exactly.
        "tuning_scores": {m: {k: float(c[k]) for k in ("mean_rmsse", "wape", "bias", "mae")} for m, c in chosen.items()},
        "sarimax_time_check": {k: v for k, v in result["timing"].items()},
        "trained_from": _git_state(repo_dir),
    }


def _md_table(df: pd.DataFrame, cols: list[str], fmt: dict[str, str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(format(v, fmt.get(c, "")) if c in fmt else str(v) for c, v in zip(cols, r)) + " |")
    return "\n".join(lines)


def build_report(cfg: Config, result: dict[str, Any]) -> str:
    fmt = {"mean_rmsse": ".4f", "wape": ".1%", "bias": "+.1%", "mae": ".2f", "fit_seconds": ".1f", "predict_seconds": ".1f", "wall_seconds": ".0f"}
    t = result["timing"]
    fb = result["fallback_log"]
    n_fb = int(fb["fallback"].sum()) if len(fb) else 0
    out = ["# Phase 3 training (tuning windows 1-3 only)", "",
           f"Selection rule: lowest mean RMSSE over windows 1-3; within {cfg.evaluation.selection.tie_tolerance:.0%} the lower "
           f"WAPE wins; |bias| > {cfg.evaluation.bias_flag_threshold:.0%} is flagged.", "",
           f"**Selected model: `{result['final'].chosen}`** ({result['final'].reason}). "
           f"Baseline to beat: `{result['best_baseline'].chosen}`.", "",
           "## Models (best configuration per family)", "",
           _md_table(result["table"].merge(pd.DataFrame([{"model": m, "config_id": c["config_id"], "mae": c["mae"]} for m, c in result["chosen"].items()]), on="model"),
                     ["model", "config_id", "mean_rmsse", "wape", "mae", "bias", "within_tolerance", "bias_flag"], fmt),
           "", "## Every configuration tried", "",
           _md_table(result["summary"], ["model", "config_id", "mean_rmsse", "wape", "bias", "fit_seconds", "predict_seconds", "wall_seconds"], fmt),
           "", "## SARIMAX", "",
           f"- Time check on {len(t['series_timed'])} series: {t['per_series_seconds']:.1f}s per series (order selection + "
           f"{cfg.backtest.n_windows} refits), estimated full run {t['estimated_full_run_seconds']:.0f}s on {t['workers']} workers "
           f"against a budget of {t['budget_seconds']:.0f}s. Training length: "
           f"{'all days since launch' if t['train_days_used'] is None else str(t['train_days_used']) + ' days'}.",
           f"- Order selection took {result['order_seconds']:.0f}s. Orders chosen: "
           + ", ".join(f"{k} x{v}" for k, v in pd.Series([candidate_key(o) if o else 'none' for o in result['orders'].values()]).value_counts().items()) + ".",
           f"- Fallbacks to `{cfg.models.sarimax.fallback}` on windows 1-3: {n_fb} of {len(fb)} series-windows."]
    if n_fb:
        out.append("- Reasons: " + "; ".join(f"{r} x{n}" for r, n in fb.loc[fb['fallback'], 'reason'].value_counts().items()) + ".")
    out += ["", "## Future-sales leakage check (windows " + ", ".join(map(str, cfg.evaluation.leakage_check_windows)) + ")", ""]
    out += [f"- {m}: {sum(r['changed'] for r in rows)} of {sum(r['forecasts'] for r in rows):,} forecasts changed"
            for m, rows in result["leakage"].items()]
    return "\n".join(out) + "\n"


def run(cfg: Config, config_path: Path) -> dict[str, Any]:
    set_global_seed(cfg.project.seed)
    panel = load_panel(cfg)
    windows = windows_from_config(cfg, panel["date"].min(), panel["date"].max())
    events = load_event_dates(cfg)
    result = tune(cfg, panel, windows, events)
    leaked = {m: sum(r["changed"] for r in rows) for m, rows in result["leakage"].items()}
    o, rd = cfg.evaluation.outputs, cfg.paths.reports_dir
    rd.mkdir(parents=True, exist_ok=True)
    result["log"].to_csv(rd / o["tuning_log"], index=False)
    result["summary"].to_csv(rd / o["tuning_summary"], index=False)
    result["order_log"].to_csv(rd / o["sarimax_orders"], index=False)
    result["fallback_log"].to_csv(rd / o["sarimax_fallbacks"], index=False)
    result["forecasts"].to_parquet(rd / o["tuning_forecasts"], index=False)
    report = build_report(cfg, result)
    (rd / o["train_report"]).write_text(report, encoding="utf-8")
    if any(leaked.values()):
        raise RuntimeError(f"Leakage check failed: {leaked}. Nothing was frozen.")
    path = write_frozen(cfg, frozen_payload(cfg, result, config_path.resolve().parent))
    result["frozen_path"], result["report"] = path, report
    return result


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0] if args else "config.yaml")
    try:
        cfg = load_config(path)
        result = run(cfg, path)
    except (ConfigError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    print(result["report"])
    print(f"Frozen selection written to {result['frozen_path']}. Commit it and tag it "
          f"'{cfg.evaluation.frozen_tag}' before `make compare`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
