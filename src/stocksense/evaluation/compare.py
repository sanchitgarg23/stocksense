"""Phase 3 comparison: run every frozen model once on all 6 windows and analyse.

Run with `python -m stocksense.evaluation.compare [config.yaml]` or
`make compare`. Refuses to start unless the frozen selection file is exactly
the version committed under evaluation.frozen_tag; the backtest additionally
checks every model's settings against it before scoring windows 4-6.

Nothing here changes the selection: it was frozen from windows 1-3.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import BASELINE_NAMES, Config, ConfigError, load_config
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.backtest import BacktestResult, check_reporting_access, metric_tables, run_backtest, window_scales
from stocksense.evaluation.diagnostics import explain, mark_scale_driven, series_diagnostics
from stocksense.evaluation.folds import ROLE_REPORTING, ROLE_TUNING, Window, windows_from_config
from stocksense.evaluation.freeze import FrozenSelectionError, load_verified_frozen
from stocksense.evaluation.metrics import pair_rmsse, paired_bootstrap, rmsse_scales, wape
from stocksense.features.build import load_event_dates
from stocksense.models.ensemble import combine
from stocksense.models.registry import factory
from stocksense.seed import set_global_seed

BASE_MODELS = ("seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost")
TREE_MODELS = ("random_forest", "xgboost")
PERIOD_WINDOWS = {"tuning (W1-3)": (1, 2, 3), "tuning excl. W1 (W2-3)": (2, 3), "reporting (W4-6)": (4, 5, 6)}


def permutation_importance(model: Any, panel: pd.DataFrame, closures_mask_fn: Any, n_repeats: int,
                           rng: np.random.Generator) -> pd.DataFrame:
    """WAPE increase when one feature is shuffled across a window's test rows, per bucket."""
    actual = panel.set_index(["series_id", "date"])["units_sold"]
    launched = panel.set_index(["series_id", "date"])["is_launched"]
    rows = []
    for bucket, (keys, X, scale) in model.last_inputs.items():
        idx = pd.MultiIndex.from_frame(keys.astype({"series_id": str}))
        y = actual.reindex(idx).to_numpy(dtype=float)
        keep = launched.reindex(idx).fillna(False).to_numpy(dtype=bool) & ~closures_mask_fn(keys["date"])
        Xk, yk, sk = X[keep].reset_index(drop=True), y[keep], scale[keep]
        base = wape(yk, np.clip(model.predict_encoded(bucket, Xk, sk), 0, None))
        for col in Xk.columns:
            incs = []
            for _ in range(n_repeats):
                Xp = Xk.copy()
                # Shuffle as a Series so categorical columns keep their dtype (and categories).
                Xp[col] = Xp[col].iloc[rng.permutation(len(Xp))].reset_index(drop=True)
                incs.append(wape(yk, np.clip(model.predict_encoded(bucket, Xp, sk), 0, None)) - base)
            rows.append({"bucket": bucket, "feature": col, "wape_increase": float(np.mean(incs))})
    return pd.DataFrame(rows)


def _ensemble_scored(results: dict[str, BacktestResult], members: list[str]) -> pd.DataFrame:
    keys = ["series_id", "date"]
    parts = []
    for w in sorted(results[members[0]].scored["window"].unique()):
        member = [results[m].scored[results[m].scored["window"] == w] for m in members]
        ens = combine([f[keys + ["forecast"]] for f in member])
        parts.append(member[0].drop(columns=["forecast", "model"]).merge(ens, on=keys).assign(model="ensemble"))
    return pd.concat(parts, ignore_index=True)


def run(cfg: Config) -> dict[str, Any]:
    frozen = load_verified_frozen(cfg)
    set_global_seed(cfg.project.seed)
    rng = np.random.default_rng(cfg.project.seed)
    panel = load_panel(cfg)
    windows = windows_from_config(cfg, panel["date"].min(), panel["date"].max())
    events = load_event_dates(cfg)
    scales = window_scales(panel, cfg, windows)
    tuning_nums = {w.number for w in windows if w.role == ROLE_TUNING}
    members = list(frozen["models"]["ensemble"]["settings"]["members"])
    check_reporting_access(factory("ensemble", cfg, events, frozen["models"]["ensemble"]["settings"])(), windows, cfg, frozen)

    results: dict[str, BacktestResult] = {}
    wall: dict[str, float] = {}
    importance: list[pd.DataFrame] = []
    closure_mask = lambda d: np.asarray(pd.DatetimeIndex(d).strftime("%m-%d").isin(list(cfg.closures.month_days)))  # noqa: E731
    for name in BASE_MODELS:
        set_global_seed(cfg.project.seed)
        settings = frozen["models"][name]["settings"]
        t0 = time.perf_counter()
        results[name] = run_backtest(factory(name, cfg, events, settings), panel, cfg, windows, frozen=frozen,
                                     keep_windows=tuning_nums if name in TREE_MODELS else None)
        wall[name] = time.perf_counter() - t0
        print(f"{name}: 6 windows in {wall[name]:.0f}s", flush=True)
        for wnum, model in results[name].models.items():  # tuning windows only
            imp = permutation_importance(model, panel, closure_mask, cfg.evaluation.importance_repeats, rng)
            importance.append(imp.assign(model=name, window=wnum))
        results[name].models.clear()

    scored = pd.concat([r.scored for r in results.values()] + [_ensemble_scored(results, members)], ignore_index=True)
    models = list(BASE_MODELS) + ["ensemble"]
    _selected, best_base = frozen["selected_model"], frozen["best_baseline"]  # lookup kept: fails loudly if missing

    # Metric tables per model.
    tables: dict[str, pd.DataFrame] = {}
    for m in models:
        for key, t in metric_tables(scored[scored["model"] == m], scales, cfg).items():
            tables.setdefault(key, []).append(t.assign(model=m))  # type: ignore[arg-type]
    tables = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}  # type: ignore[arg-type]
    ov = tables["overall"]
    base_ov = ov[ov["model"] == best_base].set_index("period")
    ov["rmsse_improvement_vs_best_baseline"] = 1 - ov["rmsse"] / ov["period"].map(base_ov["rmsse"])
    ov["wape_improvement_vs_best_baseline"] = 1 - ov["wape"] / ov["period"].map(base_ov["wape"])

    # Reproducibility: windows 1-3 rerun versus the frozen tuning scores.
    by_w = tables["by_window"]
    repro = {m: {"frozen_mean_rmsse": frozen["tuning_scores"][m]["mean_rmsse"],
                 "rerun_mean_rmsse": float(by_w[(by_w["model"] == m) & by_w["window"].isin(tuning_nums)]["rmsse"].mean())}
             for m in models}
    for r in repro.values():
        r["abs_diff"] = abs(r["frozen_mean_rmsse"] - r["rerun_mean_rmsse"])

    # Per-series RMSSE, bootstrap and wins.
    pairs = pd.concat([pair_rmsse(scored[scored["model"] == m], scales).assign(model=m) for m in models], ignore_index=True)
    boot, wins = {}, {}
    for period, wins_w in PERIOD_WINDOWS.items():
        per_series = pairs[pairs["window"].isin(wins_w)].groupby(["model", "series_id"])["rmsse"].mean().unstack("model")
        for m in [x for x in models if x not in BASELINE_NAMES]:
            boot.setdefault(period, {})[m] = paired_bootstrap(
                (per_series[m] - per_series[best_base]).to_numpy(), cfg.evaluation.bootstrap_resamples,
                cfg.evaluation.bootstrap_confidence, np.random.default_rng(cfg.project.seed))
        wins[period] = per_series[models].idxmin(axis=1).value_counts().reindex(models, fill_value=0).astype(int).to_dict()

    # Run times (seconds per window); the ensemble costs the sum of its members.
    times = pd.concat([r.timings for r in results.values()], ignore_index=True)
    rt = times.groupby("model")[["fit_seconds", "predict_seconds"]].mean()
    rt.loc["ensemble"] = rt.loc[members].sum()
    rt["windows"] = 6

    # SARIMAX fallbacks.
    fb = pd.concat(results["sarimax"].fit_logs, ignore_index=True) if results["sarimax"].fit_logs else pd.DataFrame()
    fallback = {
        "total": int(fb["fallback"].sum()) if len(fb) else 0,
        "series_windows": int(len(fb)),
        "by_window": fb.groupby("window")["fallback"].sum().astype(int).to_dict() if len(fb) else {},
        "reasons": fb.loc[fb["fallback"], "reason"].value_counts().to_dict() if len(fb) else {},
        "series": sorted(fb.loc[fb["fallback"], "series_id"].unique().tolist()) if len(fb) else [],
    }

    imp = pd.concat(importance, ignore_index=True) if importance else pd.DataFrame()
    imp_summary = (imp.groupby(["model", "feature"])["wape_increase"].mean().reset_index()
                   .sort_values(["model", "wape_increase"], ascending=[True, False])) if len(imp) else imp

    extremes = series_extremes(cfg, panel, scored, windows, frozen["selected_model"], scales)
    return {"frozen": frozen, "scored": scored, "tables": tables, "repro": repro, "bootstrap": boot, "wins": wins,
            "run_times": rt.reset_index(), "wall": wall, "fallback": fallback, "importance": imp, "importance_summary": imp_summary,
            "extremes": extremes, "windows": windows}


def series_extremes(cfg: Config, panel: pd.DataFrame, scored: pd.DataFrame, windows: list[Window], selected: str,
                    scales: pd.DataFrame) -> list[dict[str, Any]]:
    """Five best and five worst series for the selected model on windows 4-6 (by per-series RMSSE),
    with WAPE, bias, RMSSE on a recent scale and the scale-driven mark."""
    rep = [w for w in windows if w.role == ROLE_REPORTING]
    nums = [w.number for w in rep]
    sel_rep = scored[(scored["model"] == selected) & scored["window"].isin(nums)]
    diag = series_diagnostics(panel, sel_rep, rep[0].origin, cfg.closures.month_days)
    diag["rmsse"] = pair_rmsse(sel_rep, scales).groupby("series_id")["rmsse"].mean()
    recent = rmsse_scales(panel, {w.number: w.origin for w in rep}, cfg.metrics.rmsse_scale_lag_days,
                          cfg.closures.month_days, days=cfg.evaluation.recent_scale_days)
    diag["rmsse_recent"] = pair_rmsse(sel_rep, recent).groupby("series_id")["rmsse"].mean()
    diag["scale_driven"] = mark_scale_driven(diag)
    ranked = diag.sort_values("rmsse")
    out = []
    for label, part in (("best", ranked.head(5)), ("worst", ranked.tail(5).iloc[::-1])):
        for sid, row in part.iterrows():
            ev, spec = explain(row, label, cfg.evaluation.recent_scale_days)
            out.append({"group": label, "series_id": sid, "rmsse": float(row["rmsse"]), "wape": float(row["wape"]),
                        "bias": float(row["bias"]), "rmsse_recent": float(row["rmsse_recent"]),
                        "scale_driven": bool(row["scale_driven"]), "evidence": ev, "speculation": spec})
    return out


def _fmt_metrics(df: pd.DataFrame, label_cols: list[str], extra: list[str] | None = None) -> str:
    cols = label_cols + ["WAPE", "RMSSE", "MAE", "Bias", "Flag"] + [e[1] for e in (extra or [])]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.to_dict(orient="records"):
        vals = [str(r[c]) for c in label_cols] + [f"{r['wape']:.1%}", f"{r['rmsse']:.3f}", f"{r['mae']:.2f}",
                                                  f"{r['bias']:+.1%}", "bias > 5%" if r["bias_flag"] else ""]
        vals += [f"{r[k]:+.1%}" for k, _ in (extra or [])]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_report(cfg: Config, res: dict[str, Any]) -> str:
    fz = res["frozen"]
    t = res["tables"]
    order = {m: i for i, m in enumerate(list(BASE_MODELS) + ["ensemble"])}
    srt = lambda d, *k: d.sort_values(list(k) + ["model"], key=lambda s: s.map(order) if s.name == "model" else s)  # noqa: E731
    imp_cols = [("rmsse_improvement_vs_best_baseline", "RMSSE vs best baseline"), ("wape_improvement_vs_best_baseline", "WAPE vs best baseline")]
    out = ["# Phase 3 model comparison", "",
           f"Frozen selection (tag `{cfg.evaluation.frozen_tag}`), chosen on windows 1-3 only: **`{fz['selected_model']}`** "
           f"({fz['selection_reason']}). Baseline to beat: `{fz['best_baseline']}`. Windows 4-6 were scored once, after the freeze.", "",
           "Sales may understate demand when stockouts occur: the target is units sold, and M5 has no stock records.", ""]
    for period in PERIOD_WINDOWS:
        out += [f"## {period}", "", _fmt_metrics(srt(t["overall"][t["overall"]["period"] == period], "model"), ["model"], imp_cols), ""]
    out += ["## By window", "", _fmt_metrics(srt(t["by_window"], "window", "model"), ["window", "model"]), ""]
    for key, col in (("category", "cat_id"), ("store", "store_id"), ("bucket", "bucket")):
        sub = t[key][t[key]["period"].isin(["tuning (W1-3)", "reporting (W4-6)"])]
        out += [f"## By {key}", "", _fmt_metrics(srt(sub, "period", col, "model"), ["period", col, "model"]), ""]
    out += [f"## Paired bootstrap: per-series RMSSE difference versus `{fz['best_baseline']}`", "",
            f"{cfg.evaluation.bootstrap_resamples:,} resamples of the series; {cfg.evaluation.bootstrap_confidence:.0%} interval. "
            "Negative = lower RMSSE than the baseline. The bootstrap treats the series as independent; series in the "
            "same store or category share shocks, so the intervals may be too narrow.", "",
            "| Period | Model | Series | Mean difference | Interval | Clear improvement? |", "|---|---|---|---|---|---|"]
    for period, by_model in res["bootstrap"].items():
        for m, b in by_model.items():
            clear = "yes" if b["ci_high"] < 0 else ("no: interval includes 0" if b["ci_low"] <= 0 <= b["ci_high"] else "no: worse")
            mark = " (selected)" if m == fz["selected_model"] else ""
            out.append(f"| {period} | {m}{mark} | {b['n_series']} | {b['mean_diff']:+.4f} | [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] | {clear} |")
    out += ["", "## Series won (lowest per-series RMSSE)", "", "| Period | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    out += [f"| {p} | " + " | ".join(str(w[m]) for m in order) + " |" for p, w in res["wins"].items()]
    rt = res["run_times"]
    out += ["", "## Run time (mean seconds per window, all 90 series)", "", "| Model | Fit | Predict |", "|---|---|---|"]
    out += [f"| {r.model} | {r.fit_seconds:.1f} | {r.predict_seconds:.1f} |" for r in srt(rt, "model").itertuples()]
    fb = res["fallback"]
    out += ["", "## SARIMAX fallbacks", "",
            f"{fb['total']} of {fb['series_windows']} series-windows fell back to `{cfg.models.sarimax.fallback}`. "
            f"By window: {fb['by_window']}. Reasons: {fb['reasons'] or 'none'}."]
    out += ["", "## Permutation importance (windows 1-3; WAPE increase when the feature is shuffled)", ""]
    s = res["importance_summary"]
    for m in TREE_MODELS:
        top = s[s["model"] == m].head(15)
        out += [f"**{m}**", "", "| Feature | WAPE increase |", "|---|---|"] + [f"| {r.feature} | {r.wape_increase:+.2%} |" for r in top.itertuples()] + [""]
    rd = cfg.evaluation.recent_scale_days
    out += [f"## Best and worst series for `{fz['selected_model']}` (windows 4-6)", "",
            "Ranked by per-series RMSSE. Evidence = computed from the data. Speculation = a possible cause the data "
            f"cannot confirm. **Scale-driven** = RMSSE at or below the median of all series, but above the median when "
            f"the error is scaled by the series' last {rd} days before each window instead of its whole history: "
            "the series looks good only because it used to move much more.", "",
            f"| Group | Series | RMSSE | WAPE | Bias | RMSSE, {rd}-day scale | Scale-driven |", "|---|---|---|---|---|---|---|"]
    out += [f"| {e['group']} | `{e['series_id']}` | {e['rmsse']:.3f} | {e['wape']:.0%} | {e['bias']:+.0%} | "
            f"{e['rmsse_recent']:.2f} | {'yes' if e['scale_driven'] else ''} |" for e in res["extremes"]]
    out.append("")
    for e in res["extremes"]:
        out.append(f"- **{e['group']}** `{e['series_id']}`. Evidence: {'; '.join(e['evidence'])}. "
                   f"Speculation: {'; '.join(e['speculation'])}.")
    out += ["", "## Reproducibility", "", "Windows 1-3 rerun here versus the frozen tuning scores (mean RMSSE):", "",
            "| Model | Frozen | Rerun | Difference |", "|---|---|---|---|"]
    out += [f"| {m} | {r['frozen_mean_rmsse']:.6f} | {r['rerun_mean_rmsse']:.6f} | {r['abs_diff']:.2e} |" for m, r in res["repro"].items()]
    return "\n".join(out) + "\n"


def write_outputs(cfg: Config, res: dict[str, Any]) -> str:
    o, rd = cfg.evaluation.outputs, cfg.paths.reports_dir
    rd.mkdir(parents=True, exist_ok=True)
    res["scored"].to_parquet(rd / o["model_forecasts"], index=False)
    res["importance"].to_csv(rd / o["importance"], index=False)
    metrics = {k: v.to_dict(orient="records") for k, v in res["tables"].items()}
    metrics |= {"selected_model": res["frozen"]["selected_model"], "best_baseline": res["frozen"]["best_baseline"],
                "bootstrap": res["bootstrap"], "wins": res["wins"], "run_times": res["run_times"].to_dict(orient="records"),
                "wall_seconds": res["wall"], "sarimax_fallbacks": res["fallback"], "reproducibility": res["repro"],
                "extremes": res["extremes"], "importance_summary": res["importance_summary"].to_dict(orient="records")}
    (rd / o["comparison_metrics"]).write_text(json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8")
    report = build_report(cfg, res)
    (rd / o["comparison_report"]).write_text(report, encoding="utf-8")
    return report


def rebuild_report(cfg: Config) -> str:
    """Rewrite the comparison report from the saved Phase 3 outputs, without fitting or scoring any model.

    Only the best/worst list is recomputed (from the saved forecasts); every table
    is read back from comparison_metrics.json and must be unchanged.
    """
    frozen = load_verified_frozen(cfg)
    o, rd = cfg.evaluation.outputs, cfg.paths.reports_dir
    saved = json.loads((rd / o["comparison_metrics"]).read_text(encoding="utf-8"))
    scored = pd.read_parquet(rd / o["model_forecasts"])
    panel = load_panel(cfg)
    windows = windows_from_config(cfg, panel["date"].min(), panel["date"].max())
    scales = window_scales(panel, cfg, windows)
    res = {"frozen": frozen, "tables": {k: pd.DataFrame(saved[k]) for k in ("by_window", "overall", "category", "store", "bucket")},
           "repro": saved["reproducibility"], "bootstrap": saved["bootstrap"], "wins": saved["wins"],
           "run_times": pd.DataFrame(saved["run_times"]), "wall": saved["wall_seconds"], "fallback": saved["sarimax_fallbacks"],
           "importance_summary": pd.DataFrame(saved["importance_summary"]),
           "extremes": series_extremes(cfg, panel, scored, windows, frozen["selected_model"], scales)}
    saved["extremes"] = res["extremes"]
    (rd / o["comparison_metrics"]).write_text(json.dumps(saved, indent=2, default=str) + "\n", encoding="utf-8")
    report = build_report(cfg, res)
    (rd / o["comparison_report"]).write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        report_only = "--report-only" in args
        paths = [a for a in args if a != "--report-only"]
        cfg = load_config(Path(paths[0] if paths else "config.yaml"))
        if report_only:
            report = rebuild_report(cfg)
        else:
            res = run(cfg)
            report = write_outputs(cfg, res)
    except (ConfigError, FileNotFoundError, ValueError, FrozenSelectionError) as exc:
        print(f"Comparison failed: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
