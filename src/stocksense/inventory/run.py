"""Phase 4 on windows 4-6: `make inventory`. Runs only after the rules are frozen and tagged.

1. Weekly 28-day forecasts at the 12 origins in windows 4-6 (frozen Phase 3
   settings), plus the leakage check at the configured origin(s) there.
2. Daily and cumulative interval coverage and width (nothing is adjusted).
3. Shift warning: how often it fires and whether flagged series have larger errors.
4. 84-day inventory simulation per model; service-level, lead-time and
   lost-sale-cost comparisons; bootstrap of the cost difference between the
   selected model and the best baseline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config, ConfigError, load_config
from stocksense.data.future import extend_panel
from stocksense.evaluation.folds import ROLE_REPORTING, ROLE_TUNING
from stocksense.evaluation.freeze import FrozenSelectionError
from stocksense.evaluation.metrics import paired_bootstrap
from stocksense.evaluation.rolling import ALL_MODELS, leakage_checks, reproduces_phase3, run_origins
from stocksense.features.closures import observed_sales
from stocksense.inventory.calibrate import load_context
from stocksense.inventory.freeze import load_verified_rules
from stocksense.inventory.policy import protection_days
from stocksense.inventory.shift import apply_flag, compare_flagged, scaled_abs_errors, shift_stats
from stocksense.inventory.simulate import aggregate, initial_stock, series_summary, simulate
from stocksense.inventory.uncertainty import (
    add_daily_intervals, coverage_tables, cumulative_coverage, cumulative_table, error_scales)

CUM_HORIZONS = (7, 14, 21, 28)
MUTED = "#b3b3b3"  # models other than the selected one and the baseline


class InventoryCheckFailed(RuntimeError):
    """A leakage or reproducibility check failed on windows 4-6."""


def quantile_frames(rules: dict[str, Any], pool: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = [{"model": m, pool: g, "prob": float(p), "q": q}
         for m, cats in rules["daily_quantiles"].items() for g, qs in cats.items() for p, q in qs.items()]
    c = [{"model": m, pool: g, "prob": float(p), "horizon_day": h + 1, "q": v}
         for m, cats in rules["cumulative_quantiles"].items() for g, qs in cats.items() for p, vals in qs.items()
         for h, v in enumerate(vals)]
    return pd.DataFrame(d), pd.DataFrame(c)


def cum_quantile(rules: dict[str, Any], model: str, cat: str, prob: float, days: int) -> float:
    return float(rules["cumulative_quantiles"][model][cat][f"{prob:g}"][days - 1])


class Simulator:
    """Holds the 84-day demand, prices, starting stock and each model's forecasts at the review days."""

    def __init__(self, cfg: Config, panel: pd.DataFrame, cum: pd.DataFrame, rules: dict[str, Any],
                 origins: list[Any]) -> None:
        self.cfg, self.rules = cfg, rules
        rep = [o for o in origins if o.role == ROLE_REPORTING]
        self.start = rep[0].origin + pd.Timedelta(days=1)
        n_days = len(rep) * cfg.rolling.step_days
        self.dates = pd.date_range(self.start, periods=n_days, freq="D")
        self.review_days = [(o.origin + pd.Timedelta(days=1) - self.start).days for o in rep]
        self.review_origins = [o.index for o in rep]
        p = panel[(panel["date"] >= self.dates[0]) & (panel["date"] <= self.dates[-1])].copy()
        p["series_id"] = p["series_id"].astype(str)
        self.series = (p[["series_id", "item_id", "cat_id", "store_id"]].drop_duplicates("series_id").astype(str)
                       .sort_values("series_id").reset_index(drop=True))
        ids = self.series["series_id"].tolist()
        self.demand = p.pivot(index="series_id", columns="date", values="units_sold").loc[ids, self.dates].to_numpy(float)
        self.price = p.pivot(index="series_id", columns="date", values="price").loc[ids, self.dates].to_numpy(float)
        if np.isnan(self.demand).any() or np.isnan(self.price).any():
            raise ValueError("Simulation days need known sales and prices for every series")
        lb = cfg.inventory.initial_stock_lookback_days
        h = panel.assign(y=observed_sales(panel, cfg.closures.month_days).to_numpy())
        h = h[(h["date"] > rep[0].origin - pd.Timedelta(days=lb)) & (h["date"] <= rep[0].origin)]
        hist = h.assign(series_id=h["series_id"].astype(str)).pivot(index="series_id", columns="date", values="y").loc[ids]
        self.start_stock = initial_stock(hist.to_numpy(float), cfg.inventory.initial_stock_days)
        self.cum = cum.set_index(["model", "series_id", "origin_index", "horizon_day"])[["cum_forecast", "scale"]]
        self.cats = self.series["cat_id"].to_numpy()

    def levels(self, model: str, service_level: float, lead_time: int) -> np.ndarray:
        inv = self.cfg.inventory
        P = protection_days(lead_time, inv.review_period_days, inv.max_protection_days)
        q = np.array([cum_quantile(self.rules, model, c, service_level, P) for c in self.cats])
        out = np.zeros((len(self.review_origins), len(self.series)))
        for r, idx in enumerate(self.review_origins):
            keys = pd.MultiIndex.from_arrays([[model] * len(self.series), self.series["series_id"], [idx] * len(self.series),
                                              [P] * len(self.series)])
            rows = self.cum.reindex(keys)
            if rows.isna().any().any():
                raise ValueError(f"Missing cumulative forecast for {model} at origin {idx}, {P} days")
            out[r] = np.maximum(0.0, rows["cum_forecast"].to_numpy() + rows["scale"].to_numpy() * q)
        return out

    def run(self, model: str, service_level: float, lead_time: int) -> Any:
        inv = self.cfg.inventory
        return simulate(self.demand, self.price, self.start_stock, self.review_days, self.levels(model, service_level, lead_time),
                        lead_time, inv.rounding_tolerance, inv.holding_cost_rate_per_year, inv.lost_sale_cost_rate)

    def summary(self, res: Any, lost_rate: float | None = None) -> pd.DataFrame:
        return series_summary(res, self.demand, self.price, self.series, lost_rate, self.cfg.inventory.lost_sale_cost_rate)

    def daily_frame(self, res: Any, model: str) -> pd.DataFrame:
        n, T = self.demand.shape
        df = pd.DataFrame({
            "model": model, "series_id": np.repeat(self.series["series_id"].to_numpy(), T),
            "date": np.tile(self.dates.to_numpy(), n), "demand": self.demand.ravel(), "price": self.price.ravel(),
            **{k: getattr(res, k).ravel() for k in ("ordered", "received", "sold", "lost", "on_hand_end", "on_order_end",
                                                     "holding_cost", "lost_cost")}})
        return df


def run(cfg: Config, progress: Any = print) -> dict[str, Any]:
    ctx = load_context(cfg)
    rules = load_verified_rules(cfg)
    H = cfg.forecast.horizon_days
    rep = [o for o in ctx.origins if o.role == ROLE_REPORTING]
    tuning = [o for o in ctx.origins if o.role == ROLE_TUNING]
    panel = extend_panel(ctx.panel, cfg, max(o.origin for o in rep) + pd.Timedelta(days=H))

    def tick(o: Any, t: list[dict[str, Any]]) -> None:
        progress(f"origin {o.index} ({o.origin.date()}): " + ", ".join(f"{r['model']} {r['fit_seconds'] + r['predict_seconds']:.0f}s" for r in t))

    res = run_origins(cfg, panel, ctx.frozen, ctx.events, rep, rules_verified=True, on_origin_done=tick)
    fc = res["forecasts"]
    leak_origins = [ctx.origins[i - 1] for i in cfg.rolling.leakage_check_origins if ctx.origins[i - 1].role == ROLE_REPORTING]
    leak = leakage_checks(cfg, panel, ctx.frozen, ctx.events, leak_origins, rules_verified=True)
    progress("Leakage: " + ", ".join(f"{r.model}@{r.origin_index} {r.changed} changed" for r in leak.itertuples()))
    p3 = pd.read_parquet(cfg.paths.reports_dir / cfg.evaluation.outputs["model_forecasts"])
    repro = reproduces_phase3(fc, p3, rep, cfg)
    failures = []
    if (leak["changed"] > 0).any():
        failures.append("leakage check changed forecasts")
    if not (repro["max_abs_diff"] <= 1e-9).all():
        failures.append("window-start origins do not reproduce the Phase 3 forecasts")
    if failures:
        raise InventoryCheckFailed("; ".join(failures))

    # Intervals and coverage.
    pool = cfg.uncertainty.pool_by
    dq, cq = quantile_frames(rules, pool)
    scales = error_scales(ctx.panel, {o.index: o.origin for o in rep}, cfg)
    intervals = add_daily_intervals(fc, scales, dq, cfg)
    cov = coverage_tables(intervals, cfg)
    cum = cumulative_table(fc, scales, cq, cfg)
    cum_cov = cumulative_coverage(cum, cfg, CUM_HORIZONS)

    # Shift warning.
    thr = rules["shift_warning"]["threshold"]
    flags = {"tuning (W1-3)": apply_flag(shift_stats(ctx.panel, {o.index: o.origin for o in tuning}, cfg), thr),
             "reporting (W4-6)": apply_flag(shift_stats(ctx.panel, {o.index: o.origin for o in rep}, cfg), thr)}
    tuning_fc = pd.read_parquet(cfg.paths.reports_dir / cfg.inventory.outputs["calibration_forecasts"])
    tuning_scales = error_scales(ctx.panel, {o.index: o.origin for o in tuning}, cfg)
    errs = {"tuning (W1-3)": scaled_abs_errors(tuning_fc, tuning_scales, pd.Timestamp(cfg.uncertainty.calibration_end)),
            "reporting (W4-6)": scaled_abs_errors(fc, scales)}
    selected, best_base = ctx.frozen["selected_model"], ctx.frozen["best_baseline"]
    shift_rows = []
    for period in flags:
        for m in ALL_MODELS:
            r = compare_flagged(flags[period], errs[period][errs[period]["model"] == m], cfg.evaluation.bootstrap_resamples,
                                cfg.evaluation.bootstrap_confidence, np.random.default_rng(cfg.project.seed))
            shift_rows.append({"period": period, "model": m, **r})
    shift_table = pd.DataFrame(shift_rows)
    shift_flags = pd.concat([f.assign(period=p) for p, f in flags.items()], ignore_index=True)

    # Simulation.
    inv = cfg.inventory
    sim = Simulator(cfg, ctx.panel, cum, rules, ctx.origins)
    default_runs = {m: sim.run(m, inv.service_level, inv.default_lead_time_days) for m in ALL_MODELS}
    per_series = pd.concat([sim.summary(r).assign(model=m) for m, r in default_runs.items()], ignore_index=True)
    daily = pd.concat([sim.daily_frame(r, m) for m, r in default_runs.items()], ignore_index=True)
    summary = pd.concat([aggregate(per_series, ["model"]).assign(cat_id="all"),
                         aggregate(per_series, ["model", "cat_id"])], ignore_index=True)
    trade = []
    for m in ALL_MODELS:
        for sl in inv.service_levels_compared:
            r = default_runs[m] if sl == inv.service_level else sim.run(m, sl, inv.default_lead_time_days)
            trade.append(aggregate(sim.summary(r), []).assign(model=m, service_level=sl, lead_time=inv.default_lead_time_days))
        for lt in inv.lead_times_compared:
            r = default_runs[m] if lt == inv.default_lead_time_days else sim.run(m, inv.service_level, lt)
            trade.append(aggregate(sim.summary(r), []).assign(model=m, service_level=inv.service_level, lead_time=lt))
    trade_df = pd.concat(trade, ignore_index=True).drop_duplicates(["model", "service_level", "lead_time"])
    cost_rows = [aggregate(sim.summary(default_runs[m], rate), []).assign(model=m, lost_sale_cost_rate=rate)
                 for m in ALL_MODELS for rate in inv.lost_sale_cost_rates_compared]
    cost_df = pd.concat(cost_rows, ignore_index=True)

    tot = per_series.pivot(index="series_id", columns="model", values="total_cost")
    boot = paired_bootstrap((tot[selected] - tot[best_base]).to_numpy(), cfg.evaluation.bootstrap_resamples,
                            cfg.evaluation.bootstrap_confidence, np.random.default_rng(cfg.project.seed))
    boot["total_selected"] = float(tot[selected].sum())
    boot["total_baseline"] = float(tot[best_base].sum())
    boot["relative_difference"] = boot["total_selected"] / boot["total_baseline"] - 1
    boot_by_rate = {}
    for rate in inv.lost_sale_cost_rates_compared:
        t = pd.concat([sim.summary(default_runs[m], rate).assign(model=m) for m in (selected, best_base)]) \
            .pivot(index="series_id", columns="model", values="total_cost")
        boot_by_rate[f"{rate:g}"] = paired_bootstrap((t[selected] - t[best_base]).to_numpy(), cfg.evaluation.bootstrap_resamples,
                                                      cfg.evaluation.bootstrap_confidence, np.random.default_rng(cfg.project.seed))
    end_state = {sid: {"on_hand": int(sim_res_end), "pipeline": [
        {"quantity": q, "arrives": (sim.start + pd.Timedelta(days=d)).date().isoformat()} for d, q in pipe]}
        for sid, sim_res_end, pipe in zip(sim.series["series_id"], default_runs[selected].on_hand_end[:, -1],
                                          default_runs[selected].pipeline)}
    return {"forecasts": fc, "timings": res["timings"], "sarimax_log": res["sarimax_log"], "leakage": leak, "repro": repro,
            "intervals": intervals, "coverage": cov, "cum_coverage": cum_cov, "shift_table": shift_table, "shift_flags": shift_flags,
            "per_series": per_series, "daily": daily, "summary": summary, "tradeoff": trade_df, "cost_sensitivity": cost_df,
            "cost_bootstrap": boot, "cost_bootstrap_by_rate": boot_by_rate, "end_state": end_state, "selected": selected,
            "best_baseline": best_base, "rules": rules, "sim": sim, "threshold": thr}


def tradeoff_chart(cfg: Config, tradeoff: pd.DataFrame, selected: str, baseline: str, n_series: int, path: Path) -> None:
    """Fill rate against average stock at each compared service level (default lead time)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from stocksense import viz

    viz.apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    t = tradeoff[tradeoff["lead_time"] == cfg.inventory.default_lead_time_days]
    focus = {selected: (viz.SLOTS[0], -15), baseline: (viz.SLOTS[1], 9)}
    for m in ALL_MODELS:
        if m in focus:
            continue
        d = t[t["model"] == m].sort_values("service_level")
        ax.plot(d["avg_stock_units"], d["fill_rate"], marker="o", markersize=4, color=MUTED, linewidth=1, zorder=2)
    for m, (color, dy) in focus.items():
        d = t[t["model"] == m].sort_values("service_level")
        ax.plot(d["avg_stock_units"], d["fill_rate"], marker="o", markersize=8, color=color, linewidth=2, zorder=3,
                markeredgecolor="white", markeredgewidth=2)
        for _, r in d.iterrows():
            ax.annotate(f"{r['service_level']:.0%}", (r["avg_stock_units"], r["fill_rate"]), xytext=(0, dy),
                        textcoords="offset points", ha="center", va="center", fontsize=8, color=viz.TEXT_SECONDARY)
        last = d.iloc[-1]
        ax.annotate(m, (last["avg_stock_units"], last["fill_rate"]), xytext=(9, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9, color=viz.TEXT_PRIMARY)
    ax.legend(handles=[Line2D([], [], color=c, marker="o", linewidth=2, label=m) for m, (c, _) in focus.items()]
              + [Line2D([], [], color=MUTED, marker="o", markersize=4, linewidth=1,
                        label="other models (" + ", ".join(m for m in ALL_MODELS if m not in focus) + ")")],
              loc="lower right", fontsize=8, frameon=False)
    ax.set_xlabel(f"Average stock on hand, all {n_series} series (units, simulated)")
    ax.set_ylabel("Fill rate (share of demand sold)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.margins(x=0.12, y=0.08)
    ax.set_title("Fill rate against average stock, windows 4-6 (simulated)")
    fig.text(0.01, 0.01, f"Each point is a service level ({', '.join(f'{s:.0%}' for s in cfg.inventory.service_levels_compared)}); "
             f"lead time {cfg.inventory.default_lead_time_days} days. Sales may understate demand when stockouts occur.",
             fontsize=8, color=viz.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def redraw_chart(cfg: Config) -> Path:
    """Redraw the trade-off chart from the saved inventory metrics (no forecasting or simulation)."""
    o, rd = cfg.inventory.outputs, cfg.paths.reports_dir
    m = json.loads((rd / o["inventory_metrics"]).read_text(encoding="utf-8"))
    t = pd.DataFrame(m["simulation"]["tradeoff"])
    path = rd / o["tradeoff_chart"]
    tradeoff_chart(cfg, t, m["selected_model"], m["best_baseline"], int(t["series"].iloc[0]), path)
    return path


def _pct(x: float) -> str:
    return f"{x:.1%}"


def build_report(cfg: Config, res: dict[str, Any]) -> str:
    sel, base = res["selected"], res["best_baseline"]
    inv = cfg.inventory
    out = ["# Phase 4: intervals, shift warning and inventory simulation (windows 4-6)", "",
           f"Rules frozen under tag `{cfg.uncertainty.frozen_tag}` before windows 4-6 were run. Selected model `{sel}`; "
           f"baseline `{base}`. All stock and cost values are simulated. Sales may understate demand when stockouts occur.", "",
           "## Checks", "", "| Model | Origin | Forecasts | Changed under future-sales perturbation |", "|---|---|---|---|"]
    out += [f"| {r.model} | {r.origin_index} | {r.forecasts} | {r.changed} |" for r in res["leakage"].itertuples()]
    out += ["", f"Window-start origins reproduce the Phase 3 forecasts: largest difference {res['repro']['max_abs_diff'].max():.2e}.", ""]
    levels = [f"{round(lv * 100):d}" for lv in cfg.uncertainty.interval_levels]
    for key, col in (("overall", None), ("category", "cat_id"), ("store", "store_id"), ("bucket", "bucket")):
        t = res["coverage"][key]
        head = ["Model"] + ([col] if col else []) + [h for lv in levels for h in (f"{lv}% coverage", f"{lv}% width", f"{lv}% width / mean")]
        out += [f"## Daily interval coverage, {key} (windows 4-6)", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in t.to_dict(orient="records"):
            vals = [r["model"]] + ([str(r[col])] if col else [])
            vals += [v for lv in levels for v in (_pct(r[f"coverage_{lv}"]), f"{r[f'width_{lv}']:.2f}", f"{r[f'relative_width_{lv}']:.2f}")]
            out.append("| " + " | ".join(vals) + " |")
        out.append("")
    cc = res["cum_coverage"]
    sls = [f"{s:g}" for s in inv.service_levels_compared]
    head = ["Model", "Days", "Forecasts"] + [f"{lv}% coverage" for lv in levels] + [f"<= q{s}" for s in sls]
    out += ["## Cumulative (1..h days) coverage, windows 4-6", "",
            "Two-sided interval coverage, and the share of forecasts whose summed actual sales were at or below the "
            "cumulative bound at each service level.", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in cc.to_dict(orient="records"):
        out.append("| " + " | ".join([r["model"], str(r["horizon_day"]), str(r["forecasts"])] + [_pct(r[f"coverage_{lv}"]) for lv in levels]
                                     + [_pct(r[f"at_or_below_{s}"]) for s in sls]) + " |")
    st = res["shift_table"]
    out += ["", "## Shift warning", "", f"Threshold {res['threshold']:.4f}, fixed on windows 1-3. Error = mean |actual - forecast| / scale "
            "per series and origin. Interval: bootstrap over series.", "",
            "| Period | Model | Pairs | Flagged | Fire rate | Series ever flagged | Mean flagged | Mean unflagged | Median flagged | Median unflagged | Ratio | 95% interval |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in st.itertuples():
        out.append(f"| {r.period} | {r.model} | {r.pairs} | {r.flagged} | {_pct(r.fire_rate)} | {r.series_ever_flagged} | {r.mean_flagged:.3f} | "
                   f"{r.mean_unflagged:.3f} | {r.median_flagged:.3f} | {r.median_unflagged:.3f} | {r.ratio_of_means:.2f} | "
                   f"[{r.ratio_ci_low:.2f}, {r.ratio_ci_high:.2f}] |")
    sm = res["summary"]
    out += ["", f"## Simulation: {inv.service_level:.0%} service level, {inv.default_lead_time_days}-day lead time, weekly review (84 days)", "",
            "| Model | Category | Fill rate | Stockout days | Avg stock (units) | Avg stock value | Holding cost | Lost-sale cost | Total cost |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in sm.sort_values(["cat_id", "total_cost"]).itertuples():
        out.append(f"| {r.model} | {r.cat_id} | {_pct(r.fill_rate)} | {int(r.stockout_days)} | {r.avg_stock_units:,.0f} | "
                   f"{r.avg_stock_value:,.0f} | {r.holding_cost:,.2f} | {r.lost_sale_cost:,.2f} | {r.total_cost:,.2f} |")
    td = res["tradeoff"]
    out += ["", "## Service level comparison", "", "| Model | Service level | Fill rate | Stockout days | Avg stock (units) | Total cost |", "|---|---|---|---|---|---|"]
    for r in td[td["lead_time"] == inv.default_lead_time_days].sort_values(["model", "service_level"]).itertuples():
        out.append(f"| {r.model} | {r.service_level:.0%} | {_pct(r.fill_rate)} | {int(r.stockout_days)} | {r.avg_stock_units:,.0f} | {r.total_cost:,.2f} |")
    out += ["", "## Lead time comparison", "", "| Model | Lead time | Fill rate | Stockout days | Avg stock (units) | Total cost |", "|---|---|---|---|---|---|"]
    for r in td[td["service_level"] == inv.service_level].sort_values(["model", "lead_time"]).itertuples():
        out.append(f"| {r.model} | {r.lead_time} | {_pct(r.fill_rate)} | {int(r.stockout_days)} | {r.avg_stock_units:,.0f} | {r.total_cost:,.2f} |")
    out += ["", "## Lost-sale cost comparison (same orders; only the cost of a lost unit changes)", "",
            "| Model | Lost-sale cost | Holding cost | Lost-sale cost total | Total cost |", "|---|---|---|---|---|"]
    for r in res["cost_sensitivity"].sort_values(["model", "lost_sale_cost_rate"]).itertuples():
        out.append(f"| {r.model} | {r.lost_sale_cost_rate:.0%} | {r.holding_cost:,.2f} | {r.lost_sale_cost:,.2f} | {r.total_cost:,.2f} |")
    b = res["cost_bootstrap"]
    verdict = ("XGBoost reduced total simulated cost; the interval excludes 0." if b["ci_high"] < 0 else
               "XGBoost did not reduce total simulated cost." if b["mean_diff"] >= 0 else
               "XGBoost did not clearly reduce total simulated cost: the interval includes 0.")
    out += ["", f"## Cost bootstrap: `{sel}` minus `{base}`, per-series total cost", "",
            f"{b['n_series']} series, {cfg.evaluation.bootstrap_resamples:,} resamples, {cfg.evaluation.bootstrap_confidence:.0%} interval. "
            "The bootstrap treats series as independent; series in the same store share shocks, so the interval may be too narrow.", "",
            f"Total cost: {sel} {b['total_selected']:,.2f}, {base} {b['total_baseline']:,.2f} ({b['relative_difference']:+.1%}). "
            f"Mean per-series difference {b['mean_diff']:+.3f}, interval [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}].", "",
            f"**{verdict.replace('XGBoost', sel) if sel != 'xgboost' else verdict}**", "",
            "| Lost-sale cost | Mean difference | Interval |", "|---|---|---|"]
    out += [f"| {float(k):.0%} | {v['mean_diff']:+.3f} | [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}] |" for k, v in res["cost_bootstrap_by_rate"].items()]
    rt = res["timings"].groupby("model")[["fit_seconds", "predict_seconds"]].mean()
    out += ["", "## Run time (mean seconds per origin)", "", "| Model | Fit | Predict |", "|---|---|---|"]
    out += [f"| {m} | {r.fit_seconds:.1f} | {r.predict_seconds:.1f} |" for m, r in rt.iterrows()]
    sx = res["sarimax_log"]
    if len(sx):
        out += ["", f"SARIMAX fell back to weekday-mean-4 on {int(sx['fallback'].sum())} of {len(sx)} series-origins in windows 4-6."]
    return "\n".join(out) + "\n"


def write_outputs(cfg: Config, res: dict[str, Any]) -> str:
    o, rd = cfg.inventory.outputs, cfg.paths.reports_dir
    rd.mkdir(parents=True, exist_ok=True)
    res["intervals"].to_parquet(rd / o["reporting_forecasts"], index=False)
    pd.concat([t.assign(level=k) for k, t in res["coverage"].items()], ignore_index=True).to_csv(rd / o["coverage"], index=False)
    res["shift_flags"].to_csv(rd / o["shift_warning"], index=False)
    res["daily"].to_parquet(rd / o["simulation_daily"], index=False)
    res["per_series"].to_csv(rd / o["simulation_series"], index=False)
    res["summary"].to_csv(rd / o["simulation_summary"], index=False)
    tradeoff_chart(cfg, res["tradeoff"], res["selected"], res["best_baseline"], len(res["sim"].series), rd / o["tradeoff_chart"])
    rec = lambda d: d.to_dict(orient="records")  # noqa: E731
    metrics = {
        "selected_model": res["selected"], "best_baseline": res["best_baseline"], "simulated": True,
        "coverage": {k: rec(v) for k, v in res["coverage"].items()}, "cumulative_coverage": rec(res["cum_coverage"]),
        "shift_warning": {"threshold": res["threshold"], "results": rec(res["shift_table"])},
        "simulation": {"summary": rec(res["summary"]), "tradeoff": rec(res["tradeoff"]),
                       "cost_sensitivity": rec(res["cost_sensitivity"]), "cost_bootstrap": res["cost_bootstrap"],
                       "cost_bootstrap_by_lost_sale_rate": res["cost_bootstrap_by_rate"],
                       "start_date": res["sim"].dates[0].date().isoformat(), "end_date": res["sim"].dates[-1].date().isoformat(),
                       "end_state": res["end_state"]},
        "leakage": rec(res["leakage"]), "reproduces_phase3_max_abs_diff": float(res["repro"]["max_abs_diff"].max()),
        "run_times": rec(res["timings"].groupby("model")[["fit_seconds", "predict_seconds"]].mean().reset_index()),
        "sarimax_fallbacks": {"total": int(res["sarimax_log"]["fallback"].sum()) if len(res["sarimax_log"]) else 0,
                              "series_origins": int(len(res["sarimax_log"]))},
    }
    (rd / o["inventory_metrics"]).write_text(json.dumps(metrics, indent=1, default=str) + "\n", encoding="utf-8")
    report = build_report(cfg, res)
    (rd / o["inventory_report"]).write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        paths = [a for a in args if not a.startswith("--")]
        cfg = load_config(Path(paths[0] if paths else "config.yaml"))
        if "--chart-only" in args:
            print(f"Chart redrawn from saved metrics: {redraw_chart(cfg)}")
            return 0
        res = run(cfg, progress=lambda s: print(s, flush=True))
        report = write_outputs(cfg, res)
    except (ConfigError, FileNotFoundError, ValueError, FrozenSelectionError, InventoryCheckFailed) as exc:
        print(f"Inventory run stopped: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
