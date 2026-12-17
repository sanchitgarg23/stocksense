"""Write the website's JSON: `make export`.

Refits the selected model (frozen Phase 3 settings) on every sale up to the
last sales date and forecasts the next 28 days. Intervals and order
quantities use the frozen Phase 4 quantiles. Current stock is the simulated
stock at the end of the windows 4-6 simulation (selected model, default
policy). Every number comes from a pipeline run; stock and cost values are
marked simulated. Items keep their M5 IDs; M5 publishes no product names.

Files (web/public/data/): metadata.json, overview.json, model_comparison.json,
inventory.json and series/<series_id>.json, all checked against schema.json.
Numbers are rounded to `export.decimals`; the default recommendation stored in
each series file is computed from the rounded numbers it contains, so the
browser (web/src/lib/reorder.ts) reproduces it exactly.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config, ConfigError, load_config
from stocksense.data.future import extend_panel
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.backtest import run_one_window, window_scales
from stocksense.evaluation.folds import ROLE_REPORTING, windows_from_config
from stocksense.evaluation.freeze import FrozenSelectionError, load_verified_frozen
from stocksense.evaluation.metrics import pair_rmsse
from stocksense.evaluation.rolling import Origin
from stocksense.features.build import load_event_dates
from stocksense.inventory.freeze import load_verified_rules
from stocksense.inventory.policy import arrival_days, recommend, stockout_date
from stocksense.inventory.shift import apply_flag, shift_stats
from stocksense.inventory.uncertainty import add_daily_intervals, error_scales
from stocksense.models.registry import factory
from stocksense.seed import set_global_seed

CAVEATS = (
    "Sales may understate demand when stockouts occur. M5 has no stock records, so forecasts are of units sold.",
    "All stock, order and cost values are simulated; no real inventory data exists for these items.",
    "M5 publishes no product names; items are shown by their M5 IDs.",
)
DATASET = {
    "name": "M5 Forecasting - Accuracy (Walmart unit sales)",
    "source": "Kaggle M5 competition files, mirrored on Zenodo",
    "doi": "10.5281/zenodo.12636070",
    "url": "https://zenodo.org/records/12636070",
    "licence_listed_by_uploader": "CC-BY-4.0",
}


def _r(x: float | None, d: int) -> float | None:
    if x is None or not np.isfinite(x):
        return None
    v = round(float(x), d)
    return 0.0 if v == 0 else v


def _rl(xs: Any, d: int) -> list[float | None]:
    return [_r(x, d) for x in xs]


def _git_commit(cwd: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, check=False)
    return r.stdout.decode().strip() if r.returncode == 0 else "unknown"


def _per_series_backtest(cfg: Config, panel: pd.DataFrame, models: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Windows 4-6 WAPE, bias and RMSSE per series for the given models, from the Phase 3 forecasts."""
    p3 = pd.read_parquet(cfg.paths.reports_dir / cfg.evaluation.outputs["model_forecasts"])
    windows = windows_from_config(cfg, panel["date"].min(), panel["date"].max())
    rep = [w for w in windows if w.role == ROLE_REPORTING]
    scales = window_scales(panel, cfg, rep)
    out: dict[str, dict[str, Any]] = {}
    for m in models:
        s = p3[(p3["model"] == m) & p3["window"].isin([w.number for w in rep])]
        r = pair_rmsse(s, scales).groupby("series_id")["rmsse"].mean()
        g = s.groupby("series_id")
        wape = g.apply(lambda d: (d["actual"] - d["forecast"]).abs().sum() / d["actual"].sum(), include_groups=False)
        bias = g.apply(lambda d: (d["forecast"].sum() - d["actual"].sum()) / d["actual"].sum(), include_groups=False)
        for sid in r.index:
            out.setdefault(str(sid), {})[m] = {"wape": float(wape[sid]), "bias": float(bias[sid]), "rmsse": float(r[sid])}
    return out


def _events(cfg: Config, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, str]]:
    """Named calendar events (M5 calendar) between start and end, for the website charts."""
    cal = pd.read_csv(cfg.paths.raw_dir / cfg.data.m5.calendar_file,
                      usecols=["date", "event_name_1", "event_type_1", "event_name_2", "event_type_2"], parse_dates=["date"])
    cal = cal[(cal["date"] >= start) & (cal["date"] <= end)]
    out = []
    for r in cal.itertuples(index=False):
        for name, kind in ((r.event_name_1, r.event_type_1), (r.event_name_2, r.event_type_2)):
            if isinstance(name, str):
                out.append({"date": r.date.date().isoformat(), "name": name, "type": str(kind)})
    return out


STATUS_RULES = {
    "critical": "Forecast demand uses up the stock (on hand plus stock on order, from its arrival day) "
                "before an order placed now would arrive.",
    "at_risk": "Not critical, but the upper cumulative demand bound at the status bound level would use up the stock "
               "before an order placed now would arrive.",
    "order": "Neither, but the recommended order is above 0.",
    "healthy": "No order needed.",
}


def build(cfg: Config) -> dict[str, Any]:
    frozen = load_verified_frozen(cfg)
    rules = load_verified_rules(cfg)
    set_global_seed(cfg.project.seed)
    d, H, inv = cfg.export.decimals, cfg.forecast.horizon_days, cfg.inventory
    panel = load_panel(cfg)
    last = pd.Timestamp(panel["date"].max())
    ext = extend_panel(panel, cfg, last + pd.Timedelta(days=H))
    events = load_event_dates(cfg)
    selected, base = frozen["selected_model"], frozen["best_baseline"]
    model = factory(selected, cfg, events, frozen["models"][selected]["settings"])()
    origin = Origin(0, last, 0, "final")
    fc, fit_s, pred_s = run_one_window(model, ext, cfg, origin.as_window(H))
    fc = fc.astype({"series_id": str}).assign(model=selected, origin_index=0)
    ids = panel[["series_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].drop_duplicates("series_id").astype(str)
    fc = fc.merge(ids[["series_id", "cat_id"]], on="series_id")
    scales = error_scales(panel, {0: last}, cfg)
    pool = cfg.uncertainty.pool_by
    dq = pd.DataFrame([{"model": m, pool: g, "prob": float(p), "q": q} for m, cats in rules["daily_quantiles"].items()
                       for g, qs in cats.items() for p, q in qs.items()])
    fc = add_daily_intervals(fc, scales, dq, cfg).sort_values(["series_id", "date"])
    shift = apply_flag(shift_stats(panel, {0: last}, cfg), rules["shift_warning"]["threshold"]).set_index("series_id")

    inv_metrics = json.loads((cfg.paths.reports_dir / inv.outputs["inventory_metrics"]).read_text())
    if inv_metrics["simulation"]["end_date"] != last.date().isoformat():
        raise ValueError("The simulation must end on the last sales date to supply the current stock")
    end_state = inv_metrics["simulation"]["end_state"]
    cmp_metrics = json.loads((cfg.paths.reports_dir / cfg.evaluation.outputs["comparison_metrics"]).read_text())
    backtest = _per_series_backtest(cfg, panel, (selected, base))

    cum_q = {cat: {k: _rl(v, d) for k, v in levels.items() if float(k) in inv.service_levels_compared}
             for cat, levels in rules["cumulative_quantiles"][selected].items()}
    version = f"{cfg.export.schema_version}+{_git_commit(cfg.evaluation.frozen_selection_file.parent)}"
    head = {"schema_version": cfg.export.schema_version, "data_version": version}
    lt_default, sl_default = inv.default_lead_time_days, inv.service_level
    bound_level = cfg.export.status_bound_level

    series_files: dict[str, dict[str, Any]] = {}
    overview_rows = []
    hist_start = last - pd.Timedelta(days=cfg.export.history_days - 1)
    hist = panel[panel["date"] >= hist_start].assign(series_id=lambda x: x["series_id"].astype(str))
    first_day = ext[ext["date"] == last + pd.Timedelta(days=1)]
    price_first = dict(zip(first_day["series_id"].astype(str), first_day["price"].astype(float)))
    for row in ids.sort_values("series_id").itertuples(index=False):
        sid = row.series_id
        f = fc[fc["series_id"] == sid]
        daily = _rl(f["forecast"], d)
        cumulative = _rl(np.cumsum(daily), d)
        scale = _r(float(scales.loc[scales["series_id"] == sid, "scale"].iloc[0]), d)
        state = end_state[sid]
        pipeline = [{"quantity": int(p["quantity"]), "arrives": p["arrives"]} for p in state["pipeline"]]
        on_order = sum(p["quantity"] for p in pipeline)
        rec = recommend(cumulative, cum_q[row.cat_id], sl_default, scale, state["on_hand"], arrival_days(last, pipeline),
                        lt_default, inv.review_period_days, inv.max_protection_days, inv.rounding_tolerance, bound_level)
        so = stockout_date(last, int(rec["days_of_stock"]), H)
        h = hist[hist["series_id"] == sid].sort_values("date")
        price_now = price_first[sid]
        sh = shift.loc[sid]
        bt = backtest.get(sid, {})
        doc = {**head, "series_id": sid, "item_id": row.item_id, "dept_id": row.dept_id, "cat_id": row.cat_id,
               "store_id": row.store_id, "state_id": row.state_id,
               "history": {"start": h["date"].min().date().isoformat(), "units_sold": _rl(h["units_sold"], d)},
               "price": {"value": _r(price_now, 2), "currency": "USD", "date": f["date"].min().date().isoformat()},
               "forecast": {"model": selected, "origin": last.date().isoformat(), "start": f["date"].min().date().isoformat(),
                            "daily": daily, "cumulative": cumulative,
                            **{k: _rl(f[k], d) for k in ("lower_80", "upper_80", "lower_95", "upper_95")}},
               "scale": scale,
               "stock": {"simulated": True, "as_of": last.date().isoformat(), "on_hand": int(state["on_hand"]),
                         "on_order": pipeline},
               "recommendation": {"simulated": True, "lead_time_days": lt_default, "service_level": sl_default,
                                  "protection_days": int(rec["protection_days"]), "cum_forecast": rec["cum_forecast"],
                                  "cum_quantile": rec["cum_quantile"], "order_up_to": _r(rec["order_up_to"], 6),
                                  "order_quantity": int(rec["order_quantity"]), "days_of_stock": int(rec["days_of_stock"]),
                                  "days_of_stock_bound": int(rec["days_of_stock_bound"]), "bound_level": bound_level,
                                  "arrival_day": int(rec["arrival_day"]), "status": rec["status"],
                                  "stockout_date": so.date().isoformat() if so is not None else None},
               "shift_warning": {"flagged": bool(sh["flagged"]), "recent_mean": _r(sh["recent_mean"], d),
                                 "reference_mean": _r(sh["reference_mean"], d), "log_ratio": _r(sh["log_ratio"], d),
                                 "threshold": _r(rules["shift_warning"]["threshold"], d)},
               "backtest_w4_6": {m: {k: _r(v, d) for k, v in vals.items()} for m, vals in bt.items()}}
        series_files[sid] = doc
        overview_rows.append({
            "series_id": sid, "item_id": row.item_id, "cat_id": row.cat_id, "store_id": row.store_id,
            "mean_daily_sales_28d": _r(h["units_sold"].tail(28).mean(), d), "forecast_28d": cumulative[-1],
            "on_hand": doc["stock"]["on_hand"], "on_order": int(on_order), "order_quantity": doc["recommendation"]["order_quantity"],
            "days_of_stock": doc["recommendation"]["days_of_stock"], "stockout_date": doc["recommendation"]["stockout_date"],
            "days_of_stock_bound": doc["recommendation"]["days_of_stock_bound"], "status": rec["status"],
            "on_order_arrivals": pipeline, "cumulative": cumulative, "scale": scale,
            "shift_flagged": doc["shift_warning"]["flagged"]})

    metadata = {
        **head, "dataset": DATASET, "caveats": list(CAVEATS), "last_sales_date": last.date().isoformat(),
        "forecast": {"origin": last.date().isoformat(), "start": (last + pd.Timedelta(days=1)).date().isoformat(),
                     "end": (last + pd.Timedelta(days=H)).date().isoformat(), "horizon_days": H, "model": selected,
                     "best_baseline": base, "fit_seconds": _r(fit_s, 1), "predict_seconds": _r(pred_s, 1)},
        "frozen_tags": {"selection": cfg.evaluation.frozen_tag, "rules": cfg.uncertainty.frozen_tag},
        "policy": {"review_period_days": inv.review_period_days, "default_lead_time_days": lt_default,
                   "lead_time_range_days": list(cfg.export.browser_lead_time_days), "default_service_level": sl_default,
                   "service_levels": list(inv.service_levels_compared), "max_protection_days": inv.max_protection_days,
                   "rounding_tolerance": inv.rounding_tolerance, "holding_cost_rate_per_year": inv.holding_cost_rate_per_year,
                   "lost_sale_cost_rate": inv.lost_sale_cost_rate, "status_bound_level": bound_level,
                   "status_rules": dict(STATUS_RULES)},
        "uncertainty": {"model": selected, "pool_by": pool, "scale_days": cfg.uncertainty.scale_days,
                        "interval_levels": list(cfg.uncertainty.interval_levels), "calibration_end": cfg.uncertainty.calibration_end,
                        "cumulative_quantiles": cum_q},
        "files": {"overview": "overview.json", "model_comparison": "model_comparison.json", "inventory": "inventory.json",
                  "series": "series/{series_id}.json", "schema": "schema.json"},
        "simulated_fields": ["stock.on_hand", "stock.on_order", "recommendation", "inventory.json"],
        "backtest": {"windows": [{"number": w.number, "role": w.role, "origin": w.origin.date().isoformat(),
                                  "start": w.test_start.date().isoformat(), "end": w.test_end.date().isoformat()}
                                 for w in windows_from_config(cfg, panel["date"].min(), last)],
                     "rolling_step_days": cfg.rolling.step_days, "calibration_end": cfg.uncertainty.calibration_end,
                     "simulation": {"start": inv_metrics["simulation"]["start_date"], "end": inv_metrics["simulation"]["end_date"]}},
        "events": _events(cfg, hist_start, last + pd.Timedelta(days=H)),
    }
    counts = {k: sum(r["status"] == k for r in overview_rows) for k in STATUS_RULES}
    overview = {**head, "as_of": last.date().isoformat(), "simulated_stock": True, "status_counts": counts,
                "series": overview_rows}

    pick = lambda rows, **kw: [r for r in rows if all(r.get(k) == v for k, v in kw.items())]  # noqa: E731
    keep = ("wape", "rmsse", "mae", "bias")
    perf = {p: [{"model": r["model"], **{k: _r(r[k], d) for k in keep}} for r in pick(cmp_metrics["overall"], period=p)]
            for p in ("tuning (W1-3)", "reporting (W4-6)")}
    by_cat = [{"model": r["model"], "cat_id": r["cat_id"], **{k: _r(r[k], d) for k in keep}}
              for r in pick(cmp_metrics["category"], period="reporting (W4-6)")]
    boot = {p: {m: {k: _r(v, 4) if isinstance(v, float) else v for k, v in b.items()} for m, b in ms.items()}
            for p, ms in cmp_metrics["bootstrap"].items() if p in perf}
    cov = [{"model": r["model"], **{k: _r(r[k], d) for k in ("coverage_80", "coverage_95", "width_80", "width_95")}}
           for r in inv_metrics["coverage"]["overall"]]
    cov_cat = [{"model": r["model"], "cat_id": r["cat_id"], **{k: _r(r[k], d) for k in ("coverage_80", "coverage_95")}}
               for r in inv_metrics["coverage"]["category"]]
    model_comparison = {
        **head, "selected_model": selected, "best_baseline": base,
        "notes": ["Selection was frozen on windows 1-3; windows 4-6 were scored once after the freeze.",
                  "The bootstrap treats the 90 series as independent; series in one store share shocks, so intervals may be too narrow."],
        "metrics": perf, "reporting_by_category": by_cat, "bootstrap_rmsse_vs_baseline": boot,
        "series_won": {p: cmp_metrics["wins"][p] for p in perf},
        "interval_coverage_w4_6": cov, "interval_coverage_w4_6_by_category": cov_cat,
        "shift_warning": [{k: (_r(v, d) if isinstance(v, float) else v) for k, v in r.items()} for r in inv_metrics["shift_warning"]["results"]],
    }
    sim = inv_metrics["simulation"]
    cols = ("fill_rate", "stockout_days", "avg_stock_units", "avg_stock_value", "holding_cost", "lost_sale_cost", "total_cost")
    inventory = {
        **head, "simulated": True, "start_date": sim["start_date"], "end_date": sim["end_date"],
        "settings": {"service_level": sl_default, "lead_time_days": lt_default, "review_period_days": inv.review_period_days,
                     "initial_stock_days": inv.initial_stock_days, "holding_cost_rate_per_year": inv.holding_cost_rate_per_year,
                     "lost_sale_cost_rate": inv.lost_sale_cost_rate, "demand": "actual units sold; unmet demand is lost"},
        "summary": [{"model": r["model"], "cat_id": r["cat_id"], **{k: _r(r[k], d) for k in cols}} for r in sim["summary"]],
        "tradeoff": [{"model": r["model"], "service_level": r["service_level"], "lead_time_days": int(r["lead_time"]),
                      **{k: _r(r[k], d) for k in cols}} for r in sim["tradeoff"]],
        "lost_sale_cost_sensitivity": [{"model": r["model"], "lost_sale_cost_rate": r["lost_sale_cost_rate"],
                                        **{k: _r(r[k], d) for k in ("holding_cost", "lost_sale_cost", "total_cost")}}
                                       for r in sim["cost_sensitivity"]],
        "cost_bootstrap": {k: (_r(v, 4) if isinstance(v, float) else v) for k, v in sim["cost_bootstrap"].items()},
        "cost_bootstrap_by_lost_sale_rate": [
            {"lost_sale_cost_rate": float(rate), **{k: (_r(v, 4) if isinstance(v, float) else v) for k, v in b.items()}}
            for rate, b in sorted(sim["cost_bootstrap_by_lost_sale_rate"].items(), key=lambda kv: float(kv[0]))],
    }
    return {"metadata": metadata, "overview": overview, "model_comparison": model_comparison, "inventory": inventory,
            "series": series_files, "fit_seconds": fit_s, "predict_seconds": pred_s}


def _dump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def validate(docs: dict[str, Any], schema: dict[str, Any]) -> None:
    from jsonschema import Draft202012Validator

    for name in ("metadata", "overview", "model_comparison", "inventory"):
        Draft202012Validator({**schema, "$ref": f"#/$defs/{name}"}).validate(json.loads(_dump(docs[name])))
    v = Draft202012Validator({**schema, "$ref": "#/$defs/series"})
    for doc in docs["series"].values():
        v.validate(json.loads(_dump(doc)))


def write(cfg: Config, docs: dict[str, Any]) -> dict[str, int]:
    schema = json.loads(cfg.export.schema_file.read_text(encoding="utf-8"))
    validate(docs, schema)
    out = cfg.export.dir
    (out / "series").mkdir(parents=True, exist_ok=True)
    for old in (out / "series").glob("*.json"):
        if old.stem not in docs["series"]:
            old.unlink()
    sizes = {}
    for name in ("metadata", "overview", "model_comparison", "inventory"):
        path = out / f"{name}.json"
        path.write_text(_dump(docs[name]) + "\n", encoding="utf-8")
        sizes[path.name] = path.stat().st_size
    total = 0
    for sid, doc in docs["series"].items():
        path = out / "series" / f"{sid}.json"
        path.write_text(_dump(doc) + "\n", encoding="utf-8")
        total += path.stat().st_size
    sizes[f"series/*.json ({len(docs['series'])} files)"] = total
    return sizes


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(Path(args[0] if args else "config.yaml"))
        docs = build(cfg)
        sizes = write(cfg, docs)
    except (ConfigError, FileNotFoundError, ValueError, FrozenSelectionError) as exc:
        print(f"Export stopped: {exc}", file=sys.stderr)
        return 1
    print(f"Refit {docs['metadata']['forecast']['model']} in {docs['fit_seconds']:.1f}s, predicted in {docs['predict_seconds']:.1f}s.")
    for name, size in sizes.items():
        print(f"{name}: {size / 1024:.1f} KiB")
    print(f"Total: {sum(sizes.values()) / 1024:.1f} KiB in {cfg.export.dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
