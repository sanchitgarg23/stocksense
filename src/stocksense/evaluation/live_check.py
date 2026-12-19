"""Phase 7: score the published forecast against actual sales (`make live-check`).

Scored once, with nothing tuned or changed afterwards:

- XGBoost exactly as published in export.dir (forecast, 80%/95% ranges and the
  default recommended order). It was published before the actuals were seen.
- Weekday-mean-4 from live_check.baseline_file. It was computed after the
  actuals were downloaded, from frozen rules only, and committed and tagged
  before this module existed. Its SHA-256 must equal the pinned value and it
  must be byte-identical to the tagged version, or nothing is scored.

Metrics over the 28 days (23 May - 19 Jun 2016), overall and by category:
WAPE, bias, RMSSE (each product's scale from its own sales up to the origin,
after launch: the backtest definition) and 80%/95% range coverage. A secondary
check leaves out live_check.secondary_exclude_dates (Father's Day).

Stockout replay (simulated): from the published starting stock and stock on
order, plus the model's recommended order arriving at the start of its arrival
day, actual sales are met while stock lasts, over the days the order is meant to
cover (lead time + review period). Real M5 sales were themselves limited by
Walmart's actual shelves, which this replay does not know.

Paired bootstrap of the per-product RMSSE difference (XGBoost - baseline),
resampling the 90 products as if independent.

Only summary numbers are written to the website file; no daily actual sales.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config, ConfigError, load_config
from stocksense.data.actuals import ActualsError, load_actuals
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.freeze import FrozenSelectionError, read_tagged_file
from stocksense.evaluation.metrics import bias, paired_bootstrap, rmsse, rmsse_scales, wape
from stocksense.inventory.freeze import file_sha256
from stocksense.inventory.policy import arrival_days

INTERVALS = ("lower_80", "upper_80", "lower_95", "upper_95")
PRIMARY = "all 28 days"


class LiveCheckError(RuntimeError):
    """An input failed a check; nothing was scored."""


def load_verified_baseline(cfg: Config) -> dict[str, Any]:
    """The tagged baseline file, only if its SHA-256 equals the pin and it matches the tagged version byte for byte."""
    lc = cfg.live_check
    path = lc.baseline_file
    if lc.baseline_sha256 is None:
        raise LiveCheckError("live_check.baseline_sha256 is not set: freeze the baseline (make live-baseline, pin, commit, tag) first")
    if not path.is_file():
        raise LiveCheckError(f"No baseline file at {path}")
    actual = file_sha256(path)
    if actual != lc.baseline_sha256:
        raise LiveCheckError(f"{path.name} has SHA-256 {actual}, expected {lc.baseline_sha256}. Nothing scored.")
    return json.loads(read_tagged_file(path, lc.frozen_tag, "Phase 7 baseline file").decode())


def published_forecasts(cfg: Config) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    meta = json.loads((cfg.export.dir / "metadata.json").read_text(encoding="utf-8"))
    series = {}
    for path in sorted((cfg.export.dir / "series").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        f = doc["forecast"]
        series[doc["series_id"]] = {"cat_id": doc["cat_id"], "daily": f["daily"], **{k: f[k] for k in INTERVALS},
                                    "stock": doc["stock"], "recommendation": doc["recommendation"]}
    return meta, series


def day_dates(cfg: Config, day_cols: tuple[str, ...]) -> list[pd.Timestamp]:
    cal = pd.read_csv(cfg.paths.raw_dir / cfg.data.m5.calendar_file, usecols=["date", "d"]).set_index("d")["date"]
    missing = [c for c in day_cols if c not in cal.index]
    if missing:
        raise LiveCheckError(f"Calendar has no date for {missing}")
    return [pd.Timestamp(cal[c]) for c in day_cols]


def long_frame(model: str, series: dict[str, dict[str, Any]], actual: pd.DataFrame, dates: list[pd.Timestamp]) -> pd.DataFrame:
    """One row per (series, day): actual, forecast and ranges."""
    rows = []
    for sid, s in series.items():
        y = actual.loc[sid].to_numpy(dtype=float)
        if len(s["daily"]) != len(y):
            raise LiveCheckError(f"{model} {sid}: {len(s['daily'])} forecast days, {len(y)} actual days")
        for i, dt in enumerate(dates):
            rows.append((model, sid, s["cat_id"], dt, y[i], s["daily"][i], *(s[k][i] for k in INTERVALS)))
    return pd.DataFrame(rows, columns=["model", "series_id", "cat_id", "date", "actual", "forecast", *INTERVALS])


def metrics(df: pd.DataFrame, scales: pd.Series, by: list[str]) -> list[dict[str, Any]]:
    """WAPE, bias, RMSSE (mean over products of each product's RMSSE) and range coverage."""
    out = []
    for key, g in df.groupby(["model", *by], sort=True):
        key = key if isinstance(key, tuple) else (key,)
        per = [rmsse(s["actual"].to_numpy(), s["forecast"].to_numpy(), float(scales[sid])) for sid, s in g.groupby("series_id")]
        y, f = g["actual"].to_numpy(), g["forecast"].to_numpy()
        row = dict(zip(["model", *by], key))
        row.update(wape=wape(y, f), bias=bias(y, f), rmsse=float(np.nanmean(per)),
                   coverage_80=float(((y >= g["lower_80"]) & (y <= g["upper_80"])).mean()),
                   coverage_95=float(((y >= g["lower_95"]) & (y <= g["upper_95"])).mean()),
                   n_series=int(g["series_id"].nunique()), n_days=int(g["date"].nunique()))
        out.append(row)
    return out


def per_series_rmsse(df: pd.DataFrame, scales: pd.Series) -> pd.Series:
    return df.groupby("series_id").apply(
        lambda s: rmsse(s["actual"].to_numpy(), s["forecast"].to_numpy(), float(scales[s.name])), include_groups=False)


def replay(actual: np.ndarray, on_hand: float, arrivals: list[tuple[int, float]]) -> dict[str, float]:
    """Meet actual sales from stock while it lasts; deliveries arrive at the start of their day (day 1 = first day)."""
    stock = float(on_hand)
    incoming: dict[int, float] = {}
    for day, qty in arrivals:
        incoming[day] = incoming.get(day, 0.0) + float(qty)
    lost_days, lost, first = 0, 0.0, None
    for day, demand in enumerate(np.asarray(actual, float), start=1):
        stock += incoming.get(day, 0.0)
        sold = min(stock, demand)
        stock -= sold
        if demand - sold > 0:
            lost += demand - sold
            lost_days += 1
            first = first if first is not None else day
    return {"ran_out": lost_days > 0, "lost_units": lost, "demand_units": float(np.sum(actual)), "stockout_days": lost_days,
            "first_stockout_day": first}


def stockouts(model: str, series: dict[str, dict[str, Any]], actual: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for sid, s in series.items():
        rec, st = s["recommendation"], s["stock"]
        days = int(rec["protection_days"])
        arrivals = list(arrival_days(origin, st["on_order"]))
        if int(rec["order_quantity"]) > 0:
            arrivals.append((int(rec["arrival_day"]), float(rec["order_quantity"])))
        r = replay(actual.loc[sid].to_numpy(dtype=float)[:days], st["on_hand"], arrivals)
        rows.append({"model": model, "series_id": sid, "cat_id": s["cat_id"], "days": days, "status": rec["status"],
                     "order_quantity": int(rec["order_quantity"]), **r})
    return pd.DataFrame(rows)


def stockout_summary(df: pd.DataFrame, by: list[str]) -> list[dict[str, Any]]:
    out = []
    for key, g in df.groupby(["model", *by], sort=True):
        key = key if isinstance(key, tuple) else (key,)
        demand = g["demand_units"].sum()
        out.append({**dict(zip(["model", *by], key)), "products_ran_out": int(g["ran_out"].sum()), "n_products": int(len(g)),
                    "stockout_days": int(g["stockout_days"].sum()),
                    "fill_rate": float(1 - g["lost_units"].sum() / demand) if demand > 0 else None,
                    "days": int(g["days"].max())})
    return out


def run(cfg: Config) -> dict[str, Any]:
    baseline = load_verified_baseline(cfg)       # refuses a changed or untagged file before anything else
    meta, xgb = published_forecasts(cfg)
    selected, base = meta["forecast"]["model"], meta["forecast"]["best_baseline"]
    if baseline["model"] != base:
        raise LiveCheckError(f"Baseline file holds {baseline['model']}, the published best baseline is {base}")
    origin = pd.Timestamp(meta["forecast"]["origin"])
    if baseline["origin"] != meta["forecast"]["origin"]:
        raise LiveCheckError("Baseline and published forecast have different origins")
    units, check = load_actuals(cfg)
    dates = day_dates(cfg, check.day_columns)
    if dates[0] != origin + pd.Timedelta(days=1) or dates[-1] != pd.Timestamp(meta["forecast"]["end"]):
        raise LiveCheckError(f"Actuals cover {dates[0].date()}..{dates[-1].date()}, the forecast "
                             f"{meta['forecast']['start']}..{meta['forecast']['end']}")
    ids = sorted(xgb)
    if sorted(baseline["series"]) != ids:
        raise LiveCheckError("Baseline and published forecast cover different series")
    missing = [s for s in ids if s not in units.index]
    if missing:
        raise LiveCheckError(f"No actuals for {missing}")
    actual = units.loc[ids]

    panel = load_panel(cfg)
    if pd.Timestamp(panel["date"].max()) != origin:
        raise LiveCheckError("The panel's last sales date is not the published forecast origin")
    sc = rmsse_scales(panel, {0: origin}, cfg.metrics.rmsse_scale_lag_days, cfg.closures.month_days)
    scales = sc.assign(series_id=sc["series_id"].astype(str)).set_index("series_id")["scale"]

    models = {selected: xgb, base: baseline["series"]}
    df = pd.concat([long_frame(m, s, actual, dates) for m, s in models.items()], ignore_index=True)
    excl = {pd.Timestamp(x) for x in cfg.live_check.secondary_exclude_dates}
    views = {PRIMARY: df, "excluding " + ", ".join(sorted(cfg.live_check.secondary_exclude_dates)): df[~df["date"].isin(excl)]}

    n_boot, conf = cfg.evaluation.bootstrap_resamples, cfg.evaluation.bootstrap_confidence
    res: dict[str, Any] = {"models": [selected, base], "views": {}}
    for name, v in views.items():
        diff = per_series_rmsse(v[v["model"] == selected], scales) - per_series_rmsse(v[v["model"] == base], scales)
        boot = paired_bootstrap(diff.to_numpy(), n_boot, conf, np.random.default_rng(cfg.project.seed))
        res["views"][name] = {"overall": metrics(v, scales, []), "by_category": metrics(v, scales, ["cat_id"]),
                              "bootstrap_rmsse_diff": {"model": selected, "baseline": base, **boot}}
    so = pd.concat([stockouts(m, s, actual, origin) for m, s in models.items()], ignore_index=True)
    res["stockouts"] = {"overall": stockout_summary(so, []), "by_category": stockout_summary(so, ["cat_id"])}
    res["stockouts_by_series"] = so.drop(columns=["demand_units", "lost_units"]).to_dict(orient="records")

    cmp = json.loads((cfg.export.dir / "model_comparison.json").read_text(encoding="utf-8"))
    cov = {r["model"]: r for r in cmp["interval_coverage_w4_6"]}
    res["backtest_w4_6"] = [{"model": r["model"], "wape": r["wape"], "rmsse": r["rmsse"], "bias": r["bias"],
                             "coverage_80": cov[r["model"]]["coverage_80"], "coverage_95": cov[r["model"]]["coverage_95"]}
                            for r in cmp["metrics"]["reporting (W4-6)"] if r["model"] in models]
    res["backtest_bootstrap_w4_6"] = cmp["bootstrap_rmsse_vs_baseline"]["reporting (W4-6)"][selected]
    a = cfg.data.m5.actuals
    res["meta"] = {"origin": meta["forecast"]["origin"], "start": dates[0].date().isoformat(), "end": dates[-1].date().isoformat(),
                   "days": len(dates), "n_series": len(ids), "actuals": {"file": a.file, "sha256": a.sha256, "source": a.source_url},
                   "baseline": {"file": cfg.live_check.baseline_file.name, "sha256": cfg.live_check.baseline_sha256,
                                "tag": cfg.live_check.frozen_tag},
                   "secondary_exclude_dates": list(cfg.live_check.secondary_exclude_dates),
                   "bootstrap": {"n_resamples": n_boot, "confidence": conf, "seed": cfg.project.seed},
                   "data_version": meta["data_version"], "schema_version": meta["schema_version"]}
    return res


def _r(x: Any, d: int) -> Any:
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, d)
    return x


def web_document(res: dict[str, Any], decimals: int) -> dict[str, Any]:
    """Summary numbers only. No per-day or per-product actual sales."""
    m = res["meta"]
    rd = lambda rows: [{k: _r(v, decimals) for k, v in r.items()} for r in rows]  # noqa: E731
    views = list(res["views"])
    sel, base = res["models"]
    return {
        "schema_version": m["schema_version"], "data_version": m["data_version"],
        "period": {"origin": m["origin"], "start": m["start"], "end": m["end"], "days": m["days"]},
        "n_products": m["n_series"],
        "provenance": {
            sel: "Published on this site with forecast origin 22 May 2016, before the actual sales were seen.",
            base: ("Not published before. Computed after the actual sales were downloaded, from sales up to 22 May 2016 and "
                   "the frozen Phase 3 and 4 settings only, then committed and tagged before scoring."),
            "baseline_tag": m["baseline"]["tag"], "baseline_sha256": m["baseline"]["sha256"],
        },
        "actuals_source": {"name": "M5 evaluation-period sales (sales_test_evaluation.csv), released by the M5 organizers",
                           "url": m["actuals"]["source"], "sha256": m["actuals"]["sha256"], "included": False},
        "primary": {"label": views[0], "overall": rd(res["views"][views[0]]["overall"]),
                    "by_category": rd(res["views"][views[0]]["by_category"]),
                    "bootstrap_rmsse_diff": {k: _r(v, 4) for k, v in res["views"][views[0]]["bootstrap_rmsse_diff"].items()}},
        "secondary": {"label": views[1], "excluded_dates": m["secondary_exclude_dates"],
                      "reason": "19 Jun 2016 is Father's Day (and the NBA Finals end) in the M5 calendar.",
                      "overall": rd(res["views"][views[1]]["overall"]),
                      "by_category": rd(res["views"][views[1]]["by_category"]),
                      "bootstrap_rmsse_diff": {k: _r(v, 4) for k, v in res["views"][views[1]]["bootstrap_rmsse_diff"].items()}},
        "stockouts": {"simulated": True, "overall": rd(res["stockouts"]["overall"]), "by_category": rd(res["stockouts"]["by_category"])},
        "backtest_w4_6": rd(res["backtest_w4_6"]),
        "notes": [
            "The bootstrap resamples the 90 products as if independent; products in one store share shocks, so the interval may be too narrow.",
            "Stock is simulated: the published starting stock and stock on order plus the recommended order, replayed against actual sales over the days the order is meant to cover.",
            "Real M5 sales were limited by Walmart's actual shelves, which the replay does not know; sales may understate demand.",
            "Only summary numbers are shown; daily actual sales are not published.",
        ],
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def build_report(res: dict[str, Any]) -> str:
    m = res["meta"]
    lines = [f"# Phase 7: published forecast vs actual sales ({m['start']} to {m['end']})", "",
             f"Actuals: {m['actuals']['file']} (SHA-256 {m['actuals']['sha256']}), from {m['actuals']['source']}.",
             f"XGBoost: as published (origin {m['origin']}). Weekday-mean-4: {m['baseline']['file']} "
             f"(SHA-256 {m['baseline']['sha256']}, tag {m['baseline']['tag']}), computed after the actuals were downloaded "
             "from frozen rules and tagged before scoring.", ""]
    for name, v in res["views"].items():
        lines += [f"## Accuracy, {name}", "", "| Model | Category | WAPE | RMSSE | Bias | 80% range held | 95% range held |", "|---|---|---:|---:|---:|---:|---:|"]
        for r in v["overall"] + v["by_category"]:
            lines.append(f"| {r['model']} | {r.get('cat_id', 'all')} | {_pct(r['wape'])} | {r['rmsse']:.3f} | {_pct(r['bias'])} | "
                         f"{_pct(r['coverage_80'])} | {_pct(r['coverage_95'])} |")
        b = v["bootstrap_rmsse_diff"]
        lines += ["", f"RMSSE difference {b['model']} - {b['baseline']}, per product (n={b['n_series']}): mean {b['mean_diff']:+.4f}, "
                  f"{int(round(100 * m['bootstrap']['confidence']))}% interval [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]; "
                  "products resampled as if independent.", ""]
    lines += ["## Stockouts (simulated stock)", "", "| Model | Category | Products that ran out | Product-days short | Fill rate |", "|---|---|---:|---:|---:|"]
    for r in res["stockouts"]["overall"] + res["stockouts"]["by_category"]:
        lines.append(f"| {r['model']} | {r.get('cat_id', 'all')} | {r['products_ran_out']} of {r['n_products']} | {r['stockout_days']} | {_pct(r['fill_rate'])} |")
    lines += ["", "## Windows 4-6 backtest (for comparison)", "", "| Model | WAPE | RMSSE | Bias | 80% | 95% |", "|---|---:|---:|---:|---:|---:|"]
    for r in res["backtest_w4_6"]:
        lines.append(f"| {r['model']} | {_pct(r['wape'])} | {r['rmsse']:.3f} | {_pct(r['bias'])} | {_pct(r['coverage_80'])} | {_pct(r['coverage_95'])} |")
    return "\n".join(lines) + "\n"


def validate_web(doc: dict[str, Any], schema_file: Path) -> None:
    from jsonschema import Draft202012Validator

    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    Draft202012Validator({**schema, "$ref": "#/$defs/live_check"}).validate(json.loads(json.dumps(doc, allow_nan=False)))


def write_outputs(cfg: Config, res: dict[str, Any]) -> dict[str, Path]:
    lc, rep = cfg.live_check, cfg.paths.reports_dir
    rep.mkdir(parents=True, exist_ok=True)
    doc = web_document(res, cfg.export.decimals)
    validate_web(doc, cfg.export.schema_file)
    paths = {"metrics": rep / lc.outputs["metrics"], "report": rep / lc.outputs["report"], "web": cfg.export.dir / lc.web_file}
    paths["metrics"].write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    paths["report"].write_text(build_report(res), encoding="utf-8")
    paths["web"].write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
        res = run(cfg)
        paths = write_outputs(cfg, res)
    except (ConfigError, LiveCheckError, FrozenSelectionError, ActualsError, FileNotFoundError) as exc:
        print(f"live-check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(build_report(res))
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
