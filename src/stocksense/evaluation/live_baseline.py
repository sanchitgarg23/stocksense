"""Phase 7: the weekday-mean-4 forecast for the published forecast period (`make live-baseline`).

The site published only the selected model's forecast for the 28 days after the
last sales date. The best baseline (weekday-mean-4) was never published, so it
is computed here AFTER the actual sales for those days were downloaded. To keep
that honest:

- It uses only sales up to the last sales date (the processed panel), the
  frozen Phase 3 settings (verified against the phase3-frozen tag) and the
  frozen Phase 4 quantiles (verified against the phase4-frozen tag). Nothing
  is tuned.
- It goes through the same steps as the published forecast (`make export`):
  the same final origin, the same interval and order code, the same rounding,
  and the same published starting stock and stock on order.
- This module never reads the actuals file. It does not import the code that
  loads it (a test checks this), and it does not need the file to exist.

The result is written to live_check.baseline_file, then committed and tagged
(live_check.frozen_tag) and its SHA-256 pinned in config.yaml before any
scoring.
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
from stocksense.data.pipeline import load_panel
from stocksense.evaluation.backtest import run_one_window
from stocksense.evaluation.freeze import FrozenSelectionError, load_verified_frozen
from stocksense.evaluation.rolling import Origin
from stocksense.export.web import _r, _rl
from stocksense.features.build import load_event_dates
from stocksense.inventory.freeze import file_sha256, load_verified_rules
from stocksense.inventory.policy import arrival_days, recommend
from stocksense.inventory.uncertainty import add_daily_intervals, error_scales
from stocksense.models.registry import factory
from stocksense.seed import set_global_seed

INTERVAL_KEYS = ("lower_80", "upper_80", "lower_95", "upper_95")
REC_KEYS = ("protection_days", "cum_forecast", "cum_quantile", "order_up_to", "order_quantity", "days_of_stock",
            "days_of_stock_bound", "arrival_day", "status")


def published_stock(cfg: Config) -> dict[str, dict[str, Any]]:
    """Starting stock and stock on order per series, exactly as published in export.dir (simulated)."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted((cfg.export.dir / "series").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        out[doc["series_id"]] = {"on_hand": int(doc["stock"]["on_hand"]),
                                 "on_order": [{"quantity": int(p["quantity"]), "arrives": p["arrives"]} for p in doc["stock"]["on_order"]]}
    if not out:
        raise FileNotFoundError(f"No published series files in {cfg.export.dir / 'series'}")
    return out


def series_documents(cfg: Config, fc: pd.DataFrame, scales: pd.DataFrame, cum_q: dict[str, dict[str, list[float]]],
                     stock: dict[str, dict[str, Any]], origin: pd.Timestamp) -> dict[str, dict[str, Any]]:
    """Per series: rounded forecast, intervals, scale and the default recommendation, as `make export` computes them."""
    d, inv = cfg.export.decimals, cfg.inventory
    docs: dict[str, dict[str, Any]] = {}
    for sid, f in fc.sort_values(["series_id", "date"]).groupby("series_id", sort=True):
        sid = str(sid)
        if sid not in stock:
            raise KeyError(f"No published stock for {sid}")
        cat = str(f["cat_id"].iloc[0])
        daily = _rl(f["forecast"], d)
        cumulative = _rl(np.cumsum(daily), d)
        scale = _r(float(scales.loc[scales["series_id"] == sid, "scale"].iloc[0]), d)
        st = stock[sid]
        rec = recommend(cumulative, cum_q[cat], inv.service_level, scale, st["on_hand"], arrival_days(origin, st["on_order"]),
                        inv.default_lead_time_days, inv.review_period_days, inv.max_protection_days, inv.rounding_tolerance,
                        cfg.export.status_bound_level)
        docs[sid] = {"cat_id": cat, "daily": daily, "cumulative": cumulative,
                     **{k: _rl(f[k], d) for k in INTERVAL_KEYS}, "scale": scale,
                     "stock": {"simulated": True, "on_hand": st["on_hand"], "on_order": st["on_order"]},
                     "recommendation": {"simulated": True, **{k: (_r(rec[k], 6) if k == "order_up_to" else rec[k]) for k in REC_KEYS}}}
    return docs


def final_forecasts(cfg: Config, model_name: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Forecast `model_name` from the last sales date with its frozen settings; the same steps as `make export`."""
    frozen = load_verified_frozen(cfg)
    rules = load_verified_rules(cfg)
    set_global_seed(cfg.project.seed)
    H, d, inv = cfg.forecast.horizon_days, cfg.export.decimals, cfg.inventory
    panel = load_panel(cfg)
    last = pd.Timestamp(panel["date"].max())
    ext = extend_panel(panel, cfg, last + pd.Timedelta(days=H))
    model = factory(model_name, cfg, load_event_dates(cfg), frozen["models"][model_name]["settings"])()
    fc, _, _ = run_one_window(model, ext, cfg, Origin(0, last, 0, "final").as_window(H))
    ids = panel[["series_id", "cat_id"]].drop_duplicates("series_id").astype(str)
    fc = fc.astype({"series_id": str}).assign(model=model_name, origin_index=0).merge(ids, on="series_id")
    scales = error_scales(panel, {0: last}, cfg)
    pool = cfg.uncertainty.pool_by
    dq = pd.DataFrame([{"model": m, pool: g, "prob": float(p), "q": q} for m, cats in rules["daily_quantiles"].items()
                       for g, qs in cats.items() for p, q in qs.items()])
    fc = add_daily_intervals(fc, scales, dq, cfg)
    cum_q = {cat: {k: _rl(v, d) for k, v in levels.items() if float(k) in inv.service_levels_compared}
             for cat, levels in rules["cumulative_quantiles"][model_name].items()}
    docs = series_documents(cfg, fc, scales, cum_q, published_stock(cfg), last)
    head = {"model": model_name, "settings": frozen["models"][model_name]["settings"],
            "origin": last.date().isoformat(), "start": (last + pd.Timedelta(days=1)).date().isoformat(),
            "end": (last + pd.Timedelta(days=H)).date().isoformat(), "horizon_days": H,
            "lead_time_days": inv.default_lead_time_days, "service_level": inv.service_level,
            "status_bound_level": cfg.export.status_bound_level}
    return docs, head


def build(cfg: Config) -> dict[str, Any]:
    with open(cfg.evaluation.frozen_selection_file, encoding="utf-8") as fh:
        base = json.load(fh)["best_baseline"]
    docs, head = final_forecasts(cfg, base)
    return {
        "description": ("Weekday-mean-4 forecast for the published forecast period, computed after the actual sales for "
                        "that period were downloaded, from sales up to the origin and the frozen Phase 3 and Phase 4 "
                        "settings only. It reads no actual sales after the origin. Starting stock and stock on order are "
                        "the published (simulated) values. Committed and tagged before scoring."),
        "phase": 7, **head, "computed_after_actuals_downloaded": True,
        "frozen_inputs": {"phase3_selection_sha256": file_sha256(cfg.evaluation.frozen_selection_file),
                          "phase4_rules_sha256": file_sha256(cfg.uncertainty.frozen_rules_file),
                          "stock_source": "published series files in export.dir (simulated)"},
        "series": docs,
    }


def write(cfg: Config, doc: dict[str, Any]) -> Path:
    path = cfg.live_check.baseline_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
        path = write(cfg, build(cfg))
    except (ConfigError, FrozenSelectionError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"live-baseline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {path} (SHA-256 {file_sha256(path)})")
    print(f"Next: set live_check.baseline_sha256 to that value, commit both, tag '{cfg.live_check.frozen_tag}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
