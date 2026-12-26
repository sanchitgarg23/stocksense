"""Settings and reference cases for the "Your data" page (`make bulk-config`).

The page runs in the browser on the visitor's own CSV files. It forecasts with
the weekday-mean-4 method (no server, so XGBoost cannot run there) and sizes
safety stock from that method's own past errors on the uploaded sales.

This module writes two files:

- export.dir/bulk.json: every setting the browser uses;
- bulk_upload.cases_file: inputs and expected outputs computed by the Python
  model and uncertainty code, which the TypeScript version must reproduce.

The cases are synthetic test inputs; they are never shown on the site.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import Config, ConfigError, load_config
from stocksense.inventory.uncertainty import cumulative_errors, cumulative_quantiles, error_scales
from stocksense.models.baseline import WeekdayMean

POOL = "all"
MODEL = "weekday_mean_4"


def quantile_probs(cfg: Config) -> list[float]:
    """Every probability the page needs: the service levels and the status bound."""
    return sorted({*cfg.inventory.service_levels_compared, cfg.export.status_bound_level})


def settings_document(cfg: Config) -> dict[str, Any]:
    b, m, u = cfg.bulk_upload, cfg.models.weekday_mean_4, cfg.uncertainty
    return {
        "schema_version": cfg.export.schema_version,
        "horizon_days": cfg.forecast.horizon_days,
        "season_length_days": cfg.models.seasonal_naive.season_length_days,
        "weeks": m.weeks,
        "max_lookback_weeks": m.max_lookback_weeks,
        "scale_days": u.scale_days,
        "scale_lag_days": u.scale_lag_days,
        "min_scale": u.min_scale,
        "quantile_probs": quantile_probs(cfg),
        "min_history_days": b.min_history_days,
        "min_train_days": b.min_train_days,
        "origin_step_days": b.origin_step_days,
        "max_origins": b.max_origins,
        "recent_days": b.recent_days,
        "min_error_samples": b.min_error_samples,
        "max_file_mb": b.max_file_mb,
        "max_products": b.max_products,
        "page_size": b.page_size,
    }


def _case_panel(seed: int, start: str = "2024-01-01", days: int = 140) -> pd.DataFrame:
    """Three made-up test series: a weekly pattern, a sparse one with gaps, and a short one."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    weekly = np.array([4, 5, 5, 6, 9, 14, 11], dtype=float)
    a = rng.poisson(weekly[dates.dayofweek]).astype(float)
    b = rng.poisson(0.6, days).astype(float)
    b[rng.random(days) < 0.12] = np.nan  # days with no row
    c = rng.poisson(20, days).astype(float)
    frames = []
    for sid, y, first in (("A", a, 0), ("B", b, 0), ("C", c, days - 100)):
        frames.append(pd.DataFrame({"series_id": sid, "cat_id": POOL, "date": dates[first:], "units_sold": y[first:]}))
    return pd.concat(frames, ignore_index=True)


def reference_case(cfg: Config) -> dict[str, Any]:
    """Forecasts, scales and cumulative error quantiles for the test series, from the pipeline's own code."""
    b, m = cfg.bulk_upload, cfg.models.weekday_mean_4
    horizon = cfg.forecast.horizon_days
    season = cfg.models.seasonal_naive.season_length_days
    panel = _case_panel(cfg.project.seed)
    last = panel["date"].max()
    model = lambda train: WeekdayMean(m.weeks, m.max_lookback_weeks, (), season).fit(train).predict(horizon)  # noqa: E731

    origins = {k: last - pd.Timedelta(days=horizon + k * b.origin_step_days) for k in range(b.max_origins)}
    first = panel.dropna(subset=["units_sold"]).groupby("series_id")["date"].min()
    actual = panel.set_index(["series_id", "date"])["units_sold"]
    errors, scales = [], []
    for idx, origin in origins.items():
        ids = [s for s, d in first.items() if (origin - d).days + 1 >= b.min_train_days]
        train = panel[(panel["date"] <= origin) & panel["series_id"].isin(ids)]
        if train.empty:
            continue
        sc = error_scales(train, {idx: origin}, cfg)
        scales.append(sc)
        fc = model(train)
        fc["horizon_day"] = (fc["date"] - origin).dt.days
        fc["actual"] = actual.reindex(pd.MultiIndex.from_frame(fc[["series_id", "date"]])).to_numpy()
        fc = fc.dropna(subset=["actual"]).merge(sc[["series_id", "scale"]], on="series_id")
        errors.append(fc.assign(model=MODEL, cat_id=POOL, origin_index=idx, scaled_error=(fc["actual"] - fc["forecast"]) / fc["scale"]))
    cum = cumulative_errors(pd.concat(errors, ignore_index=True), horizon)
    probs = tuple(quantile_probs(cfg))
    cq = cumulative_quantiles(cum, probs, "cat_id", horizon)

    final_scale = error_scales(panel, {0: last}, cfg).set_index("series_id")["scale"]
    final = model(panel)
    series = {}
    for sid, g in panel.groupby("series_id"):
        f = final[final["series_id"] == sid].sort_values("date")
        series[str(sid)] = {
            "rows": [[d.date().isoformat(), int(v)] for d, v in zip(g["date"], g["units_sold"]) if np.isfinite(v)],
            "forecast": [float(x) for x in f["forecast"]],
            "scale": float(final_scale[sid]),
        }
    quantiles = {str(p): [float(x) for x in cq[cq["prob"] == p].sort_values("horizon_day")["q"]] for p in probs}
    return {"settings": settings_document(cfg), "last_date": last.date().isoformat(), "series": series,
            "cum_quantiles": quantiles, "samples": [int((cum["horizon_day"] == h).sum()) for h in range(1, horizon + 1)]}


def _dump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"


def write(cfg: Config) -> dict[str, Path]:
    from jsonschema import Draft202012Validator

    doc = settings_document(cfg)
    schema = json.loads(cfg.export.schema_file.read_text(encoding="utf-8"))
    Draft202012Validator({**schema, "$ref": "#/$defs/bulk"}).validate(doc)
    paths = {"settings": cfg.export.dir / cfg.bulk_upload.web_file, "cases": cfg.bulk_upload.cases_file}
    paths["settings"].write_text(_dump(doc), encoding="utf-8")
    paths["cases"].write_text(_dump(reference_case(cfg)), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        paths = write(load_config(args[0] if args else "config.yaml"))
    except ConfigError as exc:
        print(f"bulk-config failed: {exc}", file=sys.stderr)
        return 1
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
