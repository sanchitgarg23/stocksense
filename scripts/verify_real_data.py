"""Independent verification of the processed panel against the raw M5 CSVs.

Deliberately imports nothing from the pipeline (only the config loader, for
paths, stores, categories and the seed), and recomputes everything with plain
pandas:

1. Top-N items per store and category from sales up to --cutoff, compared
   with the series in the panel (and with the saved selection file).
2. Total units per series, raw file vs panel.
3. Sales, price, events and SNAP for --samples random series-days (fixed seed),
   with launch dates recomputed from the raw files.

Usage: python scripts/verify_real_data.py [config.yaml] [--cutoff 2015-12-06] [--top-n 10] [--samples 50]
Exits 1 on any mismatch. Writes artifacts/reports/independent_verification.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from stocksense.config import load_config

EVENT_COLS = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
REPORT_FILE = "independent_verification.json"


def _same(a: Any, b: Any) -> bool:
    a_na, b_na = pd.isna(a), pd.isna(b)
    if a_na or b_na:
        return bool(a_na and b_na)
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-9))
    return bool(a == b)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--cutoff", default="2015-12-06", help="last date used for ranking (inclusive)")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--samples", type=int, default=50)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    m5 = cfg.data.m5
    raw_dir = cfg.paths.raw_dir
    sales_path = next((raw_dir / f for f in m5.sales_files if (raw_dir / f).is_file()), None)
    if sales_path is None:
        print(f"No sales file in {raw_dir}", file=sys.stderr)
        return 2
    cutoff = pd.Timestamp(args.cutoff)

    # ---- raw files, plain pandas -------------------------------------------------
    cal = pd.read_csv(raw_dir / m5.calendar_file, parse_dates=["date"])
    sales = pd.read_csv(sales_path)
    sales = sales[sales["store_id"].isin(m5.stores)].reset_index(drop=True)
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    d_to_date = dict(zip(cal["d"], cal["date"]))
    date_to_d = {v: k for k, v in d_to_date.items()}
    panel = pd.read_parquet(cfg.paths.processed_dir / m5.panel_file)
    selection_file = cfg.paths.processed_dir / m5.selection_file

    results: dict[str, Any] = {"cutoff": cutoff.date().isoformat(), "sales_file": sales_path.name}
    failures: list[str] = []

    # ---- 1. selection ------------------------------------------------------------------
    rank_cols = [c for c in day_cols if d_to_date[c] <= cutoff]
    vol = sales[["store_id", "cat_id", "item_id"]].copy()
    vol["units"] = sales[rank_cols].sum(axis=1)
    vol = vol[vol["cat_id"].isin(m5.categories)]
    vol = vol.sort_values(["store_id", "cat_id", "units", "item_id"], ascending=[True, True, False, True])
    vol["rank"] = vol.groupby(["store_id", "cat_id"]).cumcount() + 1
    expected = vol[vol["rank"] <= args.top_n]

    exp_keys = set(zip(expected["store_id"], expected["item_id"]))
    got_keys = set(panel[["store_id", "item_id"]].drop_duplicates().itertuples(index=False, name=None))
    boundary_ties = []
    for (store, cat), g in vol.groupby(["store_id", "cat_id"]):
        if len(g) > args.top_n and g.iloc[args.top_n - 1]["units"] == g.iloc[args.top_n]["units"]:
            boundary_ties.append(f"{store}/{cat}")
    selection = {
        "expected_series": len(exp_keys),
        "panel_series": len(got_keys),
        "missing_from_panel": sorted(f"{i}_{s}" for s, i in exp_keys - got_keys),
        "unexpected_in_panel": sorted(f"{i}_{s}" for s, i in got_keys - exp_keys),
        "ties_at_rank_boundary": boundary_ties,
    }
    if selection_file.is_file():
        saved = pd.read_csv(selection_file)
        merged = expected.merge(saved, on=["store_id", "cat_id", "item_id"], how="outer", suffixes=("_raw", "_saved"))
        selection["selection_file_rank_mismatches"] = int((merged["rank_raw"] != merged["rank_saved"]).sum())
        selection["selection_file_volume_mismatches"] = int(
            (merged["units"] != merged["units_before_cutoff"]).sum()
        )
    if selection["missing_from_panel"] or selection["unexpected_in_panel"] or selection.get("selection_file_rank_mismatches") or selection.get("selection_file_volume_mismatches"):
        failures.append("selection")
    results["selection"] = selection

    # ---- 2. totals per series -------------------------------------------------------------
    # Totals and samples cover every series in the panel, whether or not the selection matched.
    indexed = sales.set_index(["store_id", "item_id"])
    not_in_raw = sorted(f"{i}_{s}" for s, i in got_keys if (s, i) not in indexed.index)
    chosen = indexed.loc[sorted(k for k in got_keys if k in indexed.index)]
    raw_totals = chosen[day_cols].sum(axis=1)
    raw_totals.index = [f"{i}_{s}" for s, i in raw_totals.index]
    panel_totals = panel.groupby("series_id")["units_sold"].sum()
    both = pd.DataFrame({"raw": raw_totals, "panel": panel_totals.reindex(raw_totals.index)})
    bad_totals = both[~np.isclose(both["raw"], both["panel"].fillna(-1), rtol=0, atol=1e-9)]
    results["totals"] = {
        "series_compared": int(len(both)),
        "panel_series_not_in_raw": not_in_raw,
        "mismatches": {k: {"raw": float(r.raw), "panel": float(r.panel)} for k, r in bad_totals.iterrows()},
        "raw_grand_total": float(both["raw"].sum()),
        "panel_grand_total": float(both["panel"].sum()),
    }
    if len(bad_totals) or not_in_raw:
        failures.append("totals")

    # ---- 3. random series-days ---------------------------------------------------------------
    prices = pd.read_csv(raw_dir / m5.prices_file)
    prices = prices.merge(pd.DataFrame(sorted(got_keys), columns=["store_id", "item_id"]), on=["store_id", "item_id"])
    price_lookup = prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]
    cal_idx = cal.set_index("date")
    week_start = cal.groupby("wm_yr_wk")["date"].min()

    rng = np.random.default_rng(cfg.project.seed)
    picks = panel.iloc[np.sort(rng.choice(len(panel), size=min(args.samples, len(panel)), replace=False))]
    rows = []
    for p in picks.itertuples(index=False):
        store, item, date = p.store_id, p.item_id, pd.Timestamp(p.date)
        if (store, item) not in chosen.index:
            rows.append({"series_id": p.series_id, "date": date.date().isoformat(), "raw_units": float("nan"),
                         "panel_units": None, "raw_price": None, "panel_price": None, "event": None,
                         "snap": False, "mismatched_fields": ["series not in raw file"]})
            continue
        series_raw = chosen.loc[(store, item)]
        raw_units = float(series_raw[date_to_d[date]])
        # Launch, recomputed: earlier of first priced week start and first day with sales.
        sold_days = [d_to_date[c] for c in day_cols if series_raw[c] > 0]
        priced_weeks = prices.loc[(prices["store_id"] == store) & (prices["item_id"] == item), "wm_yr_wk"]
        candidates = ([min(sold_days)] if sold_days else []) + ([week_start[priced_weeks.min()]] if len(priced_weeks) else [])
        launch = min(candidates) if candidates else pd.NaT
        exp_units = np.nan if (pd.isna(launch) or date < launch) else raw_units
        c = cal_idx.loc[date]
        exp_price = price_lookup.get((store, item, int(c["wm_yr_wk"])), np.nan)
        exp_snap = bool(c[f"snap_{p.state_id}"])
        checks = {
            "units_sold": (exp_units, p.units_sold),
            "sell_price": (exp_price, p.sell_price),
            "snap": (exp_snap, bool(p.snap)),
            **{col: (c[col], getattr(p, col)) for col in EVENT_COLS},
        }
        bad = [k for k, (e, g) in checks.items() if not _same(e, g)]
        rows.append(
            {
                "series_id": p.series_id,
                "date": date.date().isoformat(),
                "raw_units": raw_units,
                "panel_units": None if pd.isna(p.units_sold) else float(p.units_sold),
                "raw_price": None if pd.isna(exp_price) else float(exp_price),
                "panel_price": None if pd.isna(p.sell_price) else float(p.sell_price),
                "event": None if pd.isna(c["event_name_1"]) else str(c["event_name_1"]),
                "snap": exp_snap,
                "mismatched_fields": bad,
            }
        )
    sample_bad = [r for r in rows if r["mismatched_fields"]]
    results["samples"] = {
        "seed": cfg.project.seed,
        "n": len(rows),
        "mismatched_rows": len(sample_bad),
        "with_event": sum(r["event"] is not None for r in rows),
        "with_snap": sum(r["snap"] for r in rows),
        "pre_launch": sum(r["panel_units"] is None for r in rows),
        "rows": rows,
    }
    if sample_bad:
        failures.append("samples")
    results["passed"] = not failures
    results["failed_sections"] = failures

    # ---- report ---------------------------------------------------------------------------------
    s, t, sm = results["selection"], results["totals"], results["samples"]
    print("Independent verification (raw CSVs vs panel; no pipeline code)")
    print("=" * 64)
    print(f"1. Selection, top {args.top_n} per store/category on sales <= {results['cutoff']}:")
    print(f"   expected {s['expected_series']} series, panel has {s['panel_series']}; "
          f"missing {len(s['missing_from_panel'])}, unexpected {len(s['unexpected_in_panel'])}")
    for k in ("missing_from_panel", "unexpected_in_panel"):
        if s[k]:
            print(f"   {k}: {s[k]}")
    if "selection_file_rank_mismatches" in s:
        print(f"   selection file: {s['selection_file_rank_mismatches']} rank and "
              f"{s['selection_file_volume_mismatches']} volume mismatches")
    print(f"   ties at the rank-{args.top_n} boundary: {s['ties_at_rank_boundary'] or 'none'}")
    print(f"2. Total units per series: {t['series_compared']} compared, {len(t['mismatches'])} mismatches "
          f"(raw {t['raw_grand_total']:,.0f} vs panel {t['panel_grand_total']:,.0f})")
    for k, v in t["mismatches"].items():
        print(f"   {k}: raw {v['raw']} panel {v['panel']}")
    print(f"3. {sm['n']} random series-days (seed {sm['seed']}): {sm['mismatched_rows']} mismatched "
          f"({sm['with_event']} on event days, {sm['with_snap']} on SNAP days, {sm['pre_launch']} pre-launch)")
    print(f"   {'series_id':<24}{'date':<12}{'raw':>6}{'panel':>7}{'raw $':>8}{'panel $':>9}  {'snap':<5} event / mismatches")
    for r in rows:
        pu = "NaN" if r["panel_units"] is None else f"{r['panel_units']:.0f}"
        rp = "NaN" if r["raw_price"] is None else f"{r['raw_price']:.2f}"
        pp = "NaN" if r["panel_price"] is None else f"{r['panel_price']:.2f}"
        tail = (r["event"] or "") + (f"  MISMATCH: {r['mismatched_fields']}" if r["mismatched_fields"] else "")
        print(f"   {r['series_id']:<24}{r['date']:<12}{r['raw_units']:>6.0f}{pu:>7}{rp:>8}{pp:>9}  {str(r['snap']):<5} {tail}")
    print()
    print("RESULT:", "PASS" if results["passed"] else f"FAIL ({', '.join(failures)})")

    cfg.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.paths.reports_dir / REPORT_FILE
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
