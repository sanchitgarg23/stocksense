"""End to end on the synthetic fixture: Phase 3 freeze -> calibrate (windows 1-3) -> phase4 tag -> inventory -> export."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import m5_synthetic
from conftest import synthetic_config
from stocksense.data.pipeline import run as build_panel
from stocksense.evaluation import compare, train
from stocksense.evaluation.rolling import ReportingOriginsLocked, run_origins
from stocksense.export import web
from stocksense.inventory import calibrate
from stocksense.inventory import run as inventory
from stocksense.inventory.freeze import Phase4RulesError, write_rules
from stocksense.inventory.policy import arrival_days, recommend
from test_train_compare import TINY

SCHEMA = Path(__file__).resolve().parents[1] / "web" / "public" / "data" / "schema.json"
P4 = {**TINY, "uncertainty.calibration_end": "2013-01-13", "export.schema_file": str(SCHEMA)}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture(scope="module")
def phase3(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("p4")
    m5_synthetic.write_csvs(root / "data" / "raw", m5_synthetic.make_tables(future_days=28))
    cfg = synthetic_config(root, **P4)
    build_panel(cfg)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "test")
    train.run(cfg, root / "config.yaml")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "phase 3")
    _git(root, "tag", cfg.evaluation.frozen_tag)
    compare.write_outputs(cfg, compare.run(cfg))
    return root, cfg


@pytest.fixture(scope="module")
def calibrated(phase3):
    root, cfg = phase3
    res = calibrate.run(cfg, progress=lambda s: None)
    calibrate.write_outputs(cfg, res)
    return root, cfg, res


def test_time_budget_stops_the_run(phase3) -> None:
    root, _ = phase3
    cfg = synthetic_config(root, **{**P4, "rolling.time_budget_seconds": 1})
    with pytest.raises(calibrate.TimeBudgetExceeded):
        calibrate.run(cfg, progress=lambda s: None)
    assert not cfg.uncertainty.frozen_rules_file.exists()


def test_reporting_origins_are_locked_before_the_rules_are_frozen(phase3) -> None:
    _, cfg = phase3
    ctx = calibrate.load_context(cfg)
    rep = [o for o in ctx.origins if o.role == "reporting"]
    with pytest.raises(ReportingOriginsLocked):
        run_origins(cfg, ctx.panel, ctx.frozen, ctx.events, rep[:1], rules_verified=False)


def test_calibration_uses_only_windows_1_to_3(calibrated) -> None:
    _, cfg, res = calibrated
    end = pd.Timestamp(cfg.uncertainty.calibration_end)
    assert set(res["forecasts"]["role"]) == {"tuning"}
    assert res["forecasts"]["origin_index"].nunique() == 12
    assert res["errors"]["date"].max() == end
    rules = json.loads(cfg.uncertainty.frozen_rules_file.read_text())
    assert rules["calibration"]["max_date_used"] == end.date().isoformat()
    assert set(rules["cumulative_quantiles"]) == {"seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost", "ensemble"}
    assert all(len(v) == 28 for cats in rules["cumulative_quantiles"].values() for q in cats.values() for v in q.values())


def test_calibration_leakage_and_reproduction(calibrated) -> None:
    _, _, res = calibrated
    assert set(res["leakage"]["model"]) == {"seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost", "ensemble"}
    assert (res["leakage"]["changed"] == 0).all()
    assert len(res["repro"]) and (res["repro"]["max_abs_diff"] == 0).all()


def test_inventory_refuses_before_the_phase4_tag(calibrated) -> None:
    _, cfg, _ = calibrated
    with pytest.raises(Phase4RulesError, match="does not exist"):
        inventory.run(cfg, progress=lambda s: None)


@pytest.fixture(scope="module")
def ran(calibrated):
    root, cfg, _ = calibrated
    _git(root, "add", str(cfg.uncertainty.frozen_rules_file))
    _git(root, "commit", "-q", "-m", "phase 4 rules")
    _git(root, "tag", cfg.uncertainty.frozen_tag)
    res = inventory.run(cfg, progress=lambda s: None)
    report = inventory.write_outputs(cfg, res)
    return root, cfg, res, report


def test_changed_settings_or_rules_are_refused_after_the_tag(ran) -> None:
    root, cfg, _, _ = ran
    changed = synthetic_config(root, **{**P4, "inventory.lost_sale_cost_rate": 0.5,
                                        "inventory.lost_sale_cost_rates_compared": [0.15, 0.3, 0.5]})
    with pytest.raises(Phase4RulesError, match="differ"):
        inventory.run(changed, progress=lambda s: None)
    path = cfg.uncertainty.frozen_rules_file
    original = path.read_bytes()
    rules = json.loads(original)
    edited = copy.deepcopy(rules)
    edited["shift_warning"]["threshold"] = 99.0
    write_rules(cfg, edited)
    try:
        with pytest.raises(Phase4RulesError, match="differs"):
            inventory.run(cfg, progress=lambda s: None)
    finally:
        path.write_bytes(original)


def test_inventory_outputs(ran) -> None:
    _, cfg, res, report = ran
    assert set(res["forecasts"]["role"]) == {"reporting"} and res["forecasts"]["origin_index"].nunique() == 12
    assert (res["leakage"]["changed"] == 0).all() and set(res["leakage"]["origin_index"]) == {14}
    assert (res["repro"]["max_abs_diff"] == 0).all()
    cov = res["coverage"]["overall"]
    assert cov[["coverage_80", "coverage_95"]].apply(lambda s: s.between(0, 1)).all().all()
    assert (cov["width_95"] >= cov["width_80"]).all()
    assert set(res["coverage"]) == {"overall", "category", "store", "bucket"}
    sim = res["sim"]
    assert len(sim.dates) == 84 and sim.review_days == list(range(0, 84, 7))
    daily = res["daily"]
    # Same starting stock for every model.
    first = daily[daily["date"] == daily["date"].min()].assign(start=lambda d: d["on_hand_end"] + d["sold"] - d["received"])
    assert first.groupby("series_id")["start"].nunique().eq(1).all()
    assert (daily["sold"] <= daily["demand"]).all() and (daily["on_hand_end"] >= 0).all()
    assert set(res["tradeoff"]["service_level"]) == set(cfg.inventory.service_levels_compared)
    assert set(res["tradeoff"]["lead_time"]) == set(cfg.inventory.lead_times_compared)
    assert "Cost bootstrap" in report and "Shift warning" in report
    chart = cfg.paths.reports_dir / cfg.inventory.outputs["tradeoff_chart"]
    assert chart.stat().st_size > 0
    chart.unlink()
    assert inventory.redraw_chart(cfg) == chart and chart.stat().st_size > 0   # from saved metrics only


def test_shift_flag_does_not_change_forecasts(ran) -> None:
    _, _, res, _ = ran
    assert "flagged" not in res["forecasts"].columns


@pytest.fixture(scope="module")
def exported(ran):
    _, cfg, _, _ = ran
    docs = web.build(cfg)
    sizes = web.write(cfg, docs)
    return cfg, docs, sizes


def test_export_files_validate_against_the_schema(exported) -> None:
    from jsonschema import Draft202012Validator

    cfg, docs, sizes = exported
    schema = json.loads(SCHEMA.read_text())
    out = cfg.export.dir
    for name in ("metadata", "overview", "model_comparison", "inventory"):
        Draft202012Validator({**schema, "$ref": f"#/$defs/{name}"}).validate(json.loads((out / f"{name}.json").read_text()))
    files = sorted((out / "series").glob("*.json"))
    assert len(files) == len(docs["series"]) > 0
    v = Draft202012Validator({**schema, "$ref": "#/$defs/series"})
    for f in files:
        v.validate(json.loads(f.read_text()))


def test_schema_rejects_bad_documents(exported) -> None:
    from jsonschema import Draft202012Validator, ValidationError

    cfg, docs, _ = exported
    schema = json.loads(SCHEMA.read_text())
    v = Draft202012Validator({**schema, "$ref": "#/$defs/series"})
    doc = json.loads(json.dumps(next(iter(docs["series"].values()))))
    for mutate in (lambda d: d["stock"].update(simulated=False), lambda d: d["recommendation"].update(order_quantity=-1),
                   lambda d: d["forecast"]["daily"].pop(), lambda d: d.update(product_name="invented")):
        bad = copy.deepcopy(doc)
        mutate(bad)
        with pytest.raises(ValidationError):
            v.validate(bad)


def test_export_uses_real_ids_and_marks_simulated_values(exported, phase3) -> None:
    cfg, docs, _ = exported
    panel_ids = set(pd.read_parquet(cfg.paths.processed_dir / cfg.data.m5.panel_file)["series_id"].astype(str))
    assert set(docs["series"]) == panel_ids
    assert all(d["stock"]["simulated"] and d["recommendation"]["simulated"] for d in docs["series"].values())
    assert docs["overview"]["simulated_stock"] and docs["inventory"]["simulated"]
    assert any("understate demand" in c for c in docs["metadata"]["caveats"])


def test_stored_recommendation_is_reproduced_from_the_exported_numbers(exported) -> None:
    cfg, docs, _ = exported
    meta, inv = docs["metadata"], cfg.inventory
    origin = pd.Timestamp(meta["forecast"]["origin"])
    rows = {r["series_id"]: r for r in docs["overview"]["series"]}
    for d in docs["series"].values():
        r = d["recommendation"]
        table = meta["uncertainty"]["cumulative_quantiles"][d["cat_id"]]
        args = (inv.review_period_days, inv.max_protection_days, inv.rounding_tolerance, meta["policy"]["status_bound_level"])
        got = recommend(d["forecast"]["cumulative"], table, r["service_level"], d["scale"], d["stock"]["on_hand"],
                        arrival_days(origin, d["stock"]["on_order"]), r["lead_time_days"], *args)
        for k in ("order_quantity", "days_of_stock", "days_of_stock_bound", "arrival_day", "status"):
            assert got[k] == r[k], k
        assert rows[d["series_id"]]["status"] == r["status"]
        # Every lead time the browser offers works.
        lo, hi = cfg.export.browser_lead_time_days
        for lt in range(lo, hi + 1):
            recommend(d["forecast"]["cumulative"], table, r["service_level"], d["scale"], 0, [], lt, *args)
    counts = docs["overview"]["status_counts"]
    assert sum(counts.values()) == len(docs["series"])


def test_export_forecast_starts_after_the_last_sale(exported) -> None:
    cfg, docs, _ = exported
    panel = pd.read_parquet(cfg.paths.processed_dir / cfg.data.m5.panel_file)
    last = panel["date"].max()
    assert docs["metadata"]["forecast"]["start"] == (last + pd.Timedelta(days=1)).date().isoformat()
    assert docs["metadata"]["last_sales_date"] == last.date().isoformat()
    sim_end = docs["inventory"]["end_date"]
    assert sim_end == last.date().isoformat()
