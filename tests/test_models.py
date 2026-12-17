"""Phase 3 models: shared interface rules, weekday-mean-4, SARIMAX fallback, tree scaling,
reproducibility, ensemble, leakage on every model and the window 4-6 lock."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_config
from stocksense.config import Config, SarimaxCandidate
from stocksense.evaluation.backtest import ReportingWindowLocked, run_backtest, run_one_window
from stocksense.evaluation.folds import ROLE_REPORTING
from stocksense.evaluation.freeze import FrozenSelectionError, load_verified_frozen, write_frozen
from stocksense.evaluation.leakage import forecast_leakage_check
from stocksense.models import sarimax as sarimax_mod
from stocksense.models.base import finalize, known_future
from stocksense.models.baseline import WeekdayMean
from stocksense.models.ensemble import EnsembleModel, combine
from stocksense.models.registry import factory
from stocksense.models.sarimax import SarimaxModel, candidate_key
from stocksense.models.trees import RandomForestModel, XGBoostModel, apply_scale, scaled_columns, series_scales

SMALL: dict[str, Any] = {
    "models.sarimax.candidates": [{"order": [1, 0, 0], "seasonal_order": [1, 0, 0, 7]}],
    "models.sarimax.maxiter": 30,
    "models.sarimax.n_jobs": 2,
    "models.random_forest.n_jobs": 2,
    "models.random_forest.search.params": [
        {"n_estimators": 10, "max_depth": 5, "min_samples_leaf": 5, "max_features": 0.5, "max_samples": 0.5}],
    "models.xgboost.n_jobs": 2,
    "models.xgboost.early_stopping_rounds": 10,
    "models.xgboost.search.params": [
        {"max_rounds": 60, "max_depth": 3, "learning_rate": 0.2, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8}],
}


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory: pytest.TempPathFactory) -> Config:
    return synthetic_config(tmp_path_factory.mktemp("small"), **SMALL)


def _orders(cfg: Config, panel: pd.DataFrame) -> dict[str, SarimaxCandidate]:
    return {s: cfg.models.sarimax.candidates[0] for s in panel["series_id"].astype(str).unique()}


def _settings(name: str, cfg: Config, panel: pd.DataFrame) -> dict[str, Any] | None:
    if name == "sarimax":
        return {"orders": {s: candidate_key(c) for s, c in _orders(cfg, panel).items()}, "train_days": 365}
    if name == "random_forest":
        return cfg.models.random_forest.configs[1]  # series_mean scaling
    if name == "xgboost":
        return cfg.models.xgboost.configs[-1]       # series_mean, tweedie
    return None


# --- shared rules ------------------------------------------------------------------


def test_finalize_clips_negatives_and_zeroes_closures() -> None:
    fc = pd.DataFrame({"series_id": "A", "date": pd.to_datetime(["2015-12-24", "2015-12-25", "2015-12-26"]),
                       "forecast": [-2.0, 5.0, np.nan]})
    out = finalize(fc, ("12-25",))
    assert out["forecast"].tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("name", ["seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost"])
def test_every_model_follows_the_interface(name: str, panel, small_cfg: Config, fx_events, fx_windows) -> None:
    w = fx_windows[0]
    model = factory(name, small_cfg, fx_events, _settings(name, small_cfg, panel))()
    fc, fit_s, pred_s = run_one_window(model, panel, small_cfg, w)
    assert len(fc) == panel["series_id"].nunique() * 28
    assert (fc["forecast"] >= 0).all() and np.isfinite(fc["forecast"]).all()
    assert fc["date"].min() == w.test_start and fc["date"].max() == w.test_end
    assert fit_s >= 0 and pred_s >= 0
    assert json.loads(json.dumps(model.settings, default=str)) is not None


# --- weekday-mean-4 -------------------------------------------------------------------


def _one_series(units: list[float], end: str) -> pd.DataFrame:
    dates = pd.date_range(end=end, periods=len(units))
    return pd.DataFrame({"series_id": "A", "date": dates, "units_sold": units, "is_launched": ~pd.isna(units)})


def test_weekday_mean_by_hand() -> None:
    # 5 weeks; the slot for the origin's weekday has values 10, 20, 30, 40, 50 (oldest first).
    units = [float(v) for wk in range(5) for v in [1, 2, 3, 4, 5, 6, (wk + 1) * 10]]
    train = _one_series(units, "2016-03-06")
    fc = WeekdayMean(4, 52, ()).fit(train).predict(14)
    assert fc.loc[6, "forecast"] == pytest.approx((20 + 30 + 40 + 50) / 4)  # day 7 = origin's weekday
    assert fc.loc[13, "forecast"] == pytest.approx(35.0)
    assert fc.loc[0, "forecast"] == pytest.approx(1.0)


def test_weekday_mean_skips_closures_and_prelaunch() -> None:
    units = [np.nan] * 7 + [float(v) for wk in range(4) for v in [1, 2, 3, 4, 5, 6, (wk + 1) * 10]]
    train = _one_series(units, "2015-12-27")  # the last week's Sunday slot falls on 2015-12-27; 12-25 is a Friday
    fc = WeekdayMean(4, 52, ("12-25",)).fit(train).predict(7).set_index("date")["forecast"]
    # Friday slot: 5, 5, 5, (12-25 closed) -> only 3 known Friday values, all 5; the pre-launch week is skipped.
    assert fc[pd.Timestamp("2016-01-01")] == pytest.approx(5.0)
    assert fc[pd.Timestamp("2016-01-03")] == pytest.approx((10 + 20 + 30 + 40) / 4)


# --- SARIMAX fallback ------------------------------------------------------------------


def test_series_without_order_falls_back_and_is_logged(panel, small_cfg: Config, fx_windows) -> None:
    orders = _orders(small_cfg, panel)
    victim = sorted(orders)[0]
    orders[victim] = None
    w = fx_windows[0]
    model = SarimaxModel(small_cfg, orders, 365, small_cfg.project.seed)
    fc, *_ = run_one_window(model, panel, small_cfg, w)
    fb, *_ = run_one_window(WeekdayMean.from_config(small_cfg), panel, small_cfg, w)
    a = fc[fc["series_id"] == victim]["forecast"].to_numpy()
    b = fb[fb["series_id"] == victim]["forecast"].to_numpy()
    assert np.allclose(a, b)
    row = model.fit_log.set_index("series_id").loc[victim]
    assert bool(row["fallback"]) and "no usable order" in row["reason"]


def test_failed_fit_falls_back(panel, small_cfg: Config, fx_windows, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sarimax_mod, "_fit_one", lambda *a, **k: {"ok": False, "params": None, "aic": np.nan,
                                                                   "reason": "LinAlgError: boom", "seconds": 0.0})
    model = SarimaxModel(small_cfg, _orders(small_cfg, panel), 365, small_cfg.project.seed, n_jobs=1)
    run_one_window(model, panel, small_cfg, fx_windows[0])
    assert model.fit_log["fallback"].all() and (model.fit_log["reason"] == "LinAlgError: boom").all()


def test_implausible_forecast_is_rejected(small_cfg: Config) -> None:
    sample = pd.DataFrame({"y": [1.0, 2.0, 3.0, 2.0] * 10})
    future = pd.DataFrame(index=range(7))
    cand = SarimaxCandidate((0, 0, 0), (0, 0, 0, 0))
    fit = {"params": np.array([1000.0, 1.0]), "exog": []}  # intercept 1000 vs a training max of 3
    fc, reason = sarimax_mod._forecast_series(sample, future, cand, fit, small_cfg.models.sarimax, 7)
    assert fc is None and reason.startswith("implausible")
    ok_fc, ok_reason = sarimax_mod._forecast_series(sample, future, cand, {"params": np.array([2.0, 1.0]), "exog": []},
                                                    small_cfg.models.sarimax, 7)
    assert ok_reason is None and np.allclose(ok_fc, 2.0)


def test_order_selection_uses_only_data_it_is_given(panel, small_cfg: Config, fx_windows) -> None:
    train = panel[panel["date"] <= fx_windows[0].origin]
    sids = sorted(train["series_id"].astype(str).unique())[:2]
    orders, log = sarimax_mod.select_orders(train, small_cfg, None, n_jobs=1, series=sids)
    assert set(orders) == set(sids)
    assert (log["n_obs"] <= (train["date"].max() - train["date"].min()).days + 1).all()
    assert log.groupby("series_id")["chosen"].sum().le(1).all()


# --- tree models: scaling, early stopping, reproducibility ----------------------------------


def test_scaling_round_trip(panel, small_cfg: Config, fx_features, fx_windows) -> None:
    train = panel[panel["date"] <= fx_windows[0].origin]
    scales = series_scales(train, small_cfg)
    assert (scales > 0).all() and scales.notna().all()
    t = fx_features["d01_07"]
    cols = [c for c in t.columns if c.startswith(("sales_", "day_"))]
    back = apply_scale(apply_scale(t, cols, scales), cols, scales, inverse=True)
    for c in scaled_columns(cols) + ["target"]:
        np.testing.assert_allclose(back[c].to_numpy(dtype=float), t[c].to_numpy(dtype=float), rtol=1e-12, equal_nan=True)
    assert "day_of_week" not in scaled_columns(cols)


def test_scales_come_from_training_data_only(panel, small_cfg: Config, fx_windows) -> None:
    origin = fx_windows[0].origin
    train = panel[panel["date"] <= origin]
    later = panel[panel["date"] <= origin + pd.Timedelta(days=100)]
    a = series_scales(train, small_cfg)
    manual = train.assign(y=train["units_sold"].where(train["date"].dt.strftime("%m-%d") != "12-25"))
    recent = manual[manual["date"] > origin - pd.Timedelta(days=small_cfg.features.series_scale_days)]
    pd.testing.assert_series_equal(a.sort_index(), recent.groupby("series_id")["y"].mean().astype(float).sort_index(),
                                   check_names=False, check_index_type=False)
    assert not series_scales(later, small_cfg).sort_index().equals(a.sort_index())


def test_xgboost_early_stopping_uses_last_training_days_only(panel, small_cfg: Config, fx_events, fx_windows) -> None:
    w = fx_windows[0]
    model = XGBoostModel(small_cfg, small_cfg.models.xgboost.configs[0], fx_events, 42, 2)
    model.fit(panel[panel["date"] <= w.origin])
    tail = panel[(panel["date"] > w.origin - pd.Timedelta(days=28)) & (panel["date"] <= w.origin) & panel["is_launched"]]
    tail = tail[tail["date"].dt.strftime("%m-%d") != "12-25"]
    assert (model.fit_log["early_stopping_rows"] == len(tail)).all()
    assert (model.fit_log["best_rounds"] >= 1).all()


@pytest.mark.parametrize("name", ["random_forest", "xgboost"])
def test_tree_models_are_reproducible(name: str, panel, small_cfg: Config, fx_events, fx_windows) -> None:
    settings = _settings(name, small_cfg, panel)
    runs = [run_one_window(factory(name, small_cfg, fx_events, settings)(), panel, small_cfg, fx_windows[1])[0] for _ in range(2)]
    assert np.array_equal(runs[0]["forecast"].to_numpy(), runs[1]["forecast"].to_numpy())


def test_random_forest_seed_is_used(panel, small_cfg: Config, fx_events, fx_windows) -> None:
    c = small_cfg.models.random_forest.configs[0]
    a = run_one_window(RandomForestModel(small_cfg, c, fx_events, 1, 2), panel, small_cfg, fx_windows[0])[0]
    b = run_one_window(RandomForestModel(small_cfg, c, fx_events, 2, 2), panel, small_cfg, fx_windows[0])[0]
    assert not np.array_equal(a["forecast"].to_numpy(), b["forecast"].to_numpy())


# --- ensemble ----------------------------------------------------------------------------


def test_combine_is_the_equal_weight_mean() -> None:
    d = pd.to_datetime(["2016-01-01", "2016-01-02"])
    f = [pd.DataFrame({"series_id": "A", "date": d, "forecast": v}) for v in ([1.0, 2.0], [3.0, 6.0], [5.0, 1.0])]
    assert combine(f)["forecast"].tolist() == [3.0, 3.0]
    with pytest.raises(ValueError):
        combine([f[0], f[1].iloc[:1]])


def test_ensemble_model_matches_its_members(panel, small_cfg: Config, fx_events, fx_windows) -> None:
    w = fx_windows[0]
    names = ["weekday_mean_4", "random_forest"]
    members = [run_one_window(factory(n, small_cfg, fx_events, _settings(n, small_cfg, panel))(), panel, small_cfg, w)[0] for n in names]
    ens = EnsembleModel([factory(n, small_cfg, fx_events, _settings(n, small_cfg, panel))() for n in names], small_cfg.closures.month_days)
    fc, *_ = run_one_window(ens, panel, small_cfg, w)
    expected = combine(members).sort_values(["series_id", "date"])["forecast"].to_numpy()
    np.testing.assert_allclose(fc.sort_values(["series_id", "date"])["forecast"].to_numpy(), expected)


# --- leakage on every model -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["weekday_mean_4", "sarimax", "random_forest", "xgboost"])
def test_future_sales_do_not_change_any_model(name: str, panel, small_cfg: Config, fx_events, fx_windows) -> None:
    settings = _settings(name, small_cfg, panel)
    res = forecast_leakage_check(lambda _p: factory(name, small_cfg, fx_events, settings), panel, small_cfg, fx_windows[:1], seed=5)
    assert res[0]["changed"] == 0 and res[0]["forecasts"] > 0


# --- windows 4-6 lock --------------------------------------------------------------------------


def test_reporting_windows_need_matching_frozen_settings(panel, small_cfg: Config, fx_events, fx_windows) -> None:
    rep = [w for w in fx_windows if w.role == ROLE_REPORTING][:1]
    settings = _settings("random_forest", small_cfg, panel)
    make = factory("random_forest", small_cfg, fx_events, settings)
    with pytest.raises(ReportingWindowLocked, match="until model selection is frozen"):
        run_backtest(make, panel, small_cfg, rep)
    other = dict(settings, min_samples_leaf=settings["min_samples_leaf"] + 1)
    with pytest.raises(ReportingWindowLocked, match="differ from the frozen selection"):
        run_backtest(make, panel, small_cfg, rep, frozen={"models": {"random_forest": {"settings": other}}})
    res = run_backtest(make, panel, small_cfg, rep, frozen={"models": {"random_forest": {"settings": settings}}})
    assert set(res.scored["window"]) == {rep[0].number}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_frozen_selection_must_be_committed_tagged_and_unchanged(tmp_path: Path) -> None:
    cfg = synthetic_config(tmp_path)
    with pytest.raises(FrozenSelectionError, match="No frozen selection"):
        load_verified_frozen(cfg)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    path = write_frozen(cfg, {"selected_model": "xgboost", "models": {}})
    with pytest.raises(FrozenSelectionError, match="does not exist"):
        load_verified_frozen(cfg)
    _git(tmp_path, "add", str(path))
    _git(tmp_path, "commit", "-q", "-m", "freeze")
    _git(tmp_path, "tag", cfg.evaluation.frozen_tag)
    assert load_verified_frozen(cfg)["selected_model"] == "xgboost"
    write_frozen(cfg, {"selected_model": "random_forest", "models": {}})  # changed after the tag
    with pytest.raises(FrozenSelectionError, match="differs from the version tagged"):
        load_verified_frozen(cfg)
