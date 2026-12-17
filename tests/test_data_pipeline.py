"""Tests for the M5 data pipeline on the synthetic fixture."""

from __future__ import annotations

import json
from typing import Callable

import numpy as np
import pandas as pd
import pytest

import m5_synthetic as syn
from conftest import TEST_TOP_N
from stocksense.config import Config
from stocksense.data.m5 import load_raw, sales_date_range, select_series
from stocksense.data.pipeline import PipelineOutput, build, run
from stocksense.data.validate import DataValidationError
from stocksense.evaluation.folds import windows_from_config

STORES = ("CA_1", "TX_1", "WI_1")
CATS = ("FOODS", "HOBBIES", "HOUSEHOLD")


def _date(index: int) -> pd.Timestamp:
    return syn.START + pd.Timedelta(days=index)


def _series(panel: pd.DataFrame, store: str, item: str) -> pd.DataFrame:
    return panel[panel["series_id"] == f"{item}_{store}"].sort_values("date").reset_index(drop=True)


# --- selection ---------------------------------------------------------------


def test_selection_has_top_n_per_store_and_category(pipeline_output: PipelineOutput) -> None:
    sel = pipeline_output.selection
    assert len(sel) == len(STORES) * len(CATS) * TEST_TOP_N
    assert set(sel["store_id"]) == set(STORES)  # CA_2 filtered out
    assert (sel.groupby(["store_id", "cat_id"]).size() == TEST_TOP_N).all()
    assert sel["rank"].between(1, TEST_TOP_N).all()


def test_ranking_cutoff_is_before_first_backtest_window(pipeline_output: PipelineOutput) -> None:
    report = pipeline_output.report
    cutoff = pd.Timestamp(report["ranking_cutoff"])
    first_window = pd.Timestamp(report["backtest_windows"][0]["test_start"])
    assert cutoff < first_window
    assert first_window == _date(syn.FIRST_WINDOW_INDEX)
    assert (pipeline_output.selection["ranking_cutoff"] == cutoff).all()


def test_selection_ignores_sales_inside_backtest_windows(make_dataset: Callable[..., Config]) -> None:
    cfg = make_dataset()
    m5 = cfg.data.m5
    raw = load_raw(cfg.paths.raw_dir, m5.sales_files, m5.calendar_file, m5.prices_file, m5.stores)
    first, last = sales_date_range(raw)
    cutoff = windows_from_config(cfg, first, last)[0].origin

    honest = select_series(raw, m5.stores, m5.categories, TEST_TOP_N, cutoff)
    assert syn.SPIKER not in set(honest["item_id"])

    # Ranking on full history would have picked the spiker: the bias we avoid.
    leaky = select_series(raw, m5.stores, m5.categories, TEST_TOP_N, last)
    assert syn.SPIKER in set(leaky["item_id"])


def test_selection_is_unchanged_by_future_sales(make_dataset: Callable[..., Config]) -> None:
    cfg = make_dataset()
    _, baseline_sel, _ = build(cfg)

    def scramble_future(tables: dict[str, pd.DataFrame]) -> None:
        sales = tables["sales_train_evaluation.csv"]
        future = [f"d_{i + 1}" for i in range(syn.FIRST_WINDOW_INDEX, syn.N_DAYS)]
        rng = np.random.default_rng(1)
        sales[future] = rng.integers(0, 500, size=(len(sales), len(future)))

    _, changed_sel, _ = build(make_dataset(scramble_future))
    cols = ["store_id", "cat_id", "item_id", "rank", "units_before_cutoff"]
    pd.testing.assert_frame_equal(baseline_sel[cols], changed_sel[cols])


# --- long format and joins ----------------------------------------------------


def test_long_format_one_row_per_series_day(panel: pd.DataFrame) -> None:
    n_series = len(STORES) * len(CATS) * TEST_TOP_N
    assert len(panel) == n_series * syn.N_DAYS
    assert not panel.duplicated(["series_id", "date"]).any()
    assert panel.groupby("series_id")["date"].nunique().eq(syn.N_DAYS).all()
    assert panel["date"].min() == syn.START


def test_calendar_and_snap_follow_store_state(panel: pd.DataFrame) -> None:
    tx = panel[panel["store_id"] == "TX_1"]
    assert (tx["snap"] == tx["date"].dt.day.between(3, 12)).all()
    wi = panel[panel["store_id"] == "WI_1"]
    assert (wi["snap"] == wi["date"].dt.day.between(5, 14)).all()
    assert (panel["weekday"] == panel["date"].dt.day_name()).all()


def test_events_joined_including_second_event(panel: pd.DataFrame) -> None:
    sb = panel[panel["date"] == pd.Timestamp(syn.SUPERBOWL_DATES[1])]
    assert (sb["event_name_1"] == "SuperBowl").all() and sb["is_event"].all()
    easter = panel[panel["date"] == pd.Timestamp(syn.EASTER_DATES[0])]
    assert (easter["event_name_2"] == "OrthodoxEaster").all()
    plain = panel[panel["date"] == pd.Timestamp("2012-03-07")]
    assert not plain["is_event"].any()


def test_prices_joined_by_week(panel: pd.DataFrame) -> None:
    s = _series(panel, "CA_1", "FOODS_1_001")
    week = (s["date"] - syn.START).dt.days // 7
    expected = np.round(syn.base_price("FOODS_1_001") * np.where(week % 10 == 5, syn.DISCOUNT, 1.0), 2)
    np.testing.assert_allclose(s["sell_price"].to_numpy(), expected)
    assert not s["price_was_filled"].any()


# --- launch status --------------------------------------------------------------


def test_not_launched_is_distinct_from_zero_sales(panel: pd.DataFrame) -> None:
    s = _series(panel, *syn.LATE_LAUNCH)
    launch = syn.START + pd.Timedelta(days=7 * (syn.LAUNCH_INDEX // 7))  # first priced day
    before, after = s[s["date"] < launch], s[s["date"] >= launch]
    assert (before["status"] == "not_launched").all()
    assert before["units_sold"].isna().all() and before["sell_price"].isna().all()
    assert not before["is_launched"].any()
    assert after["is_launched"].all()
    assert set(after["status"]) <= {"zero_sales", "sold"}
    assert after["units_sold"].notna().all()
    assert (s["launch_date"] == launch).all()


def test_store_closure_is_zero_sales_and_flagged(panel: pd.DataFrame) -> None:
    xmas = panel[panel["date"] == pd.Timestamp("2011-12-25")]
    assert xmas["store_zero_day"].all()
    launched = xmas[xmas["is_launched"]]
    assert (launched["status"] == "zero_sales").all() and (launched["units_sold"] == 0).all()
    assert not panel.loc[panel["date"] == pd.Timestamp("2011-12-24"), "store_zero_day"].any()


def test_price_gap_is_forward_filled_and_flagged(panel: pd.DataFrame) -> None:
    s = _series(panel, *syn.PRICE_GAP)
    week = (s["date"] - syn.START).dt.days // 7
    gap = s[week.isin(syn.GAP_WEEKS)]
    assert gap["sell_price"].isna().all()
    assert gap["price_was_filled"].all()
    last_before_gap = s.loc[week == min(syn.GAP_WEEKS) - 1, "sell_price"].iloc[-1]
    assert (gap["price"] == last_before_gap).all()
    assert not s.loc[~week.isin(syn.GAP_WEEKS), "price_was_filled"].any()


def test_sales_before_first_price_launch_the_series(pipeline_output: PipelineOutput) -> None:
    s = _series(pipeline_output.panel, *syn.SALE_BEFORE_PRICE)
    assert s.loc[0, "is_launched"] and s.loc[0, "units_sold"] >= 1
    unpriced = s[(s["date"] - syn.START).dt.days // 7 < syn.FIRST_PRICED_WEEK]
    assert unpriced["price"].isna().all()  # never back-filled from the future
    report = pipeline_output.report
    assert report["series_with_sales_before_first_price"] == 1
    assert report["launched_rows_without_price"] == len(unpriced)


# --- validation -------------------------------------------------------------------


def test_clean_fixture_passes_with_expected_counts(pipeline_output: PipelineOutput) -> None:
    r = pipeline_output.report
    assert r["errors"] == []
    for key in ("panel_duplicate_rows", "panel_missing_dates", "panel_negative_sales", "raw_duplicate_price_keys"):
        assert r[key] == 0
    assert r["n_series"] == len(STORES) * len(CATS) * TEST_TOP_N
    assert r["price_filled_rows"] == 7 * len(syn.GAP_WEEKS)
    assert r["series_launched_after_first_date"] == 1
    assert {d["date"] for d in r["store_zero_days"]} == {"2011-12-25", "2012-12-25"}
    assert r["rows_not_launched"] + r["rows_zero_sales"] + r["rows_sold"] == r["n_rows"]


def _set_sale(tables: dict[str, pd.DataFrame], value: float) -> None:
    tables["sales_train_evaluation.csv"].loc[0, "d_5"] = value


@pytest.mark.parametrize(
    ("modify", "match"),
    [
        (lambda t: _set_sale(t, -3), "Negative sales"),
        (lambda t: _set_sale(t, np.nan), "Missing sales values"),
        (
            lambda t: t.__setitem__(
                "sales_train_evaluation.csv",
                pd.concat([t["sales_train_evaluation.csv"], t["sales_train_evaluation.csv"].iloc[[0]]]),
            ),
            "Duplicate ids",
        ),
        (
            lambda t: t.__setitem__("sell_prices.csv", pd.concat([t["sell_prices.csv"], t["sell_prices.csv"].iloc[[0]]])),
            "Duplicate store/item/week",
        ),
        (
            lambda t: t.__setitem__("calendar.csv", t["calendar.csv"].drop(index=100)),
            "Calendar dates are not consecutive",
        ),
    ],
    ids=["negative", "missing-sales", "dup-sales", "dup-price", "missing-date"],
)
def test_bad_data_fails_validation(make_dataset: Callable[..., Config], modify: Callable, match: str) -> None:
    cfg = make_dataset(modify)
    with pytest.raises(DataValidationError, match=match):
        run(cfg)
    report = json.loads((cfg.paths.reports_dir / cfg.data.m5.validation_report_file).read_text())
    assert report["errors"]


def test_missing_store_fails(make_dataset: Callable[..., Config]) -> None:
    cfg = make_dataset(**{"data.m5.stores": ["CA_1", "TX_1", "NV_9"]})
    with pytest.raises(DataValidationError, match="Stores not in sales file"):
        build(cfg)


def test_missing_raw_files_give_clear_error(tmp_path) -> None:
    from conftest import synthetic_config

    with pytest.raises(FileNotFoundError, match="M5 Forecasting"):
        build(synthetic_config(tmp_path))


# --- outputs -----------------------------------------------------------------------


def test_outputs_written_and_parquet_round_trips(pipeline_output: PipelineOutput) -> None:
    out = pipeline_output
    assert out.panel_path.suffix == ".parquet" and out.panel_path.is_file()
    pd.testing.assert_frame_equal(pd.read_parquet(out.panel_path), out.panel)
    sel = pd.read_csv(out.selection_path)
    assert len(sel) == len(out.selection)
    report = json.loads(out.report_path.read_text())
    assert report["n_rows"] == len(out.panel)


# --- price gaps ---------------------------------------------------------------------


def test_longest_price_gap_reported_per_series(pipeline_output: PipelineOutput) -> None:
    gaps = pipeline_output.report["price_gaps_by_series"]
    assert set(gaps) == set(pipeline_output.panel["series_id"])

    gap_series = f"{syn.PRICE_GAP[1]}_{syn.PRICE_GAP[0]}"
    assert gaps[gap_series] == {
        "longest_gap_days": 7 * len(syn.GAP_WEEKS),
        "missing_price_days": 7 * len(syn.GAP_WEEKS),
        "filled_days": 7 * len(syn.GAP_WEEKS),
    }
    # Sold before its first price: a gap at the start that nothing can fill.
    early = f"{syn.SALE_BEFORE_PRICE[1]}_{syn.SALE_BEFORE_PRICE[0]}"
    assert gaps[early] == {
        "longest_gap_days": 7 * syn.FIRST_PRICED_WEEK,
        "missing_price_days": 7 * syn.FIRST_PRICED_WEEK,
        "filled_days": 0,
    }
    # Launch is the first priced day here, so no gap.
    late = f"{syn.LATE_LAUNCH[1]}_{syn.LATE_LAUNCH[0]}"
    assert gaps[late]["longest_gap_days"] == 0

    report = pipeline_output.report
    assert report["longest_price_gap_days"] == 7 * syn.FIRST_PRICED_WEEK
    assert report["longest_price_gap_series"] == early


def test_price_was_filled_only_where_a_past_price_exists(panel: pd.DataFrame) -> None:
    filled = panel[panel["price_was_filled"]]
    assert filled["sell_price"].isna().all() and filled["price"].notna().all() and filled["is_launched"].all()
    assert not panel.loc[panel["sell_price"].notna(), "price_was_filled"].any()
