"""Checks on the evaluation-period actuals file, on small hand-made tables."""

from __future__ import annotations

import pandas as pd
import pytest

from stocksense.data.actuals import ID_COLS, ActualsError, check_actuals, day_columns

FIRST, DAYS = 10, 3


def _train(last_day: int = FIRST - 1) -> pd.DataFrame:
    rows = [("A_1_001", "A_1", "A", "CA_1", "CA"), ("B_1_002", "B_1", "B", "TX_1", "TX")]
    df = pd.DataFrame(rows, columns=list(ID_COLS))
    for d in range(1, last_day + 1):
        df[f"d_{d}"] = [d, 0]
    return df


def _actuals(values: list[list[object]] | None = None) -> pd.DataFrame:
    df = _train().loc[:, list(ID_COLS)].copy()
    vals = values or [[1, 2, 3], [0, 0, 4]]
    for j, col in enumerate(day_columns(FIRST, DAYS)):
        df[col] = [row[j] for row in vals]
    return df


def test_valid_file_passes() -> None:
    chk = check_actuals(_actuals(), _train(), FIRST, DAYS, 2)
    assert chk.n_series == 2 and chk.day_columns == ("d_10", "d_11", "d_12")
    assert chk.overlap_days == () and chk.total_units == 10


def test_wrong_day_columns_rejected() -> None:
    bad = _actuals().rename(columns={"d_12": "d_13"})
    with pytest.raises(ActualsError, match="Columns"):
        check_actuals(bad, _train(), FIRST, DAYS, 2)


def test_extra_day_column_rejected() -> None:
    bad = _actuals().assign(d_13=0)
    with pytest.raises(ActualsError, match="unexpected"):
        check_actuals(bad, _train(), FIRST, DAYS, 2)


def test_row_count_must_match() -> None:
    with pytest.raises(ActualsError, match="expected 3"):
        check_actuals(_actuals(), _train(), FIRST, DAYS, 3)


def test_series_must_match_training_file() -> None:
    bad = _actuals()
    bad.loc[1, "store_id"] = "WI_1"
    with pytest.raises(ActualsError, match="differ from the training file"):
        check_actuals(bad, _train(), FIRST, DAYS, 2)


def test_duplicate_series_rejected() -> None:
    bad = _actuals()
    bad.loc[1, ["item_id", "store_id"]] = ["A_1_001", "CA_1"]
    with pytest.raises(ActualsError, match="more than once"):
        check_actuals(bad, _train(), FIRST, DAYS, 2)


def test_metadata_must_match() -> None:
    bad = _actuals()
    bad.loc[0, "state_id"] = "TX"
    with pytest.raises(ActualsError, match="department/category/state"):
        check_actuals(bad, _train(), FIRST, DAYS, 2)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([[1, -1, 3], [0, 0, 4]], "negative"),
        ([[1, 2.5, 3], [0, 0, 4]], "whole"),
        ([[1, None, 3], [0, 0, 4]], "missing"),
        ([[1, "x", 3], [0, 0, 4]], "not numbers"),
    ],
)
def test_bad_values_rejected(values: list[list[object]], match: str) -> None:
    with pytest.raises(ActualsError, match=match):
        check_actuals(_actuals(values), _train(), FIRST, DAYS, 2)


def test_shared_days_must_agree_with_training_file() -> None:
    train = _train(last_day=FIRST)  # training file also holds d_10
    ok = _actuals([[10, 2, 3], [0, 0, 4]])
    assert check_actuals(ok, train, FIRST, DAYS, 2).overlap_days == ("d_10",)
    with pytest.raises(ActualsError, match="differ from the training file"):
        check_actuals(_actuals([[9, 2, 3], [0, 0, 4]]), train, FIRST, DAYS, 2)
