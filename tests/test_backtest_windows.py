"""The locked backtest design: exact window dates and the tuning/reporting split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from stocksense.config import load_config
from stocksense.evaluation.folds import (
    ROLE_REPORTING,
    ROLE_TUNING,
    backtest_windows,
    selection_cutoff,
    windows_from_config,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
M5_FIRST_DATE = pd.Timestamp("2011-01-29")
M5_LAST_DATE = pd.Timestamp("2016-05-22")  # last day of sales_train_evaluation.csv

# Written out by hand, not computed, so the test pins the design.
EXPECTED = [
    # number, role, origin, test_start, test_end
    (1, ROLE_TUNING, "2015-12-06", "2015-12-07", "2016-01-03"),
    (2, ROLE_TUNING, "2016-01-03", "2016-01-04", "2016-01-31"),
    (3, ROLE_TUNING, "2016-01-31", "2016-02-01", "2016-02-28"),
    (4, ROLE_REPORTING, "2016-02-28", "2016-02-29", "2016-03-27"),
    (5, ROLE_REPORTING, "2016-03-27", "2016-03-28", "2016-04-24"),
    (6, ROLE_REPORTING, "2016-04-24", "2016-04-25", "2016-05-22"),
]


@pytest.fixture()
def m5_windows():
    return windows_from_config(load_config(CONFIG_PATH), M5_FIRST_DATE, M5_LAST_DATE)


def test_config_locks_six_28_day_windows_split_3_3() -> None:
    b = load_config(CONFIG_PATH).backtest
    assert b.n_windows == 6
    assert b.window_days == 28
    assert b.tuning_windows == (1, 2, 3)
    assert b.reporting_windows == (4, 5, 6)


def test_exact_m5_window_dates_and_roles(m5_windows) -> None:
    got = [
        (w.number, w.role, str(w.origin.date()), str(w.test_start.date()), str(w.test_end.date()))
        for w in m5_windows
    ]
    assert got == EXPECTED


def test_windows_are_consecutive_non_overlapping_and_28_days(m5_windows) -> None:
    for w in m5_windows:
        assert (w.test_end - w.test_start).days + 1 == 28
        assert w.origin == w.test_start - pd.Timedelta(days=1)
    for a, b in zip(m5_windows, m5_windows[1:]):
        assert b.test_start == a.test_end + pd.Timedelta(days=1)  # no gap, no overlap
    assert m5_windows[-1].test_end == M5_LAST_DATE
    covered = pd.date_range(m5_windows[0].test_start, m5_windows[-1].test_end)
    assert len(covered) == 6 * 28


def test_tuning_windows_all_precede_reporting_windows(m5_windows) -> None:
    tuning = [w for w in m5_windows if w.role == ROLE_TUNING]
    reporting = [w for w in m5_windows if w.role == ROLE_REPORTING]
    assert [w.number for w in tuning] == [1, 2, 3]
    assert [w.number for w in reporting] == [4, 5, 6]
    assert max(w.test_end for w in tuning) < min(w.test_start for w in reporting)


def test_selection_cutoff_is_day_before_window_1() -> None:
    cutoff = selection_cutoff(load_config(CONFIG_PATH), M5_FIRST_DATE, M5_LAST_DATE)
    assert cutoff == pd.Timestamp("2015-12-06")


def test_too_little_history_before_window_1_is_rejected() -> None:
    with pytest.raises(ValueError, match="min_train_days"):
        backtest_windows(pd.Timestamp("2015-06-01"), M5_LAST_DATE, 6, 28, (1, 2, 3), (4, 5, 6), 365)


def test_window_numbers_must_cover_1_to_n() -> None:
    with pytest.raises(ValueError, match="1..n_windows"):
        backtest_windows(M5_FIRST_DATE, M5_LAST_DATE, 6, 28, (1, 2), (4, 5, 6), 365)
