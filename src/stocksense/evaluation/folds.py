"""Backtest windows: the single definition of where evaluation happens.

Design (locked in config.yaml): `n_windows` consecutive, non-overlapping
windows of `window_days` each, the last one ending on the last sales date.
Windows are numbered 1..n from oldest to newest. Each window's model may use
only data up to its origin (the day before the window starts). Tuning windows
are for choosing models and settings; reporting windows are scored once for
the final, published results.

The data pipeline also uses window 1's origin as the cutoff for ranking items,
so series selection never sees any backtest window.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stocksense.config import Config

ROLE_TUNING = "tuning"
ROLE_REPORTING = "reporting"


@dataclass(frozen=True)
class Window:
    """One backtest window. Training data: dates <= origin. Test: test_start..test_end."""

    number: int  # 1 = oldest
    role: str  # 'tuning' | 'reporting'
    origin: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def backtest_windows(
    first_date: pd.Timestamp,
    last_date: pd.Timestamp,
    n_windows: int,
    window_days: int,
    tuning_windows: tuple[int, ...],
    reporting_windows: tuple[int, ...],
    min_train_days: int,
) -> list[Window]:
    """Return windows ordered oldest first; window n ends on last_date."""
    if sorted(tuning_windows + reporting_windows) != list(range(1, n_windows + 1)):
        raise ValueError("Tuning and reporting windows must together be exactly 1..n_windows")
    first_date = pd.Timestamp(first_date).normalize()
    last_date = pd.Timestamp(last_date).normalize()
    one_day = pd.Timedelta(days=1)
    windows: list[Window] = []
    for number in range(1, n_windows + 1):
        test_end = last_date - pd.Timedelta(days=window_days * (n_windows - number))
        test_start = test_end - pd.Timedelta(days=window_days - 1)
        windows.append(
            Window(
                number=number,
                role=ROLE_TUNING if number in tuning_windows else ROLE_REPORTING,
                origin=test_start - one_day,
                test_start=test_start,
                test_end=test_end,
            )
        )
    train_days = (windows[0].origin - first_date).days + 1
    if train_days < min_train_days:
        raise ValueError(
            f"Window 1 has {train_days} training days; backtest.min_train_days requires {min_train_days}."
        )
    return windows


def windows_from_config(cfg: Config, first_date: pd.Timestamp, last_date: pd.Timestamp) -> list[Window]:
    b = cfg.backtest
    return backtest_windows(
        first_date=first_date,
        last_date=last_date,
        n_windows=b.n_windows,
        window_days=b.window_days,
        tuning_windows=b.tuning_windows,
        reporting_windows=b.reporting_windows,
        min_train_days=b.min_train_days,
    )


def selection_cutoff(cfg: Config, first_date: pd.Timestamp, last_date: pd.Timestamp) -> pd.Timestamp:
    """Last date usable for choosing series: window 1's origin."""
    return windows_from_config(cfg, first_date, last_date)[0].origin
