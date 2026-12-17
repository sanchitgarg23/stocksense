"""Rolling-origin backtest folds.

This is the single definition of where backtest windows fall. The data
pipeline uses it to rank items only on data before the first window; the
evaluation phase will use it to train and score each fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stocksense.config import Config


@dataclass(frozen=True)
class Fold:
    """One backtest fold. Training data: dates <= origin. Test: test_start..test_end."""

    index: int
    origin: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def backtest_folds(
    first_date: pd.Timestamp,
    last_date: pd.Timestamp,
    horizon_days: int,
    n_folds: int,
    step_days: int,
    min_train_days: int,
) -> list[Fold]:
    """Return folds ordered oldest first. The newest fold's test window ends on last_date."""
    first_date = pd.Timestamp(first_date).normalize()
    last_date = pd.Timestamp(last_date).normalize()
    one_day = pd.Timedelta(days=1)
    folds: list[Fold] = []
    for k in range(n_folds):
        steps_back = n_folds - 1 - k
        origin = last_date - pd.Timedelta(days=horizon_days + steps_back * step_days)
        folds.append(
            Fold(
                index=k,
                origin=origin,
                test_start=origin + one_day,
                test_end=origin + pd.Timedelta(days=horizon_days),
            )
        )
    train_days = (folds[0].origin - first_date).days + 1
    if train_days < min_train_days:
        raise ValueError(
            f"First backtest fold has {train_days} training days; "
            f"backtest.min_train_days requires {min_train_days}."
        )
    return folds


def folds_from_config(cfg: Config, first_date: pd.Timestamp, last_date: pd.Timestamp) -> list[Fold]:
    return backtest_folds(
        first_date=first_date,
        last_date=last_date,
        horizon_days=cfg.forecast.horizon_days,
        n_folds=cfg.backtest.n_folds,
        step_days=cfg.backtest.step_days,
        min_train_days=cfg.backtest.min_train_days,
    )


def selection_cutoff(cfg: Config, first_date: pd.Timestamp, last_date: pd.Timestamp) -> pd.Timestamp:
    """Last date usable for choosing series: the first fold's origin."""
    return folds_from_config(cfg, first_date, last_date)[0].origin
