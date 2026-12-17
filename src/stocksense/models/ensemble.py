"""Equal-weight ensemble: the mean of its members' final forecasts. Weights are never tuned."""

from __future__ import annotations

from typing import Any

import pandas as pd

from stocksense.models.base import Forecaster, finalize


def combine(forecasts: list[pd.DataFrame]) -> pd.DataFrame:
    """Equal-weight mean of member forecasts (series_id, date, forecast); every member must cover the same rows."""
    keyed = [f.set_index(["series_id", "date"])["forecast"].sort_index() for f in forecasts]
    for k in keyed[1:]:
        if not k.index.equals(keyed[0].index):
            raise ValueError("Ensemble members do not forecast the same series and dates")
    return (sum(keyed) / len(keyed)).rename("forecast").reset_index()


class EnsembleModel:
    name = "ensemble"

    def __init__(self, members: list[Forecaster], closure_month_days: tuple[str, ...]) -> None:
        self.members = members
        self.closures = closure_month_days

    @property
    def settings(self) -> dict[str, Any]:
        return {"weights": "equal", "members": {m.name: m.settings for m in self.members}}

    def fit(self, train: pd.DataFrame) -> "EnsembleModel":
        for m in self.members:
            m.fit(train)
        return self

    def predict(self, horizon: int, future: pd.DataFrame) -> pd.DataFrame:
        # Each member's forecast gets the shared rules (clip, closures) before averaging.
        return combine([finalize(m.predict(horizon, future), self.closures) for m in self.members])
