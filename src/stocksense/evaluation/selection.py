"""Model selection rule, applied to tuning windows only.

1. Lowest mean RMSSE over the tuning windows (mean of per-window RMSSE).
2. Models within `tie_tolerance` (relative) of the best are tied; among them,
   the lowest WAPE (pooled over the tuning windows) wins. Remaining ties break
   on RMSSE, then name, so the result is deterministic.
3. Any model with |bias| above the threshold is flagged (not excluded).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stocksense.config import SelectionConfig


@dataclass(frozen=True)
class SelectionResult:
    chosen: str
    reason: str
    table: pd.DataFrame  # model, mean_rmsse, wape, bias, within_tolerance, bias_flag


def select_model(candidates: pd.DataFrame, selection: SelectionConfig, bias_flag_threshold: float) -> SelectionResult:
    """`candidates`: one row per model with columns model, mean_rmsse, wape, bias."""
    if candidates.empty:
        raise ValueError("No candidate models")
    t = candidates.copy()
    best = t["mean_rmsse"].min()
    t["within_tolerance"] = t["mean_rmsse"] <= best * (1 + selection.tie_tolerance)
    t["bias_flag"] = t["bias"].abs() > bias_flag_threshold
    tied = t[t["within_tolerance"]].sort_values(["wape", "mean_rmsse", "model"])
    chosen = str(tied.iloc[0]["model"])
    if len(tied) == 1:
        reason = f"lowest mean RMSSE ({best:.4f})"
    else:
        reason = (
            f"{len(tied)} models within {selection.tie_tolerance:.0%} of the best mean RMSSE ({best:.4f}); "
            f"lowest WAPE among them"
        )
    if len(t) == 1:
        reason += " (only candidate)"
    return SelectionResult(chosen=chosen, reason=reason, table=t.sort_values(["mean_rmsse", "model"]).reset_index(drop=True))


def candidates_from_tables(by_window: pd.DataFrame, pooled: pd.DataFrame, model: str, windows: tuple[int, ...]) -> dict[str, object]:
    """One candidate row from a model's per-window table and its pooled tuning row."""
    per = by_window[by_window["window"].isin(windows)]
    return {
        "model": model,
        "mean_rmsse": float(per["rmsse"].mean()),
        "wape": float(pooled["wape"].iloc[0]),
        "bias": float(pooled["bias"].iloc[0]),
    }
