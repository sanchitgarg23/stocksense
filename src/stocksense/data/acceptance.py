"""Acceptance checks for the real M5 panel produced by `make data`.

The expected values below are the project's specification for the real
dataset. They are deliberately constants, not read from config.yaml: if the
data or config drift, these checks must fail and be investigated. Do not
edit them to make a run pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

EXPECTED_STORES: tuple[str, ...] = ("CA_1", "TX_1", "WI_1")
EXPECTED_CATEGORIES: tuple[str, ...] = ("FOODS", "HOBBIES", "HOUSEHOLD")
EXPECTED_SERIES = 90
EXPECTED_SERIES_PER_STORE = 30
EXPECTED_SERIES_PER_STORE_CATEGORY = 10
EXPECTED_FIRST_DATE = pd.Timestamp("2011-01-29")
EXPECTED_LAST_DATE = pd.Timestamp("2016-05-22")
EXPECTED_ROWS_WITH_PRELAUNCH = 174_690  # 90 series x 1,941 days


@dataclass(frozen=True)
class Check:
    name: str
    expected: Any
    actual: Any

    @property
    def passed(self) -> bool:
        return bool(self.expected == self.actual)


def run_checks(panel: pd.DataFrame) -> list[Check]:
    """Compare the panel with the specification. Never raises on a mismatch."""
    series = panel[["series_id", "store_id", "cat_id"]].drop_duplicates()
    checks = [Check("series", EXPECTED_SERIES, int(series["series_id"].nunique()))]

    per_store = series.groupby("store_id").size()
    checks.append(Check("stores", list(EXPECTED_STORES), sorted(per_store.index.astype(str))))
    for store in EXPECTED_STORES:
        checks.append(Check(f"series in {store}", EXPECTED_SERIES_PER_STORE, int(per_store.get(store, 0))))

    per_store_cat = series.groupby(["store_id", "cat_id"]).size()
    found_pairs = sorted(f"{s}/{c}" for s, c in per_store_cat.index)
    expected_pairs = sorted(f"{s}/{c}" for s in EXPECTED_STORES for c in EXPECTED_CATEGORIES)
    checks.append(Check("store/category pairs", expected_pairs, found_pairs))
    for store in EXPECTED_STORES:
        for cat in EXPECTED_CATEGORIES:
            checks.append(
                Check(
                    f"series in {store}/{cat}",
                    EXPECTED_SERIES_PER_STORE_CATEGORY,
                    int(per_store_cat.get((store, cat), 0)),
                )
            )

    checks.append(Check("first date", EXPECTED_FIRST_DATE.date().isoformat(), panel["date"].min().date().isoformat()))
    checks.append(Check("last date", EXPECTED_LAST_DATE.date().isoformat(), panel["date"].max().date().isoformat()))
    checks.append(Check("rows (pre-launch rows kept)", EXPECTED_ROWS_WITH_PRELAUNCH, int(len(panel))))
    return checks


def store_zero_days_by_date(panel: pd.DataFrame) -> pd.DataFrame:
    """Store-wide zero-sales days: one row per date with the stores affected."""
    rows = panel.loc[panel["store_zero_day"], ["date", "store_id"]].drop_duplicates()
    if rows.empty:
        return pd.DataFrame(columns=["date", "stores"])
    return (
        rows.sort_values(["date", "store_id"])
        .groupby("date")["store_id"]
        .agg(lambda s: ", ".join(s.astype(str)))
        .rename("stores")
        .reset_index()
    )


def format_report(checks: list[Check], zero_days: pd.DataFrame, panel: pd.DataFrame) -> str:
    lines = ["Real-output checks", "=================="]
    for c in checks:
        status = "PASS" if c.passed else "FAIL"
        detail = f"{c.actual}" if c.passed else f"expected {c.expected}, got {c.actual}"
        lines.append(f"[{status}] {c.name}: {detail}")
    failed = [c for c in checks if not c.passed]
    lines.append("")
    lines.append(f"{len(checks) - len(failed)}/{len(checks)} checks passed" + ("" if not failed else f"; {len(failed)} MISMATCH(ES)"))

    status = panel["status"].value_counts()
    lines += [
        "",
        "Row status (information only)",
        f"  not_launched: {int(status.get('not_launched', 0))}",
        f"  zero_sales:   {int(status.get('zero_sales', 0))}",
        f"  sold:         {int(status.get('sold', 0))}",
        "",
        f"Store-wide zero-sales days ({len(zero_days)} dates)",
    ]
    if zero_days.empty:
        lines.append("  none")
    for row in zero_days.itertuples(index=False):
        lines.append(f"  {pd.Timestamp(row.date).date().isoformat()} ({pd.Timestamp(row.date).day_name()}): {row.stores}")
    return "\n".join(lines)


def to_json(checks: list[Check], zero_days: pd.DataFrame) -> dict[str, Any]:
    return {
        "passed": all(c.passed for c in checks),
        "checks": [{"name": c.name, "expected": c.expected, "actual": c.actual, "passed": c.passed} for c in checks],
        "store_zero_days": [
            {"date": pd.Timestamp(r.date).date().isoformat(), "stores": r.stores.split(", ")}
            for r in zero_days.itertuples(index=False)
        ],
    }
