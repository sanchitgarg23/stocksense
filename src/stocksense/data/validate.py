"""Data checks for raw M5 tables and the built panel.

Hard failures (duplicates, missing dates, negative or missing sales, broken
joins) are collected and raised together as DataValidationError. Expected
conditions (prices absent before launch, price gaps, store zero days) are
counted in the report and do not fail the run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from stocksense.data.m5 import (
    PRICE_KEY_COLS,
    STATUS_NOT_LAUNCHED,
    STATUS_SOLD,
    STATUS_ZERO,
    M5Raw,
    day_to_date,
    price_gap_summary,
)


class DataValidationError(ValueError):
    """Raised when data breaks a hard rule. `report` holds every count."""

    def __init__(self, errors: list[str], report: dict[str, Any]) -> None:
        super().__init__("Data validation failed:\n- " + "\n- ".join(errors))
        self.errors = errors
        self.report = report


@dataclass
class ValidationResult:
    report: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def check(self, name: str, count: int, message: str) -> None:
        """Record a count that must be zero."""
        self.report[name] = int(count)
        if count:
            self.errors.append(f"{message} ({count})")

    def raise_if_errors(self) -> None:
        if self.errors:
            raise DataValidationError(self.errors, self.report)


def validate_raw(raw: M5Raw, stores: tuple[str, ...]) -> ValidationResult:
    """Check the raw tables before any reshaping."""
    res = ValidationResult()
    sales, cal, prices = raw.sales, raw.calendar, raw.prices
    day_cols = raw.day_cols

    found_stores = set(sales["store_id"].unique())
    res.check("raw_missing_stores", len(set(stores) - found_stores), f"Stores not in sales file: {sorted(set(stores) - found_stores)}")
    res.check("raw_duplicate_sales_ids", int(sales["id"].duplicated().sum()), "Duplicate ids in sales file")
    res.check(
        "raw_duplicate_store_items",
        int(sales.duplicated(["store_id", "item_id"]).sum()),
        "Duplicate store/item rows in sales file",
    )
    values = sales[day_cols]
    res.check("raw_missing_sales_values", int(values.isna().sum().sum()), "Missing sales values")
    res.check("raw_negative_sales_values", int((values < 0).sum().sum()), "Negative sales values")

    res.check("calendar_duplicate_days", int(cal["d"].duplicated().sum()), "Duplicate day labels in calendar")
    res.check("calendar_duplicate_dates", int(cal["date"].duplicated().sum()), "Duplicate dates in calendar")
    dates = cal["date"].sort_values()
    gaps = int((dates.diff().dt.days.dropna() != 1).sum())
    res.check("calendar_date_gaps", gaps, "Calendar dates are not consecutive")
    mapped = day_to_date(cal).reindex(day_cols)
    res.check("sales_days_missing_from_calendar", int(mapped.isna().sum()), "Sales days missing from calendar")

    res.check(
        "raw_duplicate_price_keys",
        int(prices.duplicated(list(PRICE_KEY_COLS)).sum()),
        "Duplicate store/item/week rows in prices",
    )
    res.check("raw_nonpositive_prices", int((prices["sell_price"] <= 0).sum()), "Zero or negative prices")
    res.report["raw_missing_price_values"] = int(prices["sell_price"].isna().sum())
    res.report["sales_file"] = raw.sales_file.name
    return res


def validate_panel(panel: pd.DataFrame, selection: pd.DataFrame, result: ValidationResult | None = None) -> ValidationResult:
    """Check the long panel and add counts to the report."""
    res = result if result is not None else ValidationResult()
    expected = set(selection["item_id"] + "_" + selection["store_id"])
    found = set(panel["series_id"].unique())
    res.check("panel_missing_series", len(expected - found), "Selected series missing from panel")
    res.check("panel_unexpected_series", len(found - expected), "Unselected series in panel")
    res.check(
        "panel_duplicate_rows",
        int(panel.duplicated(["series_id", "date"]).sum()),
        "Duplicate series/date rows",
    )

    # Missing dates: each series must cover every day from the panel's first to last date.
    first, last = panel["date"].min(), panel["date"].max()
    n_days = (last - first).days + 1
    per_series = panel.groupby("series_id")["date"].nunique()
    res.check("panel_missing_dates", int((n_days - per_series).clip(lower=0).sum()), "Missing series/date rows")

    launched = panel["is_launched"]
    res.check(
        "panel_negative_sales",
        int((panel["units_sold"] < 0).sum()),
        "Negative units_sold",
    )
    res.check(
        "panel_missing_sales_after_launch",
        int(panel.loc[launched, "units_sold"].isna().sum()),
        "Missing units_sold after launch",
    )
    res.check(
        "panel_values_before_launch",
        int(panel.loc[~launched, "units_sold"].notna().sum()),
        "units_sold present before launch",
    )
    res.check(
        "panel_never_launched_series",
        int(panel.groupby("series_id")["is_launched"].sum().eq(0).sum()),
        "Series that never launch",
    )

    status_counts = panel["status"].value_counts()
    late = panel.loc[panel["launch_date"] > first, "series_id"].nunique()
    firsts = panel.groupby("series_id")[["first_sale_date", "first_price_date"]].first()
    sold_before_priced = firsts["first_sale_date"].notna() & (
        firsts["first_price_date"].isna() | (firsts["first_sale_date"] < firsts["first_price_date"])
    )
    zero_days = (
        panel.loc[panel["store_zero_day"], ["store_id", "date"]]
        .drop_duplicates()
        .sort_values(["store_id", "date"])
    )
    launched_zero = panel.loc[launched, "status"].eq(STATUS_ZERO)

    gaps = price_gap_summary(panel)
    worst = gaps.sort_values(["longest_gap_days", "series_id"], ascending=[False, True]).iloc[0]
    res.report["longest_price_gap_days"] = int(worst["longest_gap_days"])
    res.report["longest_price_gap_series"] = str(worst["series_id"]) if worst["longest_gap_days"] > 0 else None
    res.report["price_gaps_by_series"] = {
        str(r.series_id): {
            "longest_gap_days": int(r.longest_gap_days),
            "missing_price_days": int(r.missing_price_days),
            "filled_days": int(r.filled_days),
        }
        for r in gaps.itertuples(index=False)
    }
    res.report.update(
        {
            "n_series": int(len(found)),
            "n_rows": int(len(panel)),
            "date_min": first.date().isoformat(),
            "date_max": last.date().isoformat(),
            "rows_not_launched": int(status_counts.get(STATUS_NOT_LAUNCHED, 0)),
            "rows_zero_sales": int(status_counts.get(STATUS_ZERO, 0)),
            "rows_sold": int(status_counts.get(STATUS_SOLD, 0)),
            "zero_sales_share_after_launch": float(launched_zero.mean()) if launched.any() else None,
            "series_launched_after_first_date": int(late),
            "series_with_sales_before_first_price": int(sold_before_priced.sum()),
            "price_missing_before_launch": int((~launched & panel["sell_price"].isna()).sum()),
            "price_missing_after_launch": int((launched & panel["sell_price"].isna()).sum()),
            "price_filled_rows": int(panel["price_was_filled"].sum()),
            "launched_rows_without_price": int((launched & panel["price"].isna()).sum()),
            "store_zero_days": [
                {"store_id": s, "date": d.date().isoformat()} for s, d in zero_days.itertuples(index=False)
            ],
        }
    )
    return res
