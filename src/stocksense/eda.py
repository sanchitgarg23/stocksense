"""Exploratory analysis of the M5 panel.

Each function returns an EdaResult: a table for plotting and a one-sentence
finding whose numbers are computed from the table, never typed in by hand.
All functions use launched rows only, so 'not yet launched' days never count
as zero sales. Seasonality and effect estimates also drop store zero days
(likely closures), which are reported separately.

These are descriptive comparisons on sales, not causal estimates of demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEKDAY_ORDER: tuple[str, ...] = ("Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
MONTH_NAMES: tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
PRICE_BINS: tuple[float, ...] = (-np.inf, -0.10, -0.02, 0.02, 0.10, np.inf)
PRICE_BIN_LABELS: tuple[str, ...] = ("<-10%", "-10% to -2%", "within 2%", "+2% to +10%", ">+10%")


@dataclass(frozen=True)
class EdaResult:
    table: pd.DataFrame
    finding: str


def _launched(panel: pd.DataFrame, drop_store_zero_days: bool = True) -> pd.DataFrame:
    rows = panel[panel["is_launched"]]
    if drop_store_zero_days:
        rows = rows[~rows["store_zero_day"]]
    return rows


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def store_zero_days(panel: pd.DataFrame) -> EdaResult:
    """Days when every launched series in a store sold nothing."""
    table = (
        panel.loc[panel["store_zero_day"], ["store_id", "date"]]
        .drop_duplicates()
        .sort_values(["date", "store_id"])
        .reset_index(drop=True)
    )
    if table.empty:
        return EdaResult(table, "No day had zero sales across every series in a store.")
    by_md = table["date"].dt.strftime("%m-%d").value_counts()
    top_md, top_n = by_md.index[0], int(by_md.iloc[0])
    finding = (
        f"{len(table)} store-days had zero sales across every series; the most common calendar day "
        f"is {top_md} ({top_n} store-days)."
    )
    if top_md == "12-25":
        finding += " That matches Christmas closures: these zeros are not zero demand."
    return EdaResult(table, finding)


def trend(panel: pd.DataFrame, compare_days: int = 365, smooth_days: int = 28) -> EdaResult:
    """Daily units per store, with the change between the first and last `compare_days`."""
    rows = _launched(panel, drop_store_zero_days=False)
    daily = rows.groupby(["store_id", "date"], as_index=False)["units_sold"].sum()
    daily["smoothed"] = daily.groupby("store_id")["units_sold"].transform(
        lambda s: s.rolling(smooth_days, min_periods=smooth_days).mean()
    )
    n_days = daily["date"].nunique()
    window = min(compare_days, n_days // 2)
    first_end = daily["date"].min() + pd.Timedelta(days=window - 1)
    last_start = daily["date"].max() - pd.Timedelta(days=window - 1)
    early = daily[daily["date"] <= first_end].groupby("store_id")["units_sold"].mean()
    late = daily[daily["date"] >= last_start].groupby("store_id")["units_sold"].mean()
    change = (late / early - 1).sort_values()
    parts = ", ".join(f"{s} {_pct(v)}" for s, v in change.items())
    finding = (
        f"Mean daily units changed between the first and last {window} days by: {parts}. "
        "Part of any rise can come from items launching during the period."
    )
    return EdaResult(daily, finding)


def weekly_seasonality(panel: pd.DataFrame) -> EdaResult:
    """Mean units by weekday relative to each category's overall daily mean."""
    rows = _launched(panel)
    daily = rows.groupby(["cat_id", "date", "weekday"], as_index=False)["units_sold"].sum()
    by_day = daily.groupby(["cat_id", "weekday"])["units_sold"].mean()
    overall = daily.groupby("cat_id")["units_sold"].mean()
    index = (by_day / overall.reindex(by_day.index.get_level_values("cat_id")).to_numpy()).rename("index")
    table = index.reset_index()
    table["weekday"] = pd.Categorical(table["weekday"], categories=list(WEEKDAY_ORDER), ordered=True)
    table = table.sort_values(["cat_id", "weekday"]).reset_index(drop=True)

    parts = []
    for cat, g in table.groupby("cat_id", observed=True):
        hi, lo = g.loc[g["index"].idxmax()], g.loc[g["index"].idxmin()]
        parts.append(f"{cat} peaks on {hi['weekday']} ({hi['index']:.2f}x its mean) and is lowest on {lo['weekday']} ({lo['index']:.2f}x)")
    return EdaResult(table, "; ".join(parts) + ".")


def yearly_seasonality(panel: pd.DataFrame) -> EdaResult:
    """Monthly index per category, averaged over complete calendar years only."""
    rows = _launched(panel)
    daily = rows.groupby(["cat_id", "date"], as_index=False)["units_sold"].sum()
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    # Completeness is judged on the panel's calendar, before closure days are dropped.
    all_dates = pd.Series(panel["date"].unique())
    days_per_year = all_dates.groupby(all_dates.dt.year).nunique()
    full_years = [
        int(y) for y, n in days_per_year.items() if n == pd.Timestamp(year=int(y), month=12, day=31).dayofyear
    ]
    if not full_years:
        return EdaResult(pd.DataFrame(columns=["cat_id", "month", "index"]), "No complete calendar year in the data; yearly seasonality not estimated.")
    daily = daily[daily["year"].isin(full_years)]
    monthly = daily.groupby(["cat_id", "year", "month"])["units_sold"].mean()
    yearly = daily.groupby(["cat_id", "year"])["units_sold"].mean()
    idx = monthly / yearly.reindex(monthly.index.droplevel("month")).to_numpy()
    table = idx.groupby(["cat_id", "month"]).mean().rename("index").reset_index()

    parts = []
    for cat, g in table.groupby("cat_id"):
        hi, lo = g.loc[g["index"].idxmax()], g.loc[g["index"].idxmin()]
        parts.append(
            f"{cat} is highest in {MONTH_NAMES[int(hi['month']) - 1]} ({hi['index']:.2f}x) and lowest in "
            f"{MONTH_NAMES[int(lo['month']) - 1]} ({lo['index']:.2f}x)"
        )
    years = f"{min(full_years)}-{max(full_years)}" if len(full_years) > 1 else str(full_years[0])
    return EdaResult(table, f"Over complete calendar years ({years}): " + "; ".join(parts) + ".")


def _store_cat_daily(rows: pd.DataFrame) -> pd.DataFrame:
    cols = ["store_id", "cat_id", "date", "weekday", "year", "month", "snap",
            "event_name_1", "event_type_1", "event_name_2", "event_type_2", "is_event"]
    return rows.groupby(cols, as_index=False, dropna=False)["units_sold"].sum()


def event_effects(panel: pd.DataFrame, min_occurrences: int = 3) -> EdaResult:
    """Lift on event days versus non-event days of the same store, category, year and weekday."""
    daily = _store_cat_daily(_launched(panel))
    keys = ["store_id", "cat_id", "year", "weekday"]
    baseline = daily[~daily["is_event"]].groupby(keys)["units_sold"].mean().rename("baseline")
    events = daily[daily["is_event"]].join(baseline, on=keys)
    events = events[events["baseline"] > 0]
    events["lift"] = events["units_sold"] / events["baseline"] - 1

    stacked = pd.concat(
        [
            events[["cat_id", "date", "lift", f"event_name_{i}", f"event_type_{i}"]]
            .rename(columns={f"event_name_{i}": "event_name", f"event_type_{i}": "event_type"})
            .dropna(subset=["event_name"])
            for i in (1, 2)
        ],
        ignore_index=True,
    )
    if stacked.empty:
        return EdaResult(pd.DataFrame(columns=["event_type", "event_name", "mean_lift", "n_days"]), "No event days with a usable baseline.")
    table = (
        stacked.groupby(["event_type", "event_name"])
        .agg(mean_lift=("lift", "mean"), n_days=("date", "nunique"))
        .reset_index()
        .sort_values("mean_lift")
        .reset_index(drop=True)
    )
    by_type = stacked.groupby("event_type")["lift"].mean().sort_values()
    common = table[table["n_days"] >= min_occurrences]
    type_part = ", ".join(f"{t} {_pct(v)}" for t, v in by_type.items())
    finding = f"Mean lift on event days by type: {type_part}."
    if not common.empty:
        lo, hi = common.iloc[0], common.iloc[-1]
        finding += (
            f" Among events seen on at least {min_occurrences} days, {hi['event_name']} has the largest lift "
            f"({_pct(hi['mean_lift'])}) and {lo['event_name']} the lowest ({_pct(lo['mean_lift'])})."
        )
    return EdaResult(table, finding)


def snap_effect(panel: pd.DataFrame) -> EdaResult:
    """Units on SNAP days versus non-SNAP days of the same store, category and month."""
    daily = _store_cat_daily(_launched(panel))
    keys = ["store_id", "cat_id", "year", "month"]
    means = daily.groupby(keys + ["snap"])["units_sold"].mean().unstack("snap")
    if True not in means.columns or False not in means.columns:
        return EdaResult(pd.DataFrame(columns=["cat_id", "snap_lift"]), "SNAP and non-SNAP days do not both occur.")
    means = means.dropna()
    means = means[means[False] > 0]
    lift = (means[True] / means[False] - 1).rename("snap_lift")
    table = lift.groupby("cat_id").mean().reset_index().sort_values("snap_lift", ascending=False).reset_index(drop=True)
    parts = ", ".join(f"{r.cat_id} {_pct(r.snap_lift)}" for r in table.itertuples())
    finding = f"Average SNAP-day lift within the same store and month: {parts}."
    if "HOBBIES" in set(table["cat_id"]) and table.loc[table["cat_id"] == "HOBBIES", "snap_lift"].iloc[0] > 0:
        finding += (
            " HOBBIES, which SNAP benefits cannot buy, shows a similar lift, so this is not evidence of a SNAP "
            "effect: SNAP days fall in the first half of each month and may carry a pay-cycle or calendar effect."
        )
    return EdaResult(table, finding)


def price_effects(panel: pd.DataFrame) -> EdaResult:
    """Units relative to each series' mean, grouped by price relative to its median price."""
    rows = _launched(panel)
    rows = rows[rows["price"].notna()].copy()
    rows["rel_price"] = rows["price"] / rows.groupby("series_id")["price"].transform("median") - 1
    rows["units_index"] = rows["units_sold"] / rows.groupby("series_id")["units_sold"].transform("mean")
    rows = rows[np.isfinite(rows["units_index"])]
    rows["price_bin"] = pd.cut(rows["rel_price"], bins=list(PRICE_BINS), labels=list(PRICE_BIN_LABELS))
    table = (
        rows.groupby(["cat_id", "price_bin"], observed=False)
        .agg(units_index=("units_index", "mean"), share_of_days=("units_index", "size"))
        .reset_index()
    )
    table["share_of_days"] = table["share_of_days"] / table.groupby("cat_id")["share_of_days"].transform("sum")

    parts = []
    for cat, g in table.groupby("cat_id"):
        g = g.set_index("price_bin")
        regular = g.loc["within 2%", "units_index"]
        cat_rows = rows[rows["cat_id"] == cat]
        cheap = cat_rows.loc[cat_rows["rel_price"] < -0.02, "units_index"]
        if pd.notna(regular) and len(cheap):
            parts.append(
                f"{cat} sells {cheap.mean():.2f}x its mean when priced more than 2% below its median "
                f"vs {regular:.2f}x within 2% of it ({len(cheap) / len(cat_rows):.1%} of its days are discounted)"
            )
    finding = ("; ".join(parts) + ". Price changes overlap with trend and promotions, so this is correlation, not elasticity.") if parts else "Too few price changes to compare."
    return EdaResult(table, finding)


def zero_sales_share(panel: pd.DataFrame) -> EdaResult:
    """Share of launched days with zero sales, per series, plus pre-launch share."""
    per_series = (
        panel.groupby(["series_id", "cat_id"])
        .agg(
            zero_share=("status", lambda s: float((s == "zero_sales").sum()) / max(int((s != "not_launched").sum()), 1)),
            not_launched_share=("status", lambda s: float((s == "not_launched").mean())),
        )
        .reset_index()
    )
    by_cat = per_series.groupby("cat_id")["zero_share"].median().sort_values(ascending=False)
    over_half = int((per_series["zero_share"] > 0.5).sum())
    pre = int((per_series["not_launched_share"] > 0).sum())
    parts = ", ".join(f"{c} {v:.1%}" for c, v in by_cat.items())
    finding = (
        f"Median share of zero-sales days after launch: {parts}. {over_half} of {len(per_series)} series "
        f"have zeros on more than half their launched days; {pre} series have pre-launch days, which are excluded."
    )
    return EdaResult(per_series, finding)
