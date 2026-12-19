"""Load and check the evaluation-period actual sales (d_1942-d_1969).

These actuals are used only to score the forecast already published in
web/public/data. They never feed training, features, intervals or any choice.

Checks (any failure raises ActualsError; nothing is repaired or dropped):
- the file's columns are the five ID columns plus exactly the configured day
  columns, in order (d_1942 ... d_1969 for 28 days);
- it has the expected number of series, each once;
- its series (item_id + store_id) are exactly those of the training sales file,
  with the same department, category and state;
- every value is a whole number, 0 or more, with nothing missing;
- days it shares with the training file, if any, hold the same values.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stocksense.config import Config

ID_COLS = ("item_id", "dept_id", "cat_id", "store_id", "state_id")


class ActualsError(ValueError):
    """The actuals file failed a check. The message says which and how."""


@dataclass(frozen=True)
class ActualsCheck:
    n_series: int
    day_columns: tuple[str, ...]
    overlap_days: tuple[str, ...]
    total_units: int
    zero_share: float


def day_columns(first_day: int, days: int) -> tuple[str, ...]:
    return tuple(f"d_{first_day + i}" for i in range(days))


def series_ids(frame: pd.DataFrame) -> pd.Series:
    """The project's series ID: item_id + '_' + store_id (e.g. HOBBIES_1_370_TX_1)."""
    return frame["item_id"].astype(str) + "_" + frame["store_id"].astype(str)


def check_actuals(actuals: pd.DataFrame, train: pd.DataFrame, first_day: int, days: int, expected_series: int) -> ActualsCheck:
    want = day_columns(first_day, days)
    cols = tuple(actuals.columns)
    if cols != ID_COLS + want:
        extra = [c for c in cols if c not in ID_COLS + want]
        missing = [c for c in ID_COLS + want if c not in cols]
        raise ActualsError(
            f"Columns differ from {ID_COLS[0]}..{ID_COLS[-1]} + {want[0]}..{want[-1]} ({days} days): "
            f"missing {missing}, unexpected {extra}, order {'ok' if not extra and not missing else 'n/a'}"
        )
    if len(actuals) != expected_series:
        raise ActualsError(f"{len(actuals):,} rows, expected {expected_series:,}")
    ids = series_ids(actuals)
    dupes = ids[ids.duplicated()].unique().tolist()
    if dupes:
        raise ActualsError(f"{len(dupes)} series appear more than once, e.g. {dupes[:3]}")

    train_ids = series_ids(train)
    only_actuals = sorted(set(ids) - set(train_ids))
    only_train = sorted(set(train_ids) - set(ids))
    if only_actuals or only_train:
        raise ActualsError(
            f"Series differ from the training file: {len(only_actuals)} only in actuals (e.g. {only_actuals[:3]}), "
            f"{len(only_train)} only in training (e.g. {only_train[:3]})"
        )
    a_meta = actuals.assign(sid=ids).set_index("sid")[list(ID_COLS)]
    t_meta = train.assign(sid=train_ids).set_index("sid")[list(ID_COLS)].loc[a_meta.index]
    differ = (a_meta.astype(str) != t_meta.astype(str)).any(axis=1)
    if differ.any():
        raise ActualsError(f"{int(differ.sum())} series have different department/category/state, e.g. {differ[differ].index[:3].tolist()}")

    values = actuals[list(want)]
    if values.isna().any().any():
        raise ActualsError(f"{int(values.isna().sum().sum())} missing values")
    numeric = values.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ActualsError("Some values are not numbers")
    arr = numeric.to_numpy(dtype=float)
    if (arr < 0).any():
        raise ActualsError(f"{int((arr < 0).sum())} negative values")
    if not np.all(arr == np.floor(arr)):
        raise ActualsError(f"{int((arr != np.floor(arr)).sum())} values are not whole numbers")

    overlap = tuple(c for c in want if c in train.columns)
    if overlap:
        t_vals = train.assign(sid=train_ids).set_index("sid").loc[ids, list(overlap)].to_numpy(dtype=float)
        mismatched = int((t_vals != arr[:, [want.index(c) for c in overlap]]).sum())
        if mismatched:
            raise ActualsError(f"{mismatched} values on shared days {overlap[0]}..{overlap[-1]} differ from the training file")

    return ActualsCheck(
        n_series=len(actuals),
        day_columns=want,
        overlap_days=overlap,
        total_units=int(arr.sum()),
        zero_share=float((arr == 0).mean()),
    )


def load_actuals(cfg: Config) -> tuple[pd.DataFrame, ActualsCheck]:
    """Read and check the actuals file. Returns units sold, one row per series ID, one column per day."""
    a = cfg.data.m5.actuals
    raw: Path = cfg.paths.raw_dir
    path = raw / a.file
    if not path.is_file():
        raise ActualsError(f"{path} not found. Run make download.")
    train_file = next((raw / f for f in cfg.data.m5.sales_files if (raw / f).is_file()), None)
    if train_file is None:
        raise ActualsError(f"No training sales file ({', '.join(cfg.data.m5.sales_files)}) in {raw}")
    actuals = pd.read_csv(path)
    train_cols = pd.read_csv(train_file, nrows=0).columns
    want = day_columns(a.first_day, a.days)
    usecols = list(ID_COLS) + [c for c in want if c in train_cols]
    train = pd.read_csv(train_file, usecols=usecols)
    check = check_actuals(actuals, train, a.first_day, a.days, a.expected_series)
    units = actuals.assign(series_id=series_ids(actuals)).set_index("series_id")[list(want)].astype(int)
    return units, check
