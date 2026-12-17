"""Typed loading and validation of config.yaml.

Validation enforces the project's leakage rule for the bucketed direct
strategy: for every horizon bucket, every sales lag and rolling shift must be
at least the bucket's last day, so each feature is known at the forecast origin.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_STRATEGIES = ("direct_buckets",)
SUPPORTED_ROLLING_STATS = ("mean", "std")
EVALUATION_OUTPUT_KEYS = ("baseline_forecasts", "baseline_metrics", "baseline_report", "features_report")
SUPPORTED_METRICS = ("wape", "rmsse", "mae", "bias")
SUPPORTED_RMSSE_AGGREGATIONS = ("mean",)
SUPPORTED_UNCERTAINTY_SOURCES = ("backtest_residuals",)
MODEL_NAMES = ("seasonal_naive", "sarimax", "random_forest", "xgboost")
SARIMAX_TRENDS = ("n", "c", "t", "ct")
RF_MAX_FEATURES_NAMES = ("sqrt", "log2")
XGB_OBJECTIVES = ("reg:squarederror", "reg:tweedie", "count:poisson")


class ConfigError(ValueError):
    """Raised when config.yaml is missing keys or breaks a project rule."""


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    seed: int


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    models_dir: Path
    reports_dir: Path
    web_data_dir: Path
    features_dir: Path


@dataclass(frozen=True)
class DownloadConfig:
    record_url: str
    url: str
    archive_file: str
    md5: str
    size_bytes: int
    retries: int
    retry_wait_seconds: int
    timeout_seconds: int
    extract: tuple[str, ...]


@dataclass(frozen=True)
class M5Config:
    sales_files: tuple[str, ...]
    calendar_file: str
    prices_file: str
    stores: tuple[str, ...]
    categories: tuple[str, ...]
    top_n_per_category: int
    panel_file: str
    selection_file: str
    validation_report_file: str
    download: DownloadConfig


@dataclass(frozen=True)
class DataConfig:
    date_col: str
    series_id_cols: tuple[str, ...]
    target_col: str
    freq: str
    m5: M5Config


@dataclass(frozen=True)
class Bucket:
    """Horizon days first_day..last_day (1-based) share one model and feature set."""

    name: str
    first_day: int
    last_day: int
    min_lag_days: int


@dataclass(frozen=True)
class ForecastConfig:
    horizon_days: int
    strategy: str
    buckets: tuple[Bucket, ...]

    def bucket_for(self, horizon_day: int) -> Bucket:
        for b in self.buckets:
            if b.first_day <= horizon_day <= b.last_day:
                return b
        raise ValueError(f"Horizon day {horizon_day} is outside 1..{self.horizon_days}")


@dataclass(frozen=True)
class RollingConfig:
    windows_days: tuple[int, ...]
    stats: tuple[str, ...]
    min_periods: dict[str, int]


@dataclass(frozen=True)
class FeaturesConfig:
    weekly_lags: int
    weekly_lag_step_days: int
    annual_lag_days: int
    rolling: RollingConfig
    price_trailing_days: int


@dataclass(frozen=True)
class ClosuresConfig:
    month_days: tuple[str, ...]  # "MM-DD"


@dataclass(frozen=True)
class SelectionConfig:
    metric: str
    tie_tolerance: float
    tiebreak_metric: str


@dataclass(frozen=True)
class EvaluationConfig:
    selection: SelectionConfig
    bias_flag_threshold: float
    reporting_windows_open_for: tuple[str, ...]
    outputs: dict[str, str]


def bucket_sales_lags(bucket: Bucket, features: FeaturesConfig) -> tuple[int, ...]:
    """The sales lags a bucket uses. Single source for the feature builder and validation."""
    weekly = tuple(bucket.min_lag_days + k * features.weekly_lag_step_days for k in range(features.weekly_lags))
    return weekly + ((features.annual_lag_days,) if features.annual_lag_days not in weekly else ())


def bucket_rolling_shift(bucket: Bucket) -> int:
    """Rolling windows end `shift` days before the target day."""
    return bucket.min_lag_days


@dataclass(frozen=True)
class BacktestConfig:
    n_windows: int
    window_days: int
    tuning_windows: tuple[int, ...]
    reporting_windows: tuple[int, ...]
    min_train_days: int


@dataclass(frozen=True)
class SeasonalNaiveConfig:
    season_length_days: int
    max_lookback_weeks: int


@dataclass(frozen=True)
class SarimaxConfig:
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    trend: str
    enforce_stationarity: bool
    enforce_invertibility: bool
    maxiter: int


@dataclass(frozen=True)
class RandomForestConfig:
    n_estimators: int
    max_depth: int | None
    min_samples_leaf: int
    max_features: float | str
    n_jobs: int


@dataclass(frozen=True)
class XGBoostConfig:
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    objective: str
    tweedie_variance_power: float
    early_stopping_rounds: int


@dataclass(frozen=True)
class ModelsConfig:
    seasonal_naive: SeasonalNaiveConfig
    sarimax: SarimaxConfig
    random_forest: RandomForestConfig
    xgboost: XGBoostConfig


@dataclass(frozen=True)
class MetricsConfig:
    primary: tuple[str, ...]
    secondary: tuple[str, ...]
    rmsse_scale_lag_days: int
    rmsse_aggregation: str


@dataclass(frozen=True)
class InventoryConfig:
    service_level: float
    default_lead_time_days: int
    review_period_days: int
    uncertainty_source: str


@dataclass(frozen=True)
class Config:
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    forecast: ForecastConfig
    features: FeaturesConfig
    closures: ClosuresConfig
    backtest: BacktestConfig
    models: ModelsConfig
    metrics: MetricsConfig
    evaluation: EvaluationConfig
    inventory: InventoryConfig


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid section: '{key}'")
    return value


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"Missing key '{where}.{key}'")
    return section[key]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{name}' must be a positive integer, got {value!r}")
    return value


def _int_tuple(values: Any, name: str) -> tuple[int, ...]:
    if not isinstance(values, list) or not values:
        raise ConfigError(f"'{name}' must be a non-empty list")
    return tuple(_positive_int(v, name) for v in values)


def _str_tuple(values: Any, name: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ConfigError(f"'{name}' must be a list of strings")
    return tuple(values)


def pd_timestamp_valid(month_day: str) -> bool:
    """True if MM-DD is a real calendar day (checked against a leap year)."""
    import datetime as _dt

    _dt.date(2000, int(month_day[:2]), int(month_day[3:]))
    return True


def _exact_keys(section: dict[str, Any], expected: tuple[str, ...], where: str) -> None:
    """Reject missing and unknown keys, so typos cannot silently fall back to defaults."""
    missing = [k for k in expected if k not in section]
    unknown = sorted(set(section) - set(expected))
    if missing:
        raise ConfigError(f"Missing keys in '{where}': {missing}")
    if unknown:
        raise ConfigError(f"Unknown keys in '{where}': {unknown}")


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"'{name}' must be a non-negative integer, got {value!r}")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"'{name}' must be true or false, got {value!r}")
    return value


def _fraction(value: Any, name: str) -> float:
    """A number in (0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
        raise ConfigError(f"'{name}' must be a number in (0, 1], got {value!r}")
    return float(value)


def _choice(value: Any, allowed: tuple[str, ...], name: str) -> str:
    if value not in allowed:
        raise ConfigError(f"'{name}' must be one of {allowed}, got {value!r}")
    return str(value)


def _int_list(value: Any, length: int, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ConfigError(f"'{name}' must be a list of {length} integers, got {value!r}")
    return tuple(_non_negative_int(v, name) for v in value)


def _parse_download(raw: dict[str, Any]) -> DownloadConfig:
    where = "data.m5.download"
    _exact_keys(
        raw,
        ("record_url", "url", "archive_file", "md5", "size_bytes", "retries", "retry_wait_seconds",
         "timeout_seconds", "extract"),
        where,
    )
    for key in ("record_url", "url"):
        if not isinstance(raw[key], str) or not raw[key].startswith("https://"):
            raise ConfigError(f"'{where}.{key}' must be an https:// URL, got {raw[key]!r}")
    md5 = raw["md5"]
    if not isinstance(md5, str) or len(md5) != 32 or any(c not in "0123456789abcdef" for c in md5):
        raise ConfigError(f"'{where}.md5' must be 32 lowercase hex characters, got {md5!r}")
    extract = _str_tuple(raw["extract"], f"{where}.extract")
    if not extract or len(set(extract)) != len(extract) or any("/" in f or "\\" in f for f in extract):
        raise ConfigError(f"'{where}.extract' must be a non-empty list of distinct plain file names")
    return DownloadConfig(
        record_url=raw["record_url"],
        url=raw["url"],
        archive_file=str(raw["archive_file"]),
        md5=md5,
        size_bytes=_positive_int(raw["size_bytes"], f"{where}.size_bytes"),
        retries=_non_negative_int(raw["retries"], f"{where}.retries"),
        retry_wait_seconds=_non_negative_int(raw["retry_wait_seconds"], f"{where}.retry_wait_seconds"),
        timeout_seconds=_positive_int(raw["timeout_seconds"], f"{where}.timeout_seconds"),
        extract=extract,
    )


def _parse_models(raw: dict[str, Any]) -> ModelsConfig:
    _exact_keys(raw, MODEL_NAMES, "models")

    sn = raw["seasonal_naive"]
    if not isinstance(sn, dict):
        raise ConfigError("'models.seasonal_naive' must be a mapping")
    _exact_keys(sn, ("season_length_days", "max_lookback_weeks"), "models.seasonal_naive")
    seasonal_naive = SeasonalNaiveConfig(
        season_length_days=_positive_int(sn["season_length_days"], "models.seasonal_naive.season_length_days"),
        max_lookback_weeks=_positive_int(sn["max_lookback_weeks"], "models.seasonal_naive.max_lookback_weeks"),
    )

    sx = raw["sarimax"]
    if not isinstance(sx, dict):
        raise ConfigError("'models.sarimax' must be a mapping")
    _exact_keys(
        sx,
        ("order", "seasonal_order", "trend", "enforce_stationarity", "enforce_invertibility", "maxiter"),
        "models.sarimax",
    )
    order = _int_list(sx["order"], 3, "models.sarimax.order")
    seasonal_order = _int_list(sx["seasonal_order"], 4, "models.sarimax.seasonal_order")
    if any(seasonal_order[:3]) and seasonal_order[3] < 2:
        raise ConfigError("'models.sarimax.seasonal_order' needs a season length s >= 2")
    sarimax = SarimaxConfig(
        order=order,  # type: ignore[arg-type]
        seasonal_order=seasonal_order,  # type: ignore[arg-type]
        trend=_choice(sx["trend"], SARIMAX_TRENDS, "models.sarimax.trend"),
        enforce_stationarity=_bool(sx["enforce_stationarity"], "models.sarimax.enforce_stationarity"),
        enforce_invertibility=_bool(sx["enforce_invertibility"], "models.sarimax.enforce_invertibility"),
        maxiter=_positive_int(sx["maxiter"], "models.sarimax.maxiter"),
    )

    rf = raw["random_forest"]
    if not isinstance(rf, dict):
        raise ConfigError("'models.random_forest' must be a mapping")
    _exact_keys(rf, ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "n_jobs"), "models.random_forest")
    max_features = rf["max_features"]
    if isinstance(max_features, str):
        max_features = _choice(max_features, RF_MAX_FEATURES_NAMES, "models.random_forest.max_features")
    else:
        max_features = _fraction(max_features, "models.random_forest.max_features")
    n_jobs = rf["n_jobs"]
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0 or n_jobs < -1:
        raise ConfigError(f"'models.random_forest.n_jobs' must be -1 or a positive integer, got {n_jobs!r}")
    random_forest = RandomForestConfig(
        n_estimators=_positive_int(rf["n_estimators"], "models.random_forest.n_estimators"),
        max_depth=None if rf["max_depth"] is None else _positive_int(rf["max_depth"], "models.random_forest.max_depth"),
        min_samples_leaf=_positive_int(rf["min_samples_leaf"], "models.random_forest.min_samples_leaf"),
        max_features=max_features,
        n_jobs=n_jobs,
    )

    xg = raw["xgboost"]
    if not isinstance(xg, dict):
        raise ConfigError("'models.xgboost' must be a mapping")
    _exact_keys(
        xg,
        (
            "n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree",
            "objective", "tweedie_variance_power", "early_stopping_rounds",
        ),
        "models.xgboost",
    )
    power = xg["tweedie_variance_power"]
    if isinstance(power, bool) or not isinstance(power, (int, float)) or not 1 < float(power) < 2:
        raise ConfigError(f"'models.xgboost.tweedie_variance_power' must be in (1, 2), got {power!r}")
    xgboost = XGBoostConfig(
        n_estimators=_positive_int(xg["n_estimators"], "models.xgboost.n_estimators"),
        max_depth=_positive_int(xg["max_depth"], "models.xgboost.max_depth"),
        learning_rate=_fraction(xg["learning_rate"], "models.xgboost.learning_rate"),
        subsample=_fraction(xg["subsample"], "models.xgboost.subsample"),
        colsample_bytree=_fraction(xg["colsample_bytree"], "models.xgboost.colsample_bytree"),
        objective=_choice(xg["objective"], XGB_OBJECTIVES, "models.xgboost.objective"),
        tweedie_variance_power=float(power),
        early_stopping_rounds=_positive_int(xg["early_stopping_rounds"], "models.xgboost.early_stopping_rounds"),
    )
    if xgboost.early_stopping_rounds >= xgboost.n_estimators:
        raise ConfigError("'models.xgboost.early_stopping_rounds' must be smaller than n_estimators")
    return ModelsConfig(seasonal_naive=seasonal_naive, sarimax=sarimax, random_forest=random_forest, xgboost=xgboost)


def parse_config(raw: dict[str, Any], root: Path | None = None) -> Config:
    """Build and validate a Config from a parsed YAML mapping.

    Relative paths are resolved against ``root`` when it is given.
    """
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a YAML mapping")

    p = _section(raw, "project")
    seed = _require(p, "seed", "project")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigError(f"'project.seed' must be a non-negative integer, got {seed!r}")
    project = ProjectConfig(name=str(_require(p, "name", "project")), seed=seed)

    pa = _section(raw, "paths")
    path_keys = ("raw_dir", "interim_dir", "processed_dir", "models_dir", "reports_dir", "web_data_dir", "features_dir")
    resolved: dict[str, Path] = {}
    for key in path_keys:
        path = Path(_require(pa, key, "paths"))
        resolved[key] = (root / path) if (root is not None and not path.is_absolute()) else path
    paths = PathsConfig(**resolved)

    d = _section(raw, "data")
    m = _section(d, "m5")
    download = _parse_download(_section(m, "download"))
    m5 = M5Config(
        sales_files=_str_tuple(_require(m, "sales_files", "data.m5"), "data.m5.sales_files"),
        calendar_file=str(_require(m, "calendar_file", "data.m5")),
        prices_file=str(_require(m, "prices_file", "data.m5")),
        stores=_str_tuple(_require(m, "stores", "data.m5"), "data.m5.stores"),
        categories=_str_tuple(_require(m, "categories", "data.m5"), "data.m5.categories"),
        top_n_per_category=_positive_int(
            _require(m, "top_n_per_category", "data.m5"), "data.m5.top_n_per_category"
        ),
        panel_file=str(_require(m, "panel_file", "data.m5")),
        selection_file=str(_require(m, "selection_file", "data.m5")),
        validation_report_file=str(_require(m, "validation_report_file", "data.m5")),
        download=download,
    )
    if m5.calendar_file not in download.extract or m5.prices_file not in download.extract:
        raise ConfigError("'data.m5.download.extract' must include the calendar and prices files")
    if not set(m5.sales_files) & set(download.extract):
        raise ConfigError("'data.m5.download.extract' must include one of 'data.m5.sales_files'")
    for name, values in (("sales_files", m5.sales_files), ("stores", m5.stores), ("categories", m5.categories)):
        if not values:
            raise ConfigError(f"'data.m5.{name}' must not be empty")
        if len(set(values)) != len(values):
            raise ConfigError(f"'data.m5.{name}' contains duplicates")
    data = DataConfig(
        date_col=str(_require(d, "date_col", "data")),
        series_id_cols=_str_tuple(_require(d, "series_id_cols", "data"), "data.series_id_cols"),
        target_col=str(_require(d, "target_col", "data")),
        freq=str(_require(d, "freq", "data")),
        m5=m5,
    )
    if data.freq != "D":
        raise ConfigError(f"'data.freq' must be 'D' (daily), got {data.freq!r}")
    if not data.series_id_cols:
        raise ConfigError("'data.series_id_cols' must name at least one column")

    f = _section(raw, "forecast")
    _exact_keys(f, ("horizon_days", "strategy", "buckets"), "forecast")
    h = _positive_int(f["horizon_days"], "forecast.horizon_days")
    strategy = _choice(f["strategy"], SUPPORTED_STRATEGIES, "forecast.strategy")
    if not isinstance(f["buckets"], list) or not f["buckets"]:
        raise ConfigError("'forecast.buckets' must be a non-empty list")
    buckets = []
    for i, bk in enumerate(f["buckets"]):
        where = f"forecast.buckets[{i}]"
        if not isinstance(bk, dict):
            raise ConfigError(f"'{where}' must be a mapping")
        _exact_keys(bk, ("name", "first_day", "last_day", "min_lag_days"), where)
        bucket = Bucket(
            name=str(bk["name"]),
            first_day=_positive_int(bk["first_day"], f"{where}.first_day"),
            last_day=_positive_int(bk["last_day"], f"{where}.last_day"),
            min_lag_days=_positive_int(bk["min_lag_days"], f"{where}.min_lag_days"),
        )
        if bucket.first_day > bucket.last_day:
            raise ConfigError(f"'{where}': first_day must be <= last_day")
        buckets.append(bucket)
    expected_first = 1
    for bucket in buckets:
        if bucket.first_day != expected_first:
            raise ConfigError(
                f"Buckets must be contiguous from day 1: '{bucket.name}' starts on day {bucket.first_day}, "
                f"expected {expected_first}"
            )
        expected_first = bucket.last_day + 1
    if expected_first - 1 != h:
        raise ConfigError(f"Buckets end on day {expected_first - 1}, but forecast.horizon_days is {h}")
    if len({b.name for b in buckets}) != len(buckets):
        raise ConfigError("Bucket names must be unique")
    forecast = ForecastConfig(horizon_days=h, strategy=strategy, buckets=tuple(buckets))

    fe = _section(raw, "features")
    _exact_keys(fe, ("weekly_lags", "weekly_lag_step_days", "annual_lag_days", "rolling", "price_trailing_days"), "features")
    r = _section(fe, "rolling")
    _exact_keys(r, ("windows_days", "stats", "min_periods"), "features.rolling")
    stats = _str_tuple(r["stats"], "features.rolling.stats")
    unknown_stats = set(stats) - set(SUPPORTED_ROLLING_STATS)
    if unknown_stats:
        raise ConfigError(f"Unsupported rolling stats: {sorted(unknown_stats)}")
    mp = r["min_periods"]
    if not isinstance(mp, dict) or set(mp) != set(stats):
        raise ConfigError("'features.rolling.min_periods' must give one value per rolling stat")
    rolling = RollingConfig(
        windows_days=_int_tuple(r["windows_days"], "features.rolling.windows_days"),
        stats=stats,
        min_periods={k: _positive_int(v, f"features.rolling.min_periods.{k}") for k, v in mp.items()},
    )
    features = FeaturesConfig(
        weekly_lags=_positive_int(fe["weekly_lags"], "features.weekly_lags"),
        weekly_lag_step_days=_positive_int(fe["weekly_lag_step_days"], "features.weekly_lag_step_days"),
        annual_lag_days=_positive_int(fe["annual_lag_days"], "features.annual_lag_days"),
        rolling=rolling,
        price_trailing_days=_positive_int(fe["price_trailing_days"], "features.price_trailing_days"),
    )

    # Leakage guard, per bucket: a feature for target day origin + h may only
    # read days <= origin. A lag L reads origin + h - L, so L >= h is needed for
    # every h in the bucket, i.e. L >= last_day. The same holds for the shift
    # that ends each rolling window.
    for bucket in forecast.buckets:
        short = [lag for lag in bucket_sales_lags(bucket, features) if lag < bucket.last_day]
        if short:
            raise ConfigError(
                f"Leakage: bucket '{bucket.name}' (days {bucket.first_day}-{bucket.last_day}) uses sales lags "
                f"{short}, shorter than its last day {bucket.last_day}."
            )
        if bucket_rolling_shift(bucket) < bucket.last_day:
            raise ConfigError(
                f"Leakage: bucket '{bucket.name}' rolling shift {bucket_rolling_shift(bucket)} is shorter "
                f"than its last day {bucket.last_day}."
            )
    longest_lag = max(max(bucket_sales_lags(b, features)) for b in forecast.buckets)

    c = _section(raw, "closures")
    _exact_keys(c, ("month_days",), "closures")
    month_days = _str_tuple(c["month_days"], "closures.month_days")
    for md in month_days:
        try:
            ok = len(md) == 5 and md[2] == "-" and pd_timestamp_valid(md)
        except ValueError:
            ok = False
        if not ok:
            raise ConfigError(f"'closures.month_days' entries must be MM-DD, got {md!r}")
    closures = ClosuresConfig(month_days=month_days)

    b = _section(raw, "backtest")
    _exact_keys(b, ("n_windows", "window_days", "tuning_windows", "reporting_windows", "min_train_days"), "backtest")
    backtest = BacktestConfig(
        n_windows=_positive_int(b["n_windows"], "backtest.n_windows"),
        window_days=_positive_int(b["window_days"], "backtest.window_days"),
        tuning_windows=_int_tuple(b["tuning_windows"], "backtest.tuning_windows"),
        reporting_windows=_int_tuple(b["reporting_windows"], "backtest.reporting_windows"),
        min_train_days=_positive_int(b["min_train_days"], "backtest.min_train_days"),
    )
    if backtest.window_days != h:
        raise ConfigError(
            f"'backtest.window_days'={backtest.window_days} must equal forecast.horizon_days={h}"
        )
    tuning, reporting = backtest.tuning_windows, backtest.reporting_windows
    if set(tuning) & set(reporting):
        raise ConfigError(f"Windows {sorted(set(tuning) & set(reporting))} are both tuning and reporting windows")
    if len(set(tuning)) != len(tuning) or len(set(reporting)) != len(reporting):
        raise ConfigError("'backtest.tuning_windows' and 'backtest.reporting_windows' must not repeat windows")
    if sorted(tuning + reporting) != list(range(1, backtest.n_windows + 1)):
        raise ConfigError(
            f"Tuning and reporting windows must together be exactly 1..{backtest.n_windows}, "
            f"got tuning={list(tuning)} reporting={list(reporting)}"
        )
    if max(tuning) > min(reporting):
        raise ConfigError("Every tuning window must come before every reporting window")
    if backtest.min_train_days <= longest_lag:
        raise ConfigError(
            f"'backtest.min_train_days'={backtest.min_train_days} must exceed the longest "
            f"lag ({longest_lag}) so the first window has usable features."
        )

    models = _parse_models(_section(raw, "models"))

    mt = _section(raw, "metrics")
    _exact_keys(mt, ("primary", "secondary", "rmsse_scale_lag_days", "rmsse_aggregation"), "metrics")
    metrics = MetricsConfig(
        primary=_str_tuple(mt["primary"], "metrics.primary"),
        secondary=_str_tuple(mt["secondary"], "metrics.secondary"),
        rmsse_scale_lag_days=_positive_int(mt["rmsse_scale_lag_days"], "metrics.rmsse_scale_lag_days"),
        rmsse_aggregation=_choice(mt["rmsse_aggregation"], SUPPORTED_RMSSE_AGGREGATIONS, "metrics.rmsse_aggregation"),
    )
    if not metrics.primary:
        raise ConfigError("'metrics.primary' must list at least one metric")
    all_metrics = metrics.primary + metrics.secondary
    unknown_metrics = set(all_metrics) - set(SUPPORTED_METRICS)
    if unknown_metrics:
        raise ConfigError(f"Unsupported metrics: {sorted(unknown_metrics)} (supported: {SUPPORTED_METRICS})")
    if len(set(all_metrics)) != len(all_metrics):
        raise ConfigError("A metric is listed twice across 'metrics.primary' and 'metrics.secondary'")

    ev = _section(raw, "evaluation")
    _exact_keys(ev, ("selection", "bias_flag_threshold", "reporting_windows_open_for", "outputs"), "evaluation")
    sel = _section(ev, "selection")
    _exact_keys(sel, ("metric", "tie_tolerance", "tiebreak_metric"), "evaluation.selection")
    tol = sel["tie_tolerance"]
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 <= float(tol) < 1:
        raise ConfigError(f"'evaluation.selection.tie_tolerance' must be in [0, 1), got {tol!r}")
    selection = SelectionConfig(
        metric=_choice(sel["metric"], SUPPORTED_METRICS, "evaluation.selection.metric"),
        tie_tolerance=float(tol),
        tiebreak_metric=_choice(sel["tiebreak_metric"], SUPPORTED_METRICS, "evaluation.selection.tiebreak_metric"),
    )
    if selection.metric == selection.tiebreak_metric:
        raise ConfigError("'evaluation.selection.tiebreak_metric' must differ from 'metric'")
    bias_thr = ev["bias_flag_threshold"]
    if isinstance(bias_thr, bool) or not isinstance(bias_thr, (int, float)) or not 0 < float(bias_thr) < 1:
        raise ConfigError(f"'evaluation.bias_flag_threshold' must be in (0, 1), got {bias_thr!r}")
    open_for = _str_tuple(ev["reporting_windows_open_for"], "evaluation.reporting_windows_open_for")
    unknown_models = set(open_for) - set(MODEL_NAMES)
    if unknown_models:
        raise ConfigError(f"'evaluation.reporting_windows_open_for' has unknown models {sorted(unknown_models)}")
    outputs = ev["outputs"]
    if not isinstance(outputs, dict):
        raise ConfigError("'evaluation.outputs' must map names to file names")
    _exact_keys(outputs, EVALUATION_OUTPUT_KEYS, "evaluation.outputs")
    if not all(isinstance(v, str) and v for v in outputs.values()):
        raise ConfigError("'evaluation.outputs' must map names to file names")
    evaluation = EvaluationConfig(
        selection=selection,
        bias_flag_threshold=float(bias_thr),
        reporting_windows_open_for=open_for,
        outputs=dict(outputs),
    )

    inv = _section(raw, "inventory")
    service_level = _require(inv, "service_level", "inventory")
    if not isinstance(service_level, (int, float)) or not 0.5 <= float(service_level) < 1.0:
        raise ConfigError(f"'inventory.service_level' must be in [0.5, 1.0), got {service_level!r}")
    inventory = InventoryConfig(
        service_level=float(service_level),
        default_lead_time_days=_positive_int(
            _require(inv, "default_lead_time_days", "inventory"), "inventory.default_lead_time_days"
        ),
        review_period_days=_positive_int(
            _require(inv, "review_period_days", "inventory"), "inventory.review_period_days"
        ),
        uncertainty_source=_choice(
            _require(inv, "uncertainty_source", "inventory"),
            SUPPORTED_UNCERTAINTY_SOURCES,
            "inventory.uncertainty_source",
        ),
    )

    return Config(
        project=project,
        paths=paths,
        data=data,
        forecast=forecast,
        features=features,
        closures=closures,
        backtest=backtest,
        models=models,
        metrics=metrics,
        evaluation=evaluation,
        inventory=inventory,
    )


def load_config(path: str | Path = "config.yaml") -> Config:
    """Read, parse and validate a config file. Relative paths resolve against its folder."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return parse_config(raw, root=config_path.resolve().parent)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "config.yaml"
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        print(f"Invalid config: {exc}", file=sys.stderr)
        return 1
    print(
        f"OK: {path} (horizon={cfg.forecast.horizon_days}d, "
        f"buckets={[b.name for b in cfg.forecast.buckets]}, seed={cfg.project.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
