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
EVALUATION_OUTPUT_KEYS = (
    "baseline_forecasts", "baseline_metrics", "baseline_report", "features_report",
    "tuning_log", "tuning_summary", "sarimax_orders", "sarimax_fallbacks", "tuning_forecasts", "train_report",
    "model_forecasts", "comparison_metrics", "comparison_report", "importance",
)
SUPPORTED_METRICS = ("wape", "rmsse", "mae", "bias")
SUPPORTED_RMSSE_AGGREGATIONS = ("mean",)
SUPPORTED_UNCERTAINTY_SOURCES = ("backtest_residuals",)
INVENTORY_OUTPUT_KEYS = (
    "calibration_forecasts", "calibration_errors", "calibration_report", "reporting_forecasts", "coverage",
    "shift_warning", "simulation_daily", "simulation_series", "simulation_summary", "tradeoff_chart",
    "inventory_metrics", "inventory_report",
)
SUPPORTED_POOL_BY = ("cat_id",)
MODEL_NAMES = ("seasonal_naive", "weekday_mean_4", "sarimax", "random_forest", "xgboost", "ensemble")
BASELINE_NAMES = ("seasonal_naive", "weekday_mean_4")
TUNED_NAMES = ("sarimax", "random_forest", "xgboost")
# Phase 3 search limits (a project rule, not a tunable setting).
MAX_SARIMAX_CANDIDATES = 6
MAX_RF_CONFIGS = 12
MAX_XGB_CONFIGS = 20
SARIMAX_EXOG = ("is_event", "snap", "log_price_ratio")
SCALING_OPTIONS = ("none", "series_mean")
SARIMAX_TRENDS = ("n", "c", "t", "ct")
RF_MAX_FEATURES_NAMES = ("sqrt", "log2")
XGB_OBJECTIVES = ("reg:squarederror", "reg:tweedie")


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
class ActualsConfig:
    """Evaluation-period actual sales, used only to score the published forecast."""

    source_url: str
    url: str
    file: str
    sha256: str
    size_bytes: int
    first_day: int
    days: int
    expected_series: int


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
    actuals: ActualsConfig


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
    series_scale_days: int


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
    frozen_selection_file: Path
    frozen_tag: str
    leakage_check_windows: tuple[int, ...]
    bootstrap_resamples: int
    bootstrap_confidence: float
    importance_repeats: int
    recent_scale_days: int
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
class WeekdayMeanConfig:
    weeks: int
    max_lookback_weeks: int


@dataclass(frozen=True)
class SarimaxCandidate:
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]


@dataclass(frozen=True)
class SarimaxConfig:
    candidates: tuple[SarimaxCandidate, ...]
    trend: str
    exog: tuple[str, ...]
    enforce_stationarity: bool
    enforce_invertibility: bool
    maxiter: int
    train_days: int | None
    time_check_series: int
    time_budget_seconds: float
    reduced_train_days: int
    implausible_ratio: float
    fallback: str
    n_jobs: int


@dataclass(frozen=True)
class RandomForestConfig:
    n_jobs: int
    configs: tuple[dict[str, Any], ...]  # expanded search: scaling x params


@dataclass(frozen=True)
class XGBoostConfig:
    n_jobs: int
    early_stopping_rounds: int
    early_stopping_days: int
    tweedie_variance_power: float
    configs: tuple[dict[str, Any], ...]  # expanded search: scaling x objective x params


@dataclass(frozen=True)
class EnsembleConfig:
    members: tuple[str, ...]


@dataclass(frozen=True)
class ModelsConfig:
    seasonal_naive: SeasonalNaiveConfig
    weekday_mean_4: WeekdayMeanConfig
    sarimax: SarimaxConfig
    random_forest: RandomForestConfig
    xgboost: XGBoostConfig
    ensemble: EnsembleConfig


@dataclass(frozen=True)
class MetricsConfig:
    primary: tuple[str, ...]
    secondary: tuple[str, ...]
    rmsse_scale_lag_days: int
    rmsse_aggregation: str


@dataclass(frozen=True)
class RollingOriginsConfig:
    step_days: int
    leakage_check_origins: tuple[int, ...]
    time_budget_seconds: int


@dataclass(frozen=True)
class UncertaintyConfig:
    scale_days: int
    scale_lag_days: int
    min_scale: float
    calibration_end: str
    interval_levels: tuple[float, ...]
    pool_by: str
    quantile_grid: tuple[float, ...]
    frozen_rules_file: Path
    frozen_tag: str

    def interval_probs(self) -> dict[float, tuple[float, float]]:
        """Central interval level -> (lower, upper) quantile probabilities."""
        return {lv: (round((1 - lv) / 2, 6), round(1 - (1 - lv) / 2, 6)) for lv in self.interval_levels}


@dataclass(frozen=True)
class ShiftWarningConfig:
    recent_days: int
    reference_days: int
    smoothing_units: float
    target_fire_rate: float


@dataclass(frozen=True)
class InventoryConfig:
    service_level: float
    default_lead_time_days: int
    review_period_days: int
    max_protection_days: int
    uncertainty_source: str
    holding_cost_rate_per_year: float
    lost_sale_cost_rate: float
    initial_stock_days: int
    initial_stock_lookback_days: int
    rounding_tolerance: float
    service_levels_compared: tuple[float, ...]
    lead_times_compared: tuple[int, ...]
    lost_sale_cost_rates_compared: tuple[float, ...]
    outputs: dict[str, str]


@dataclass(frozen=True)
class ExportConfig:
    dir: Path
    schema_file: Path
    schema_version: str
    history_days: int
    browser_lead_time_days: tuple[int, int]
    decimals: int
    status_bound_level: float


@dataclass(frozen=True)
class LiveCheckConfig:
    """Phase 7: score the published forecast against the evaluation-period actuals."""

    baseline_file: Path
    baseline_sha256: str | None
    frozen_tag: str
    secondary_exclude_dates: tuple[str, ...]
    web_file: str
    context_lag_weeks: tuple[int, ...]
    outputs: dict[str, str]


@dataclass(frozen=True)
class BulkUploadConfig:
    """"Your data" page: forecasting a visitor's uploaded sales in the browser."""

    web_file: str
    cases_file: Path
    min_history_days: int
    min_train_days: int
    origin_step_days: int
    max_origins: int
    recent_days: int
    min_error_samples: int
    max_file_mb: int
    max_products: int
    page_size: int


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
    rolling: RollingOriginsConfig
    uncertainty: UncertaintyConfig
    shift_warning: ShiftWarningConfig
    inventory: InventoryConfig
    export: ExportConfig
    live_check: LiveCheckConfig
    bulk_upload: BulkUploadConfig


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


def _parse_actuals(raw: dict[str, Any]) -> ActualsConfig:
    where = "data.m5.actuals"
    _exact_keys(
        raw, ("source_url", "url", "file", "sha256", "size_bytes", "first_day", "days", "expected_series"), where
    )
    for key in ("source_url", "url"):
        if not isinstance(raw[key], str) or not raw[key].startswith("https://"):
            raise ConfigError(f"'{where}.{key}' must be an https:// URL, got {raw[key]!r}")
    sha = raw["sha256"]
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ConfigError(f"'{where}.sha256' must be 64 lowercase hex characters, got {sha!r}")
    file = raw["file"]
    if not isinstance(file, str) or not file or "/" in file or "\\" in file:
        raise ConfigError(f"'{where}.file' must be a plain file name, got {file!r}")
    return ActualsConfig(
        source_url=raw["source_url"],
        url=raw["url"],
        file=file,
        sha256=sha,
        size_bytes=_positive_int(raw["size_bytes"], f"{where}.size_bytes"),
        first_day=_positive_int(raw["first_day"], f"{where}.first_day"),
        days=_positive_int(raw["days"], f"{where}.days"),
        expected_series=_positive_int(raw["expected_series"], f"{where}.expected_series"),
    )


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"'{where}' must be a mapping")
    return value


def _n_jobs(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value == 0 or value < -1:
        raise ConfigError(f"'{where}' must be -1 or a positive integer, got {value!r}")
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ConfigError(f"'{name}' must be a positive number, got {value!r}")
    return float(value)


def _rf_params(entry: Any, where: str) -> dict[str, Any]:
    e = _mapping(entry, where)
    _exact_keys(e, ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "max_samples"), where)
    mf = e["max_features"]
    mf = _choice(mf, RF_MAX_FEATURES_NAMES, f"{where}.max_features") if isinstance(mf, str) else _fraction(mf, f"{where}.max_features")
    return {
        "n_estimators": _positive_int(e["n_estimators"], f"{where}.n_estimators"),
        "max_depth": None if e["max_depth"] is None else _positive_int(e["max_depth"], f"{where}.max_depth"),
        "min_samples_leaf": _positive_int(e["min_samples_leaf"], f"{where}.min_samples_leaf"),
        "max_features": mf,
        "max_samples": _fraction(e["max_samples"], f"{where}.max_samples"),
    }


def _xgb_params(entry: Any, where: str) -> dict[str, Any]:
    e = _mapping(entry, where)
    keys = ("max_rounds", "max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree")
    _exact_keys(e, keys, where)
    return {
        "max_rounds": _positive_int(e["max_rounds"], f"{where}.max_rounds"),
        "max_depth": _positive_int(e["max_depth"], f"{where}.max_depth"),
        "learning_rate": _fraction(e["learning_rate"], f"{where}.learning_rate"),
        "min_child_weight": _positive_float(e["min_child_weight"], f"{where}.min_child_weight"),
        "subsample": _fraction(e["subsample"], f"{where}.subsample"),
        "colsample_bytree": _fraction(e["colsample_bytree"], f"{where}.colsample_bytree"),
    }


def _unique_list(values: Any, allowed: tuple[str, ...], where: str) -> tuple[str, ...]:
    out = _str_tuple(values, where)
    if not out or len(set(out)) != len(out):
        raise ConfigError(f"'{where}' must be a non-empty list without repeats")
    for v in out:
        _choice(v, allowed, where)
    return out


def _parse_models(raw: dict[str, Any]) -> ModelsConfig:
    _exact_keys(raw, MODEL_NAMES, "models")

    sn = _mapping(raw["seasonal_naive"], "models.seasonal_naive")
    _exact_keys(sn, ("season_length_days", "max_lookback_weeks"), "models.seasonal_naive")
    seasonal_naive = SeasonalNaiveConfig(
        season_length_days=_positive_int(sn["season_length_days"], "models.seasonal_naive.season_length_days"),
        max_lookback_weeks=_positive_int(sn["max_lookback_weeks"], "models.seasonal_naive.max_lookback_weeks"),
    )

    wm = _mapping(raw["weekday_mean_4"], "models.weekday_mean_4")
    _exact_keys(wm, ("weeks", "max_lookback_weeks"), "models.weekday_mean_4")
    weekday_mean_4 = WeekdayMeanConfig(
        weeks=_positive_int(wm["weeks"], "models.weekday_mean_4.weeks"),
        max_lookback_weeks=_positive_int(wm["max_lookback_weeks"], "models.weekday_mean_4.max_lookback_weeks"),
    )
    if weekday_mean_4.max_lookback_weeks < weekday_mean_4.weeks:
        raise ConfigError("'models.weekday_mean_4.max_lookback_weeks' must be >= weeks")

    sx = _mapping(raw["sarimax"], "models.sarimax")
    _exact_keys(
        sx,
        ("candidates", "trend", "exog", "enforce_stationarity", "enforce_invertibility", "maxiter",
         "train_days", "time_check", "implausible_ratio", "fallback", "n_jobs"),
        "models.sarimax",
    )
    cands = sx["candidates"]
    if not isinstance(cands, list) or not 1 <= len(cands) <= MAX_SARIMAX_CANDIDATES:
        raise ConfigError(f"'models.sarimax.candidates' must list 1 to {MAX_SARIMAX_CANDIDATES} orders")
    candidates = []
    for i, c in enumerate(cands):
        where = f"models.sarimax.candidates[{i}]"
        c = _mapping(c, where)
        _exact_keys(c, ("order", "seasonal_order"), where)
        order = _int_list(c["order"], 3, f"{where}.order")
        seasonal = _int_list(c["seasonal_order"], 4, f"{where}.seasonal_order")
        if any(seasonal[:3]) and seasonal[3] < 2:
            raise ConfigError(f"'{where}.seasonal_order' needs a season length s >= 2")
        candidates.append(SarimaxCandidate(order=order, seasonal_order=seasonal))  # type: ignore[arg-type]
    if len(set(candidates)) != len(candidates):
        raise ConfigError("'models.sarimax.candidates' lists the same order twice")
    if len({(c.order[1], c.seasonal_order[1]) for c in candidates}) != 1:
        raise ConfigError("'models.sarimax.candidates' must share d and D so their AICs are comparable")
    fallback = _choice(sx["fallback"], BASELINE_NAMES, "models.sarimax.fallback")
    tc = _mapping(sx["time_check"], "models.sarimax.time_check")
    _exact_keys(tc, ("n_series", "budget_seconds", "reduced_train_days"), "models.sarimax.time_check")
    sarimax = SarimaxConfig(
        candidates=tuple(candidates),
        trend=_choice(sx["trend"], SARIMAX_TRENDS, "models.sarimax.trend"),
        exog=_unique_list(sx["exog"], SARIMAX_EXOG, "models.sarimax.exog"),
        enforce_stationarity=_bool(sx["enforce_stationarity"], "models.sarimax.enforce_stationarity"),
        enforce_invertibility=_bool(sx["enforce_invertibility"], "models.sarimax.enforce_invertibility"),
        maxiter=_positive_int(sx["maxiter"], "models.sarimax.maxiter"),
        train_days=None if sx["train_days"] is None else _positive_int(sx["train_days"], "models.sarimax.train_days"),
        time_check_series=_positive_int(tc["n_series"], "models.sarimax.time_check.n_series"),
        time_budget_seconds=_positive_float(tc["budget_seconds"], "models.sarimax.time_check.budget_seconds"),
        reduced_train_days=_positive_int(tc["reduced_train_days"], "models.sarimax.time_check.reduced_train_days"),
        implausible_ratio=_positive_float(sx["implausible_ratio"], "models.sarimax.implausible_ratio"),
        fallback=fallback,
        n_jobs=_n_jobs(sx["n_jobs"], "models.sarimax.n_jobs"),
    )
    if sarimax.implausible_ratio <= 1:
        raise ConfigError("'models.sarimax.implausible_ratio' must be > 1")

    rf = _mapping(raw["random_forest"], "models.random_forest")
    _exact_keys(rf, ("n_jobs", "search"), "models.random_forest")
    rs = _mapping(rf["search"], "models.random_forest.search")
    _exact_keys(rs, ("scaling", "params"), "models.random_forest.search")
    scalings = _unique_list(rs["scaling"], SCALING_OPTIONS, "models.random_forest.search.scaling")
    if not isinstance(rs["params"], list) or not rs["params"]:
        raise ConfigError("'models.random_forest.search.params' must be a non-empty list")
    rf_params = [_rf_params(e, f"models.random_forest.search.params[{i}]") for i, e in enumerate(rs["params"])]
    rf_configs = tuple(
        {"config_id": f"rf{k + 1:02d}", "scaling": sc, **pr}
        for k, (sc, pr) in enumerate((sc, pr) for sc in scalings for pr in rf_params)
    )
    if len(rf_configs) > MAX_RF_CONFIGS:
        raise ConfigError(f"Random Forest search has {len(rf_configs)} configurations; at most {MAX_RF_CONFIGS} are allowed")
    random_forest = RandomForestConfig(n_jobs=_n_jobs(rf["n_jobs"], "models.random_forest.n_jobs"), configs=rf_configs)

    xg = _mapping(raw["xgboost"], "models.xgboost")
    _exact_keys(xg, ("n_jobs", "early_stopping_rounds", "early_stopping_days", "tweedie_variance_power", "search"), "models.xgboost")
    power = xg["tweedie_variance_power"]
    if isinstance(power, bool) or not isinstance(power, (int, float)) or not 1 < float(power) < 2:
        raise ConfigError(f"'models.xgboost.tweedie_variance_power' must be in (1, 2), got {power!r}")
    xs = _mapping(xg["search"], "models.xgboost.search")
    _exact_keys(xs, ("scaling", "objective", "params"), "models.xgboost.search")
    x_scalings = _unique_list(xs["scaling"], SCALING_OPTIONS, "models.xgboost.search.scaling")
    objectives = _unique_list(xs["objective"], XGB_OBJECTIVES, "models.xgboost.search.objective")
    if not isinstance(xs["params"], list) or not xs["params"]:
        raise ConfigError("'models.xgboost.search.params' must be a non-empty list")
    x_params = [_xgb_params(e, f"models.xgboost.search.params[{i}]") for i, e in enumerate(xs["params"])]
    combos = [(sc, ob, pr) for sc in x_scalings for ob in objectives for pr in x_params]
    xgb_configs = tuple(
        {"config_id": f"xgb{k + 1:02d}", "scaling": sc, "objective": ob, **pr} for k, (sc, ob, pr) in enumerate(combos)
    )
    if len(xgb_configs) > MAX_XGB_CONFIGS:
        raise ConfigError(f"XGBoost search has {len(xgb_configs)} configurations; at most {MAX_XGB_CONFIGS} are allowed")
    xgboost = XGBoostConfig(
        n_jobs=_n_jobs(xg["n_jobs"], "models.xgboost.n_jobs"),
        early_stopping_rounds=_positive_int(xg["early_stopping_rounds"], "models.xgboost.early_stopping_rounds"),
        early_stopping_days=_positive_int(xg["early_stopping_days"], "models.xgboost.early_stopping_days"),
        tweedie_variance_power=float(power),
        configs=xgb_configs,
    )
    if any(xgboost.early_stopping_rounds >= c["max_rounds"] for c in xgb_configs):
        raise ConfigError("'models.xgboost.early_stopping_rounds' must be smaller than every max_rounds")

    en = _mapping(raw["ensemble"], "models.ensemble")
    _exact_keys(en, ("members",), "models.ensemble")
    members = _unique_list(en["members"], TUNED_NAMES, "models.ensemble.members")
    if len(members) < 2:
        raise ConfigError("'models.ensemble.members' needs at least 2 models")
    return ModelsConfig(
        seasonal_naive=seasonal_naive,
        weekday_mean_4=weekday_mean_4,
        sarimax=sarimax,
        random_forest=random_forest,
        xgboost=xgboost,
        ensemble=EnsembleConfig(members=members),
    )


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
        actuals=_parse_actuals(_section(m, "actuals")),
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
    if data.m5.actuals.days != h:
        raise ConfigError(f"'data.m5.actuals.days' ({data.m5.actuals.days}) must equal 'forecast.horizon_days' ({h})")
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
    _exact_keys(
        fe,
        ("weekly_lags", "weekly_lag_step_days", "annual_lag_days", "rolling", "price_trailing_days", "series_scale_days"),
        "features",
    )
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
        series_scale_days=_positive_int(fe["series_scale_days"], "features.series_scale_days"),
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
    _exact_keys(
        ev,
        ("selection", "bias_flag_threshold", "reporting_windows_open_for", "frozen_selection_file", "frozen_tag",
         "leakage_check_windows", "bootstrap", "importance", "diagnostics", "outputs"),
        "evaluation",
    )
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
    frozen_path = Path(str(ev["frozen_selection_file"]))
    if root is not None and not frozen_path.is_absolute():
        frozen_path = root / frozen_path
    tag = ev["frozen_tag"]
    if not isinstance(tag, str) or not tag or any(ch.isspace() for ch in tag):
        raise ConfigError(f"'evaluation.frozen_tag' must be a git tag name, got {tag!r}")
    leak_windows = _int_tuple(ev["leakage_check_windows"], "evaluation.leakage_check_windows")
    if not leak_windows or not set(leak_windows) <= set(tuning):
        raise ConfigError("'evaluation.leakage_check_windows' must be a non-empty subset of the tuning windows")
    bs = _section(ev, "bootstrap")
    _exact_keys(bs, ("n_resamples", "confidence"), "evaluation.bootstrap")
    conf = bs["confidence"]
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 < float(conf) < 1:
        raise ConfigError(f"'evaluation.bootstrap.confidence' must be in (0, 1), got {conf!r}")
    imp = _section(ev, "importance")
    _exact_keys(imp, ("n_repeats",), "evaluation.importance")
    diag = _section(ev, "diagnostics")
    _exact_keys(diag, ("recent_scale_days",), "evaluation.diagnostics")
    evaluation = EvaluationConfig(
        selection=selection,
        bias_flag_threshold=float(bias_thr),
        reporting_windows_open_for=open_for,
        frozen_selection_file=frozen_path,
        frozen_tag=tag,
        leakage_check_windows=leak_windows,
        bootstrap_resamples=_positive_int(bs["n_resamples"], "evaluation.bootstrap.n_resamples"),
        bootstrap_confidence=float(conf),
        importance_repeats=_positive_int(imp["n_repeats"], "evaluation.importance.n_repeats"),
        recent_scale_days=_positive_int(diag["recent_scale_days"], "evaluation.diagnostics.recent_scale_days"),
        outputs=dict(outputs),
    )

    rolling, uncertainty, shift_warning, inventory, export = _parse_phase4(raw, root, forecast)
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
        rolling=rolling,
        uncertainty=uncertainty,
        shift_warning=shift_warning,
        inventory=inventory,
        export=export,
        live_check=_parse_live_check(_section(raw, "live_check"), root),
        bulk_upload=_parse_bulk_upload(_section(raw, "bulk_upload"), root, _section(raw, "forecast")),
    )


def _parse_live_check(raw: dict[str, Any], root: Path | None) -> LiveCheckConfig:
    where = "live_check"
    _exact_keys(raw, ("baseline_file", "baseline_sha256", "frozen_tag", "secondary_exclude_dates", "web_file", "context_lag_weeks", "outputs"), where)
    sha = raw["baseline_sha256"]
    if sha is not None and (not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
        raise ConfigError(f"'{where}.baseline_sha256' must be null or 64 lowercase hex characters, got {sha!r}")
    tag = raw["frozen_tag"]
    if not isinstance(tag, str) or not tag or any(c.isspace() for c in tag):
        raise ConfigError(f"'{where}.frozen_tag' must be a git tag name, got {tag!r}")
    dates = _str_tuple(raw["secondary_exclude_dates"], f"{where}.secondary_exclude_dates")
    for value in dates:
        try:
            import datetime as _dt

            _dt.date.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"'{where}.secondary_exclude_dates' must hold YYYY-MM-DD dates, got {value!r}") from exc
    web_file = raw["web_file"]
    if not isinstance(web_file, str) or not web_file.endswith(".json") or "/" in web_file:
        raise ConfigError(f"'{where}.web_file' must be a plain .json file name, got {web_file!r}")
    outputs = _mapping(raw["outputs"], f"{where}.outputs")
    _exact_keys(outputs, ("metrics", "report", "context"), f"{where}.outputs")
    lags = _int_tuple(raw["context_lag_weeks"], f"{where}.context_lag_weeks")
    if not lags or any(x <= 0 for x in lags) or len(set(lags)) != len(lags):
        raise ConfigError(f"'{where}.context_lag_weeks' must be distinct positive whole weeks, got {list(lags)}")
    return LiveCheckConfig(
        baseline_file=_resolve(raw["baseline_file"], root, f"{where}.baseline_file"),
        baseline_sha256=sha,
        frozen_tag=tag,
        secondary_exclude_dates=dates,
        web_file=web_file,
        context_lag_weeks=lags,
        outputs={k: str(v) for k, v in outputs.items()},
    )


def _parse_bulk_upload(raw: dict[str, Any], root: Path | None, forecast: dict[str, Any]) -> BulkUploadConfig:
    where = "bulk_upload"
    ints = ("min_history_days", "min_train_days", "origin_step_days", "max_origins", "recent_days",
            "min_error_samples", "max_file_mb", "max_products", "page_size")
    _exact_keys(raw, ("web_file", "cases_file", *ints), where)
    web_file = raw["web_file"]
    if not isinstance(web_file, str) or not web_file.endswith(".json") or "/" in web_file:
        raise ConfigError(f"'{where}.web_file' must be a plain .json file name, got {web_file!r}")
    values = {k: _positive_int(raw[k], f"{where}.{k}") for k in ints}
    need = values["min_train_days"] + int(forecast["horizon_days"])
    if values["min_history_days"] < need:
        raise ConfigError(f"'{where}.min_history_days' must be at least min_train_days + horizon_days = {need}")
    return BulkUploadConfig(web_file=web_file, cases_file=_resolve(raw["cases_file"], root, f"{where}.cases_file"), **values)


def _prob(value: Any, name: str, low: float = 0.0, high: float = 1.0) -> float:
    """A number strictly between low and high."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low < float(value) < high:
        raise ConfigError(f"'{name}' must be a number in ({low}, {high}), got {value!r}")
    return float(value)


def _prob_tuple(values: Any, name: str, low: float = 0.0, high: float = 1.0) -> tuple[float, ...]:
    if not isinstance(values, list) or not values:
        raise ConfigError(f"'{name}' must be a non-empty list")
    out = tuple(_prob(v, name, low, high) for v in values)
    if list(out) != sorted(set(out)):
        raise ConfigError(f"'{name}' must be strictly increasing, got {values!r}")
    return out


def _resolve(value: Any, root: Path | None, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"'{name}' must be a path")
    path = Path(value)
    return root / path if root is not None and not path.is_absolute() else path


def _parse_phase4(raw: dict[str, Any], root: Path | None, forecast: ForecastConfig) -> tuple[
        RollingOriginsConfig, UncertaintyConfig, ShiftWarningConfig, InventoryConfig, ExportConfig]:
    H = forecast.horizon_days
    ro = _section(raw, "rolling")
    _exact_keys(ro, ("step_days", "leakage_check_origins", "time_budget_seconds"), "rolling")
    rolling = RollingOriginsConfig(
        step_days=_positive_int(ro["step_days"], "rolling.step_days"),
        leakage_check_origins=_int_tuple(ro["leakage_check_origins"], "rolling.leakage_check_origins"),
        time_budget_seconds=_positive_int(ro["time_budget_seconds"], "rolling.time_budget_seconds"),
    )

    un = _section(raw, "uncertainty")
    _exact_keys(un, ("scale_days", "scale_lag_days", "min_scale", "calibration_end", "interval_levels", "pool_by",
                     "quantile_grid", "frozen_rules_file", "frozen_tag"), "uncertainty")
    min_scale = un["min_scale"]
    if isinstance(min_scale, bool) or not isinstance(min_scale, (int, float)) or float(min_scale) <= 0:
        raise ConfigError(f"'uncertainty.min_scale' must be a positive number, got {min_scale!r}")
    try:
        import datetime as _dt

        _dt.date.fromisoformat(str(un["calibration_end"]))
    except ValueError as exc:
        raise ConfigError(f"'uncertainty.calibration_end' must be an ISO date, got {un['calibration_end']!r}") from exc
    tag = un["frozen_tag"]
    if not isinstance(tag, str) or not tag or any(ch.isspace() for ch in tag):
        raise ConfigError(f"'uncertainty.frozen_tag' must be a git tag name, got {tag!r}")
    uncertainty = UncertaintyConfig(
        scale_days=_positive_int(un["scale_days"], "uncertainty.scale_days"),
        scale_lag_days=_positive_int(un["scale_lag_days"], "uncertainty.scale_lag_days"),
        min_scale=float(min_scale),
        calibration_end=str(un["calibration_end"]),
        interval_levels=_prob_tuple(un["interval_levels"], "uncertainty.interval_levels"),
        pool_by=_choice(un["pool_by"], SUPPORTED_POOL_BY, "uncertainty.pool_by"),
        quantile_grid=_prob_tuple(un["quantile_grid"], "uncertainty.quantile_grid"),
        frozen_rules_file=_resolve(un["frozen_rules_file"], root, "uncertainty.frozen_rules_file"),
        frozen_tag=tag,
    )
    needed = {p for pair in uncertainty.interval_probs().values() for p in pair}
    if not needed <= set(uncertainty.quantile_grid):
        raise ConfigError(f"'uncertainty.quantile_grid' must contain the interval bounds {sorted(needed)}")

    sw = _section(raw, "shift_warning")
    _exact_keys(sw, ("recent_days", "reference_days", "smoothing_units", "target_fire_rate"), "shift_warning")
    smooth = sw["smoothing_units"]
    if isinstance(smooth, bool) or not isinstance(smooth, (int, float)) or float(smooth) <= 0:
        raise ConfigError(f"'shift_warning.smoothing_units' must be a positive number, got {smooth!r}")
    shift_warning = ShiftWarningConfig(
        recent_days=_positive_int(sw["recent_days"], "shift_warning.recent_days"),
        reference_days=_positive_int(sw["reference_days"], "shift_warning.reference_days"),
        smoothing_units=float(smooth),
        target_fire_rate=_prob(sw["target_fire_rate"], "shift_warning.target_fire_rate"),
    )

    inv = _section(raw, "inventory")
    _exact_keys(inv, ("service_level", "default_lead_time_days", "review_period_days", "max_protection_days",
                      "uncertainty_source", "holding_cost_rate_per_year", "lost_sale_cost_rate", "initial_stock_days",
                      "initial_stock_lookback_days", "rounding_tolerance", "service_levels_compared",
                      "lead_times_compared", "lost_sale_cost_rates_compared", "outputs"), "inventory")
    service_level = _prob(inv["service_level"], "inventory.service_level", 0.5, 1.0)
    levels = _prob_tuple(inv["service_levels_compared"], "inventory.service_levels_compared", 0.5, 1.0)
    review = _positive_int(inv["review_period_days"], "inventory.review_period_days")
    max_prot = _positive_int(inv["max_protection_days"], "inventory.max_protection_days")
    if max_prot > H:
        raise ConfigError(f"'inventory.max_protection_days' ({max_prot}) may not exceed the {H}-day forecast horizon")
    lead = _non_negative_int(inv["default_lead_time_days"], "inventory.default_lead_time_days")
    leads = tuple(_non_negative_int(v, "inventory.lead_times_compared") for v in inv["lead_times_compared"])
    for lt in (lead, *leads):
        if lt + review > max_prot:
            raise ConfigError(f"Lead time {lt} + review period {review} exceeds max_protection_days {max_prot}")
    outputs = inv["outputs"]
    if not isinstance(outputs, dict):
        raise ConfigError("'inventory.outputs' must map names to file names")
    _exact_keys(outputs, INVENTORY_OUTPUT_KEYS, "inventory.outputs")
    tol = inv["rounding_tolerance"]
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 <= float(tol) < 1e-3:
        raise ConfigError(f"'inventory.rounding_tolerance' must be in [0, 0.001), got {tol!r}")
    inventory = InventoryConfig(
        service_level=service_level,
        default_lead_time_days=lead,
        review_period_days=review,
        max_protection_days=max_prot,
        uncertainty_source=_choice(inv["uncertainty_source"], SUPPORTED_UNCERTAINTY_SOURCES, "inventory.uncertainty_source"),
        holding_cost_rate_per_year=_prob(inv["holding_cost_rate_per_year"], "inventory.holding_cost_rate_per_year"),
        lost_sale_cost_rate=_prob(inv["lost_sale_cost_rate"], "inventory.lost_sale_cost_rate", 0.0, 10.0),
        initial_stock_days=_positive_int(inv["initial_stock_days"], "inventory.initial_stock_days"),
        initial_stock_lookback_days=_positive_int(inv["initial_stock_lookback_days"], "inventory.initial_stock_lookback_days"),
        rounding_tolerance=float(tol),
        service_levels_compared=levels,
        lead_times_compared=leads,
        lost_sale_cost_rates_compared=_prob_tuple(inv["lost_sale_cost_rates_compared"],
                                                  "inventory.lost_sale_cost_rates_compared", 0.0, 10.0),
        outputs=dict(outputs),
    )
    if service_level not in levels:
        raise ConfigError("'inventory.service_level' must be one of 'inventory.service_levels_compared'")
    if not set(levels) <= set(uncertainty.quantile_grid):
        raise ConfigError("'uncertainty.quantile_grid' must contain every compared service level")
    if lead not in leads:
        raise ConfigError("'inventory.default_lead_time_days' must be one of 'inventory.lead_times_compared'")

    ex = _section(raw, "export")
    _exact_keys(ex, ("dir", "schema_file", "schema_version", "history_days", "browser_lead_time_days", "decimals",
                     "status_bound_level"), "export")
    blt = ex["browser_lead_time_days"]
    if not isinstance(blt, list) or len(blt) != 2:
        raise ConfigError("'export.browser_lead_time_days' must be [min, max]")
    lo_lt, hi_lt = (_positive_int(v, "export.browser_lead_time_days") for v in blt)
    if lo_lt > hi_lt or hi_lt + review > max_prot:
        raise ConfigError(f"'export.browser_lead_time_days' must be increasing and max + review <= {max_prot}")
    version = ex["schema_version"]
    if not isinstance(version, str) or len(version.split(".")) != 3:
        raise ConfigError(f"'export.schema_version' must look like 1.0.0, got {version!r}")
    export = ExportConfig(
        dir=_resolve(ex["dir"], root, "export.dir"),
        schema_file=_resolve(ex["schema_file"], root, "export.schema_file"),
        schema_version=version,
        history_days=_positive_int(ex["history_days"], "export.history_days"),
        browser_lead_time_days=(lo_lt, hi_lt),
        decimals=_positive_int(ex["decimals"], "export.decimals"),
        status_bound_level=_prob(ex["status_bound_level"], "export.status_bound_level"),
    )
    if export.status_bound_level not in inventory.service_levels_compared:
        raise ConfigError("'export.status_bound_level' must be one of 'inventory.service_levels_compared' "
                          "(its cumulative quantiles are exported)")
    return rolling, uncertainty, shift_warning, inventory, export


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
