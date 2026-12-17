"""Typed loading and validation of config.yaml.

Validation enforces the project's leakage rule for the direct forecasting
strategy: every feature must be known at the forecast origin, so lags and
the rolling-window shift must be at least the forecast horizon.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_STRATEGIES = ("direct",)
SUPPORTED_ROLLING_STATS = ("mean", "std", "min", "max", "median")
SUPPORTED_METRICS = ("mae", "rmse", "wape", "mase", "bias")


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


@dataclass(frozen=True)
class DataConfig:
    date_col: str
    series_id_cols: tuple[str, ...]
    target_col: str
    freq: str
    m5: M5Config


@dataclass(frozen=True)
class ForecastConfig:
    horizon_days: int
    strategy: str


@dataclass(frozen=True)
class RollingConfig:
    shift_days: int
    windows_days: tuple[int, ...]
    stats: tuple[str, ...]


@dataclass(frozen=True)
class FeaturesConfig:
    lags_days: tuple[int, ...]
    rolling: RollingConfig
    calendar: tuple[str, ...]


@dataclass(frozen=True)
class BacktestConfig:
    n_folds: int
    step_days: int
    min_train_days: int


@dataclass(frozen=True)
class MetricsConfig:
    primary: str
    report: tuple[str, ...]
    mase_season_length_days: int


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
    backtest: BacktestConfig
    models: dict[str, Any]
    metrics: MetricsConfig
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
    path_keys = ("raw_dir", "interim_dir", "processed_dir", "models_dir", "reports_dir", "web_data_dir")
    resolved: dict[str, Path] = {}
    for key in path_keys:
        path = Path(_require(pa, key, "paths"))
        resolved[key] = (root / path) if (root is not None and not path.is_absolute()) else path
    paths = PathsConfig(**resolved)

    d = _section(raw, "data")
    m = _section(d, "m5")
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
    )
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
    forecast = ForecastConfig(
        horizon_days=_positive_int(_require(f, "horizon_days", "forecast"), "forecast.horizon_days"),
        strategy=str(_require(f, "strategy", "forecast")),
    )
    if forecast.strategy not in SUPPORTED_STRATEGIES:
        raise ConfigError(
            f"'forecast.strategy' must be one of {SUPPORTED_STRATEGIES}, got {forecast.strategy!r}"
        )

    fe = _section(raw, "features")
    r = _section(fe, "rolling")
    rolling = RollingConfig(
        shift_days=_positive_int(_require(r, "shift_days", "features.rolling"), "features.rolling.shift_days"),
        windows_days=_int_tuple(_require(r, "windows_days", "features.rolling"), "features.rolling.windows_days"),
        stats=_str_tuple(_require(r, "stats", "features.rolling"), "features.rolling.stats"),
    )
    unknown_stats = set(rolling.stats) - set(SUPPORTED_ROLLING_STATS)
    if unknown_stats:
        raise ConfigError(f"Unsupported rolling stats: {sorted(unknown_stats)}")
    features = FeaturesConfig(
        lags_days=_int_tuple(_require(fe, "lags_days", "features"), "features.lags_days"),
        rolling=rolling,
        calendar=_str_tuple(_require(fe, "calendar", "features"), "features.calendar"),
    )

    # Leakage guard: with a direct strategy, a feature for target day
    # origin + h (1 <= h <= horizon) must use only data <= origin. A lag of k
    # days reaches origin + h - k, which is <= origin for all h only if
    # k >= horizon. The same holds for the rolling-window shift.
    h = forecast.horizon_days
    short_lags = [lag for lag in features.lags_days if lag < h]
    if short_lags:
        raise ConfigError(
            f"Leakage: lags {short_lags} are shorter than forecast.horizon_days={h}. "
            "With the direct strategy every lag must be >= the horizon."
        )
    if rolling.shift_days < h:
        raise ConfigError(
            f"Leakage: features.rolling.shift_days={rolling.shift_days} is shorter than "
            f"forecast.horizon_days={h}."
        )

    b = _section(raw, "backtest")
    backtest = BacktestConfig(
        n_folds=_positive_int(_require(b, "n_folds", "backtest"), "backtest.n_folds"),
        step_days=_positive_int(_require(b, "step_days", "backtest"), "backtest.step_days"),
        min_train_days=_positive_int(_require(b, "min_train_days", "backtest"), "backtest.min_train_days"),
    )
    if backtest.min_train_days <= max(features.lags_days):
        raise ConfigError(
            f"'backtest.min_train_days'={backtest.min_train_days} must exceed the longest "
            f"lag ({max(features.lags_days)}) so the first fold has usable features."
        )

    models = _section(raw, "models")

    mt = _section(raw, "metrics")
    metrics = MetricsConfig(
        primary=str(_require(mt, "primary", "metrics")),
        report=_str_tuple(_require(mt, "report", "metrics"), "metrics.report"),
        mase_season_length_days=_positive_int(
            _require(mt, "mase_season_length_days", "metrics"), "metrics.mase_season_length_days"
        ),
    )
    unknown_metrics = set(metrics.report) - set(SUPPORTED_METRICS)
    if unknown_metrics:
        raise ConfigError(f"Unsupported metrics: {sorted(unknown_metrics)}")
    if metrics.primary not in metrics.report:
        raise ConfigError(f"'metrics.primary'={metrics.primary!r} must be listed in 'metrics.report'")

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
        uncertainty_source=str(_require(inv, "uncertainty_source", "inventory")),
    )

    return Config(
        project=project,
        paths=paths,
        data=data,
        forecast=forecast,
        features=features,
        backtest=backtest,
        models=models,
        metrics=metrics,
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
        f"lags={list(cfg.features.lags_days)}, seed={cfg.project.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
