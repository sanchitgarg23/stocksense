"""The frozen Phase 4 rules: interval quantiles, shift threshold and every inventory setting.

`make calibrate` writes them from windows 1-3 only. They are then committed and
tagged (uncertainty.frozen_tag). `make inventory` and `make export` run only
if the tag exists, the rules file is byte-identical to the tagged version, the
settings in config.yaml still equal the ones recorded in it, and the Phase 3
selection it was built on is unchanged.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

from stocksense.config import Config
from stocksense.evaluation.freeze import FrozenSelectionError, read_tagged_file


class Phase4RulesError(FrozenSelectionError):
    """The Phase 4 rules are missing, untagged, changed, or no longer match config.yaml."""


def _plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {k: _plain(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, Path):
        return obj.name
    return obj


def frozen_settings(cfg: Config) -> dict[str, Any]:
    """Every setting that decides intervals, the shift flag, orders and the simulation."""
    inv = _plain(cfg.inventory)
    inv.pop("outputs")
    unc = _plain(cfg.uncertainty)
    unc.pop("frozen_rules_file")
    return {"horizon_days": cfg.forecast.horizon_days, "closures": list(cfg.closures.month_days),
            "rolling": _plain(cfg.rolling), "uncertainty": unc, "shift_warning": _plain(cfg.shift_warning),
            "inventory": inv, "seed": cfg.project.seed}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rules(cfg: Config, rules: dict[str, Any]) -> Path:
    path = cfg.uncertainty.frozen_rules_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rules, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_verified_rules(cfg: Config) -> dict[str, Any]:
    path = cfg.uncertainty.frozen_rules_file
    try:
        rules = json.loads(read_tagged_file(path, cfg.uncertainty.frozen_tag, "Phase 4 rules file").decode())
    except FrozenSelectionError as exc:
        raise Phase4RulesError(str(exc)) from exc
    canon = lambda d: json.dumps(d, sort_keys=True)  # noqa: E731
    if canon(rules["settings"]) != canon(frozen_settings(cfg)):
        raise Phase4RulesError("Settings in config.yaml differ from the frozen Phase 4 rules. Windows 4-6 stay locked.")
    if rules["phase3_selection_sha256"] != file_sha256(cfg.evaluation.frozen_selection_file):
        raise Phase4RulesError("The Phase 3 selection changed after the Phase 4 rules were frozen.")
    return rules
