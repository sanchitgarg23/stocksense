"""Global seeding so every run is reproducible."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed Python's and NumPy's global RNGs and return a seeded Generator.

    Models must also receive the seed explicitly (e.g. XGBoost ``random_state``);
    this function does not reach into library-specific RNGs.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
