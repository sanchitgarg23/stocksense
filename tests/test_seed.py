"""Tests for reproducible seeding."""

from __future__ import annotations

import random

import numpy as np
import pytest

from stocksense.seed import set_global_seed


def test_same_seed_gives_same_draws() -> None:
    rng_a = set_global_seed(42)
    a = (random.random(), np.random.rand(), rng_a.random())
    rng_b = set_global_seed(42)
    b = (random.random(), np.random.rand(), rng_b.random())
    assert a == b


def test_different_seeds_differ() -> None:
    assert set_global_seed(1).random() != set_global_seed(2).random()


def test_negative_seed_rejected() -> None:
    with pytest.raises(ValueError):
        set_global_seed(-1)
