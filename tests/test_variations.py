"""Tests for the D2D, C2C and retention drift variation models."""

import numpy as np
import pytest

from memristor_crossbar.simulator import CrossbarArray
from memristor_crossbar.variations import (
    apply_c2c_variations,
    apply_d2d_variations,
    apply_retention_drift,
)

G = np.full((3, 3), 1e-5)


@pytest.mark.parametrize("func", [apply_d2d_variations, apply_c2c_variations])
@pytest.mark.parametrize("sigma", [-0.05, float("nan"), float("inf")])
def test_variations_reject_negative_or_non_finite_sigma(func, sigma: float) -> None:
    with pytest.raises(ValueError, match="sigma"):
        func(G, sigma, seed=1)


@pytest.mark.parametrize("func", [apply_d2d_variations, apply_c2c_variations])
def test_zero_sigma_still_means_no_variation(func) -> None:
    np.testing.assert_array_equal(func(G, 0.0, seed=1), G)


@pytest.mark.parametrize("exponent", [-0.1, float("nan")])
def test_retention_drift_rejects_negative_or_non_finite_exponent(exponent: float) -> None:
    with pytest.raises(ValueError, match="drift_exponent"):
        apply_retention_drift(G, time_seconds=100.0, drift_exponent=exponent)


@pytest.mark.parametrize("t0", [0.0, -1.0, float("inf")])
def test_retention_drift_rejects_non_positive_reference_time(t0: float) -> None:
    with pytest.raises(ValueError, match="t0_seconds"):
        apply_retention_drift(G, time_seconds=100.0, t0_seconds=t0)


def test_retention_drift_rejects_non_finite_time() -> None:
    with pytest.raises(ValueError, match="time_seconds"):
        apply_retention_drift(G, time_seconds=float("nan"))


def test_crossbar_apply_variations_rejects_negative_sigma() -> None:
    array = CrossbarArray(num_rows=2, num_cols=2)
    with pytest.raises(ValueError, match="sigma_d2d"):
        array.apply_variations(sigma_d2d=-0.5, seed=1)
