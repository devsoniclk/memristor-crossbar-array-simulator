"""Stochastic variation models: Device-to-Device (D2D), Cycle-to-Cycle (C2C), and drift."""

from __future__ import annotations

import numpy as np


def apply_d2d_variations(
    conductance_matrix: np.ndarray,
    sigma_d2d: float = 0.05,
    seed: int | None = None,
) -> np.ndarray:
    """Apply log-normal spatial device-to-device conductance mismatch.

    Args:
        conductance_matrix: Nominal conductance values in Siemens.
        sigma_d2d: Relative standard deviation of log-normal variation.
        seed: Random generator seed for reproducibility.

    Returns:
        Perturbed conductance matrix.
    """
    if sigma_d2d <= 0.0:
        return conductance_matrix.copy()

    rng = np.random.default_rng(seed)
    multiplier = np.exp(rng.normal(0.0, sigma_d2d, size=conductance_matrix.shape))
    return np.maximum(conductance_matrix * multiplier, 1e-12)


def apply_c2c_variations(
    conductance_matrix: np.ndarray,
    sigma_c2c: float = 0.02,
    seed: int | None = None,
) -> np.ndarray:
    """Apply temporal Gaussian cycle-to-cycle read/programming noise.

    Args:
        conductance_matrix: Conductance matrix in Siemens.
        sigma_c2c: Relative standard deviation of Gaussian fluctuation.
        seed: Random generator seed.

    Returns:
        Fluctuated conductance matrix.
    """
    if sigma_c2c <= 0.0:
        return conductance_matrix.copy()

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma_c2c, size=conductance_matrix.shape)
    return np.maximum(conductance_matrix * (1.0 + noise), 1e-12)


def apply_retention_drift(
    conductance_matrix: np.ndarray,
    time_seconds: float,
    drift_exponent: float = 0.08,
    t0_seconds: float = 1.0,
) -> np.ndarray:
    """Apply temporal structural relaxation conductance drift: G(t) = G_0 * (t / t0)^(-v).

    Args:
        conductance_matrix: Initial conductance matrix at t0.
        time_seconds: Elapsed time since programming in seconds.
        drift_exponent: Structural relaxation exponent (typically 0.05 - 0.12).
        t0_seconds: Reference initial time in seconds.

    Returns:
        Drifted conductance matrix.
    """
    if time_seconds <= t0_seconds or drift_exponent <= 0.0:
        return conductance_matrix.copy()

    decay_factor = (time_seconds / t0_seconds) ** (-drift_exponent)
    return np.maximum(conductance_matrix * decay_factor, 1e-12)
