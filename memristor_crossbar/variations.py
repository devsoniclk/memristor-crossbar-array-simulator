"""Stochastic variation models: Device-to-Device (D2D), Cycle-to-Cycle (C2C), and drift."""

from __future__ import annotations

import numpy as np


def _check_non_negative(name: str, value: float) -> float:
    """Return ``value`` as a float, or raise if it is negative or not finite."""
    value = float(value)
    if not (np.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be a finite number >= 0, got {value}")
    return value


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
    sigma_d2d = _check_non_negative("sigma_d2d", sigma_d2d)
    if sigma_d2d == 0.0:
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
    sigma_c2c = _check_non_negative("sigma_c2c", sigma_c2c)
    if sigma_c2c == 0.0:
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
    drift_exponent = _check_non_negative("drift_exponent", drift_exponent)
    t0_seconds = float(t0_seconds)
    if not (np.isfinite(t0_seconds) and t0_seconds > 0.0):
        raise ValueError(f"t0_seconds must be a finite time > 0, got {t0_seconds}")
    time_seconds = float(time_seconds)
    if not np.isfinite(time_seconds):
        raise ValueError(f"time_seconds must be finite, got {time_seconds}")

    if time_seconds <= t0_seconds or drift_exponent == 0.0:
        return conductance_matrix.copy()

    decay_factor = (time_seconds / t0_seconds) ** (-drift_exponent)
    return np.maximum(conductance_matrix * decay_factor, 1e-12)
