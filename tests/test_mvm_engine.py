"""Tests for hardware-aware analog Matrix-Vector Multiplication (MVM) engine."""

import numpy as np
import pytest

from memristor_crossbar.mvm import AnalogMVMEngine, DifferentialMapping
from memristor_crossbar.solver import KirchhoffNodalSolver


def test_differential_weight_mapping() -> None:
    mapping = DifferentialMapping(g_on=1e-4, g_off=1e-6, w_max=2.0)
    w_original = np.array([[-1.5, 0.0, 1.2], [0.5, -2.0, 0.0]])
    g_pos, g_neg = mapping.map_weights(w_original)

    # Check bounds
    assert np.all(g_pos >= mapping.g_off - 1e-12)
    assert np.all(g_pos <= mapping.g_on + 1e-12)
    assert np.all(g_neg >= mapping.g_off - 1e-12)
    assert np.all(g_neg <= mapping.g_on + 1e-12)

    # Reconstruct
    w_recon = mapping.reconstruct_weights(g_pos, g_neg)
    np.testing.assert_allclose(w_recon, w_original, rtol=1e-5)


def test_ideal_mvm_precision() -> None:
    # Ideal crossbar with zero line resistance must have < 0.1% error and correlation > 0.999
    m, n = 8, 8
    rng = np.random.default_rng(42)
    weights = rng.uniform(-1.0, 1.0, size=(m, n))
    inputs = rng.uniform(0.0, 1.0, size=m)

    solver = KirchhoffNodalSolver(r_row=0.0, r_col=0.0)
    engine = AnalogMVMEngine(solver=solver, dac_bits=None, adc_bits=None)
    _y_est, metrics = engine.compute_mvm(weights, inputs)

    assert metrics.relative_error < 1e-3
    assert metrics.pearson_r > 0.999
    assert metrics.snr_db > 60.0


def test_mvm_quantization_effects() -> None:
    m, n = 8, 8
    rng = np.random.default_rng(42)
    weights = rng.uniform(-1.0, 1.0, size=(m, n))
    inputs = rng.uniform(0.0, 1.0, size=m)

    # Coarse 3-bit DAC and 4-bit ADC
    solver = KirchhoffNodalSolver(r_row=0.0, r_col=0.0)
    engine_coarse = AnalogMVMEngine(solver=solver, dac_bits=3, adc_bits=4)
    _y_coarse, metrics_coarse = engine_coarse.compute_mvm(weights, inputs)

    # Fine 8-bit DAC and 8-bit ADC
    engine_fine = AnalogMVMEngine(solver=solver, dac_bits=8, adc_bits=8)
    _y_fine, metrics_fine = engine_fine.compute_mvm(weights, inputs)

    # Finer quantization must yield lower error and higher SNR
    assert metrics_fine.relative_error < metrics_coarse.relative_error
    assert metrics_fine.snr_db > metrics_coarse.snr_db


def test_thermal_noise_injection() -> None:
    m, n = 4, 4
    weights = np.ones((m, n))
    inputs = np.ones(m)

    solver = KirchhoffNodalSolver(r_row=0.0, r_col=0.0)
    engine_noisy = AnalogMVMEngine(solver=solver, enable_noise=True)

    y_1, _ = engine_noisy.compute_mvm(weights, inputs)
    y_2, _ = engine_noisy.compute_mvm(weights, inputs)

    # Repeated runs with thermal noise must not be bitwise identical
    assert not np.array_equal(y_1, y_2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"g_on": 1e-6, "g_off": 1e-6},  # zero window: kappa = 0 gives NaN outputs
        {"g_on": 1e-6, "g_off": 1e-4},  # LRS below HRS
        {"g_on": 1e-4, "g_off": 0.0},
        {"g_on": 1e-4, "g_off": -1e-6},  # negative conductance
        {"w_max": 0.0},
        {"w_max": -1.0},
        {"g_on": float("nan")},
    ],
)
def test_differential_mapping_rejects_nonphysical_ranges(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        DifferentialMapping(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dac_bits": 0},  # zero levels: every input became NaN
        {"adc_bits": 0},
        {"dac_bits": -1},  # negative levels: every input became zero
        {"adc_bits": 2.5},
        {"v_read": 0.0},  # division by v_read gave NaN outputs
        {"v_read": -0.2},  # negative full scale silently disabled the ADC
        {"v_read": float("nan")},
    ],
)
def test_mvm_engine_rejects_invalid_converter_settings(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        AnalogMVMEngine(**kwargs)


def test_mvm_engine_accepts_whole_number_bits() -> None:
    # JSON clients may send 8.0; numpy callers may pass np.int64.
    engine = AnalogMVMEngine(dac_bits=np.int64(4), adc_bits=8.0)
    assert engine.dac_bits == 4
    assert engine.adc_bits == 8
    assert AnalogMVMEngine(dac_bits=None, adc_bits=None).dac_bits is None


def test_compute_mvm_accepts_nested_list_weights() -> None:
    weights = [[0.5, -0.25], [-0.75, 1.0]]
    inputs = [1.0, 0.5]
    engine = AnalogMVMEngine(solver=KirchhoffNodalSolver(r_row=0.0, r_col=0.0))
    y_list, _ = engine.compute_mvm(weights, inputs)
    y_array, _ = engine.compute_mvm(np.array(weights), np.array(inputs))
    np.testing.assert_allclose(y_list, y_array)
    np.testing.assert_allclose(y_list, np.dot(inputs, weights), rtol=1e-6)


def test_compute_mvm_rejects_non_matrix_weights() -> None:
    engine = AnalogMVMEngine()
    with pytest.raises(ValueError, match="2-D matrix"):
        engine.compute_mvm(np.array([0.5, -0.5]), np.array([1.0, 1.0]))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_compute_mvm_rejects_non_finite_inputs(bad: float) -> None:
    engine = AnalogMVMEngine(solver=KirchhoffNodalSolver(r_row=1.0, r_col=1.0))
    with pytest.raises(ValueError, match="inputs must be finite"):
        engine.compute_mvm(np.ones((2, 2)), [bad, 0.5])
