"""Tests for top-level CrossbarArray system container."""

import numpy as np

from memristor_crossbar.simulator import CrossbarArray


def test_crossbar_initialization() -> None:
    array = CrossbarArray(num_rows=4, num_cols=4, device_model="vteam")
    assert array.num_rows == 4
    assert array.num_cols == 4
    assert array.conductances.shape == (4, 4)
    assert array.resistances.shape == (4, 4)


def test_crossbar_pulse_step() -> None:
    array = CrossbarArray(num_rows=4, num_cols=4, device_model="linear_drift")
    r_before = array.devices[0][0].get_resistance()
    curr, _state = array.step_device(row=0, col=0, voltage=2.0, dt=1e-4)
    assert curr > 0
    assert array.devices[0][0].get_resistance() <= r_before


def test_crossbar_variations() -> None:
    array = CrossbarArray(num_rows=4, num_cols=4)
    g_init = array.conductances.copy()
    g_varied = array.apply_variations(sigma_d2d=0.08, sigma_c2c=0.03, seed=42)

    assert g_varied.shape == (4, 4)
    assert not np.array_equal(g_init, g_varied)


def test_crossbar_mvm_execution() -> None:
    array = CrossbarArray(num_rows=4, num_cols=4, r_row=0.5, r_col=0.5)
    rng = np.random.default_rng(10)
    w = rng.uniform(-1.0, 1.0, size=(4, 4))
    x = rng.uniform(0.0, 1.0, size=4)

    y_est, metrics = array.compute_mvm(w, x)
    assert y_est.shape == (4,)
    assert metrics.pearson_r > 0.8
