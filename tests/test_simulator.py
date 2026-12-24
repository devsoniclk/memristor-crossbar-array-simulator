"""Tests for top-level CrossbarArray system container."""

import numpy as np
import pytest

from memristor_crossbar.devices import LinearIonDriftModel, StanfordPKUModel, VTEAMModel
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


def test_crossbar_variations_d2d_and_c2c_are_independent() -> None:
    # With a fixed seed, the D2D and C2C draws must not reuse the same random numbers.
    base = CrossbarArray(num_rows=20, num_cols=20).conductances

    d2d_only = CrossbarArray(num_rows=20, num_cols=20)
    g_d2d = d2d_only.apply_variations(sigma_d2d=0.02, sigma_c2c=0.0, seed=7)

    c2c_only = CrossbarArray(num_rows=20, num_cols=20)
    g_c2c = c2c_only.apply_variations(sigma_d2d=0.0, sigma_c2c=0.02, seed=7)

    d2d_noise = np.log(g_d2d / base).ravel()
    c2c_noise = (g_c2c / base - 1.0).ravel()
    corr = np.corrcoef(d2d_noise, c2c_noise)[0, 1]
    assert abs(corr) < 0.3


def test_crossbar_variations_reproducible_with_seed() -> None:
    first = CrossbarArray(num_rows=4, num_cols=4).apply_variations(seed=11)
    second = CrossbarArray(num_rows=4, num_cols=4).apply_variations(seed=11)
    np.testing.assert_array_equal(first, second)


def test_crossbar_variations_apply_to_stanford_pku_devices() -> None:
    array = CrossbarArray(num_rows=4, num_cols=4, device_model="stanford_pku")
    g_init = array.conductances.copy()
    g_varied = array.apply_variations(sigma_d2d=0.05, sigma_c2c=0.0, seed=3)

    assert not np.allclose(g_init, g_varied)
    # A 5% log-normal spread must show up as a spread of the same order.
    log_ratio = np.log(g_varied / g_init)
    assert np.std(log_ratio) > 0.01
    assert np.max(np.abs(log_ratio)) < 0.3


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("vteam", VTEAMModel),
        ("linear_drift", LinearIonDriftModel),
        ("Stanford-PKU", StanfordPKUModel),
        ("stanford_pku", StanfordPKUModel),
    ],
)
def test_crossbar_device_model_names(name: str, expected: type) -> None:
    array = CrossbarArray(num_rows=2, num_cols=2, device_model=name)
    assert isinstance(array.devices[0][0], expected)


def test_crossbar_rejects_unknown_device_model() -> None:
    # A typo must not silently fall back to VTEAM devices.
    with pytest.raises(ValueError, match="Unknown device model"):
        CrossbarArray(num_rows=2, num_cols=2, device_model="vteem")
