"""Additional comprehensive tests for programming algorithms, power dissipation, and drift."""

import numpy as np
import pytest

from memristor_crossbar.selectors import NonLinearSelector
from memristor_crossbar.simulator import CrossbarArray
from memristor_crossbar.variations import apply_retention_drift


def test_retention_drift_relaxation() -> None:
    g_init = np.full((4, 4), 1e-4)
    # Drift after 100 seconds
    g_drifted = apply_retention_drift(
        g_init, time_seconds=100.0, drift_exponent=0.1, t0_seconds=1.0
    )
    # Conductance must decrease over time (resistance relaxes upward)
    assert np.all(g_drifted < g_init)
    # Drift with time <= t0 should return copy
    g_no_drift = apply_retention_drift(g_init, time_seconds=0.5, t0_seconds=1.0)
    np.testing.assert_array_equal(g_no_drift, g_init)


def test_crossbar_closed_loop_programming() -> None:
    array = CrossbarArray(num_rows=2, num_cols=2, device_model="vteam")
    # Initial state is high resistance (100 kOhm -> 12.5 uS)
    target_g = 2.5e-5  # 25 uS
    programmed_g = array.program_cell(row=0, col=0, target_conductance=target_g, max_pulses=30)
    assert abs(programmed_g - target_g) <= (0.25 * target_g)


@pytest.mark.parametrize("target_g", [2e-6, 2e-5, 1e-4, 5e-4])
def test_crossbar_programming_stanford_pku(target_g: float) -> None:
    # Fixed write pulses used to slam the filament gap between its bounds.
    array = CrossbarArray(num_rows=1, num_cols=1, device_model="stanford_pku")
    programmed_g = array.program_cell(row=0, col=0, target_conductance=target_g)
    assert abs(programmed_g - target_g) <= 0.05 * target_g


def test_crossbar_matrix_programming() -> None:
    array = CrossbarArray(num_rows=2, num_cols=2, device_model="vteam")
    target_matrix = np.full((2, 2), 4e-5)
    achieved = array.program_matrix(target_matrix, tolerance=0.1)
    assert achieved.shape == (2, 2)


def test_crossbar_power_dissipation() -> None:
    array = CrossbarArray(num_rows=4, num_cols=4, r_row=1.0, r_col=1.0)
    v_in = np.array([0.5, 0.5, 0.5, 0.5])
    power_watts = array.compute_power_dissipation(v_in)
    assert power_watts > 0.0
    # Power for 4x4 array at 0.5V with conductances ~1e-5 should be on order of 10-100 uW
    assert power_watts < 1.0


def test_crossbar_read_cell_and_sneak_ratio() -> None:
    array = CrossbarArray(num_rows=4, num_cols=4, r_row=0.5, r_col=0.5)
    i_sensed, i_direct = array.read_cell(row=0, col=0, v_read=0.2, scheme="one_third")
    assert i_sensed != 0.0
    assert i_direct != 0.0

    ratio = array.compute_sneak_path_ratio(
        target_row=0, target_col=0, v_read=0.2, scheme="one_half"
    )
    assert ratio >= 0.0


def test_crossbar_invalid_bounds() -> None:
    array = CrossbarArray(num_rows=2, num_cols=2)
    with pytest.raises(IndexError):
        array.apply_voltage_pulse(row=5, col=0, voltage=1.0, dt=1e-4)

    with pytest.raises(ValueError):
        array.set_conductance_matrix(np.ones((4, 4)))

    with pytest.raises(ValueError):
        CrossbarArray(num_rows=-1, num_cols=2)


def test_nonlinear_selector_symmetry() -> None:
    sel = NonLinearSelector()
    g_mem = 1e-4
    # Bipolar symmetric response: G_eff(V) == G_eff(-V)
    g_pos = sel.effective_conductance(1.0, g_mem)
    g_neg = sel.effective_conductance(-1.0, g_mem)
    assert pytest.approx(g_pos, rel=1e-4) == g_neg


def test_crossbar_read_cell_rejects_unknown_scheme() -> None:
    # "half" is the SneakPathAnalyzer spelling and must not silently ground the rows.
    array = CrossbarArray(num_rows=4, num_cols=4, r_row=0.5, r_col=0.5)
    half = array.read_cell(row=0, col=0, v_read=0.2, scheme="half")
    one_half = array.read_cell(row=0, col=0, v_read=0.2, scheme="one_half")
    grounded = array.read_cell(row=0, col=0, v_read=0.2, scheme="ground_unselected")
    assert half == one_half
    assert half != grounded

    with pytest.raises(ValueError, match="Unknown read scheme"):
        array.read_cell(row=0, col=0, v_read=0.2, scheme="quarter")


def test_crossbar_cell_access_rejects_negative_indices() -> None:
    # Negative indices used to wrap around to the last row or column.
    array = CrossbarArray(num_rows=2, num_cols=2)
    with pytest.raises(IndexError):
        array.read_cell(row=-1, col=0)
    with pytest.raises(IndexError):
        array.read_cell(row=0, col=2)
    with pytest.raises(IndexError):
        array.program_cell(row=-1, col=0, target_conductance=1e-5)
