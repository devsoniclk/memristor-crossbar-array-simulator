"""Tests for physical memristor device models and boundary window functions."""

import numpy as np
import pytest

from memristor_crossbar.devices import (
    BiolekWindow,
    JoglekarWindow,
    LinearIonDriftModel,
    StanfordPKUModel,
    VTEAMModel,
)


def test_joglekar_window() -> None:
    win = JoglekarWindow(p=1)
    # Peak at center x=0.5: f(0.5) = 1 - (2(0.5)-1)^2 = 1.0
    assert pytest.approx(win.evaluate(0.5), rel=1e-5) == 1.0
    # Zero at boundaries x=0, x=1
    assert pytest.approx(win.evaluate(0.0), rel=1e-5) == 0.0
    assert pytest.approx(win.evaluate(1.0), rel=1e-5) == 0.0


def test_biolek_window() -> None:
    win = BiolekWindow(p=2)
    # Forward current (i > 0): stp = 0
    f_fwd = win.evaluate(0.5, current_or_voltage=1.0)
    assert 0.0 < f_fwd <= 1.0

    # Reverse current (i <= 0): stp = 1
    f_rev = win.evaluate(0.5, current_or_voltage=-1.0)
    assert 0.0 < f_rev <= 1.0


def test_linear_ion_drift_step() -> None:
    dev = LinearIonDriftModel(r_on=100.0, r_off=10000.0, state=0.5)
    r_initial = dev.get_resistance()
    assert 100.0 < r_initial < 10000.0

    # Positive voltage should increase state x and reduce resistance (SET)
    curr, state = dev.step(voltage=2.0, dt=1e-4)
    assert curr > 0
    assert state >= 0.5
    assert dev.get_resistance() <= r_initial


def test_vteam_thresholds() -> None:
    dev = VTEAMModel(
        r_on=1000.0,
        r_off=50000.0,
        v_on=0.5,
        v_off=-0.4,
        w_on=0.0,
        w_off=10e-9,
        w_state=5.0e-9,
    )
    w_init = dev.w_state

    # Sub-threshold positive voltage (V < v_on): dw/dt must be 0
    _curr, _state = dev.step(voltage=0.2, dt=1e-3)
    assert pytest.approx(dev.w_state, rel=1e-6) == w_init

    # Above-threshold positive voltage (V >= v_on): switches toward ON (k_on < 0 decreases w)
    _curr, _state = dev.step(voltage=1.0, dt=1e-3)
    assert dev.w_state < w_init

    # Sub-threshold negative voltage (V > v_off): dw/dt must be 0
    w_curr = dev.w_state
    _curr, _state = dev.step(voltage=-0.1, dt=1e-3)
    assert pytest.approx(dev.w_state, rel=1e-6) == w_curr

    # Below-threshold negative voltage (V <= v_off): switches toward OFF (k_off > 0 increases w)
    _curr, _state = dev.step(voltage=-1.0, dt=1e-3)
    assert dev.w_state > w_curr


def test_vteam_pulse_train_pinched_hysteresis() -> None:
    dev = VTEAMModel(r_on=1000.0, r_off=10000.0, v_on=0.4, v_off=-0.4)
    t = np.linspace(0, 2 * np.pi, 100)
    voltages = 0.8 * np.sin(t)
    currents, _resistances, _states = dev.simulate_pulse_train(voltages, dt=1e-3)

    assert len(currents) == 100
    # Zero voltage must yield zero current (pinched hysteresis origin)
    zero_v_idx = 0
    assert pytest.approx(voltages[zero_v_idx], abs=1e-6) == 0.0
    assert pytest.approx(currents[zero_v_idx], abs=1e-6) == 0.0


def test_stanford_pku_kinetics() -> None:
    dev = StanfordPKUModel()
    gap_init = dev.gap
    r_init = dev.get_resistance()

    # Positive voltage: filament grows, gap decreases, resistance decreases
    _curr, _state = dev.step(voltage=1.2, dt=1e-4)
    assert dev.gap < gap_init
    assert dev.get_resistance() < r_init

    # Negative voltage: filament dissolves, gap increases, resistance increases
    gap_after_set = dev.gap
    _curr, _state = dev.step(voltage=-1.2, dt=1e-4)
    assert dev.gap > gap_after_set


@pytest.mark.parametrize("model", [LinearIonDriftModel, VTEAMModel, StanfordPKUModel])
@pytest.mark.parametrize("dt", [0.0, -1e-4, float("nan"), float("inf")])
def test_pulse_train_rejects_invalid_time_steps(model, dt: float) -> None:
    dev = model()
    with pytest.raises(ValueError, match="dt must be a finite time step > 0"):
        dev.simulate_pulse_train(np.array([0.5, 1.0]), dt=dt)


@pytest.mark.parametrize("voltages", [[0.5, float("nan")], [float("inf")], [[0.5, 1.0]]])
def test_pulse_train_rejects_non_finite_or_non_vector_voltages(voltages) -> None:
    dev = VTEAMModel()
    with pytest.raises(ValueError, match="voltages must be"):
        dev.simulate_pulse_train(voltages, dt=1e-4)


def test_pulse_train_accepts_plain_lists() -> None:
    currents, resistances, states = VTEAMModel().simulate_pulse_train([0.0, 1.0], dt=1e-4)
    assert currents.shape == resistances.shape == states.shape == (2,)
