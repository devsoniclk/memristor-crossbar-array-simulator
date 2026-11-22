"""Tests for access selectors (Ohmic, Non-Linear 1S1R, Transistor 1T1R)."""

import numpy as np
import pytest

from memristor_crossbar.selectors import (
    NonLinearSelector,
    OhmicSelector,
    TransistorSelector,
)


def test_ohmic_selector() -> None:
    sel = OhmicSelector()
    g_mem = 1e-4
    assert sel.effective_conductance(1.0, g_mem) == g_mem
    assert sel.effective_conductance(0.1, g_mem) == g_mem


def test_nonlinear_selector_suppression() -> None:
    sel = NonLinearSelector(v_threshold=0.5, subthreshold_leakage=1e-11)
    g_mem = 1e-4

    # Low voltage (0.1 V) in subthreshold: conductance is strongly suppressed
    g_low = sel.effective_conductance(0.1, g_mem)
    assert g_low < 1e-6

    # High voltage (1.5 V) above threshold: high conduction through selector
    g_high = sel.effective_conductance(1.5, g_mem)
    assert g_high > g_low
    assert g_high > 1e-5


def test_transistor_selector() -> None:
    sel_on = TransistorSelector(r_on=100.0, is_active=True)
    g_mem = 1e-4  # R_mem = 10,000 Ohm
    # R_total = 100 + 10,000 = 10,100 Ohm
    g_eff = sel_on.effective_conductance(1.0, g_mem)
    assert pytest.approx(g_eff, rel=1e-3) == 1.0 / 10100.0

    sel_off = TransistorSelector(g_off=1e-11, is_active=False)
    assert sel_off.effective_conductance(1.0, g_mem) == 1e-11


def test_vectorized_selector_matrix() -> None:
    sel = NonLinearSelector()
    v_mat = np.array([[0.1, 1.2], [0.2, 1.5]])
    g_mat = np.full((2, 2), 1e-4)
    g_eff = sel.effective_conductance_matrix(v_mat, g_mat)

    assert g_eff.shape == (2, 2)
    # High voltage entries must have substantially higher conductance
    assert g_eff[0, 1] > g_eff[0, 0] * 10.0
    assert g_eff[1, 1] > g_eff[1, 0] * 10.0
