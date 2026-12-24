"""Tests for Kirchhoff Modified Nodal Analysis (MNA) solver and parasitic line resistance."""

import numpy as np
import pytest

from memristor_crossbar.selectors import NonLinearSelector, OhmicSelector
from memristor_crossbar.solver import KirchhoffNodalSolver


def test_ideal_zero_parasitic_recovery() -> None:
    # When R_row = 0 and R_col = 0, KCL mesh must exactly match ideal matrix multiplication
    m, n = 4, 4
    g_matrix = np.full((m, n), 1e-4)  # 100 uS
    v_in = np.array([0.5, 0.2, 0.1, 0.8])

    solver = KirchhoffNodalSolver(r_row=0.0, r_col=0.0, selector=OhmicSelector())
    solution = solver.solve(g_matrix, v_in)

    # Ideal current = sum_i(G_ij * V_i)
    ideal_i_out = np.dot(v_in, g_matrix)
    np.testing.assert_allclose(solution.i_out, ideal_i_out, rtol=1e-5)
    assert solution.max_wl_ir_drop == 0.0
    assert solution.max_bl_ir_drop == 0.0


def test_parasitic_ir_drop_monotonicity() -> None:
    # With non-zero wire resistance, wordline voltage must drop as index j increases
    m, n = 4, 8
    g_matrix = np.full((m, n), 1e-4)
    v_in = np.full(m, 1.0)

    solver = KirchhoffNodalSolver(r_row=2.0, r_col=2.0, selector=OhmicSelector())
    solution = solver.solve(g_matrix, v_in)

    # On row 0, node voltage V_WL(0, j) must strictly decrease along the wordline
    for j in range(n - 1):
        assert solution.v_wl[0, j] >= solution.v_wl[0, j + 1]

    # Bitline voltage V_BL(i, j) drops as it approaches sensing ground at bottom (i = m-1)
    for i in range(m - 1):
        assert solution.v_bl[i, 0] >= solution.v_bl[i + 1, 0]

    assert solution.max_wl_ir_drop > 0.0
    assert solution.max_bl_ir_drop > 0.0


def test_nonlinear_selector_solver_convergence() -> None:
    m, n = 4, 4
    g_matrix = np.full((m, n), 1e-4)
    v_in = np.array([1.0, 0.5, 0.1, 0.0])

    sel = NonLinearSelector()
    solver = KirchhoffNodalSolver(r_row=1.0, r_col=1.0, selector=sel)
    solution = solver.solve(g_matrix, v_in)

    assert solution.iterations >= 1
    assert solution.i_out.shape == (n,)
    assert np.all(solution.i_out >= 0.0)


def test_invalid_vin_dimension() -> None:
    g_matrix = np.full((4, 4), 1e-4)
    v_in = np.array([1.0, 0.5])  # Incorrect dimension
    solver = KirchhoffNodalSolver()
    with pytest.raises(ValueError, match="does not match row count"):
        solver.solve(g_matrix, v_in)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"r_row": -5.0, "r_col": -5.0},  # used to be clamped to an ideal wire
        {"r_row": float("nan")},  # used to make every node voltage NaN
        {"r_col": float("inf")},
        {"r_source": -1.0},
        {"r_sense": float("inf")},  # open sense node: every output read zero
        {"max_nonlinear_iters": 0},  # loop never ran: every output read zero
    ],
)
def test_solver_rejects_invalid_parameters(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        KirchhoffNodalSolver(**kwargs)


def test_solver_accepts_zero_resistances() -> None:
    solver = KirchhoffNodalSolver(r_row=0.0, r_col=0.0, r_source=0.0, r_sense=0.0)
    solution = solver.solve(np.full((2, 2), 1e-4), np.array([0.2, 0.1]))
    np.testing.assert_allclose(solution.i_out, [3e-5, 3e-5], rtol=1e-6)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
@pytest.mark.parametrize("r_wire", [0.0, 1.0])
def test_solver_rejects_empty_conductance_matrix(shape: tuple, r_wire: float) -> None:
    solver = KirchhoffNodalSolver(r_row=r_wire, r_col=r_wire)
    with pytest.raises(ValueError, match="non-empty 2-D"):
        solver.solve(np.zeros(shape), np.ones(shape[0]))


@pytest.mark.parametrize("bad", [-1e-4, float("nan"), float("inf")])
@pytest.mark.parametrize("r_wire", [0.0, 1.0])
def test_solver_rejects_negative_or_non_finite_conductances(bad: float, r_wire: float) -> None:
    g_matrix = np.full((2, 2), 1e-4)
    g_matrix[1, 0] = bad
    solver = KirchhoffNodalSolver(r_row=r_wire, r_col=r_wire)
    with pytest.raises(ValueError, match="finite conductances >= 0"):
        solver.solve(g_matrix, np.array([0.2, 0.1]))


def test_solver_accepts_nested_lists() -> None:
    solver = KirchhoffNodalSolver(r_row=0.0, r_col=0.0)
    solution = solver.solve([[1e-4, 0.0], [1e-4, 1e-4]], [0.2, 0.1])
    np.testing.assert_allclose(solution.i_out, [3e-5, 1e-5], rtol=1e-6)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("r_wire", [0.0, 1.0])
def test_solver_rejects_non_finite_input_voltages(bad: float, r_wire: float) -> None:
    solver = KirchhoffNodalSolver(r_row=r_wire, r_col=r_wire)
    with pytest.raises(ValueError, match="v_in must hold finite voltages"):
        solver.solve(np.full((2, 2), 1e-5), np.array([0.1, bad]))
