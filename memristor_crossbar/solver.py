"""Kirchhoff Modified Nodal Analysis (MNA) mesh grid solver for crossbar arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from memristor_crossbar.selectors import OhmicSelector, SelectorDevice


@dataclass
class NodalSolution:
    """Complete electro-physical nodal solution across a crossbar array."""

    v_wl: np.ndarray  # Wordline node voltages, shape (M, N)
    v_bl: np.ndarray  # Bitline node voltages, shape (M, N)
    v_drop: np.ndarray  # Crosspoint voltage drop (V_WL - V_BL), shape (M, N)
    i_cell: np.ndarray  # Current flowing through each crosspoint, shape (M, N)
    i_out: np.ndarray  # Total output current collected at each bitline, shape (N,)
    effective_g: np.ndarray  # Effective conductance at operating point, shape (M, N)
    max_wl_ir_drop: float  # Maximum IR drop on wordlines (V)
    max_bl_ir_drop: float  # Maximum IR drop on bitlines (V)
    iterations: int  # Solver convergence iterations


class KirchhoffNodalSolver:
    """Vectorized Kirchhoff Current Law (KCL) solver for crossbars with wire parasitics."""

    def __init__(
        self,
        r_row: float = 1.0,  # Inter-cell wordline metal resistance (Ohms)
        r_col: float = 1.0,  # Inter-cell bitline metal resistance (Ohms)
        r_source: float = 1.0,  # Wordline driver output impedance (Ohms)
        r_sense: float = 1e-3,  # Transimpedance sensing load resistance (Ohms)
        selector: SelectorDevice | None = None,
        max_nonlinear_iters: int = 15,
        nonlinear_tolerance: float = 1e-5,
    ) -> None:
        for name, value in (
            ("r_row", r_row),
            ("r_col", r_col),
            ("r_source", r_source),
            ("r_sense", r_sense),
        ):
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be a finite resistance >= 0, got {value}")
        if max_nonlinear_iters < 1:
            raise ValueError(f"max_nonlinear_iters must be at least 1, got {max_nonlinear_iters}")
        self.r_row = float(r_row)
        self.r_col = float(r_col)
        self.r_source = float(max(r_source, 1e-6))
        self.r_sense = float(max(r_sense, 1e-6))
        self.selector = selector if selector is not None else OhmicSelector()
        self.max_nonlinear_iters = max_nonlinear_iters
        self.nonlinear_tolerance = nonlinear_tolerance

    def solve(
        self,
        conductance_matrix: np.ndarray,
        v_in: np.ndarray,
    ) -> NodalSolution:
        """Solve steady-state KCL mesh equations for given conductances and input voltages.

        Args:
            conductance_matrix: Memristor conductances, shape (M, N) in Siemens.
            v_in: Input driver voltages applied at each row, shape (M,).

        Returns:
            NodalSolution containing node voltages, currents, and IR-drop metrics.
        """
        conductance_matrix = np.asarray(conductance_matrix, dtype=np.float64)
        if conductance_matrix.ndim != 2 or conductance_matrix.size == 0:
            raise ValueError(
                "conductance_matrix must be a non-empty 2-D array, "
                f"got shape {conductance_matrix.shape}"
            )
        if not np.all(np.isfinite(conductance_matrix)) or np.any(conductance_matrix < 0.0):
            raise ValueError("conductance_matrix must hold finite conductances >= 0")
        m, n = conductance_matrix.shape
        v_in_vec = np.asarray(v_in, dtype=np.float64).flatten()
        if len(v_in_vec) != m:
            raise ValueError(f"v_in dimension {len(v_in_vec)} does not match row count {m}")
        if not np.all(np.isfinite(v_in_vec)):
            raise ValueError("v_in must hold finite voltages")

        # Fast path: Ideal zero-parasitic crossbar
        if self.r_row < 1e-9 and self.r_col < 1e-9 and isinstance(self.selector, OhmicSelector):
            v_wl = np.repeat(v_in_vec[:, np.newaxis], n, axis=1)
            v_bl = np.zeros((m, n), dtype=np.float64)
            v_drop = v_wl - v_bl
            effective_g = conductance_matrix.copy()
            i_cell = effective_g * v_drop
            i_out = np.sum(i_cell, axis=0)
            return NodalSolution(
                v_wl=v_wl,
                v_bl=v_bl,
                v_drop=v_drop,
                i_cell=i_cell,
                i_out=i_out,
                effective_g=effective_g,
                max_wl_ir_drop=0.0,
                max_bl_ir_drop=0.0,
                iterations=1,
            )

        # Non-ideal parasitic mesh solver with Picard iteration for non-linear selectors
        total_nodes = 2 * m * n
        g_eff = conductance_matrix.copy()
        v_wl = np.repeat(v_in_vec[:, np.newaxis], n, axis=1)
        v_bl = np.zeros((m, n), dtype=np.float64)
        v_drop = v_wl - v_bl

        g_row = 1.0 / max(self.r_row, 1e-9)
        g_col = 1.0 / max(self.r_col, 1e-9)
        g_src = 1.0 / self.r_source
        g_sns = 1.0 / self.r_sense

        iterations = 0
        for it in range(self.max_nonlinear_iters):
            iterations += 1
            # Update effective conductances based on current voltage drop
            g_eff = self.selector.effective_conductance_matrix(v_drop, conductance_matrix)

            # Build sparse linear system A * V = b
            a_mat = sparse.lil_matrix((total_nodes, total_nodes), dtype=np.float64)
            b_vec = np.zeros(total_nodes, dtype=np.float64)

            # Wordline equations: k = i * n + j
            for i in range(m):
                for j in range(n):
                    k_wl = i * n + j
                    k_bl = m * n + k_wl
                    g_c = float(g_eff[i, j])

                    diag = g_c
                    # Crosspoint connection to bitline
                    a_mat[k_wl, k_bl] -= g_c

                    # Left connection
                    if j == 0:
                        diag += g_src
                        b_vec[k_wl] += g_src * v_in_vec[i]
                    else:
                        diag += g_row
                        a_mat[k_wl, k_wl - 1] -= g_row

                    # Right connection
                    if j < n - 1:
                        diag += g_row
                        a_mat[k_wl, k_wl + 1] -= g_row

                    a_mat[k_wl, k_wl] = diag

            # Bitline equations: k = m * n + i * n + j
            for i in range(m):
                for j in range(n):
                    k_wl = i * n + j
                    k_bl = m * n + k_wl
                    g_c = float(g_eff[i, j])

                    diag = g_c
                    # Crosspoint connection to wordline
                    a_mat[k_bl, k_wl] -= g_c

                    # Top connection
                    if i > 0:
                        k_top = m * n + (i - 1) * n + j
                        diag += g_col
                        a_mat[k_bl, k_top] -= g_col

                    # Bottom connection
                    if i < m - 1:
                        k_bot = m * n + (i + 1) * n + j
                        diag += g_col
                        a_mat[k_bl, k_bot] -= g_col
                    else:
                        diag += g_sns

                    a_mat[k_bl, k_bl] = diag

            # Solve linear system
            a_csr = a_mat.tocsr()
            try:
                v_solution = spsolve(a_csr, b_vec)
            except Exception:  # noqa: BLE001
                # Dense fallback
                v_solution = np.linalg.solve(a_mat.toarray(), b_vec)

            new_v_wl = v_solution[: m * n].reshape((m, n))
            new_v_bl = v_solution[m * n :].reshape((m, n))
            new_v_drop = new_v_wl - new_v_bl

            # Check convergence for non-linear selectors
            if isinstance(self.selector, OhmicSelector):
                v_wl = new_v_wl
                v_bl = new_v_bl
                v_drop = new_v_drop
                break

            max_delta = np.max(np.abs(new_v_drop - v_drop))
            v_wl = new_v_wl
            v_bl = new_v_bl
            v_drop = new_v_drop

            if max_delta < self.nonlinear_tolerance:
                break

        # Calculate currents
        i_cell = g_eff * v_drop
        i_out = g_sns * v_bl[m - 1, :]

        # IR drops
        ideal_wl = np.repeat(v_in_vec[:, np.newaxis], n, axis=1)
        max_wl_ir_drop = float(np.max(np.abs(ideal_wl - v_wl)))
        max_bl_ir_drop = float(np.max(np.abs(v_bl)))

        return NodalSolution(
            v_wl=v_wl,
            v_bl=v_bl,
            v_drop=v_drop,
            i_cell=i_cell,
            i_out=i_out,
            effective_g=g_eff,
            max_wl_ir_drop=max_wl_ir_drop,
            max_bl_ir_drop=max_bl_ir_drop,
            iterations=iterations,
        )
