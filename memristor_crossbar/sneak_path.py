"""Sneak-path current leakage and read margin analysis in crossbar arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memristor_crossbar.selectors import (
    OhmicSelector,
    SelectorDevice,
)
from memristor_crossbar.solver import KirchhoffNodalSolver


@dataclass
class SneakPathResult:
    """Quantitative results of sneak-path analysis for a targeted crosspoint."""

    target_row: int
    target_col: int
    bias_scheme: str  # "full", "half", or "one_third"
    i_target: float  # Current through target device (Amperes)
    i_total_bitline: float  # Total current collected at selected bitline (Amperes)
    i_sneak: float  # Parasitic sneak-path current: I_total - I_target (Amperes)
    sneak_ratio: float  # Ratio of sneak current to target current: I_sneak / I_target
    read_margin: float  # Read margin signal between LRS and HRS (Amperes)
    is_readable: bool  # True if target signal is distinguishable from leakage (> 10%)


class SneakPathAnalyzer:
    """Evaluates sneak-path leakage current and read margins under diverse bias schemes."""

    def __init__(
        self,
        v_read: float = 0.5,
        r_row: float = 1.0,
        r_col: float = 1.0,
        g_on: float = 1e-4,  # Low-resistance state (10 kOhm)
        g_off: float = 1e-6,  # High-resistance state (1 MOhm)
    ) -> None:
        self.v_read = float(v_read)
        self.r_row = float(r_row)
        self.r_col = float(r_col)
        self.g_on = float(g_on)
        self.g_off = float(g_off)

    def analyze_crosspoint(
        self,
        m: int,
        n: int,
        target_row: int,
        target_col: int,
        target_is_hrs: bool = True,
        selector: SelectorDevice | None = None,
        bias_scheme: str = "half",
    ) -> SneakPathResult:
        """Evaluate sneak path leakage for a single targeted cell surrounded by worst-case background.

        Worst-case sneak scenario: target cell is in High-Resistance State (HRS),
        while all other cells in the crossbar are in Low-Resistance State (LRS).
        """
        if m < 1 or n < 1:
            raise ValueError(f"Array dimensions must be positive, got ({m}, {n})")
        if not (0 <= target_row < m and 0 <= target_col < n):
            raise IndexError(f"Target cell ({target_row}, {target_col}) out of bounds ({m}, {n})")

        sel = selector if selector is not None else OhmicSelector()
        solver = KirchhoffNodalSolver(r_row=self.r_row, r_col=self.r_col, selector=sel)

        # Build worst-case conductance grid: all LRS except target
        g_grid = np.full((m, n), self.g_on, dtype=np.float64)
        g_grid[target_row, target_col] = self.g_off if target_is_hrs else self.g_on

        # Setup input voltages based on bias scheme
        v_in = np.zeros(m, dtype=np.float64)
        if bias_scheme == "full":
            v_in[target_row] = self.v_read
        elif bias_scheme == "half":
            v_in.fill(self.v_read * 0.5)
            v_in[target_row] = self.v_read
        elif bias_scheme == "one_third":
            v_in.fill(self.v_read * (1.0 / 3.0))
            v_in[target_row] = self.v_read
        else:
            raise ValueError(f"Unknown bias scheme: {bias_scheme}")

        solution = solver.solve(g_grid, v_in)

        i_target = float(abs(solution.i_cell[target_row, target_col]))
        i_total_bl = float(abs(solution.i_out[target_col]))
        i_sneak = max(0.0, i_total_bl - i_target)
        sneak_ratio = i_sneak / max(i_target, 1e-15)

        # Evaluate complementary state for read margin
        g_grid_lrs = g_grid.copy()
        g_grid_lrs[target_row, target_col] = self.g_on
        sol_lrs = solver.solve(g_grid_lrs, v_in)
        i_lrs = float(abs(sol_lrs.i_out[target_col]))

        g_grid_hrs = g_grid.copy()
        g_grid_hrs[target_row, target_col] = self.g_off
        sol_hrs = solver.solve(g_grid_hrs, v_in)
        i_hrs = float(abs(sol_hrs.i_out[target_col]))

        read_margin = i_lrs - i_hrs
        is_readable = bool(read_margin > (0.1 * i_hrs) and sneak_ratio < 10.0)

        return SneakPathResult(
            target_row=target_row,
            target_col=target_col,
            bias_scheme=bias_scheme,
            i_target=i_target,
            i_total_bitline=i_total_bl,
            i_sneak=i_sneak,
            sneak_ratio=sneak_ratio,
            read_margin=read_margin,
            is_readable=is_readable,
        )

    def sweep_array_limits(
        self,
        sizes: list[int] | None = None,
        selector: SelectorDevice | None = None,
        bias_scheme: str = "half",
    ) -> list[dict[str, float]]:
        """Sweep square array sizes and measure sneak ratio scaling."""
        if sizes is None:
            sizes = [4, 8, 16, 32]

        results = []
        for s in sizes:
            res = self.analyze_crosspoint(
                m=s,
                n=s,
                target_row=0,
                target_col=0,
                target_is_hrs=True,
                selector=selector,
                bias_scheme=bias_scheme,
            )
            results.append(
                {
                    "size": s,
                    "sneak_ratio": res.sneak_ratio,
                    "read_margin_ua": res.read_margin * 1e6,
                    "is_readable": 1.0 if res.is_readable else 0.0,
                }
            )
        return results
