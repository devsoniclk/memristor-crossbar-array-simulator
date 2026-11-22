"""Access selector devices for sneak-path mitigation in crossbar arrays."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class SelectorDevice(ABC):
    """Abstract selector device (1S1R / 1T1R)."""

    @abstractmethod
    def effective_conductance(self, v_cell: float, g_mem: float) -> float:
        """Calculate effective cell conductance of selector in series with memristor.

        Args:
            v_cell: Total voltage dropped across the crosspoint (Volts).
            g_mem: Conductance of the memristor element (Siemens).

        Returns:
            Effective total series conductance (Siemens).
        """

    def effective_conductance_matrix(
        self, v_matrix: np.ndarray, g_matrix: np.ndarray
    ) -> np.ndarray:
        """Vectorized effective conductance evaluation across a crossbar array."""
        m, n = g_matrix.shape
        out = np.zeros_like(g_matrix, dtype=np.float64)
        for i in range(m):
            for j in range(n):
                out[i, j] = self.effective_conductance(float(v_matrix[i, j]), float(g_matrix[i, j]))
        return out


@dataclass
class OhmicSelector(SelectorDevice):
    """Passive 1R crossbar selector (no access device, pure ohmic connection)."""

    def effective_conductance(self, v_cell: float, g_mem: float) -> float:
        return float(g_mem)

    def effective_conductance_matrix(
        self, v_matrix: np.ndarray, g_matrix: np.ndarray
    ) -> np.ndarray:
        return g_matrix.copy()


@dataclass
class NonLinearSelector(SelectorDevice):
    """1S1R non-linear threshold selector (e.g. Ovonic or FAST threshold switch).

    Models exponential/hyperbolic sine I-V switching characteristics:
    I_sel(V) = I_0 * sinh(alpha * V).
    """

    i_0: float = 1e-8  # Characteristic current scale (Amperes)
    alpha: float = 8.0  # Voltage non-linearity factor (1/Volts)
    v_threshold: float = 0.4  # Subthreshold transition knee (Volts)
    subthreshold_leakage: float = 1e-10  # Subthreshold conductance (Siemens)

    def effective_conductance(self, v_cell: float, g_mem: float) -> float:
        abs_v = abs(v_cell)
        if abs_v < 1e-6:
            return float(self.subthreshold_leakage)

        # In subthreshold regime (|V| < v_threshold), high suppression
        if abs_v < self.v_threshold:
            suppression = (abs_v / self.v_threshold) ** 3.0
            g_sel = max(self.subthreshold_leakage, self.i_0 * self.alpha * suppression)
            return float(1.0 / (1.0 / max(g_sel, 1e-12) + 1.0 / max(g_mem, 1e-12)))

        # Above threshold: solve series I_sel(V_sel) = I_mem(V_mem)
        # Using Newton iteration on V_sel in [0, abs_v]
        v_sel = abs_v * 0.5
        for _ in range(8):
            i_sel = self.i_0 * np.sinh(np.clip(self.alpha * v_sel, -30.0, 30.0))
            v_mem = abs_v - v_sel
            i_mem = g_mem * v_mem
            diff = i_sel - i_mem

            di_sel = self.i_0 * self.alpha * np.cosh(np.clip(self.alpha * v_sel, -30.0, 30.0))
            di_mem = -g_mem
            derivative = di_sel - di_mem
            if abs(derivative) < 1e-14:
                break
            v_sel = float(np.clip(v_sel - diff / derivative, 0.0, abs_v))

        i_total = g_mem * (abs_v - v_sel)
        return float(max(i_total / abs_v, self.subthreshold_leakage))


@dataclass
class TransistorSelector(SelectorDevice):
    """1T1R active transistor gate selector (FET access transistor).

    When gate is active and cell voltage is near read potential, channel conducts
    with on-resistance r_on. In unselected cells (e.g. half-bias V/2 or grounded lines),
    the gate is inactive and conductance drops to subthreshold leakage g_off.
    """

    r_on: float = 100.0  # Transistor on-channel resistance (Ohms)
    g_off: float = 1e-11  # Subthreshold off-leakage conductance (Siemens)
    is_active: bool = True  # Row/Cell gate activation state
    v_gate_threshold: float = 0.35  # Threshold voltage for active cell gating (Volts)

    def effective_conductance(self, v_cell: float, g_mem: float) -> float:
        if not self.is_active:
            return float(self.g_off)

        # Gate-activated selection: if cell voltage is below gate threshold,
        # cell is in unselected/half-biased state with gate off
        if abs(v_cell) < self.v_gate_threshold:
            return float(self.g_off)

        r_total = self.r_on + 1.0 / max(g_mem, 1e-12)
        return float(1.0 / r_total)
