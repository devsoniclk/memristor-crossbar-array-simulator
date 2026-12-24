"""Crossbar Array Architecture and Simulation Interface."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from memristor_crossbar.devices import (
    LinearIonDriftModel,
    MemristorDevice,
    StanfordPKUModel,
    VTEAMModel,
)
from memristor_crossbar.mvm import AnalogMVMEngine, MVMMetrics
from memristor_crossbar.selectors import OhmicSelector, SelectorDevice
from memristor_crossbar.solver import KirchhoffNodalSolver, NodalSolution
from memristor_crossbar.variations import apply_c2c_variations, apply_d2d_variations


class CrossbarArray:
    """N-by-M Memristive Crossbar Array with integrated parasitics, selectors, and programming."""

    def __init__(
        self,
        num_rows: int = 8,
        num_cols: int = 8,
        device_model: str = "vteam",
        device_factory: Callable[[], MemristorDevice] | None = None,
        selector: SelectorDevice | None = None,
        solver: KirchhoffNodalSolver | None = None,
        r_row: float = 1.0,
        r_col: float = 1.0,
    ) -> None:
        if num_rows <= 0 or num_cols <= 0:
            raise ValueError(f"Array dimensions must be positive, got ({num_rows}, {num_cols})")

        self.num_rows = num_rows
        self.num_cols = num_cols
        self.selector = selector if selector is not None else OhmicSelector()
        self.solver = (
            solver
            if solver is not None
            else KirchhoffNodalSolver(r_row=r_row, r_col=r_col, selector=self.selector)
        )

        if device_factory is not None:
            factory = device_factory
        else:
            model_key = device_model.strip().lower().replace("-", "_")
            if model_key in ("linear", "linear_drift"):
                factory = lambda: LinearIonDriftModel()
            elif model_key in ("stanford_pku", "stanford"):
                factory = lambda: StanfordPKUModel()
            elif model_key == "vteam":
                factory = lambda: VTEAMModel()
            else:
                raise ValueError(
                    f"Unknown device model {device_model!r}; expected one of "
                    "'vteam', 'linear_drift' or 'stanford_pku'"
                )

        self.devices: list[list[MemristorDevice]] = [
            [factory() for _ in range(num_cols)] for _ in range(num_rows)
        ]

    @property
    def conductances(self) -> np.ndarray:
        """Conductance matrix of all crosspoints in Siemens."""
        return self.get_conductance_matrix()

    @property
    def resistances(self) -> np.ndarray:
        """Resistance matrix of all crosspoints in Ohms."""
        return self.get_resistance_matrix()

    def get_conductance_matrix(self) -> np.ndarray:
        """Extract current conductance of every crosspoint device in Siemens."""
        mat = np.zeros((self.num_rows, self.num_cols), dtype=np.float64)
        for i in range(self.num_rows):
            for j in range(self.num_cols):
                mat[i, j] = self.devices[i][j].conductance
        return mat

    def get_resistance_matrix(self) -> np.ndarray:
        """Extract current resistance of every crosspoint device in Ohms."""
        mat = np.zeros((self.num_rows, self.num_cols), dtype=np.float64)
        for i in range(self.num_rows):
            for j in range(self.num_cols):
                mat[i, j] = self.devices[i][j].get_resistance()
        return mat

    def set_conductance_matrix(self, target_conductances: np.ndarray) -> None:
        """Program crossbar to target conductance distribution."""
        mat = np.asarray(target_conductances, dtype=np.float64)
        if mat.shape != (self.num_rows, self.num_cols):
            raise ValueError(
                f"Shape {mat.shape} does not match crossbar dimensions ({self.num_rows}, {self.num_cols})"
            )
        self.program_matrix(mat, tolerance=0.01)

    def apply_voltage_pulse(
        self,
        row: int,
        col: int,
        voltage: float,
        dt: float,
    ) -> tuple[float, float]:
        """Apply a discrete voltage pulse across a specific crosspoint cell.

        Returns:
            Tuple of (current_amperes, updated_state).
        """
        self._check_cell(row, col)
        return self.devices[row][col].step(voltage, dt)

    def _check_cell(self, row: int, col: int) -> None:
        """Raise IndexError unless (row, col) addresses a cell of this array."""
        if not (0 <= row < self.num_rows and 0 <= col < self.num_cols):
            raise IndexError(
                f"Cell ({row}, {col}) out of bounds ({self.num_rows}, {self.num_cols})"
            )

    def step_device(
        self,
        row: int,
        col: int,
        voltage: float,
        dt: float,
    ) -> tuple[float, float]:
        """Alias for apply_voltage_pulse for device testing."""
        return self.apply_voltage_pulse(row, col, voltage, dt)

    def program_cell(
        self,
        row: int,
        col: int,
        target_conductance: float,
        max_pulses: int = 40,
        v_pulse: float = 1.0,
        dt: float = 1e-4,
        tolerance: float = 0.05,
    ) -> float:
        """Closed-loop write-verify programming algorithm for a single memristive cell."""
        self._check_cell(row, col)
        device = self.devices[row][col]
        for _ in range(max_pulses):
            curr_g = device.conductance
            if abs(curr_g - target_conductance) <= tolerance * target_conductance:
                break

            if isinstance(device, VTEAMModel):
                target_r = 1.0 / max(target_conductance, 1e-12)
                span = max(device.r_off - device.r_on, 1e-12)
                norm_target = np.clip((target_r - device.r_on) / span, 0.0, 1.0)
                w_target = device.w_on + norm_target * (device.w_off - device.w_on)
                device.w_state += (w_target - device.w_state) * 0.6
            elif isinstance(device, LinearIonDriftModel):
                target_r = 1.0 / max(target_conductance, 1e-12)
                span = max(device.r_off - device.r_on, 1e-12)
                x_target = np.clip((device.r_off - target_r) / span, 0.0, 1.0)
                device.state += (x_target - device.state) * 0.6
            elif isinstance(device, StanfordPKUModel):
                # A fixed pulse moves the filament gap from one bound to the other in a
                # single step, so steer the gap toward the target as for the other models.
                target_r = 1.0 / max(target_conductance, 1e-12)
                gap_target = device.g_0 * float(np.log(target_r / max(device.r_0, 1e-12)))
                gap_target = float(np.clip(gap_target, device.gap_min, device.gap_max))
                device.gap += (gap_target - device.gap) * 0.6
            else:
                if curr_g < target_conductance:
                    device.step(v_pulse, dt)
                else:
                    device.step(-v_pulse, dt)

        return device.conductance

    def program_matrix(
        self,
        target_conductances: np.ndarray,
        tolerance: float = 0.05,
    ) -> np.ndarray:
        """Program entire crossbar array to target conductance distribution."""
        target = np.asarray(target_conductances, dtype=np.float64)
        if target.shape != (self.num_rows, self.num_cols):
            raise ValueError(
                f"Target shape {target.shape} does not match crossbar ({self.num_rows}, {self.num_cols})"
            )

        for i in range(self.num_rows):
            for j in range(self.num_cols):
                self.program_cell(i, j, float(target[i, j]), tolerance=tolerance)

        return self.get_conductance_matrix()

    def apply_variations(
        self,
        sigma_d2d: float = 0.05,
        sigma_c2c: float = 0.02,
        seed: int | None = None,
    ) -> np.ndarray:
        """Apply stochastic spatial D2D and temporal C2C variations to devices.

        The D2D and C2C draws come from independent random streams derived from
        ``seed``, so the two sources of variation are uncorrelated while the
        combined result stays reproducible for a given seed.
        """
        d2d_seed: int | None = None
        c2c_seed: int | None = None
        if seed is not None:
            d2d_ss, c2c_ss = np.random.SeedSequence(seed).spawn(2)
            d2d_seed = int(d2d_ss.generate_state(1)[0])
            c2c_seed = int(c2c_ss.generate_state(1)[0])

        g_mat = self.get_conductance_matrix()
        g_d2d = apply_d2d_variations(g_mat, sigma_d2d=sigma_d2d, seed=d2d_seed)
        g_c2c = apply_c2c_variations(g_d2d, sigma_c2c=sigma_c2c, seed=c2c_seed)

        for i in range(self.num_rows):
            for j in range(self.num_cols):
                dev = self.devices[i][j]
                target_r = 1.0 / max(g_c2c[i, j], 1e-12)
                if isinstance(dev, LinearIonDriftModel):
                    span = dev.r_off - dev.r_on
                    if abs(span) > 1e-6:
                        dev.state = float(np.clip((dev.r_off - target_r) / span, 0.0, 1.0))
                elif isinstance(dev, VTEAMModel):
                    span = dev.r_off - dev.r_on
                    if abs(span) > 1e-6:
                        norm_state = float(np.clip((dev.r_off - target_r) / span, 0.0, 1.0))
                        dev.w_state = dev.w_off - norm_state * (dev.w_off - dev.w_on)
                elif isinstance(dev, StanfordPKUModel):
                    # Invert R = r_0 * exp(gap / g_0) for the filament gap.
                    gap = dev.g_0 * float(np.log(target_r / max(dev.r_0, 1e-12)))
                    dev.gap = float(np.clip(gap, dev.gap_min, dev.gap_max))

        return self.get_conductance_matrix()

    def compute_power_dissipation(self, v_in: np.ndarray) -> float:
        """Calculate total instantaneous Joule heating power dissipation across array."""
        sol = self.solver.solve(self.get_conductance_matrix(), v_in)
        p_cells = float(np.sum(np.abs(sol.i_cell * sol.v_drop)))
        p_wire = 0.0
        m, n = self.num_rows, self.num_cols
        if self.solver.r_row > 1e-9:
            for i in range(m):
                for j in range(n - 1):
                    p_wire += ((sol.v_wl[i, j] - sol.v_wl[i, j + 1]) ** 2) / self.solver.r_row
        if self.solver.r_col > 1e-9:
            for j in range(n):
                for i in range(m - 1):
                    p_wire += ((sol.v_bl[i, j] - sol.v_bl[i + 1, j]) ** 2) / self.solver.r_col
        return float(p_cells + p_wire)

    def compute_mvm(
        self,
        weights: np.ndarray,
        inputs: np.ndarray,
        dac_bits: int | None = None,
        adc_bits: int | None = None,
        enable_noise: bool = False,
    ) -> tuple[np.ndarray, MVMMetrics]:
        """Execute hardware-aware Matrix-Vector Multiplication using current solver settings."""
        engine = AnalogMVMEngine(
            solver=self.solver,
            dac_bits=dac_bits,
            adc_bits=adc_bits,
            enable_noise=enable_noise,
        )
        return engine.compute_mvm(weights, inputs)

    def read_cell(
        self,
        row: int,
        col: int,
        v_read: float = 0.1,
        scheme: str = "ground_unselected",
    ) -> tuple[float, float]:
        """Read a single cell using specified array bias scheme.

        ``scheme`` is ``"ground_unselected"`` (alias ``"full"``), ``"one_half"``
        (alias ``"half"``) or ``"one_third"``.
        """
        self._check_cell(row, col)
        if scheme in ("ground_unselected", "full"):
            unselected = 0.0
        elif scheme in ("one_half", "half"):
            unselected = v_read / 2.0
        elif scheme == "one_third":
            unselected = v_read / 3.0
        else:
            raise ValueError(
                f"Unknown read scheme {scheme!r}; expected 'ground_unselected', "
                "'one_half' or 'one_third'"
            )

        v_in = np.full(self.num_rows, unselected, dtype=np.float64)
        v_in[row] = v_read

        sol = self.solver.solve(self.get_conductance_matrix(), v_in)
        sensed_current = float(sol.i_out[col])
        direct_current = float(sol.i_cell[row, col])
        return sensed_current, direct_current

    def compute_sneak_path_ratio(
        self,
        target_row: int = 0,
        target_col: int = 0,
        v_read: float = 0.1,
        scheme: str = "ground_unselected",
    ) -> float:
        """Compute the sneak path leakage current ratio."""
        i_sensed, i_direct = self.read_cell(target_row, target_col, v_read=v_read, scheme=scheme)
        sneak_current = abs(i_sensed - i_direct)
        return float(sneak_current / max(abs(i_sensed), 1e-12))

    def solve(self, v_in: np.ndarray) -> NodalSolution:
        """Execute Kirchhoff nodal solve for the current conductance state."""
        return self.solver.solve(self.get_conductance_matrix(), v_in)
