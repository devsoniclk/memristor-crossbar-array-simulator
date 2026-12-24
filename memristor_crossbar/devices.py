"""Physics-based memristor device models and dynamic state equations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class WindowFunction(ABC):
    """Abstract boundary window function f(x)."""

    @abstractmethod
    def evaluate(self, x: float, current_or_voltage: float = 0.0) -> float:
        """Evaluate window function at state x in [0, 1]."""


@dataclass
class JoglekarWindow(WindowFunction):
    """Joglekar non-linear boundary window function: f(x) = 1 - (2x - 1)^(2p)."""

    p: int = 1

    def evaluate(self, x: float, current_or_voltage: float = 0.0) -> float:
        x_clamped = np.clip(x, 0.0, 1.0)
        return float(1.0 - (2.0 * x_clamped - 1.0) ** (2 * self.p))


@dataclass
class BiolekWindow(WindowFunction):
    """Biolek boundary window function with current direction dependency."""

    p: int = 1

    def evaluate(self, x: float, current_or_voltage: float = 0.0) -> float:
        x_clamped = np.clip(x, 0.0, 1.0)
        # stp(-i): 1 if i <= 0 (reset/increase R), 0 if i > 0 (set/decrease R)
        stp = 1.0 if current_or_voltage <= 0.0 else 0.0
        return float(1.0 - (x_clamped - stp) ** (2 * self.p))


class MemristorDevice(ABC):
    """Abstract base class for two-terminal memristive devices."""

    @abstractmethod
    def get_resistance(self) -> float:
        """Return current resistance in Ohms."""

    @property
    def conductance(self) -> float:
        """Return current conductance in Siemens."""
        r = self.get_resistance()
        return 1.0 / max(r, 1e-12)

    @abstractmethod
    def step(self, voltage: float, dt: float) -> tuple[float, float]:
        """Apply voltage for duration dt.

        Returns:
            Tuple of (current_amperes, updated_state).
        """

    def simulate_pulse_train(
        self, voltages: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulate device response across a 1D sequence of voltage pulses.

        Returns:
            Tuple of (currents, resistances, states).
        """
        voltages = np.asarray(voltages, dtype=np.float64)
        if voltages.ndim != 1:
            raise ValueError(f"voltages must be a 1-D sequence, got shape {voltages.shape}")
        if not np.all(np.isfinite(voltages)):
            raise ValueError("voltages must be finite")
        dt = float(dt)
        if not (np.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be a finite time step > 0, got {dt}")
        n_steps = len(voltages)
        currents = np.zeros(n_steps, dtype=np.float64)
        resistances = np.zeros(n_steps, dtype=np.float64)
        states = np.zeros(n_steps, dtype=np.float64)

        for idx, v in enumerate(voltages):
            curr, state = self.step(float(v), dt)
            currents[idx] = curr
            resistances[idx] = self.get_resistance()
            states[idx] = state

        return currents, resistances, states


@dataclass
class LinearIonDriftModel(MemristorDevice):
    """HP-style linear ion drift model with non-linear window boundaries."""

    r_on: float = 100.0  # Low resistance state (Ohms)
    r_off: float = 16000.0  # High resistance state (Ohms)
    d_thickness: float = 10e-9  # Active layer thickness (meters)
    mobility: float = 1e-14  # Ion dopant mobility (m^2 / (V * s))
    state: float = 0.1  # Normalized state w/D in [0, 1]
    window: WindowFunction = field(default_factory=lambda: BiolekWindow(p=2))

    def get_resistance(self) -> float:
        x = np.clip(self.state, 0.0, 1.0)
        return float(self.r_on * x + self.r_off * (1.0 - x))

    def step(self, voltage: float, dt: float) -> tuple[float, float]:
        r = self.get_resistance()
        current = voltage / max(r, 1e-12)

        # dx/dt = (mobility * r_on / d^2) * current * window(x, current)
        window_val = self.window.evaluate(self.state, current)
        rate = (self.mobility * self.r_on / (self.d_thickness**2)) * current * window_val

        # Runge-Kutta 2nd order or Euler update
        self.state = float(np.clip(self.state + rate * dt, 0.0, 1.0))
        return current, self.state


@dataclass
class VTEAMModel(MemristorDevice):
    """Voltage Threshold Adaptive Memristor (VTEAM) model.

    Features distinct positive/negative voltage thresholds with polynomial
    rate kinetics and bounded state transitions.
    """

    r_on: float = 1000.0
    r_off: float = 100000.0
    v_on: float = 0.4  # Threshold for switching toward ON (Volts)
    v_off: float = -0.3  # Threshold for switching toward OFF (Volts)
    k_on: float = -2.0e-3  # Rate coefficient ON (m/s)
    k_off: float = 1.5e-3  # Rate coefficient OFF (m/s)
    alpha_on: float = 3.0  # Non-linear exponent ON
    alpha_off: float = 3.0  # Non-linear exponent OFF
    w_on: float = 0.0  # State boundary ON (meters)
    w_off: float = 10e-9  # State boundary OFF (meters)
    w_state: float = 8.0e-9  # Current state variable w in [w_on, w_off]

    def get_resistance(self) -> float:
        w_span = self.w_off - self.w_on
        frac = (self.w_state - self.w_on) / max(w_span, 1e-18)
        frac = np.clip(frac, 0.0, 1.0)
        return float(self.r_on + (self.r_off - self.r_on) * frac)

    def step(self, voltage: float, dt: float) -> tuple[float, float]:
        # Switching dynamics based on threshold voltages
        if voltage >= self.v_on:
            dw_dt = self.k_on * ((voltage / self.v_on) - 1.0) ** self.alpha_on
        elif voltage <= self.v_off:
            dw_dt = self.k_off * ((voltage / self.v_off) - 1.0) ** self.alpha_off
        else:
            dw_dt = 0.0

        w_min = min(self.w_on, self.w_off)
        w_max = max(self.w_on, self.w_off)
        self.w_state = float(np.clip(self.w_state + dw_dt * dt, w_min, w_max))

        r = self.get_resistance()
        current = voltage / max(r, 1e-12)
        norm_state = (self.w_state - w_min) / max(w_max - w_min, 1e-18)
        return current, float(norm_state)


@dataclass
class StanfordPKUModel(MemristorDevice):
    """Physics-based filament gap kinetics model (Stanford-PKU RRAM)."""

    gap_min: float = 0.1e-9  # Minimum filament gap distance (meters)
    gap_max: float = 1.7e-9  # Maximum filament gap distance (meters)
    gap: float = 1.2e-9  # Initial gap distance (meters)
    g_0: float = 0.25e-9  # Characteristic tunneling distance (meters)
    r_0: float = 1000.0  # Base resistance parameter (Ohms)
    v_0: float = 20.0  # Velocity scale (m/s)
    e_a: float = 0.6  # Activation energy (eV)
    a_0: float = 0.25e-9  # Hopping distance (meters)
    gamma_0: float = 16.0  # Local field enhancement factor
    beta: float = 0.8  # Field reduction coefficient
    temperature: float = 300.0  # Absolute temperature (Kelvin)

    def get_resistance(self) -> float:
        clamped_gap = np.clip(self.gap, self.gap_min, self.gap_max)
        return float(self.r_0 * np.exp(clamped_gap / self.g_0))

    def step(self, voltage: float, dt: float) -> tuple[float, float]:
        k_b = 8.617333262145e-5  # Boltzmann constant in eV/K
        q_over_kt = 1.0 / (k_b * self.temperature)

        # Field enhancement factor as function of gap
        gap_nm = self.gap * 1e9
        gamma = max(1.0, self.gamma_0 - self.beta * (gap_nm**1.5))

        # Filament growth rate equation
        arg = np.clip(gamma * self.a_0 * voltage * 1e9 * q_over_kt, -40.0, 40.0)
        dg_dt = -self.v_0 * np.exp(-self.e_a * q_over_kt) * np.sinh(arg)

        self.gap = float(np.clip(self.gap + dg_dt * dt, self.gap_min, self.gap_max))
        r = self.get_resistance()
        current = voltage / max(r, 1e-12)
        norm_gap = (self.gap - self.gap_min) / max(self.gap_max - self.gap_min, 1e-18)
        return current, float(norm_gap)
