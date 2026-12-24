"""Hardware-aware analog Matrix-Vector Multiplication (MVM) engine and quantization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memristor_crossbar.solver import KirchhoffNodalSolver


@dataclass
class MVMMetrics:
    """Comprehensive performance and error metrics for analog MVM execution."""

    relative_error: float  # Relative L2 error ||I_actual - I_ideal|| / ||I_ideal||
    mae: float  # Mean Absolute Error (Amperes)
    snr_db: float  # Signal-to-Distortion / Noise Ratio in dB
    pearson_r: float  # Pearson correlation coefficient in [-1, 1]
    max_ir_drop_v: float  # Peak IR drop voltage loss (Volts)
    ideal_output: np.ndarray  # Ground truth ideal mathematical product
    actual_output: np.ndarray  # Real hardware-executed quantized & parasitic output


class DifferentialMapping:
    """Differential conductance pair mapping for signed matrix representation."""

    def __init__(
        self,
        g_on: float = 1e-4,  # Low-resistance state conductance (Siemens)
        g_off: float = 1e-6,  # High-resistance state conductance (Siemens)
        w_max: float = 1.0,  # Maximum expected absolute weight value
    ) -> None:
        self.g_on = float(g_on)
        self.g_off = float(g_off)
        self.w_max = float(w_max)
        if not (np.isfinite(self.g_off) and self.g_off > 0.0):
            raise ValueError(f"g_off must be a positive conductance, got {g_off}")
        if not (np.isfinite(self.g_on) and self.g_on > self.g_off):
            raise ValueError(f"g_on ({g_on}) must be greater than g_off ({g_off})")
        if not (np.isfinite(self.w_max) and self.w_max > 0.0):
            raise ValueError(f"w_max must be positive, got {w_max}")
        self.kappa = (self.g_on - self.g_off) / self.w_max

    def map_weights(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map signed weight matrix into positive and negative conductance matrices.

        Returns:
            Tuple of (G_positive, G_negative), each with shape equal to weights.shape.
        """
        w_clamped = np.clip(weights, -self.w_max, self.w_max)
        g_pos = np.full_like(w_clamped, self.g_off, dtype=np.float64)
        g_neg = np.full_like(w_clamped, self.g_off, dtype=np.float64)

        pos_mask = w_clamped >= 0.0
        neg_mask = ~pos_mask

        g_pos[pos_mask] = self.g_off + self.kappa * w_clamped[pos_mask]
        g_neg[neg_mask] = self.g_off + self.kappa * np.abs(w_clamped[neg_mask])

        return g_pos, g_neg

    def reconstruct_weights(self, g_pos: np.ndarray, g_neg: np.ndarray) -> np.ndarray:
        """Reconstruct signed weight matrix from conductance pairs."""
        return (g_pos - g_neg) / self.kappa


def _check_bits(name: str, bits: int | None) -> int | None:
    """Return a converter resolution unchanged, or raise if it is not a whole number >= 1."""
    if bits is None:
        return None
    whole = isinstance(bits, (int, np.integer)) or (
        isinstance(bits, (float, np.floating)) and float(bits).is_integer()
    )
    if isinstance(bits, bool) or not whole or bits < 1:
        raise ValueError(f"{name} must be a whole number of bits >= 1 or None, got {bits!r}")
    return int(bits)


class AnalogMVMEngine:
    """End-to-end hardware-aware analog MVM simulator with DAC/ADC and parasitics."""

    def __init__(
        self,
        solver: KirchhoffNodalSolver | None = None,
        mapping: DifferentialMapping | None = None,
        v_read: float = 0.2,  # Maximum read voltage pulse (Volts)
        dac_bits: int | None = None,  # Input DAC resolution (e.g. 4 or 8 bits)
        adc_bits: int | None = None,  # Output ADC resolution (e.g. 8 bits)
        temperature_kelvin: float = 300.0,  # Operating temperature for thermal noise
        bandwidth_hz: float = 1e7,  # Read circuit sensing bandwidth (Hz)
        enable_noise: bool = False,
    ) -> None:
        self.solver = solver if solver is not None else KirchhoffNodalSolver()
        self.mapping = mapping if mapping is not None else DifferentialMapping()
        self.v_read = float(v_read)
        if not (np.isfinite(self.v_read) and self.v_read > 0.0):
            raise ValueError(f"v_read must be a positive voltage, got {v_read}")
        self.dac_bits = _check_bits("dac_bits", dac_bits)
        self.adc_bits = _check_bits("adc_bits", adc_bits)
        self.temperature = float(temperature_kelvin)
        self.bandwidth = float(bandwidth_hz)
        self.enable_noise = enable_noise

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        """Quantize continuous inputs into DAC voltage levels."""
        if self.dac_bits is None:
            # Normalized directly to [0, v_read]
            return np.clip(x, 0.0, 1.0) * self.v_read

        levels = 2**self.dac_bits - 1
        x_norm = np.clip(x, 0.0, 1.0)
        x_quantized = np.round(x_norm * levels) / levels
        return x_quantized * self.v_read

    def quantize_output(self, i_out: np.ndarray, i_full_scale: float) -> np.ndarray:
        """Quantize output current using ADC levels."""
        if self.adc_bits is None or i_full_scale <= 1e-12:
            return i_out.copy()

        levels = 2**self.adc_bits - 1
        i_norm = np.clip(i_out / i_full_scale, -1.0, 1.0)
        i_quantized = np.round((i_norm + 1.0) * 0.5 * levels) / levels
        return (i_quantized * 2.0 - 1.0) * i_full_scale

    def add_thermal_noise(self, i_out: np.ndarray, g_total_per_col: np.ndarray) -> np.ndarray:
        """Add Johnson-Nyquist thermal current noise: sigma^2 = 4 * k_B * T * BW * G."""
        if not self.enable_noise:
            return i_out.copy()

        k_b = 1.380649e-23  # J/K
        sigma_sq = 4.0 * k_b * self.temperature * self.bandwidth * g_total_per_col
        sigma = np.sqrt(np.maximum(sigma_sq, 1e-24))
        noise = np.random.normal(0.0, sigma)
        return i_out + noise

    def compute_mvm(
        self,
        weights: np.ndarray,
        inputs: np.ndarray,
    ) -> tuple[np.ndarray, MVMMetrics]:
        """Compute hardware-aware analog MVM: y = W * x.

        Args:
            weights: Real-valued weight matrix, shape (M, N).
            inputs: Real-valued input vector, shape (M,) normalized to [0, 1].

        Returns:
            Tuple of (estimated_y, MVMMetrics).
        """
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 2:
            raise ValueError(f"weights must be a 2-D matrix, got shape {weights.shape}")
        m, _n = weights.shape
        x_vec = np.asarray(inputs, dtype=np.float64).flatten()
        if not np.all(np.isfinite(x_vec)):
            raise ValueError("inputs must be finite")
        v_in = self.quantize_input(x_vec)

        # Map weights to differential pairs
        g_pos, g_neg = self.mapping.map_weights(weights)

        # Solve positive crossbar array
        sol_pos = self.solver.solve(g_pos, v_in)
        # Solve negative crossbar array
        sol_neg = self.solver.solve(g_neg, v_in)

        i_pos = sol_pos.i_out
        i_neg = sol_neg.i_out

        # Optional thermal noise
        if self.enable_noise:
            i_pos = self.add_thermal_noise(i_pos, np.sum(sol_pos.effective_g, axis=0))
            i_neg = self.add_thermal_noise(i_neg, np.sum(sol_neg.effective_g, axis=0))

        # Differential output current
        i_diff = i_pos - i_neg

        # Full scale current calibration for ADC
        i_max_possible = float(m * self.mapping.g_on * self.v_read)
        i_diff_quant = self.quantize_output(i_diff, i_max_possible)

        # Reconstruct output vector: y_est = i_diff / (v_read * kappa)
        y_estimated = i_diff_quant / (self.v_read * self.mapping.kappa)

        # Ground truth ideal mathematical product
        y_ideal = np.dot(x_vec, weights)

        # Metrics calculation
        diff = y_estimated - y_ideal
        norm_ideal = float(np.linalg.norm(y_ideal))
        norm_diff = float(np.linalg.norm(diff))
        rel_error = norm_diff / max(norm_ideal, 1e-12)
        mae = float(np.mean(np.abs(diff)))

        if norm_diff < 1e-12:
            snr_db = 100.0
        else:
            snr_db = float(10.0 * np.log10(max(norm_ideal**2, 1e-12) / (norm_diff**2)))

        # Pearson correlation
        if np.std(y_ideal) > 1e-9 and np.std(y_estimated) > 1e-9:
            corr = float(np.corrcoef(y_ideal, y_estimated)[0, 1])
        else:
            corr = 1.0 if rel_error < 1e-3 else 0.0

        max_ir_drop = max(
            sol_pos.max_wl_ir_drop,
            sol_pos.max_bl_ir_drop,
            sol_neg.max_wl_ir_drop,
            sol_neg.max_bl_ir_drop,
        )

        metrics = MVMMetrics(
            relative_error=rel_error,
            mae=mae,
            snr_db=snr_db,
            pearson_r=corr,
            max_ir_drop_v=max_ir_drop,
            ideal_output=y_ideal,
            actual_output=y_estimated,
        )

        return y_estimated, metrics
