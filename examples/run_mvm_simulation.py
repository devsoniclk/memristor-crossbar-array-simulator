"""Example demonstrating hardware-aware analog MVM with line parasitics and quantization."""

import numpy as np

from memristor_crossbar.mvm import AnalogMVMEngine
from memristor_crossbar.solver import KirchhoffNodalSolver


def main() -> None:
    print("=== Memristor Crossbar Analog MVM Simulation ===")
    m, n = 16, 16
    rng = np.random.default_rng(123)

    # Normalized weights and input vector
    weights = rng.uniform(-1.0, 1.0, size=(m, n))
    inputs = rng.uniform(0.0, 1.0, size=m)

    # 1. Ideal zero-parasitic crossbar
    ideal_solver = KirchhoffNodalSolver(r_row=0.0, r_col=0.0)
    ideal_engine = AnalogMVMEngine(solver=ideal_solver)
    _y_ideal_sim, metrics_ideal = ideal_engine.compute_mvm(weights, inputs)

    print("Ideal Crossbar (R_wire = 0.0 Ohm):")
    print(f"  Relative Error: {metrics_ideal.relative_error * 100:.4f}%")
    print(f"  Signal-to-Noise: {metrics_ideal.snr_db:.2f} dB")
    print(f"  Pearson Correlation: {metrics_ideal.pearson_r:.4f}")

    # 2. Non-ideal crossbar with R_wire = 1.5 Ohm and 8-bit DAC/ADC
    real_solver = KirchhoffNodalSolver(r_row=1.5, r_col=1.5)
    real_engine = AnalogMVMEngine(
        solver=real_solver,
        dac_bits=8,
        adc_bits=8,
        enable_noise=True,
    )
    _y_real_sim, metrics_real = real_engine.compute_mvm(weights, inputs)

    print("\nNon-Ideal Crossbar (R_wire = 1.5 Ohm, 8-bit DAC/ADC, Thermal Noise):")
    print(f"  Relative Error: {metrics_real.relative_error * 100:.2f}%")
    print(f"  MAE: {metrics_real.mae:.4f}")
    print(f"  Signal-to-Distortion: {metrics_real.snr_db:.2f} dB")
    print(f"  Pearson Correlation: {metrics_real.pearson_r:.4f}")
    print(f"  Peak IR Drop: {metrics_real.max_ir_drop_v * 1e3:.2f} mV")


if __name__ == "__main__":
    main()
