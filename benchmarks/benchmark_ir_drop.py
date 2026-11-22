"""Benchmark measuring IR drop and computational latency across scaling crossbar arrays."""

import time

import numpy as np

from memristor_crossbar.mvm import AnalogMVMEngine
from memristor_crossbar.solver import KirchhoffNodalSolver


def run_benchmark() -> None:
    print("=== Crossbar IR Drop & Latency Scaling Benchmark ===")
    sizes = [8, 16, 32, 48, 64]
    r_wires = [0.1, 1.0, 5.0]

    header = f"{'Size':<10} | {'R_wire (Ohm)':<14} | {'Rel Error (%)':<15} | {'Max IR Drop (mV)':<18} | {'Latency (ms)':<12}"
    print(header)
    print("-" * len(header))

    rng = np.random.default_rng(42)
    for s in sizes:
        weights = rng.uniform(-1.0, 1.0, size=(s, s))
        inputs = rng.uniform(0.0, 1.0, size=s)

        for rw in r_wires:
            solver = KirchhoffNodalSolver(r_row=rw, r_col=rw)
            engine = AnalogMVMEngine(solver=solver)

            t0 = time.perf_counter()
            _, metrics = engine.compute_mvm(weights, inputs)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            print(
                f"{f'{s}x{s}':<10} | "
                f"{rw:<14.1f} | "
                f"{metrics.relative_error * 100:<15.2f} | "
                f"{metrics.max_ir_drop_v * 1e3:<18.2f} | "
                f"{latency_ms:<12.2f}"
            )


if __name__ == "__main__":
    run_benchmark()
