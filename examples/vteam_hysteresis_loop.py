"""Example demonstrating VTEAM pinched hysteresis I-V loop."""

import numpy as np

from memristor_crossbar.devices import VTEAMModel


def main() -> None:
    print("=== VTEAM Memristor Pinched Hysteresis I-V Simulation ===")
    device = VTEAMModel(
        r_on=1000.0,
        r_off=100000.0,
        v_on=0.5,
        v_off=-0.4,
    )

    # Apply 2 full cycles of bipolar sinusoidal voltage
    n_pts = 200
    t = np.linspace(0, 4 * np.pi, n_pts)
    voltages = 1.0 * np.sin(t)
    dt = 1e-3

    currents, resistances, _states = device.simulate_pulse_train(voltages, dt)

    print(f"Total steps: {n_pts}")
    print(f"R_initial: {resistances[0] / 1e3:.2f} kOhm")
    print(f"R_final:   {resistances[-1] / 1e3:.2f} kOhm")
    print(f"R_min:     {np.min(resistances) / 1e3:.2f} kOhm")
    print(f"R_max:     {np.max(resistances) / 1e3:.2f} kOhm")
    print("Zero-crossing pinched check (V=0 -> I=0):")
    for idx in [0, 50, 100, 150]:
        print(f"  t[{idx}]: V = {voltages[idx]:+.3f} V | I = {currents[idx] * 1e6:+.3f} uA")


if __name__ == "__main__":
    main()
