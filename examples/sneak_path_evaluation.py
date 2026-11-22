"""Example evaluating sneak-path suppression under 1R, 1S1R, and 1T1R architectures."""

from memristor_crossbar.selectors import NonLinearSelector, OhmicSelector, TransistorSelector
from memristor_crossbar.sneak_path import SneakPathAnalyzer


def main() -> None:
    print("=== Sneak Path Suppression Benchmark ===")
    analyzer = SneakPathAnalyzer(r_row=1.0, r_col=1.0)
    architectures = [
        ("Passive 1R (Ohmic)", OhmicSelector()),
        ("1S1R (Threshold Selector)", NonLinearSelector()),
        ("1T1R (Gated Transistor)", TransistorSelector()),
    ]

    for size in [8, 16, 32]:
        print(f"\n--- Array Size: {size}x{size} ---")
        for name, sel in architectures:
            res = analyzer.analyze_crosspoint(
                m=size,
                n=size,
                target_row=0,
                target_col=0,
                selector=sel,
                bias_scheme="half",
            )
            print(
                f"{name:<28}: Sneak Ratio = {res.sneak_ratio:>7.2f}x | "
                f"Read Margin = {res.read_margin * 1e6:>7.2f} uA | "
                f"Readable = {res.is_readable}"
            )


if __name__ == "__main__":
    main()
