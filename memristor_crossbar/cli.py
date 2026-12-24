"""Terminal Command Line Interface (CLI) for Memristor Crossbar Array Simulator."""

from __future__ import annotations

import argparse
import sys

import numpy as np
from rich.console import Console
from rich.markup import escape

from memristor_crossbar.audit import audit_repository
from memristor_crossbar.devices import LinearIonDriftModel, StanfordPKUModel, VTEAMModel
from memristor_crossbar.mvm import AnalogMVMEngine
from memristor_crossbar.selectors import NonLinearSelector, OhmicSelector, TransistorSelector
from memristor_crossbar.sneak_path import SneakPathAnalyzer
from memristor_crossbar.solver import KirchhoffNodalSolver

console = Console()

DEVICE_MODELS = {
    "vteam": VTEAMModel,
    "linear": LinearIonDriftModel,
    "linear_drift": LinearIonDriftModel,
    "stanford_pku": StanfordPKUModel,
    "stanford": StanfordPKUModel,
}

SELECTORS = {
    "ohmic": OhmicSelector,
    "nonlinear": NonLinearSelector,
    "transistor": TransistorSelector,
}

BIAS_SCHEMES = ("full", "half", "one_third")


def _positive_int(text: str) -> int:
    """Parse a whole number >= 1 for argparse."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _finite_float(text: str) -> float:
    """Parse a finite float for argparse."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if not np.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be finite, got {text!r}")
    return value


def _positive_float(text: str) -> float:
    """Parse a finite float > 0 for argparse."""
    value = _finite_float(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {text!r}")
    return value


def _non_negative_float(text: str) -> float:
    """Parse a finite float >= 0 for argparse."""
    value = _finite_float(text)
    if value < 0.0:
        raise argparse.ArgumentTypeError(f"must be at least 0, got {text!r}")
    return value


def cmd_simulate(args: argparse.Namespace) -> int:
    """Simulate single memristor pulse train response."""
    model_name = getattr(args, "model", "vteam").lower()
    steps = getattr(args, "steps", 50)
    amplitude = getattr(args, "amplitude", 1.0)
    dt = getattr(args, "dt", 1e-4)

    t = np.linspace(0, 2 * np.pi, steps)
    voltages = amplitude * np.sin(t)

    if model_name not in DEVICE_MODELS:
        console.print(
            f"[red]Unknown device model {model_name!r}; "
            f"choose one of {', '.join(DEVICE_MODELS)}.[/red]"
        )
        return 2
    dev = DEVICE_MODELS[model_name]()

    _currents, resistances, _states = dev.simulate_pulse_train(voltages, dt=dt)
    console.print(
        f"[green]Simulated {model_name.upper()}: R_min={np.min(resistances):.1f} Ω, "
        f"R_max={np.max(resistances):.1f} Ω across {steps} steps.[/green]"
    )
    return 0


def cmd_mvm(args: argparse.Namespace) -> int:
    """Execute analog Matrix-Vector Multiplication on crossbar."""
    rows = getattr(args, "rows", 8)
    cols = getattr(args, "cols", 8)
    r_wire = getattr(args, "r_wire", 1.0)
    selector_str = getattr(args, "selector", "ohmic").lower()
    dac_bits = getattr(args, "dac_bits", 8)
    adc_bits = getattr(args, "adc_bits", 8)

    if selector_str not in SELECTORS:
        console.print(
            f"[red]Unknown selector {selector_str!r}; choose one of {', '.join(SELECTORS)}.[/red]"
        )
        return 2
    sel = SELECTORS[selector_str]()

    rng = np.random.default_rng(42)
    weights = rng.uniform(-1.0, 1.0, size=(rows, cols))
    inputs = rng.uniform(0.0, 1.0, size=rows)

    solver = KirchhoffNodalSolver(r_row=r_wire, r_col=r_wire, selector=sel)
    engine = AnalogMVMEngine(
        solver=solver,
        dac_bits=dac_bits,
        adc_bits=adc_bits,
    )

    _y_est, metrics = engine.compute_mvm(weights, inputs)
    console.print(
        f"[green]MVM {rows}x{cols}: Rel Error={metrics.relative_error:.3%}, "
        f"SNR={metrics.snr_db:.2f} dB, Pearson r={metrics.pearson_r:.4f}[/green]"
    )
    return 0


def cmd_sneak_paths(args: argparse.Namespace) -> int:
    """Evaluate sneak-path leakage and read margins."""
    size = getattr(args, "size", 8)
    r_wire = getattr(args, "r_wire", 1.0)
    bias = getattr(args, "bias", "half")
    selector_str = getattr(args, "selector", "ohmic").lower()

    if bias not in BIAS_SCHEMES:
        console.print(
            f"[red]Unknown bias scheme {bias!r}; choose one of {', '.join(BIAS_SCHEMES)}.[/red]"
        )
        return 2
    if selector_str not in SELECTORS:
        console.print(
            f"[red]Unknown selector {selector_str!r}; choose one of {', '.join(SELECTORS)}.[/red]"
        )
        return 2

    analyzer = SneakPathAnalyzer(r_row=r_wire, r_col=r_wire)
    res = analyzer.analyze_crosspoint(
        m=size,
        n=size,
        target_row=0,
        target_col=0,
        target_is_hrs=True,
        selector=SELECTORS[selector_str](),
        bias_scheme=bias,
    )

    console.print(
        f"[green]Sneak Path {size}x{size} ({bias} bias, {selector_str} selector): "
        f"Sneak Ratio={res.sneak_ratio:.3f}, "
        f"Read Margin={res.read_margin * 1e6:.2f} µA, Readable={res.is_readable}[/green]"
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Run autonomous codebase security and integrity audit."""
    report = audit_repository(".")
    if report.passed:
        if not report.issues:
            console.print(
                f"[green]Audit PASSED ({report.scanned_files} files scanned, 0 issues).[/green]"
            )
            return 0
        notes = len(report.issues)
        console.print(
            f"[green]Audit PASSED ({report.scanned_files} files scanned, "
            f"{notes} note{'' if notes == 1 else 's'}).[/green]"
        )
        for note in report.issues:
            console.print(f"  {escape(note)}")
        return 0
    else:
        console.print(
            f"[red]Audit FAILED: {len(report.syntax_errors)} syntax errors, "
            f"{len(report.secret_findings)} secret findings.[/red]"
        )
        for finding in [*report.syntax_errors, *report.secret_findings, *report.issues]:
            console.print(f"  {escape(finding)}")
        return 1


def main() -> None:
    """CLI argument parser and entry point."""
    parser = argparse.ArgumentParser(
        prog="memristor-sim",
        description="Physics-based memristive switching dynamics, Kirchhoff grid solver, and analog MVM simulator",
    )
    subparsers = parser.add_subparsers(dest="command")

    # simulate
    p_sim = subparsers.add_parser("simulate")
    p_sim.add_argument("--model", type=str.lower, default="vteam", choices=sorted(DEVICE_MODELS))
    p_sim.add_argument("--steps", type=_positive_int, default=50)
    p_sim.add_argument("--amplitude", type=_finite_float, default=1.0)
    p_sim.add_argument("--dt", type=_positive_float, default=1e-4)

    # mvm
    p_mvm = subparsers.add_parser("mvm")
    p_mvm.add_argument("--rows", type=_positive_int, default=8)
    p_mvm.add_argument("--cols", type=_positive_int, default=8)
    p_mvm.add_argument("--r-wire", type=_non_negative_float, default=1.0)
    p_mvm.add_argument("--selector", type=str.lower, default="ohmic", choices=sorted(SELECTORS))
    p_mvm.add_argument("--dac-bits", type=_positive_int, default=8)
    p_mvm.add_argument("--adc-bits", type=_positive_int, default=8)

    # sneak-paths
    p_sneak = subparsers.add_parser("sneak-paths")
    p_sneak.add_argument("--size", type=_positive_int, default=8)
    p_sneak.add_argument("--r-wire", type=_non_negative_float, default=1.0)
    p_sneak.add_argument("--bias", type=str.lower, default="half", choices=BIAS_SCHEMES)
    p_sneak.add_argument("--selector", type=str.lower, default="ohmic", choices=sorted(SELECTORS))

    # audit
    subparsers.add_parser("audit")

    args = parser.parse_args()
    if args.command == "simulate":
        sys.exit(cmd_simulate(args))
    elif args.command == "mvm":
        sys.exit(cmd_mvm(args))
    elif args.command == "sneak-paths":
        sys.exit(cmd_sneak_paths(args))
    elif args.command == "audit":
        sys.exit(cmd_audit(args))
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
