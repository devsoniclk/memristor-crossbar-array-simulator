"""Tests for CLI subcommands."""

import argparse

from memristor_crossbar import cli
from memristor_crossbar.cli import cmd_audit, cmd_mvm, cmd_simulate, cmd_sneak_paths


def test_cli_simulate() -> None:
    args = argparse.Namespace(
        model="vteam",
        steps=20,
        amplitude=1.0,
        dt=1e-4,
    )
    ret = cmd_simulate(args)
    assert ret == 0


def test_cli_mvm() -> None:
    args = argparse.Namespace(
        rows=4,
        cols=4,
        r_wire=0.5,
        selector="ohmic",
        dac_bits=8,
        adc_bits=8,
    )
    ret = cmd_mvm(args)
    assert ret == 0


def test_cli_sneak_paths() -> None:
    args = argparse.Namespace(
        size=4,
        r_wire=1.0,
        bias="half",
    )
    ret = cmd_sneak_paths(args)
    assert ret == 0


def test_cli_audit() -> None:
    args = argparse.Namespace()
    ret = cmd_audit(args)
    assert ret == 0


def test_cli_simulate_runs_the_requested_model(monkeypatch) -> None:
    built: list[str] = []
    for name, model in list(cli.DEVICE_MODELS.items()):

        def make(model=model):
            built.append(model.__name__)
            return model()

        monkeypatch.setitem(cli.DEVICE_MODELS, name, make)

    for name in ("linear_drift", "stanford", "LINEAR"):
        assert cmd_simulate(argparse.Namespace(model=name, steps=10, amplitude=1.0, dt=1e-4)) == 0
    assert built == ["LinearIonDriftModel", "StanfordPKUModel", "LinearIonDriftModel"]


def test_cli_rejects_unknown_model_and_selector() -> None:
    assert cmd_simulate(argparse.Namespace(model="vteem", steps=10, amplitude=1.0, dt=1e-4)) == 2
    args = argparse.Namespace(rows=4, cols=4, r_wire=0.5, selector="diode", dac_bits=8, adc_bits=8)
    assert cmd_mvm(args) == 2
