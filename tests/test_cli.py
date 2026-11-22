"""Tests for CLI subcommands."""

import argparse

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
