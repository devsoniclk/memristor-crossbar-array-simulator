"""Tests for CLI subcommands."""

import argparse
import sys

import pytest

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


def _run_main(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["memristor-sim", *argv])
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    return excinfo.value.code


def test_cli_sneak_paths_accepts_every_bias_scheme(monkeypatch) -> None:
    for bias in ("full", "half", "one_third", "HALF"):
        assert _run_main(monkeypatch, "sneak-paths", "--size", "3", "--bias", bias) == 0


@pytest.mark.parametrize(
    "argv",
    [
        ("sneak-paths", "--bias", "quarter"),
        ("sneak-paths", "--size", "0"),
        ("sneak-paths", "--r-wire", "-1"),
        ("mvm", "--rows", "0"),
        ("mvm", "--cols", "-3"),
        ("mvm", "--dac-bits", "0"),
        ("mvm", "--r-wire", "nan"),
        ("simulate", "--steps", "0"),
        ("simulate", "--dt", "-0.0001"),
        ("simulate", "--dt", "0"),
        ("simulate", "--amplitude", "inf"),
    ],
)
def test_cli_reports_bad_option_values_as_usage_errors(monkeypatch, capsys, argv) -> None:
    assert _run_main(monkeypatch, *argv) == 2
    err = capsys.readouterr().err
    assert "usage: memristor-sim" in err
    assert "Traceback" not in err


def test_cmd_sneak_paths_rejects_unknown_bias() -> None:
    assert cmd_sneak_paths(argparse.Namespace(size=4, r_wire=1.0, bias="quarter")) == 2


def test_cli_audit_failure_lists_the_findings(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "broken.py").write_text("def broken(:\n")
    (tmp_path / "leaky.py").write_text("api_key = '" + "A" * 24 + "'\n")
    monkeypatch.chdir(tmp_path)

    ret = cmd_audit(argparse.Namespace())

    out = capsys.readouterr().out
    assert ret == 1
    assert "broken.py:1:" in out
    assert "leaky.py: Potential hardcoded token/secret" in out
    assert "Missing LICENSE file." in out


@pytest.mark.parametrize(
    ("name", "selector_cls"),
    [
        ("ohmic", "OhmicSelector"),
        ("nonlinear", "NonLinearSelector"),
        ("transistor", "TransistorSelector"),
    ],
)
def test_cli_sneak_paths_uses_the_requested_selector(monkeypatch, name, selector_cls) -> None:
    used: list[str] = []
    original = cli.SneakPathAnalyzer.analyze_crosspoint

    def spy(self, *args, **kwargs):
        used.append(type(kwargs["selector"]).__name__)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cli.SneakPathAnalyzer, "analyze_crosspoint", spy)

    assert _run_main(monkeypatch, "sneak-paths", "--size", "4", "--selector", name) == 0
    assert used == [selector_cls]


def test_cmd_sneak_paths_rejects_unknown_selector() -> None:
    args = argparse.Namespace(size=4, r_wire=1.0, bias="half", selector="diode")
    assert cmd_sneak_paths(args) == 2


def test_cli_audit_pass_lists_notes_instead_of_saying_zero_issues(
    tmp_path, monkeypatch, capsys
) -> None:
    (tmp_path / "LICENSE").write_text("MIT License\nCopyright (c) Someone Else\n")
    (tmp_path / "ok.py").write_text("x = 1\n")
    monkeypatch.chdir(tmp_path)

    ret = cmd_audit(argparse.Namespace())

    out = capsys.readouterr().out
    assert ret == 0
    assert "Audit PASSED" in out
    assert "0 issues" not in out
    assert "1 note" in out
    assert "LICENSE does not attribute Lakshitha Dananjaya." in out
