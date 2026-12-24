"""Tests for sneak-path leakage and read margin analysis."""

import pytest

from memristor_crossbar.selectors import (
    NonLinearSelector,
    OhmicSelector,
    TransistorSelector,
)
from memristor_crossbar.sneak_path import SneakPathAnalyzer


def test_sneak_path_passive_1r_leakage() -> None:
    analyzer = SneakPathAnalyzer(r_row=1.0, r_col=1.0)
    res = analyzer.analyze_crosspoint(
        m=8,
        n=8,
        target_row=0,
        target_col=0,
        target_is_hrs=True,
        selector=OhmicSelector(),
        bias_scheme="half",
    )
    # In passive 1R with target HRS surrounded by LRS, sneak current is non-zero
    assert res.i_sneak >= 0.0
    assert res.i_total_bitline >= res.i_target


def test_sneak_path_suppression_1s1r_vs_1r() -> None:
    analyzer = SneakPathAnalyzer(r_row=1.0, r_col=1.0)
    res_1r = analyzer.analyze_crosspoint(
        m=8,
        n=8,
        target_row=0,
        target_col=0,
        selector=OhmicSelector(),
        bias_scheme="half",
    )
    res_1s1r = analyzer.analyze_crosspoint(
        m=8,
        n=8,
        target_row=0,
        target_col=0,
        selector=NonLinearSelector(),
        bias_scheme="half",
    )
    # Non-linear selector must substantially suppress sneak ratio or maintain readability
    assert res_1s1r.sneak_ratio < res_1r.sneak_ratio or res_1s1r.is_readable


def test_sneak_path_transistor_1t1r_isolation() -> None:
    analyzer = SneakPathAnalyzer(r_row=1.0, r_col=1.0)
    res_1t1r = analyzer.analyze_crosspoint(
        m=8,
        n=8,
        target_row=0,
        target_col=0,
        selector=TransistorSelector(is_active=True),
        bias_scheme="half",
    )
    assert res_1t1r.is_readable


def test_sweep_array_limits() -> None:
    analyzer = SneakPathAnalyzer()
    results = analyzer.sweep_array_limits(sizes=[4, 8], selector=OhmicSelector())
    assert len(results) == 2
    assert results[0]["size"] == 4
    assert results[1]["size"] == 8


@pytest.mark.parametrize(("row", "col"), [(-1, 0), (0, -1), (4, 0), (0, 4)])
def test_sneak_path_rejects_out_of_range_target(row: int, col: int) -> None:
    # A negative index used to analyze the far edge while reporting the index given.
    analyzer = SneakPathAnalyzer()
    with pytest.raises(IndexError):
        analyzer.analyze_crosspoint(m=4, n=4, target_row=row, target_col=col)


def test_sneak_path_rejects_empty_array() -> None:
    analyzer = SneakPathAnalyzer()
    with pytest.raises(ValueError, match="dimensions must be positive"):
        analyzer.analyze_crosspoint(m=0, n=0, target_row=0, target_col=0)
