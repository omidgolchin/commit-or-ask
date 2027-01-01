"""Regression tests from the 2026-12-21 external review."""
import pytest

from commit_or_ask import __version__
from commit_or_ask import Gate, build_report, evaluate
from commit_or_ask.cli import main

CASES = [[2.0, 0.0], [0.1, 0.0], [0.0, 2.0], [0.0, 0.1]] * 10
GOLD = [0, 1, 1, 0] * 10


def test_evaluate_defaults_to_fitted_ratios():
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(CASES, GOLD)
    result = evaluate(gate, CASES, GOLD, n_boot=0)
    assert sorted(result["by_cost_ratio"]) == [20.0]


def test_build_report_defaults_to_fitted_ratios():
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(CASES, GOLD)
    report = build_report(gate, CASES, GOLD, n_boot=0)
    assert "20" in report


def test_evaluate_explicit_unfitted_ratio_still_refused():
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(CASES, GOLD)
    with pytest.raises(RuntimeError):
        evaluate(gate, CASES, GOLD, cost_ratios=[5.0], n_boot=0)


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "commit-or-ask %s" % __version__ in capsys.readouterr().out


def test_evaluate_unfitted_gate_says_not_fitted():
    with pytest.raises(RuntimeError, match="gate is not fitted"):
        evaluate(Gate(cost_ratio=20.0, answer_reliability=1.0), CASES, GOLD, n_boot=0)
