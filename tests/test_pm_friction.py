"""Friction fixes: lazy package imports, CLI demo, warning dedup.

The lazy-import tests run in a subprocess: once any other test has
imported a submodule, this process can no longer show that a bare
``import commit_or_ask`` loads nothing.
"""

import os
import subprocess
import sys

import pytest

import commit_or_ask
from commit_or_ask.cli import main as cli_main

SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def run_fresh(code):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.abspath(SRC)
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True,
        text=True, env=env)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


# -- lazy imports -------------------------------------------------------


def test_bare_import_loads_no_submodule():
    out = run_fresh(
        "import sys, commit_or_ask\n"
        "print([m for m in sys.modules "
        "if m.startswith('commit_or_ask.')])")
    assert out == "[]"


def test_name_access_loads_only_its_submodule():
    out = run_fresh(
        "import sys\n"
        "from commit_or_ask import Gate\n"
        "print(sorted(m for m in sys.modules "
        "if m.startswith('commit_or_ask.')))")
    # gate + shared _core/spine only: no door submodule rides
    # along (spine is core underneath the doors, 2026-12-31).
    assert out == ("['commit_or_ask._core', "
                   "'commit_or_ask.gate', "
                   "'commit_or_ask.spine']")


def test_submodule_attribute_access_is_lazy():
    out = run_fresh(
        "import sys, commit_or_ask\n"
        "assert 'commit_or_ask.gate' not in sys.modules\n"
        "gate = commit_or_ask.gate\n"
        "print(gate.Gate is commit_or_ask.Gate)")
    assert out == "True"


def test_all_exported_names_resolve():
    assert len(commit_or_ask.__all__) == 238
    assert len(set(commit_or_ask.__all__)) == 238
    for name in commit_or_ask.__all__:
        assert getattr(commit_or_ask, name) is not None, name
    assert set(commit_or_ask.__all__) <= set(dir(commit_or_ask))


def test_star_import_and_unknown_attribute():
    namespace = {}
    exec("from commit_or_ask import *", namespace)
    exported = {k for k in namespace if not k.startswith("__")}
    assert exported == set(commit_or_ask.__all__)
    with pytest.raises(AttributeError):
        commit_or_ask.no_such_name


def test_gate_cost_ratio_no_silent_default():
    # 0.9.0 breaking: no silent prices.
    with pytest.raises(ValueError, match="no silent prices"):
        commit_or_ask.Gate()
    gate = commit_or_ask.Gate(illustrative_prices=True)
    assert gate.cost_ratio == 20.0
    assert gate.illustrative_prices is True
    assert gate.prices_assumed == {"cost_ratio": 20.0, "answer_reliability": 1.0}
    assert "No silent prices" in commit_or_ask.__doc__


# -- CLI demo -------------------------------------------------------------


def test_cli_demo_runs_on_synthetic_data(capsys):
    assert cli_main(["demo", "--n-boot", "20"]) == 0
    out = capsys.readouterr().out
    assert "Demo (synthetic data" in out
    assert "Commit-or-ask demo report" in out
    assert "delta_L" in out
    assert "ask_budget=0.1" in out
    # The default price is stated, not silently assumed.
    assert "ILLUSTRATIVE PRICES ASSUMED" in out and "cost_ratio=20" in out


def test_cli_demo_sample_alias_and_cost_ratio(capsys):
    assert cli_main(["sample", "--cost-ratio", "5",
                     "--n-boot", "0", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert "seed 3" in out
    assert "Cost ratio 5" in out
    with pytest.raises(SystemExit):
        cli_main(["demo", "--cost-ratio", "0"])


# -- grouped-split warning is not duplicated ------------------------------


def test_grouped_warning_full_text_once(tmp_path, capsys):
    import random

    rng = random.Random(0)
    lines = ["case_id,candidate,score,gold,group"]
    for i in range(200):
        gold = rng.randrange(3)
        scores = [rng.gauss(0, 1) for _ in range(3)]
        scores[gold] += 2.0
        for j, score in enumerate(scores):
            lines.append("c%d,cand%d,%.3f,cand%d,group-%d"
                         % (i, j, score, gold, i % 4))
    path = tmp_path / "grouped.csv"
    path.write_text("\n".join(lines) + "\n")
    assert cli_main(["evaluate", str(path), "--cost-ratio", "20", "--answer-reliability", "1", "--n-boot", "10"]) == 0
    captured = capsys.readouterr()
    # Full warning (with group names) once, in the report header;
    # stderr gets a one-line pointer, not a second copy.
    assert captured.out.count("WARNING: group is the split unit") == 1
    assert "Calibration groups" in captured.out
    assert "split unit" in captured.err
    assert "Calibration groups" not in captured.err
    grouped = [line for line in captured.err.splitlines()
               if "grouped split" in line]
    assert len(grouped) == 1


# -- gate warning dedup -----------------------------------------------------


def test_gate_warnings_have_no_duplicates():
    import random
    import warnings

    rng = random.Random(1)
    cases, gold = [], []
    for _ in range(300):
        correct = rng.randrange(3)
        scores = [rng.gauss(0, 1) for _ in range(3)]
        scores[correct] += 0.2  # weak signal: degeneracy territory
        cases.append(scores)
        gold.append(correct)
    gate = commit_or_ask.Gate(cost_ratio=1000.0, answer_reliability=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate.fit(cases, gold, cost_ratios=[1000.0, 1000.0])
    messages = [note["message"] for note in gate.warnings]
    assert len(messages) == len(set(messages))
    emitted = [str(w.message) for w in caught]
    assert len(emitted) == len(set(emitted))
