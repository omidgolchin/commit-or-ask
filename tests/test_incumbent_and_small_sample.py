"""Current-cutoff comparison and the small-sample warning."""
import random
import runpy
import warnings
from pathlib import Path

import pytest

from commit_or_ask import Gate, build_report, evaluate, from_label_scores
from commit_or_ask.cli import main as cli_main


def make(n, seed, error=0.25):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        top = rng.uniform(0.45, 1.0)  # first option always leads
        cases.append([top, (1 - top) * 0.7, (1 - top) * 0.3])
        gold.append(1 if rng.random() < error * 2 * (1 - top) / 0.6 else 0)
    return cases, gold


def fitted(n=1000, **kwargs):
    gate = Gate(score_type="probabilities", cost_ratio=20,
                answer_reliability=1.0, **kwargs)
    return gate.fit(*make(n, 1)) or gate


def hand_loss(cases, gold, cutoff, ratio):
    return sum(1.0 if max(c) < cutoff else (0.0 if g == 0 else ratio)
               for c, g in zip(cases, gold)) / len(cases)


def test_incumbent_loss_matches_hand_count():
    gate, (cases, gold) = fitted(), make(800, 2)
    out = evaluate(gate, cases, gold, incumbent_threshold=0.8, n_boot=200)
    row = out["incumbent"]["by_cost_ratio"][20]
    assert row["incumbent_loss"] == pytest.approx(
        hand_loss(cases, gold, 0.8, 20))
    assert row["gate_loss"] == pytest.approx(
        out["by_cost_ratio"][20]["gate_loss"])
    assert row["gate_minus_incumbent"] == pytest.approx(
        row["gate_loss"] - row["incumbent_loss"])
    low, high = row["gate_minus_incumbent_ci"]
    assert low <= row["gate_minus_incumbent"] <= high


def test_same_rule_gives_exactly_zero_difference():
    gate, (cases, gold) = fitted(signal="top1"), make(500, 3)
    out = evaluate(gate, cases, gold, n_boot=100,
                   incumbent_threshold=gate.thresholds[20])
    row = out["incumbent"]["by_cost_ratio"][20]
    assert row["gate_minus_incumbent"] == pytest.approx(0)
    assert row["verdict"] == "no clear difference"


def test_per_case_costs_and_unknown_gold():
    gate, (cases, gold) = fitted(), make(300, 4)
    gold[0] = None
    errors = [10.0 + (i % 5) for i in range(300)]
    out = evaluate(gate, cases, gold, incumbent_threshold=0.8, n_boot=0,
                   error_costs=errors, ask_costs=[2.0] * 300)
    row = out["incumbent"]["by_cost_ratio"][20]
    expected = sum(2.0 if max(c) < 0.8 else (0.0 if g == 0 else e)
                   for c, g, e in list(zip(cases, gold, errors))[1:]) / 299
    assert row["incumbent_loss"] == pytest.approx(expected)
    assert row["gate_loss"] == pytest.approx(
        out["by_cost_ratio"][20]["gate_loss"])
    assert row["gate_minus_incumbent_ci"] is None


def test_absent_by_default_and_bad_value_rejected():
    gate, (cases, gold) = fitted(), make(200, 5)
    assert evaluate(gate, cases, gold, n_boot=0)["incumbent"] is None
    assert "current cutoff" not in build_report(gate, cases, gold, n_boot=0)
    with pytest.raises(ValueError):
        evaluate(gate, cases, gold, n_boot=0,
                 incumbent_threshold=float("nan"))


def test_report_and_cli_show_the_table(tmp_path, capsys):
    gate, (cases, gold) = fitted(), make(400, 6)
    text = build_report(gate, cases, gold, n_boot=50,
                        incumbent_threshold=0.8)
    assert "## Against your current cutoff (0.8)" in text
    path = tmp_path / "log.csv"
    path.write_text("case_id,candidate,score,gold,group\n" + "".join(
        "%d,c%d,%.4f,c%d,\n" % (i, j, s, g)
        for i, (c, g) in enumerate(zip(cases, gold))
        for j, s in enumerate(c)))
    assert cli_main(["evaluate", str(path), "--cost-ratio", "20",
                     "--answer-reliability", "1", "--n-boot", "20",
                     "--score-type", "probabilities",
                     "--incumbent", "0.8"]) == 0
    assert "Against your current cutoff" in capsys.readouterr().out


def test_small_sample_warning_counts_mistakes_not_only_rows():
    def notes(cases, gold):
        gate = Gate(score_type="probabilities", cost_ratio=20,
                    answer_reliability=1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gate.fit(cases, gold)
        return gate, [str(w.message) for w in caught
                      if "labelled cases" in str(w.message)]
    gate, seen = notes(*make(30, 7))
    assert len(seen) == 1 and gate.fit_info["small_sample"]
    gate, seen = notes(*make(1000, 8))
    assert not seen and not gate.fit_info["small_sample"]
    cases, _ = make(1000, 9)
    gate, seen = notes(cases, [0] * 995 + [1] * 5)
    assert len(seen) == 1 and gate.fit_info["n_wrong_top"] == 5


def test_decision_model_answers_plug_in():
    answers = [{"billing": 0.92, "technical": 0.05, "sales": 0.03}]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cases, gold, labels, _ = from_label_scores(
            answers, gold=["billing"], complete=True)
    assert cases == [[0.92, 0.05, 0.03]] and gold == [0]


def test_example_runs(capsys):
    root = Path(__file__).resolve().parents[1]
    runpy.run_path(str(root / "examples" / "decision_model.py"),
                   run_name="__main__")
    assert "0.80 cutoff" in capsys.readouterr().out
