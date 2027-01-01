"""Is the model good enough to act at all?"""
import json
import os
import random
import subprocess
import sys

import pytest

from commit_or_ask import model_check
from commit_or_ask.cli import main
from commit_or_ask.readiness import check_rows, markdown_model_check


def _rows(n, accuracy, useful, seed=0):
    """(confidence, right) pairs; useful says if confidence tracks truth."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        right = rng.random() < accuracy
        conf = (rng.betavariate(8, 1) if right else rng.betavariate(2, 3)) \
            if useful else rng.random()
        rows.append((conf, right))
    return rows


def _check(rows, ratio=5, **kwargs):
    return check_rows(rows, cost_ratio=ratio, answer_reliability=1.0,
                      **kwargs)


def test_a_useful_model_is_cleared():
    result = _check(_rows(600, 0.8, True))
    assert result["verdict"] == "act_above_cutoff"
    assert result["weak_spot"] is None
    assert result["cost_per_case"] < result["always_ask_cost"]


def test_confidence_that_says_nothing_is_named():
    result = _check(_rows(600, 0.7, False), ratio=20)
    assert result["verdict"] == "keep_asking"
    assert result["weak_spot"] == "confidence"
    assert result["perfect_confidence_cost"] < 0.5
    assert "confidence" in result["reason"]


def test_a_weak_model_is_named():
    result = _check(_rows(600, 0.3, False), ratio=20)
    assert (result["verdict"], result["weak_spot"]) == ("keep_asking",
                                                        "model")


def test_few_cases_give_no_verdict():
    assert _check(_rows(120, 0.9, True))["verdict"] == "not_enough_data"


def test_a_handful_of_lucky_cases_is_not_enough():
    # Two cases out of 400 stand out and happen to be right.
    rng = random.Random(1)
    rows = [(0.5 * rng.random(), rng.random() < 0.5) for _ in range(398)]
    rows += [(0.99, True), (0.98, True)]
    assert _check(rows, ratio=20)["verdict"] == "keep_asking"


def test_noise_is_rarely_cleared():
    cleared = sum(_check(_rows(300, 0.7, False, seed=s), ratio=20)["verdict"]
                  == "act_above_cutoff" for s in range(40))
    assert cleared <= 1


def test_groups_widen_the_error():
    rows = _rows(300, 0.8, True) * 2
    alone = _check(rows)
    grouped = _check(rows, groups=list(range(300)) * 2)
    assert grouped["saving_standard_error"] > alone["saving_standard_error"]


def test_unreliable_answers_make_asking_dearer():
    result = check_rows(_rows(400, 0.8, True), cost_ratio=10,
                        answer_reliability=0.9)
    assert result["always_ask_cost"] == pytest.approx(2.0)


def test_candidate_scores_and_unknown_answers():
    rng = random.Random(3)
    cases: list = []
    gold: list = []
    for _ in range(500):
        top = 0.5 + 0.5 * rng.random()
        cases.append([top, 1 - top])
        gold.append(0 if rng.random() < top else 1)
    gold[:20] = [None] * 20
    result = model_check(cases, gold, cost_ratio=3, answer_reliability=1.0,
                         score_type="probabilities")
    assert result["n"] == 480


def test_import_order_does_not_matter():
    """The function must not be shadowed by a module of the same name."""
    code = ("from commit_or_ask.readiness import check_rows\n"
            "from commit_or_ask import model_check\n"
            "assert callable(model_check)")
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": "src"})


def test_prices_are_required():
    with pytest.raises(ValueError, match="silent prices"):
        check_rows(_rows(300, 0.8, True))
    labelled = check_rows(_rows(300, 0.8, True), illustrative_prices=True)
    assert labelled["prices_assumed"] == {"cost_ratio": 20.0,
                                          "answer_reliability": 1.0}
    assert "Illustrative prices" in markdown_model_check(labelled)


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "log.csv"
    lines = ["id,score,correct"]
    lines += ["%d,%.4f,%d" % (i, c, r)
              for i, (c, r) in enumerate(_rows(400, 0.8, True))]
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_command_prints_a_plain_answer(log, capsys):
    assert main(["check", log, "--cost-ratio", "5",
                 "--answer-reliability", "1"]) == 0
    assert "Yes, above a cutoff" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["check", "audit"])
def test_json_output_is_valid(command, log, capsys):
    main([command, log, "--cost-ratio", "5", "--answer-reliability", "1",
          "--json"])
    out = capsys.readouterr().out
    json.loads(out, parse_constant=lambda name: pytest.fail(name))


def test_command_reads_candidate_logs(capsys):
    main(["check", "examples/logged_scores.csv", "--cost-ratio", "20",
          "--answer-reliability", "1", "--json"])
    assert json.loads(capsys.readouterr().out)["verdict"]


def test_command_explains_a_missing_file(capsys):
    with pytest.raises(SystemExit):
        main(["check", "nope.csv", "--cost-ratio", "5",
              "--answer-reliability", "1"])
    assert "not found" in capsys.readouterr().err
