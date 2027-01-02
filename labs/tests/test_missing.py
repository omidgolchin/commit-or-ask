"""Missing-information signals added to confidence."""
import random
import runpy
from pathlib import Path

import pytest

from commit_or_ask_labs import MissingInfoGate, missing_fields


def _data(n, seed):
    """Confident either way; only the missing signal tells them apart."""
    rng = random.Random(seed)
    confidence, missing, right = [], [], []
    for _ in range(n):
        vague = rng.random() < 0.4
        confidence.append(0.9 + 0.1 * rng.random())
        missing.append({"ambiguity": min(1, max(0, rng.gauss(
            0.7 if vague else 0.2, 0.12)))})
        right.append(not vague)
    return confidence, missing, right


def _gate():
    return MissingInfoGate(cost_ratio=20, answer_reliability=1.0).fit(
        *_data(500, 0))


def test_it_helps_when_confidence_hides_the_gap():
    result = _gate().evaluate(*_data(500, 1), n_boot=300)
    cost = result["cost_per_case"]
    assert cost["with_missing_info"] < 0.8 < cost["confidence_only"]
    assert result["minus_confidence_only"]["interval"][1] < 0


def test_a_useless_signal_does_not_open_the_door():
    rng = random.Random(5)
    confidence, _, right = _data(500, 2)
    noise = [{"ambiguity": rng.random()} for _ in right]
    gate = MissingInfoGate(cost_ratio=20, answer_reliability=1.0).fit(
        confidence, noise, right)
    fresh_confidence, _, fresh_right = _data(500, 3)
    fresh_noise = [{"ambiguity": rng.random()} for _ in fresh_right]
    cost = gate.evaluate(fresh_confidence, fresh_noise, fresh_right,
                         n_boot=0)["cost_per_case"]
    assert cost["with_missing_info"] < 1.15


def test_decision_carries_the_question_only_when_asking():
    gate = _gate()
    ask = gate.decide(0.97, {"ambiguity": 0.9}, question="Which bolt?")
    act = gate.decide(0.97, {"ambiguity": 0.0}, question="Which bolt?")
    assert (ask.action, ask.question) == ("ask", "Which bolt?")
    assert (act.action, act.question) == ("commit", None)


def test_signals_must_match_the_fit():
    with pytest.raises(ValueError, match="expected the signals"):
        _gate().decide(0.9, {"risk": 0.1})


def test_bad_input_is_refused():
    gate = MissingInfoGate(cost_ratio=5, answer_reliability=1.0)
    with pytest.raises(RuntimeError, match="fit"):
        gate.decide(0.9, {"ambiguity": 0.1})
    with pytest.raises(ValueError, match="align"):
        gate.fit([0.9], [], [True])
    with pytest.raises(ValueError, match="between 0 and 1"):
        gate.fit([90.0, 10.0], [{"a": 0}, {"a": 1}], [True, False])
    with pytest.raises(ValueError, match="silent prices"):
        MissingInfoGate()


def test_missing_fields_names_the_gap():
    found = missing_fields(
        ["part", "destination", "torque"],
        {"part": "", "destination": "tray 1"},
        options={"part": ["M6x20", "M8x20"], "torque": ["8 Nm"]})
    assert found["missing"] == ["part"]
    assert found["share"] == pytest.approx(1 / 3)
    assert found["question"] == "Which part: M6x20 or M8x20?"


def test_nothing_missing():
    assert missing_fields(["part"], {"part": "M6x20"}) == {
        "missing": [], "share": 0.0, "question": None}


def test_robot_example_numbers(capsys):
    """The numbers quoted in docs/missing.md."""
    path = Path(__file__).parents[1] / "examples" / "robot_missing_info.py"
    runpy.run_path(str(path), run_name="__main__")
    out = capsys.readouterr().out.split("costs 20 questions")[1]
    rows = {line.split()[0]: line.split()[1:] for line in out.splitlines()
            if line and line[0] in "acfw"}
    assert rows["with_missing_info"] == ["0.87", "0.86", "0.79"]
    assert rows["confidence_only"] == ["0.95", "0.92", "0.88"]
    assert rows["fixed_0.80"] == ["0.77", "0.89", "0.67"]
