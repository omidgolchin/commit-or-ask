import random

import pytest

from commit_or_ask import Gate
from commit_or_ask_labs import (
    BlackBoxSampler, calibrate_perturbation, make_perturbation,
    markdown_perturbation_report, perturbation_levels,
)
from commit_or_ask_labs.perturb import PERTURBATION_KINDS, STRENGTH_LADDER

TEXT = "Please help me check my card balance quickly today"


def test_strength_zero_and_none_are_identity():
    for kind in PERTURBATION_KINDS:
        p = make_perturbation(0.0, kind=kind)
        assert p(TEXT, random.Random(0), 1) == TEXT
    p = make_perturbation(0.9, kind="none")
    assert p(TEXT, random.Random(0), 1) == TEXT
    assert p("", random.Random(0), 1) == ""


def test_make_perturbation_validation_and_non_text():
    with pytest.raises(ValueError):
        make_perturbation(1.5)
    with pytest.raises(ValueError):
        make_perturbation(-0.1)
    with pytest.raises(ValueError):
        make_perturbation(0.5, kind="paraphrase-magic")
    p = make_perturbation(0.5)
    with pytest.raises(TypeError, match="perturb_for_strength"):
        p({"image": 1}, random.Random(0), 1)


def test_perturbation_deterministic_given_seed():
    for kind in PERTURBATION_KINDS:
        p = make_perturbation(0.5, kind=kind)
        a = [p(TEXT, random.Random(7), i) for i in range(3)]
        b = [p(TEXT, random.Random(7), i) for i in range(3)]
        assert a == b
        assert all(x.split() for x in a)  # never empty


def test_extreme_dropout_keeps_one_word():
    p = make_perturbation(1.0, kind="word_dropout")
    out = p(TEXT, random.Random(0), 1)
    assert len(out.split()) == 1
    p = make_perturbation(1.0, kind="truncation")
    assert len(p(TEXT, random.Random(0), 1).split()) == 1


def test_dropout_strength_monotone_in_expectation():
    text = " ".join("w%d" % i for i in range(50))
    kept = []
    for s in (0.1, 0.5, 0.9):
        p = make_perturbation(s, kind="word_dropout")
        rng = random.Random(0)
        kept.append(sum(len(p(text, rng, i).split())
                        for i in range(50)) / 50)
    assert kept[0] > kept[1] > kept[2]


def test_levels_cover_ladder():
    levels = perturbation_levels()
    assert [lv["strength"] for lv in levels] == list(STRENGTH_LADDER)
    assert levels[0]["level"] == 0


def _keyword_predict(text):
    # Deterministic black box: label by surviving keywords.
    t = text.lower()
    if "card" in t and "balance" in t:
        return "balance"
    if "card" in t:
        return "card"
    return "other"


def _cases(n=200):
    inputs, gold = [], []
    for i in range(n):
        if i % 2:
            inputs.append("check my card balance please today now")
            gold.append("balance")
        else:
            # Fragile: one keyword carries the label, and the
            # gold says the system is wrong on these.
            inputs.append("card")
            gold.append("balance")
    return inputs, gold


def test_calibrate_finds_or_honestly_misses():
    inputs, gold = _cases()
    report = calibrate_perturbation(
        _keyword_predict, inputs, gold,
        strengths=[0.0, 0.2, 0.5], kind="word_dropout",
        n_samples=5, seed=0, cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
    rows = report["rows"]
    # Identity control: deterministic box is unanimous, no flips,
    # AUROC 0.5 by ties.
    assert rows[0]["unanimous_rate"] == 1.0
    assert rows[0]["flip_rate"] == 0.0
    assert rows[0]["auroc_disagreement_vs_error"] == \
        pytest.approx(0.5)
    assert rows[0]["verdict"] == "too_weak"
    assert rows[2]["flip_rate"] > rows[1]["flip_rate"] > 0
    assert report["total_predict_calls"] == 3 * 200 * 5
    assert report["recommendation"]["verdict"] in (
        "usable_strength_found", "no_signal_floor")
    md = markdown_perturbation_report(report)
    assert "| strength |" in md and "Recommendation:" in md


def test_calibrate_no_signal_floor_when_unmovable():
    # Constant predictor: no perturbation can move it.
    inputs, gold = _cases(100)
    report = calibrate_perturbation(
        lambda x: "balance", inputs, gold,
        strengths=[0.2, 0.8], kind="mixed", seed=0, cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
    rec = report["recommendation"]
    assert rec["verdict"] == "no_signal_floor"
    assert rec["floor"] == "all_too_weak"
    assert rec["strength"] is None
    assert all(r["unanimous_rate"] == 1.0 for r in report["rows"])


def test_calibrate_gate_delta_l_and_net():
    inputs, gold = _cases(400)
    report = calibrate_perturbation(
        _keyword_predict, inputs, gold, strengths=[0.5],
        kind="word_dropout", seed=0, call_cost_in_asks=0.1, cost_ratio=20.0, answer_reliability=1.0)
    gate = report["rows"][0]["gate"]
    assert gate is not None
    assert gate["n_cal"] + gate["n_test"] == 400
    assert gate["net_delta_l"] == pytest.approx(
        gate["delta_l"] + 4 * 0.1)


def test_calibrate_custom_perturb_for_non_text():
    # Numeric inputs with a modality-native perturbation.
    def factory(strength):
        def perturb(x, rng, i):
            return x + rng.uniform(-strength, strength)
        return perturb

    inputs = [float(i % 10) for i in range(200)]
    gold = ["big" if x >= 5 else "small" for x in inputs]
    report = calibrate_perturbation(
        lambda x: "big" if x >= 5 else "small", inputs, gold,
        strengths=[0.0, 1.0], perturb_for_strength=factory, seed=0, cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
    assert report["kind"] == "custom"
    assert report["rows"][0]["unanimous_rate"] == 1.0
    assert report["rows"][1]["flip_rate"] > 0


def test_calibrate_validation():
    with pytest.raises(ValueError):
        calibrate_perturbation(_keyword_predict, [], [], cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
    with pytest.raises(ValueError):
        calibrate_perturbation(_keyword_predict, ["a"], ["a", "b"], cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
    with pytest.raises(ValueError):
        calibrate_perturbation(_keyword_predict, ["a"], ["a"],
                               strengths=[], cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
    with pytest.raises(ValueError):
        calibrate_perturbation(_keyword_predict, ["a"], ["a"],
                               kind="nope", cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
    with pytest.raises(ValueError):
        calibrate_perturbation(_keyword_predict, ["a"], ["a"],
                               n_samples=1, cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)


def test_perturbation_feeds_black_box_sampler_and_gate():
    sampler = BlackBoxSampler(
        _keyword_predict, n_samples=5,
        perturb=make_perturbation(0.4, kind="word_dropout"),
        seed=0, cache=False, call_cost_in_asks=0.0)
    inputs, gold = _cases(200)
    adapted, results = sampler.sample_many(
        inputs, gold=gold, candidate="first")
    assert len(results) == 200
    gate = Gate(score_type="scores", signal="margin", cost_ratio=20, answer_reliability=1.0)
    gate.fit(adapted.cases, adapted.gold, ask_budget=0.10)
    decision, sampled = sampler.decide(
        inputs[1], gate, candidate="first")
    assert sampled.first_label == "balance"
    assert decision.action in ("commit", "ask")
