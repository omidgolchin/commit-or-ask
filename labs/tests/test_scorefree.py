import random
import warnings

import pytest

from commit_or_ask import Gate, evaluate, triage
from commit_or_ask_labs import (
    BlackBoxSampler, agreement_signal, from_agreement, net_delta_l,
    rank_by_text_uncertainty, text_signals,
)


def test_agreement_signal_counts_and_ties():
    sig = agreement_signal(["a", "b", "a", "c", "a"])
    assert sig["top_label"] == "a"
    assert sig["runner_up"] == "b"
    assert sig["agreement_rate"] == pytest.approx(0.6)
    assert sig["margin"] == pytest.approx(0.4)
    assert sig["distinct"] == 3
    # Tie: first appearance wins, so the original call breaks it.
    assert agreement_signal(["b", "a"])["top_label"] == "b"
    with pytest.raises(ValueError):
        agreement_signal(["only-one"])


def test_from_agreement_gate_ready_and_gold_mapping():
    cases, gold, labels, groups = from_agreement(
        [["a", "a", "b"], ["b", "b", "b"], ["a", "c", "c"],
         ["a", "a", "a"]],
        gold=["a", "b", "x", None], case_ids=["c1", "c2", "c3", "c4"])
    assert cases[0] == pytest.approx([2 / 3, 1 / 3])
    assert labels[1] == ["b", None]      # unanimous placeholder
    assert cases[1] == [1.0, 0.0]
    assert gold == [0, 0, "wrong", None]  # never-sampled = known-wrong
    gate = Gate(score_type="probabilities", cost_ratio=5, answer_reliability=1.0)
    gate.fit(cases, gold)
    result = evaluate(gate, cases, gold, n_boot=0)
    assert result["n_known_wrong"] == 1
    rows = triage(cases, labels=labels, score_type="probabilities")
    assert rows[0]["confidence"] <= rows[-1]["confidence"]


def test_from_agreement_fixed_labels():
    cases, gold, labels, _ = from_agreement(
        [["a", "b"], ["b", "b"]], gold=[1, "b"], labels=["a", "b", "c"])
    assert cases[0] == pytest.approx([0.5, 0.5, 0.0])
    assert gold == [1, 1]
    assert labels[0] == ["a", "b", "c"]
    with pytest.raises(ValueError):
        from_agreement([["a", "z"]], labels=["a", "b"])
    with pytest.raises(ValueError):
        from_agreement([["a", "b"]], gold=["z"], labels=["a", "b"])


def test_from_agreement_unanimous_warns():
    with pytest.warns(UserWarning, match="unanimous"):
        from_agreement([["a", "a"], ["b", "b", "b"]])


def test_sampler_cost_cache_and_perturb():
    calls = []

    def predict(x):
        calls.append(x)
        return "a" if "x" in x else "b"

    sampler = BlackBoxSampler(
        predict, n_samples=4, call_cost_in_asks=0.25,
        perturb=lambda x, rng, i: x + "?" if i == 3 else x)
    result = sampler.sample("x")
    assert result.samples == ["a", "a", "a", "a"]
    assert result.extra_calls == 3
    assert result.resample_cost_asks == pytest.approx(0.75)
    again = sampler.sample("x")
    assert again.cached and again.n_calls == 0
    assert len(calls) == 4  # cache made no new calls
    summary = sampler.cost_summary()
    assert summary["total_calls"] == 4
    assert summary["cache_hits"] == 1
    sampler.clear_cache()
    sampler.sample("x")
    assert len(calls) == 8


def test_sampler_deterministic_seed_and_decide():
    def make():
        rng = random.Random(7)
        return BlackBoxSampler(
            lambda x: rng.choice(["a", "a", "b"]), n_samples=5,
            seed=1, cache=False, call_cost_in_asks=0.0)

    adapted, results = make().sample_many(["x"] * 20)
    adapted2, results2 = make().sample_many(["x"] * 20)
    assert [r.samples for r in results] == \
        [r.samples for r in results2]

    gate = Gate(score_type="probabilities", cost_ratio=5, answer_reliability=1.0)
    gate.fit(adapted.cases, [0] * 20)
    decision, sampled = make().decide("x", gate)
    assert decision.action in ("commit", "ask")
    assert decision.label == sampled.label


def test_sampler_rejects_bad_inputs():
    with pytest.raises(ValueError):
        BlackBoxSampler(lambda x: "a", n_samples=1, call_cost_in_asks=0.0)
    with pytest.raises(ValueError):
        BlackBoxSampler(lambda x: "a", call_cost_in_asks=-1)
    with pytest.raises(ValueError):
        BlackBoxSampler("not-callable", call_cost_in_asks=0.0)


def test_net_delta_l_prices_resampling():
    assert net_delta_l(-1.0, 5, 0.1) == pytest.approx(-0.6)
    assert net_delta_l(-0.3, 5, 0.1) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        net_delta_l(-1.0, 1, 0.1)


def test_text_signals_weak_and_ranked():
    hedged = text_signals("Maybe it could be around five, I think?")
    plain = text_signals("The answer is five.")
    assert hedged["hedge_count"] >= 3
    assert hedged["weak_uncertainty"] > plain["weak_uncertainty"]
    assert "weak" in hedged["basis"]
    rows = rank_by_text_uncertainty(
        ["The answer is five.", "Perhaps it might be five?"],
        case_ids=["p", "h"])
    assert rows[0]["case_id"] == "h"
    with pytest.raises(ValueError):
        text_signals(42)


def test_agreement_beats_random_on_synthetic_black_box():
    # Cases are easy (system mostly right and consistent) or hard
    # (system flips and is often wrong): agreement must rank errors.
    rng = random.Random(3)
    samples, gold = [], []
    for i in range(600):
        hard = i % 2 == 0
        truth = "a"
        p_right = 0.55 if hard else 0.95
        samples.append([
            truth if rng.random() < p_right else "b"
            for _ in range(5)])
        gold.append(truth)
    cases, gold_idx, labels, _ = from_agreement(samples, gold=gold)
    half = len(cases) // 2
    gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
    gate.fit(cases[:half], gold_idx[:half])
    result = evaluate(gate, cases[half:], gold_idx[half:], n_boot=200)
    assert result["auroc"] > 0.7
    row = result["by_cost_ratio"][20.0]
    assert row["delta_L"] < 0
    assert row["delta_L"] < row["random_gate_loss"] \
        - row["always_commit_loss"]


def test_from_agreement_first_candidate():
    # Original answer "a"; resamples mostly flip to "b". Plurality
    # would commit "b"; candidate="first" gates the original "a"
    # with agreement share 1/5.
    cases, gold, labels, _ = from_agreement(
        [["a", "b", "b", "b", "c"], ["b", "b", "a", "b", "b"]],
        gold=["a", "a"], candidate="first")
    assert cases[0] == pytest.approx([0.2, 0.0])
    assert labels[0] == ["a", None]
    assert gold == [0, "wrong"]
    with pytest.raises(ValueError):
        from_agreement([["a", "b"]], candidate="first",
                       labels=["a", "b"])
    with pytest.raises(ValueError):
        from_agreement([["a", "b"]], candidate="median")


def test_first_candidate_gate_keeps_original_as_choice():
    # Agreement below half must not flip the commit candidate:
    # with score_type="scores" the original stays choice 0 and
    # a correct original counts correct.
    samples = [["a", "b", "b", "b", "b"]] * 10 + \
        [["a", "a", "a", "a", "b"]] * 10
    cases, gold, labels, _ = from_agreement(
        samples, gold=["a"] * 20, candidate="first")
    gate = Gate(score_type="scores", signal="margin",
                cost_ratio=5, answer_reliability=1.0)
    gate.fit(cases, gold)
    result = evaluate(gate, cases, gold, n_boot=0)
    assert result["error_rate_always_commit"] == 0.0
