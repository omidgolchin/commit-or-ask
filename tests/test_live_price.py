"""The cutoff follows the price of this case, live."""
import math
import random

import pytest

from commit_or_ask import Gate, evaluate


def _data(n=800, seed=0):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        top = 0.5 + 0.5 * rng.random()
        cases.append([top, 1.0 - top])
        gold.append(0 if rng.random() < top else 1)
    return cases, gold


def _gate(cost_ratio=5, reliability=1.0, **fit):
    cases, gold = _data()
    return Gate(signal="top1", score_type="probabilities",
                cost_ratio=cost_ratio, answer_reliability=reliability
                ).fit(cases, gold, **fit)


def test_price_changes_the_decision():
    gate = _gate()
    case = [0.85, 0.15]
    cheap_mistake = gate.decide(case, error_cost=2, ask_cost=1)
    dear_mistake = gate.decide(case, error_cost=100, ask_cost=1)
    assert cheap_mistake.action == "commit"
    assert dear_mistake.action == "ask"
    assert cheap_mistake.threshold < dear_mistake.threshold


@pytest.mark.parametrize("reliability", [1.0, 0.8])
@pytest.mark.parametrize("ratio", [0.5, 1.5, 3, 7, 20, 150])
def test_any_price_matches_a_fresh_fit(ratio, reliability):
    live = _gate(reliability=reliability).threshold_for(ratio)
    fresh = _gate(cost_ratio=ratio, reliability=reliability).threshold
    cases, gold = _data()
    ask_loss = 1 + (1 - reliability) * ratio

    def loss(cut):
        return sum(ask_loss if c[0] < cut else (0 if g == 0 else ratio)
                   for c, g in zip(cases, gold))

    assert loss(live) == pytest.approx(loss(fresh))


def test_dearer_mistakes_never_mean_fewer_questions():
    gate = _gate()
    cuts = [gate.threshold_for(r) for r in (0.1, 1, 2, 5, 10, 50, 1000)]
    assert cuts == sorted(cuts)


def test_free_mistake_and_free_question():
    gate = _gate()
    assert gate.decide([0.5, 0.5], error_cost=0, ask_cost=1).action == "commit"
    assert gate.decide([1.0, 0.0], error_cost=5, ask_cost=0).action == "ask"


def test_named_cutoff_does_not_move():
    gate = _gate(ask_budget=0.1)
    a, b = [gate.decide([0.6, 0.4], threshold_name="ask_budget=0.1",
                        error_cost=e, ask_cost=1).threshold for e in (1, 500)]
    assert a == b


def test_saved_gate_keeps_following_the_price():
    gate = _gate()
    loaded = Gate.from_json(gate.to_json())
    for ratio in (1, 4, 60):
        assert loaded.threshold_for(ratio) == gate.threshold_for(ratio)


def test_gate_saved_before_0_11_warns_instead_of_guessing():
    data = _gate().to_dict()
    del data["price_curve"]
    old = Gate.from_dict(data)
    with pytest.warns(UserWarning, match="saved before 0.11"):
        decision = old.decide([0.85, 0.15], error_cost=100, ask_cost=1)
    assert decision.threshold == old.threshold
    with pytest.raises(RuntimeError, match="price curve"):
        old.threshold_for(7)


def test_evaluation_charges_what_decide_would_do():
    gate = _gate()
    cases, gold = _data(400, seed=1)
    rng = random.Random(2)
    errors = [rng.choice([2.0, 10.0, 80.0]) for _ in cases]
    asks = [rng.choice([1.0, 3.0]) for _ in cases]
    total = 0.0
    for case, answer, error, ask in zip(cases, gold, errors, asks):
        decision = gate.decide(case, error_cost=error, ask_cost=ask)
        if decision.action == "ask":
            total += ask
        elif answer != decision.choice:
            total += error
    row = evaluate(gate, cases, gold, error_costs=errors, ask_costs=asks,
                   n_boot=50)["by_cost_ratio"][5.0]
    assert row["gate_loss"] == pytest.approx(total / len(cases))
    assert row["threshold_moves_with_price"] is True


def test_changing_a_setting_drops_the_curve():
    gate = _gate()
    gate.answer_reliability = 0.5
    with pytest.raises(RuntimeError):
        gate.threshold_for(5)


@pytest.mark.parametrize("bad", [-1, float("nan"), "5", True])
def test_bad_price_is_refused(bad):
    with pytest.raises(ValueError):
        _gate().threshold_for(bad)
    assert math.isinf(_gate().threshold_for(float("inf")))
