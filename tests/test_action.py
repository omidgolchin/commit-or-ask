import pytest

from commit_or_ask.action import (
    ActionCase, ActionGate, evaluate_action, from_action_logs)


def case(**kw):
    base = dict(scores=[0.6, 0.4], labels=["A", "B"],
                wrong_costs=[0, 50], ask_cost=1.0, stop_cost=3.0)
    base.update(kw)
    return ActionCase(**base)


def test_ask_when_expected_commit_loss_high():
    d = ActionGate().decide(case())
    assert d.action == "ask"
    assert d.expected_losses["commit"] == pytest.approx(20.0)


def test_commit_when_confident_and_cheap():
    d = ActionGate().decide(case(scores=[0.99, 0.01],
                                 wrong_costs=[0, 10]))
    assert d.action == "commit"


def test_asymmetric_costs_change_decision():
    # Same scores, cheap escape -> commit; expensive escape -> ask.
    cheap = ActionGate().decide(case(wrong_costs=[0, 1]))
    dear = ActionGate().decide(case(wrong_costs=[0, 500]))
    assert cheap.action == "commit"
    assert dear.action == "ask"


def test_safety_critical_never_commits_without_floor():
    d = ActionGate().decide(case(scores=[0.999, 0.001],
                                 tier="safety_critical"))
    assert d.action != "commit"
    assert d.safety_blocked


def test_safety_floor_declared_and_met():
    g = ActionGate(safety_min_top1=0.99)
    d = g.decide(case(scores=[0.995, 0.005], wrong_costs=[0, 10],
                      tier="safety_critical"))
    assert d.action == "commit"


def test_deadline_makes_ask_infeasible_stop_wins():
    d = ActionGate().decide(case(tier="safety_critical",
                                 ask_latency_s=10, deadline_s=2))
    assert d.action == "stop"
    assert not d.feasible["ask"]


def test_delay_cost_priced():
    d = ActionGate().decide(case(ask_latency_s=100,
                                 delay_cost_per_s=1.0))
    assert d.expected_losses["ask"] == pytest.approx(101.0)
    assert d.action == "stop"


def test_escalate_door():
    d = ActionGate().decide(case(ask_cost=100, stop_cost=100,
                                 escalate_cost=2.0))
    assert d.action == "escalate"


def test_operator_reliability_residual():
    d = ActionGate().decide(case(operator_reliability=0.5))
    assert d.expected_losses["ask"] == pytest.approx(1 + 0.5 * 20)


def test_no_costs_declared_raises():
    with pytest.raises(ValueError, match="declared"):
        ActionGate().decide(ActionCase(scores=[0.6, 0.4]))


def test_cost_matrix():
    g = ActionGate(cost_matrix=[[0, 50], [5, 0]])
    d = g.decide(ActionCase(scores=[0.6, 0.4], ask_cost=1,
                            stop_cost=3))
    assert d.action == "ask"


def test_ask_capacity_rationing_keeps_biggest_saving():
    cases = [case(wrong_costs=[0, 10], stop_cost=None),
             case(wrong_costs=[0, 500], stop_cost=None),
             case(wrong_costs=[0, 50], stop_cost=None)]
    ds = ActionGate().decide_many(cases, ask_capacity=1)
    asks = [i for i, d in enumerate(ds) if d.action == "ask"]
    assert asks == [1]
    assert "rationed" in ds[0].reason or ds[0].action != "ask"


def test_evaluate_action_beats_always_commit():
    cases = []
    for i in range(200):
        gold = 0 if i % 5 else 1
        cases.append(case(gold=gold))
    out = evaluate_action(cases, ActionGate(), n_boot=200)
    assert out["gate_loss"] < out["always_commit_loss"]
    assert out["delta_ci95"][1] < 0
    assert out["n"] == 200


def test_from_action_logs():
    cases = from_action_logs([
        {"probs": [0.7, 0.3], "actions": ["pass", "scrap"],
         "outcome": "pass", "tier": "costly", "wrong_costs": [0, 9],
         "cell": "line-3"}])
    assert cases[0].labels == ["pass", "scrap"]
    assert cases[0].context == {"cell": "line-3"}


def test_invalid_tier():
    with pytest.raises(ValueError):
        case(tier="dangerous")
