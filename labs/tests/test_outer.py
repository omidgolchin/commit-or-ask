import random

import pytest

from commit_or_ask import Case
from commit_or_ask_labs.outer import (
    Expert, LiveMonitor, assign_experts, congestion_price,
    congestion_priced_queue, correct_later_decision, design_ask,
    estimate_expert_reliability, evaluate_correct_later,
    route_to_expert,
)

CASE = Case(id=1, candidates=("a", "b", "c"),
            scores=(0.5, 0.4, 0.1), score_type="probabilities")


def test_design_ask_no_silent_prices():
    with pytest.raises(ValueError, match="no silent prices"):
        design_ask(CASE, error_cost=20)


def test_design_ask_illustrative_labelled():
    out = design_ask(CASE, error_cost=20, illustrative_prices=True)
    assert out["illustrative_prices"] is True
    assert out["decision"].detail["prices_assumed"]


def test_design_ask_cheapest_question_wins():
    out = design_ask(
        CASE, error_cost=20,
        question_costs={"confirm_top": 0.2, "choose_top2": 5,
                        "choose_topk": 5, "choose_all": 5},
        reliabilities={"confirm_top": 0.99, "choose_top2": 0.99,
                       "choose_topk": 0.99, "choose_all": 0.99})
    assert out["best_shape"] == "confirm_top"
    assert out["decision"].action == "ask"
    assert out["decision"].question == "a?"


def test_design_ask_commit_can_win():
    sure = Case(id=2, candidates=("a", "b"), scores=(0.999, 0.001),
                score_type="probabilities")
    out = design_ask(sure, error_cost=20, illustrative_prices=True)
    assert out["best_shape"] == "commit"


def test_route_to_expert_picks_priced_best():
    experts = [Expert("operator", reliability=0.9, price=1),
               Expert("big-model", reliability=0.99, price=3,
                      kind="model")]
    out = route_to_expert(CASE, experts, error_cost=20)
    # operator: 1+.1*20=3 ; big: 3+.01*20=3.2 ; commit: .5*20=10
    assert out["chosen_expert"] == "operator"
    assert out["decision"].route == "operator"


def test_route_latency_needs_price():
    experts = [Expert("slow", reliability=0.99, price=1,
                      latency_minutes=60)]
    with pytest.raises(ValueError, match="no silent prices"):
        route_to_expert(CASE, experts, error_cost=20)
    out = route_to_expert(CASE, experts, error_cost=20,
                          latency_price_per_minute=0.1)
    assert out["options"][0]["latency_cost"] == pytest.approx(6.0)


def test_expert_group_reliability_missing_raises():
    case = Case(id=3, candidates=("a", "b"), scores=(0.6, 0.4),
                group="rare", score_type="probabilities")
    expert = Expert("op", reliability={"common": 0.95}, price=1)
    with pytest.raises(ValueError, match="no declared reliability"):
        route_to_expert(case, [expert], error_cost=20)


def test_assign_experts_respects_capacity():
    cases = [Case(id=i, candidates=("a", "b"), scores=(0.6, 0.4),
                  score_type="probabilities") for i in range(10)]
    out = assign_experts(
        cases, [Expert("op", reliability=0.95, price=1, capacity=3)],
        error_cost=20)
    asked = [r for r in out["assignments"] if r["action"] == "ask"]
    assert len(asked) == 3
    assert out["expected_saving"] > 0


def test_estimate_expert_reliability_counts_once():
    out = estimate_expert_reliability(
        [{"expert": "op", "correct": i < 90} for i in range(100)])
    assert out["op"]["n"] == 100
    assert out["op"]["reliability"] == pytest.approx(0.9)
    assert out["op"]["ci_low"] < 0.9 < out["op"]["ci_high"]


def test_congestion_price_rises_and_labels():
    with pytest.raises(ValueError, match="no silent prices"):
        congestion_price(1.0, 1.0)
    out = congestion_price(1.0, 1.0, slope=1.0, power=2.0)
    assert out["price"] == pytest.approx(2.0)
    ill = congestion_price(1.0, 0.5, illustrative_prices=True)
    assert ill["illustrative_prices"] is True


def test_congestion_queue_shadow_price_and_rejection():
    rows = [{"id": i, "expected_loss_avoided": 10 - i,
             "review_minutes": 10} for i in range(10)]
    out = congestion_priced_queue(rows, capacity_minutes=50,
                                  base_ask_cost=1, slope=1, power=2)
    assert len(out["queue"]) == 5
    assert out["shadow_price_per_minute"] is not None
    assert out["utilisation"] == pytest.approx(1.0)


def test_correct_later_wins_when_correction_cheap():
    out = correct_later_decision(
        CASE, error_cost=20, ask_cost=5, answer_reliability=0.95,
        flag_cost=0.1, correction_cost=1, correction_success=0.95,
        residual_harm=20)
    assert out["policy"] == "act_and_correct"
    assert out["decision"].route == "commit_correct_later"


def test_correct_later_no_silent_prices():
    with pytest.raises(ValueError, match="no silent prices"):
        correct_later_decision(CASE, error_cost=20)


def _batch(n, seed, shift=0.0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        p = min(max(rng.betavariate(8, 2) - shift, 0.51), 0.99)
        out.append(Case(
            id=i, candidates=("a", "b"), scores=(p, 1 - p),
            gold=0 if rng.random() < p else 1,
            score_type="probabilities"))
    return out


def test_monitor_ok_then_alarm_on_shift():
    monitor = LiveMonitor(_batch(500, 0), threshold=0.8)
    assert monitor.observe(_batch(200, 1))["status"] in (
        "ok", "watch")
    shifted = monitor.observe(_batch(300, 2, shift=0.25))
    assert shifted["status"] in ("alarm", "recalibrate")


def test_monitor_insufficient_data_not_healthy():
    monitor = LiveMonitor(_batch(500, 0), threshold=0.8)
    assert monitor.observe(_batch(10, 1))["status"] == \
        "insufficient_data"


def test_monitor_recalibrate_abstains_without_labels():
    monitor = LiveMonitor(_batch(500, 0), threshold=0.8)
    out = monitor.recalibrate(_batch(50, 1), error_cost=20,
                              ask_cost=1, answer_reliability=0.95)
    assert out["status"] == "collect_labels"
    assert out["labels_needed"] == 150


def test_monitor_roundtrip():
    monitor = LiveMonitor(_batch(200, 0), threshold=0.8)
    clone = LiveMonitor.from_dict(monitor.to_dict())
    assert clone.threshold == 0.8
    assert clone.observe(_batch(100, 1))["status"] in (
        "ok", "watch", "alarm", "recalibrate")


def test_evaluate_correct_later_beats_commit():
    out = evaluate_correct_later(
        _batch(300, 3), error_cost=20, ask_cost=1,
        answer_reliability=0.95, flag_cost=0.1, correction_cost=2,
        correction_success=0.9, residual_harm=20)
    assert out["mean_loss"]["priced_policy"] < \
        out["mean_loss"]["commit"]
    assert out["differences"]["priced_minus_commit"]["ci_high"] < 0


def test_duplicate_expert_names_rejected():
    experts = [Expert("op", reliability=0.99, price=100),
               Expert("op", reliability=0.5, price=1)]
    with pytest.raises(ValueError, match="unique"):
        route_to_expert(CASE, experts, error_cost=20)


def test_congestion_shadow_zero_when_capacity_slack():
    out = congestion_priced_queue(
        [{"id": 1, "expected_loss_avoided": 10,
          "review_minutes": 10}],
        capacity_minutes=1000, base_ask_cost=1, slope=1, power=2)
    assert out["shadow_price_per_minute"] == pytest.approx(0.0, abs=1e-5)
    assert "greedy" in out["method"]


def test_monitor_unlabelled_not_ok():
    monitor = LiveMonitor(_batch(500, 0), threshold=0.8)
    unlabelled = [Case(id=c.id, candidates=c.candidates,
                       scores=c.scores,
                       score_type="probabilities")
                  for c in _batch(200, 1)]
    assert monitor.observe(unlabelled)["status"] in (
        "insufficient_labels", "alarm", "watch")


def test_estimate_reliability_strict():
    with pytest.raises(ValueError):
        estimate_expert_reliability([{"expert": "op"}])
    with pytest.raises(ValueError):
        estimate_expert_reliability(
            [{"expert": "op", "correct": "false"}])
