"""Contract tests for the coherent spine (2026-12-31).

Existing door APIs are contracts; these pin the spine
underneath them: one Case, one Decision, one sweep, one
queue, persistence, per-case costs in the core Gate.
"""

import json

import pytest

from commit_or_ask import (
    Case, Decision, EarnedBar, Gate, best_threshold,
    calibration_race, case_from_row, cases_from_adapter_result,
    cases_from_rows, cases_to_arrays, earned_verdict, evaluate,
    gate_from_json, gate_to_json, priced_queue, threshold_sweep,
)
from commit_or_ask.gate import AdapterResult
from commit_or_ask.spine import Decision as SpineDecision


def test_case_schema_gold_and_costs():
    case = Case(id="a", candidates=("x", "y"), scores=(2, 0),
                gold="x", group="g", error_cost=100, ask_cost=2,
                route="incumbent")
    assert case.choice == 0 and case.label == "x"
    assert case.correct is True
    assert case.cost_ratio == 50
    assert Case.from_dict(case.to_dict()).gold == 0
    # Unknown gold never counts wrong; known-wrong does.
    assert Case(scores=(1, 0), gold=None).correct is None
    assert Case(scores=(1, 0), gold="wrong").correct is False
    # Gold absent from truncated candidates collapses, stated.
    absent = Case(candidates=("x", "y"), scores=(1, 0), gold="z")
    assert absent.gold == "wrong"
    assert absent.metadata["gold_label_absent"] == "z"


def test_case_adapters_from_existing_shapes():
    scalar = case_from_row({"id": 1, "score": 75,
                            "correct": False, "route": "auto",
                            "error_cost": 50, "ask_cost": 1,
                            "context": "kept"})
    assert scalar.scores == (0.75, 0.25)
    assert scalar.gold == "wrong" and scalar.route == "auto"
    assert scalar.metadata["context"] == "kept"
    assert "scalar_log" in scalar.metadata

    topk = case_from_row({"case_id": "t", "topk": [
        {"label": "a", "score": 0.7},
        {"label": "b", "score": 0.3}], "gold": "b"})
    assert topk.candidates == ("a", "b") and topk.gold == 1

    result = AdapterResult([[2.0, 0.0], [0.0, 2.0]], [0, 1],
                           [["x", "y"], ["x", "y"]],
                           ["g1", "g2"], case_ids=["c1", "c2"])
    cases = cases_from_adapter_result(result)
    assert [c.id for c in cases] == ["c1", "c2"]
    scores, gold, labels, groups, ids = cases_to_arrays(cases)
    assert scores == [[2.0, 0.0], [0.0, 2.0]] and gold == [0, 1]
    assert groups == ["g1", "g2"] and ids == ["c1", "c2"]
    assert len(cases_from_rows([{"score": 0.9,
                                 "correct": True}])) == 1


def test_one_decision_type_everywhere():
    assert Decision is SpineDecision
    # Positional construction is the old contract.
    old = Decision("commit", 0, 0.9, 0.5, "x")
    assert old.action == "commit" and old.label == "x"
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit([[2, 0], [0, 2]] * 10, [0, 1] * 10)
    decision = gate.decide([2, 0], labels=["x", "y"],
                           case_id="c9")
    assert isinstance(decision, SpineDecision)
    assert decision.reason and decision.guarantee
    assert decision.provenance["door"] == "gate"
    assert decision.case_id == "c9"
    assert Decision.from_dict(decision.to_dict()).action \
        == decision.action
    with pytest.raises(ValueError):
        Decision("maybe")


def test_door_decisions_wrap_to_spine():
    from commit_or_ask_labs import (
        ActionCase, ActionGate, CascadeGate, RegressionGate, SetGate,
    )
    cases = [[2, 0], [0, 2]] * 20
    gold = [0, 1] * 20
    action = ActionGate().decide(ActionCase(
        scores=[0.6, 0.4], labels=["A", "B"],
        wrong_costs=[0, 50], ask_cost=1.0, stop_cost=3.0,
        case_id="a1", operator_reliability=1.0, escalate_reliability=1.0, delay_cost_per_s=0.0, ask_latency_s=0.0, escalate_latency_s=0.0))
    assert action.as_decision().action in (
        "commit", "ask", "stop", "escalate")
    assert action.decision.provenance["door"] == "action"

    cascade = CascadeGate(cost_ratio=20.0, defer_cost=1.0, cheap_cost=0.0, latency_price=0.0, cheap_latency=0.0, expensive_latency=0.0).fit(
        [{"cheap_scores": c, "expensive_scores": c, "gold": g}
         for c, g in zip(cases, gold)])
    wrapped = cascade.decide(
        {"cheap_scores": [0.1, 0.0],
         "expensive_scores": [2, 0]}).as_decision()
    assert wrapped.action in ("commit", "escalate")
    if wrapped.action == "escalate":
        assert wrapped.provenance["native_action"] == "defer"

    regression = RegressionGate(ask_cost=1.0, over_cost=1.0, under_cost=1.0).fit(
        [{"prediction": 10.0, "lower": 9.0, "upper": 11.0,
          "actual": 10.0}] * 20)
    wrapped = regression.decide(
        {"prediction": 10.0, "lower": 0.0,
         "upper": 20.0}).as_decision()
    assert wrapped.action in ("commit", "ask", "stop")
    assert wrapped.provenance["door"] == "regression"

    from commit_or_ask_labs import from_ranked_sets
    set_gate = SetGate(k=1, cost_ratio=20.0, answer_reliability=1.0).fit(
        from_ranked_sets(cases, gold_sets=[[g] for g in gold],
                         k=1))
    wrapped = set_gate.decide(
        from_ranked_sets([[2, 0]], k=1)[0]).as_decision()
    assert wrapped.action in ("commit", "ask")
    assert "committed" in wrapped.provenance


def test_threshold_sweep_per_case_costs():
    conf = [0.9, 0.8, 0.6, 0.55]
    correct = [True, True, False, False]
    sweep = threshold_sweep(conf, correct, error_costs=20,
                            ask_costs=1, answer_reliability=1.0)
    assert sweep[0]["ask_rate"] == 0.0
    assert sweep[-1]["threshold"] == float("inf")
    best = best_threshold(conf, correct, error_costs=20, ask_costs=1.0, answer_reliability=1.0)
    assert best["loss"] == min(r["loss"] for r in sweep)
    # Per-case: the expensive wrong case moves the cut.
    priced = best_threshold(
        conf, correct, error_costs=[1, 1, 100, 1],
        ask_costs=[1, 1, 1, 1], answer_reliability=1.0)
    assert priced["threshold"] > 0.6
    # Unknown gold excluded, never priced.
    assert best_threshold(conf + [0.1], correct + [None],
                          error_costs=20, ask_costs=1.0, answer_reliability=1.0)["loss"] == best["loss"]


def test_earned_bar_named_params():
    bar = EarnedBar("auroc", min_statistic=0.55, min_each=30)
    assert bar.verdict(0.9, n_correct=50, n_wrong=50)["verdict"] \
        == "earned"
    weak = earned_verdict(0.52, bar=bar, n_correct=50,
                          n_wrong=50)
    assert weak["verdict"] == "abstain" and weak["reasons"]
    assert earned_verdict(None)["verdict"] == "abstain"
    sigma = EarnedBar("auroc", 0.55, min_each=0, max_ece=0.10)
    assert sigma.verdict(0.9, ece=0.2)["verdict"] == "abstain"


def test_one_queue_capacity_and_audit():
    rows = [{"id": i, "p_error": 0.5, "error_cost": 100 - i,
             "review_minutes": 1, "ask_cost": 1} for i in range(20)]
    result = priced_queue(rows, capacity_minutes=10,
                          audit_share=0.2, seed=0, review_reliability=1.0)
    assert result["minutes_used"] <= 10
    assert result["n_audit"] == 2
    active = [r for r in result["queue"] if r["kind"] == "active"]
    assert active[0]["expected_loss_avoided"] >= \
        active[-1]["expected_loss_avoided"]
    # Cases capacity binds too; audit separated.
    by_cases = priced_queue(rows, capacity_cases=5,
                            audit_share=0.2, seed=0, review_reliability=1.0)
    assert by_cases["cases_selected"] == 5
    assert by_cases["n_audit"] == 1
    with pytest.raises(ValueError):
        priced_queue([{"id": 1, "expected_loss": 1, "review_minutes": 1, "ask_cost": 0}, {"id": 1, "expected_loss": 1, "review_minutes": 1, "ask_cost": 0}],
                     capacity_cases=1, review_reliability=1.0)


def test_calibration_race_do_no_harm():
    probs = [0.9] * 50 + [0.1] * 50
    gold = [1] * 45 + [0] * 5 + [1] * 5 + [0] * 45
    result = calibration_race(probs, gold)
    assert result["method"] in (
        "identity", "platt", "beta", "isotonic")


def test_per_case_costs_core_gate():
    cases = [[2, 0], [0, 2], [1, 0.9], [0.9, 1]] * 20
    gold = [0, 1, 1, 0] * 20
    error_costs = [100, 100, 2, 2] * 20
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold, error_costs=error_costs, ask_costs=[1.0]*len(cases))
    assert gate.fit_info["per_case_costs"] is True
    info = gate.threshold_info["cost_ratio=20"]
    assert info["per_case_costs"] and info["delta_L"] < 0
    result = evaluate(gate, cases, gold,
                      error_costs=error_costs, ask_costs=[1.0]*len(cases), n_boot=50)
    row = result["by_cost_ratio"][20.0]
    assert row["per_case_costs"] and row["delta_L"] < 0
    assert row["delta_L_ci"] is not None
    # Uniform fit unchanged when no per-case costs passed.
    plain = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    assert plain.fit_info["per_case_costs"] is False


def test_fit_cases_decide_case_and_persistence():
    cases = [Case(id=str(i), candidates=("x", "y"),
                  scores=(2, 0) if i % 2 == 0 else (0, 2),
                  gold="x" if i % 2 == 0 else "y",
                  error_cost=50, ask_cost=1)
             for i in range(40)]
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit_cases(cases, ask_budget=0.1)
    decision = gate.decide_case(cases[0])
    assert decision.case_id == "0" and decision.action == "commit"
    text = gate.to_json()
    loaded = Gate.from_json(text)
    assert loaded.threshold == gate.threshold
    assert loaded.named_thresholds == gate.named_thresholds
    assert loaded.decide([2, 0]).action == "commit"
    assert json.loads(text)["library_version"]
    assert gate_from_json(gate_to_json(gate)).threshold \
        == gate.threshold
    with pytest.raises(ValueError):
        Gate.from_dict({"format": "other"})


def test_checker_defect_regressions():
    # No capacity: audit share reserves nothing, order priced.
    rows = [{"id": i, "expected_loss": 100 - i,
             "review_minutes": 1, "ask_cost": 1} for i in range(5)]
    result = priced_queue(rows, review_reliability=1.0)
    assert result["n_audit"] == 0
    assert result["selected_ids"] == [0, 1, 2, 3, 4]
    # Pooled leftover audit capacity.
    pooled = priced_queue(
        [{"id": "a", "expected_loss": 60, "review_minutes": 6, "ask_cost": 1},
         {"id": "b", "expected_loss": 9, "review_minutes": 3, "ask_cost": 1},
         {"id": "c", "expected_loss": 8, "review_minutes": 3, "ask_cost": 1}],
        capacity_minutes=10, audit_share=0.2, seed=0, review_reliability=1.0)
    assert pooled["minutes_used"] == 9
    # Earned bar: NaN abstains.
    assert earned_verdict(float("nan"))["verdict"] == "abstain"
    # Case adapters validate correctness vocabulary and score.
    with pytest.raises(ValueError):
        case_from_row({"score": 0.9, "correct": "maybe"})
    with pytest.raises(ValueError):
        case_from_row({"score": -0.5, "correct": True})
    candidate = case_from_row(
        {"candidates": ["x", "y"], "scores": [0.9, 0.1],
         "correct": False})
    assert candidate.gold == "wrong"
    # Evaluate validates per-case costs, accepts generators.
    cases = [[2, 0], [0, 2]] * 10
    gold = [0, 1] * 10
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    with pytest.raises(ValueError):
        evaluate(gate, cases, gold,
                 error_costs=[-1] * len(cases), ask_costs=[1] * len(cases), n_boot=0)
    result = evaluate(gate, cases, gold,
                      error_costs=iter([50] * len(cases)),
                      ask_costs=[1] * len(cases), n_boot=0)
    assert result["by_cost_ratio"][20.0]["per_case_costs"]
