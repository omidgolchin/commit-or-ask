import pytest

from commit_or_ask_labs.action import (
    ActionCase, ActionGate, evaluate_action, from_action_logs)


def case(**kw):
    base = dict(scores=[0.6, 0.4], labels=["A", "B"],
                wrong_costs=[0, 50], ask_cost=1.0, stop_cost=3.0,
                operator_reliability=1.0, escalate_reliability=1.0,
                delay_cost_per_s=0.0, ask_latency_s=0.0, escalate_latency_s=0.0)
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
        ActionGate().decide(ActionCase(scores=[0.6, 0.4], ask_cost=1.0, operator_reliability=1.0, escalate_reliability=1.0, delay_cost_per_s=0.0, ask_latency_s=0.0, escalate_latency_s=0.0))


def test_cost_matrix():
    g = ActionGate(cost_matrix=[[0, 50], [5, 0]])
    d = g.decide(ActionCase(scores=[0.6, 0.4], ask_cost=1,
                            stop_cost=3, operator_reliability=1.0, escalate_reliability=1.0, delay_cost_per_s=0.0, ask_latency_s=0.0, escalate_latency_s=0.0))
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


# -- calibration prerequisite --------------------------------------
from commit_or_ask_labs.action import calibration_report


def saturated_cases(n=100):
    # Confident and half wrong: the SECOM pattern in miniature.
    return [case(scores=[0.999, 0.001], gold=i % 2)
            for i in range(n)]


def test_calibration_report_flags_saturated_wrong():
    report = calibration_report(saturated_cases())
    assert report["verdict"] == "miscalibrated"
    assert report["saturated"] is True
    assert report["ece"] > 0.4
    assert report["accuracy"] == pytest.approx(0.5)
    assert report["suggested_temperature_in_sample"] > 1.0


def test_calibration_report_ok_when_confidence_matches():
    cases = []
    for i in range(200):
        gold = 0 if i % 5 else 1  # 80% correct at top1 0.8
        cases.append(case(scores=[0.8, 0.2], gold=gold))
    report = calibration_report(cases)
    assert report["verdict"] == "ok"
    assert report["ece"] == pytest.approx(0.0, abs=1e-9)


def test_calibration_insufficient_data_never_passes():
    report = calibration_report(saturated_cases(10))
    assert report["verdict"] == "insufficient_data"


def test_require_blocks_commit_until_check_passes():
    gate = ActionGate(calibration="require")
    d = gate.decide(case(scores=[0.99, 0.01], wrong_costs=[0, 10]))
    assert d.action != "commit"
    assert d.calibration_blocked
    assert "calibration" in d.reason
    with pytest.warns(UserWarning, match="calibration"):
        gate.check_calibration(saturated_cases())
    d = gate.decide(case(scores=[0.99, 0.01], wrong_costs=[0, 10]))
    assert d.action != "commit"
    assert d.calibration_warning is not None


def test_warn_mode_attaches_warning_but_still_prices():
    gate = ActionGate()  # warn is the default
    with pytest.warns(UserWarning, match="calibration"):
        gate.check_calibration(saturated_cases())
    d = gate.decide(case(scores=[0.999, 0.001], wrong_costs=[0, 10]))
    assert d.calibration_warning is not None
    assert not d.calibration_blocked


def test_off_mode_restores_old_behaviour():
    gate = ActionGate(calibration="off")
    d = gate.decide(case(scores=[0.999, 0.001], wrong_costs=[0, 10]))
    assert d.action == "commit"
    assert d.calibration_warning is None


def test_fit_calibration_softens_and_gate_asks():
    gate = ActionGate(calibration="require")
    with pytest.warns(UserWarning):
        fit = gate.fit_calibration(saturated_cases())
    assert fit["temperature"] > 1.0
    assert fit["report_before"]["verdict"] == "miscalibrated"
    assert fit["report_after"]["ece"] < fit["report_before"]["ece"]
    # Calibrated to ~50/50, expected commit loss now prices the
    # real uncertainty: ask wins instead of a confident commit.
    d = gate.decide(case(scores=[0.999, 0.001]))
    assert d.action == "ask"
    assert d.top1 < 0.6


def test_evaluate_action_reports_calibration():
    out = evaluate_action(saturated_cases(), ActionGate(),
                          n_boot=100)
    assert out["calibration"]["verdict"] == "miscalibrated"
    assert out["calibration_blocked"] == 0


def test_invalid_calibration_policy():
    with pytest.raises(ValueError, match="calibration"):
        ActionGate(calibration="sometimes")
