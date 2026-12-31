import math
import random

import pytest

from commit_or_ask import (
    Gate,
    auroc,
    evaluate,
    n_for_selective_risk,
    n_for_wrong_commit_reduction,
    read_logged_scores,
    risk_coverage,
    signals,
)


def make_cases(n, seed=0, clear_share=0.7):
    # Synthetic scorer: the correct candidate gets a boost, large on
    # clear cases and small on ambiguous ones.
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        correct = rng.randrange(6)
        boost = 2.4 if rng.random() < clear_share else 0.5
        scores = [rng.gauss(0, 1) for _ in range(6)]
        scores[correct] += boost
        cases.append(scores)
        gold.append(correct)
    return cases, gold


def test_signals_clear_winner():
    sig = signals([5.0, 0.0, 0.0])
    assert sig["choice"] == 0
    assert sig["margin"] > 0.9
    assert sig["entropy"] < 0.1


def test_signals_tie_is_unsure():
    sig = signals([1.0, 1.0, 1.0])
    assert sig["margin"] == pytest.approx(0.0)
    assert sig["entropy"] == pytest.approx(1.0)


def test_probabilities_score_type():
    sig = signals([0.7, 0.2, 0.1], score_type="probabilities")
    assert sig["choice"] == 0
    assert sig["margin"] == pytest.approx(0.5)


def test_decide_commit_and_ask():
    cases, gold = make_cases(600, seed=1)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cases, gold)
    clear = gate.decide([6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        labels=["a", "b", "c", "d", "e", "f"])
    unsure = gate.decide([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert clear.action == "commit" and clear.label == "a"
    assert unsure.action == "ask"


def test_threshold_rises_with_cost_ratio():
    cases, gold = make_cases(800, seed=2)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cases, gold, cost_ratios=[5, 20, 100])
    assert gate.thresholds[5.0] <= gate.thresholds[20.0]
    assert gate.thresholds[20.0] <= gate.thresholds[100.0]


def test_unfitted_ratio_is_refused():
    cases, gold = make_cases(200, seed=3)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cases, gold)
    with pytest.raises(RuntimeError):
        gate.decide(cases[0], cost_ratio=7)
    with pytest.raises(RuntimeError):
        evaluate(gate, cases, gold, cost_ratios=[7])


def test_gate_beats_always_commit_and_random():
    cal_cases, cal_gold = make_cases(1000, seed=4)
    test_cases, test_gold = make_cases(1000, seed=5)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold,
                                   cost_ratios=[5, 20, 100])
    result = evaluate(gate, test_cases, test_gold, n_boot=200, seed=0)
    row = result["by_cost_ratio"][20.0]
    assert row["delta_L"] < 0
    assert row["gate_loss"] < row["random_gate_loss"]
    assert row["gate_loss"] < row["always_commit_loss"]
    assert 0 < row["ask_rate"] < 1
    assert row["selective_risk"] < result["error_rate_always_commit"]
    lo, hi = row["delta_L_ci"]
    assert lo <= row["delta_L"] <= hi


def test_auroc_perfect_and_chance():
    # Confident when right, unsure when wrong: AUROC 1.
    cases = [[5.0, 0.0], [5.0, 0.0], [0.1, 0.0], [0.1, 0.0]]
    gold = [0, 0, 1, 1]
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0)
    assert auroc(gate, cases, gold) == pytest.approx(1.0)
    # Same confidence either way: AUROC 0.5.
    cases = [[1.0, 0.0]] * 4
    assert auroc(gate, cases, gold) == pytest.approx(0.5)


def test_risk_coverage_curve():
    cases, gold = make_cases(500, seed=6)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0)
    curve = risk_coverage(gate, cases, gold)
    assert curve[-1]["coverage"] == pytest.approx(1.0)
    # Full coverage selective risk is just the error rate.
    errors = sum(1 for c, g in zip(cases, gold)
                 if signals(c)["choice"] != g)
    assert curve[-1]["selective_risk"] == pytest.approx(errors / 500)
    # Risk at half coverage should be no worse than at full coverage
    # on data where the signal means something.
    half = curve[249]
    assert half["selective_risk"] <= curve[-1]["selective_risk"]


def test_cluster_bootstrap_runs():
    cal_cases, cal_gold = make_cases(400, seed=7)
    test_cases, test_gold = make_cases(400, seed=8)
    groups = [i // 4 for i in range(400)]  # 100 groups of 4
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold)
    result = evaluate(gate, test_cases, test_gold, cost_ratios=[20],
                      groups=groups, n_boot=100, seed=0)
    lo, hi = result["by_cost_ratio"][20.0]["delta_L_ci"]
    assert lo <= hi


def test_sample_size_helpers():
    # 2% risk to +/-1 point: about 750 committed cases.
    out = n_for_selective_risk(risk=0.02, half_width=0.01, coverage=0.85)
    assert 740 <= out["committed_cases"] <= 770
    assert out["total_cases"] > out["committed_cases"]
    # Halving a 6% wrong-commit rate: roughly 750 per arm unpaired.
    out = n_for_wrong_commit_reduction(0.06, 0.03)
    assert 700 <= out["cases_per_arm_unpaired"] <= 800


def test_read_logged_scores(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text(
        "case_id,candidate,score,gold,group\n"
        "c1,wrench,2.1,wrench,g1\n"
        "c1,hammer,0.3,wrench,g1\n"
        "c2,wrench,0.2,hammer,g1\n"
        "c2,hammer,1.9,hammer,g1\n"
    )
    cases, gold, labels, groups = read_logged_scores(str(path))
    assert cases == [[2.1, 0.3], [0.2, 1.9]]
    assert gold == [0, 1]
    assert labels[0] == ["wrench", "hammer"]
    assert groups == ["g1", "g1"]


def test_bad_inputs():
    with pytest.raises(ValueError):
        signals([1.0])
    with pytest.raises(ValueError):
        signals([math.nan, 0.0])
    with pytest.raises(ValueError):
        Gate(signal="nope", cost_ratio=20.0, answer_reliability=1.0)


# -- complementary functions (0.2.0) ---------------------------------------

import warnings as _warnings

from commit_or_ask import (
    EscalationGate,
    check_scores,
    clarification_question,
    group_report,
    shift_check,
)


def test_budget_mode_respects_ask_budget():
    cal_cases, cal_gold = make_cases(1000, seed=20)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold, ask_budget=0.10)
    info = gate.threshold_info["ask_budget=0.1"]
    assert info["ask_rate"] <= 0.10 + 1e-9
    # Within budget it asks as much as allowed, so it should beat
    # never asking on wrong commits.
    assert info["wrong_commit_rate"] < info["always_commit_loss"] / 20
    decision = gate.decide([0.1] * 6, threshold_name="ask_budget=0.1")
    assert decision.action in ("commit", "ask")
    test_cases, test_gold = make_cases(1000, seed=21)
    result = evaluate(gate, test_cases, test_gold, cost_ratios=[20],
                      threshold_names=["ask_budget=0.1"], n_boot=100)
    row = result["by_threshold"]["ask_budget=0.1"]
    assert row["asks_per_100"] == pytest.approx(100 * row["ask_rate"])
    assert row["wrong_commits_per_100"] == pytest.approx(
        100 * row["wrong_commit_rate"])
    with pytest.raises(RuntimeError):
        gate.decide(test_cases[0], threshold_name="ask_budget=0.5")


def test_target_modes_meet_ceilings_on_calibration():
    cal_cases, cal_gold = make_cases(1500, seed=22)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(
        cal_cases, cal_gold,
        selective_risk_ceiling=0.02, wrong_commit_ceiling=0.01)
    risk_info = gate.threshold_info["selective_risk<=0.02"]
    assert (risk_info["selective_risk"] is None
            or risk_info["selective_risk"] <= 0.02 + 1e-9)
    wrong_info = gate.threshold_info["wrong_commit<=0.01"]
    assert wrong_info["wrong_commit_rate"] <= 0.01 + 1e-9
    # A tighter ceiling asks at least as much.
    gate2 = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold,
                                    wrong_commit_ceiling=0.05)
    assert (gate2.threshold_info["wrong_commit<=0.05"]["ask_rate"]
            <= wrong_info["ask_rate"] + 1e-9)


def test_noisy_answers_raise_ask_loss_and_shrink_saving():
    cal_cases, cal_gold = make_cases(1000, seed=23)
    test_cases, test_gold = make_cases(1000, seed=24)
    perfect = Gate(cost_ratio=20, answer_reliability=1.0).fit(
        cal_cases, cal_gold)
    noisy = Gate(cost_ratio=20, answer_reliability=0.8).fit(
        cal_cases, cal_gold)
    row_p = evaluate(perfect, test_cases, test_gold, cost_ratios=[20],
                     n_boot=0)["by_cost_ratio"][20.0]
    row_n = evaluate(noisy, test_cases, test_gold, cost_ratios=[20],
                     n_boot=0)["by_cost_ratio"][20.0]
    # Always-ask: 1 + 0.2 * 20 = 5 when answers resolve 80% of time.
    assert row_p["always_ask_loss"] == pytest.approx(1.0)
    assert row_n["always_ask_loss"] == pytest.approx(5.0)
    # Noisier answers: gate asks no more, saves no more.
    assert row_n["ask_rate"] <= row_p["ask_rate"] + 1e-9
    assert row_n["delta_L"] >= row_p["delta_L"] - 1e-9
    # Override at evaluate time is honoured.
    row_o = evaluate(perfect, test_cases, test_gold, cost_ratios=[20],
                     n_boot=0, answer_reliability=0.5
                     )["by_cost_ratio"][20.0]
    assert row_o["always_ask_loss"] == pytest.approx(11.0)
    with pytest.raises(ValueError):
        Gate(answer_reliability=1.5, cost_ratio=20.0)


def test_shift_check_alarms_on_shifted_batch():
    cal_cases, cal_gold = make_cases(1000, seed=25, clear_share=0.9)
    same_cases, same_gold = make_cases(1000, seed=26, clear_share=0.9)
    shifted_cases, shifted_gold = make_cases(1000, seed=27,
                                             clear_share=0.1)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold)
    calm = shift_check(gate, cal_cases, cal_gold, same_cases, same_gold,
                       n_boot=200, seed=0)
    assert calm["alarm"] is False
    drifted = shift_check(gate, cal_cases, cal_gold,
                          shifted_cases, shifted_gold,
                          n_boot=200, seed=0)
    assert drifted["alarm"] is True
    assert drifted["reasons"]
    assert drifted["new"]["asks_per_100"] > drifted["calibration"][
        "asks_per_100"]


def test_group_report_splits_rates():
    cal_cases, cal_gold = make_cases(1000, seed=28)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold)
    easy_cases, easy_gold = make_cases(500, seed=29, clear_share=1.0)
    hard_cases, hard_gold = make_cases(500, seed=30, clear_share=0.0)
    cases = easy_cases + hard_cases
    gold = easy_gold + hard_gold
    groups = ["easy"] * 500 + ["hard"] * 500
    report = group_report(gate, cases, gold, groups)
    assert report["easy"]["n"] == 500
    assert report["hard"]["ask_rate"] > report["easy"]["ask_rate"]
    assert report["hard"]["asks_per_100"] == pytest.approx(
        100 * report["hard"]["ask_rate"])
    assert "delta_L" in report["hard"]


def test_clarification_question_top_two():
    out = clarification_question([2.0, 1.8, 0.0],
                                 labels=["wrench", "hammer", "saw"])
    assert out["question"] == "wrench or hammer?"
    assert [o["label"] for o in out["options"]] == ["wrench", "hammer"]
    assert out["options"][0]["prob"] > out["options"][1]["prob"]
    assert out["margin"] == pytest.approx(
        out["options"][0]["prob"] - out["options"][1]["prob"])
    unnamed = clarification_question([0.0, 3.0, 1.0])
    assert unnamed["options"][0]["index"] == 1
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0)
    assert gate.clarify([2.0, 1.8, 0.0],
                        labels=["wrench", "hammer", "saw"]
                        )["question"] == "wrench or hammer?"


def test_escalation_gate_three_actions_ordered():
    cal_cases, cal_gold = make_cases(1500, seed=31)
    test_cases, test_gold = make_cases(1000, seed=32)
    gate = EscalationGate(cost_ratio=50, ask_price=1.0,
                          escalate_price=4.0, answer_reliability=1.0, escalate_reliability=1.0).fit(cal_cases, cal_gold)
    assert gate.escalate_threshold <= gate.ask_threshold
    clear = gate.decide([8.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    unsure = gate.decide([0.1] * 6)
    assert clear.action == "commit"
    assert unsure.action in ("ask", "escalate")
    result = gate.evaluate(test_cases, test_gold)
    total = (result["commit_rate"] + result["ask_rate"]
             + result["escalate_rate"])
    assert total == pytest.approx(1.0)
    assert result["delta_L"] < 0
    assert result["asks_per_100"] == pytest.approx(
        100 * result["ask_rate"])
    # Escalation priced out of reach collapses to ask/commit.
    pricey = EscalationGate(cost_ratio=50, ask_price=1.0,
                            escalate_price=1000.0, answer_reliability=1.0, escalate_reliability=1.0).fit(cal_cases,
                                                       cal_gold)
    assert pricey.evaluate(test_cases, test_gold)["escalate_rate"] == 0.0


def test_check_scores_catches_problems():
    # Distances: lowest score is correct.
    cases = [[0.1, 0.9, 0.8], [0.7, 0.2, 0.9], [0.8, 0.9, 0.1]] * 20
    gold = [0, 1, 2] * 20
    codes = [n["code"] for n in check_scores(cases, gold)]
    assert "inverted_scores" in codes
    # Probabilities declared as logits.
    cases = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]
    codes = [n["code"] for n in check_scores(cases)]
    assert "looks_like_probabilities" in codes
    # Probabilities not summing to 1.
    codes = [n["code"] for n in check_scores(
        [[0.7, 0.7, 0.7]], score_type="probabilities")]
    assert "probabilities_not_summing" in codes
    # Entropy on truncated lists.
    codes = [n["code"] for n in check_scores(
        [[2.0, 1.0, 0.0]], signal="entropy", top_k=3)]
    assert "entropy_top_k_truncated" in codes
    # Clean scores: no warnings.
    cases, gold = make_cases(200, seed=33)
    assert check_scores(cases, gold) == []
    # fit() surfaces warnings instead of staying silent.
    dist_cases = [[0.1, 0.9, 0.8], [0.7, 0.2, 0.9],
                  [0.8, 0.9, 0.1]] * 20
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(dist_cases, [0, 1, 2] * 20)
    assert gate.warnings
    assert caught
