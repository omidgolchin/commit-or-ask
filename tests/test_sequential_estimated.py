"""Estimated-weight sequential allocation (policy="estimated").

Weight per steps-remaining bucket, estimated from calibration only:
error_rate * (1 + damage), damage = excess next-step error
probability after a wrong commit versus a correct one, floored at 0.
Thresholds use the same matched-budget quantile construction as the
allocated policy: budget quantile of confidence / weight, scaled
back by weight.
"""

import random

import pytest

from commit_or_ask import (
    SequentialGate,
    evaluate_sequential,
    make_episode,
)


def step_scores(correct, gap):
    # Gold is candidate 0; a larger gap means a larger margin.
    return [gap, 0.0] if correct else [0.0, gap]


def two_step_episodes(patterns, gaps=None):
    """patterns: list of (first_correct, second_correct)."""
    episodes = []
    for i, (first, second) in enumerate(patterns):
        if gaps is None:
            gap1, gap2 = 0.11 + 0.17 * i, 0.13 + 0.19 * i
        else:
            gap1, gap2 = gaps[i]
        episodes.append(make_episode(
            [step_scores(first, gap1), step_scores(second, gap2)],
            golds=[0, 0]))
    return episodes


# -- weight estimation: hand-checkable case --------------------------------

def test_estimated_weights_hand_checked():
    # 10 episodes. First step (remaining=1): wrong 2/10 -> err 0.2.
    # Second step (remaining=0): wrong 4/10 -> err 0.4.
    # Damage of a first-step error: second wrong 2/2 after a wrong
    # first step, 2/8 after a correct one -> 1.0 - 0.25 = 0.75.
    # Weights: remaining=1: 0.2 * 1.75 = 0.35; remaining=0: 0.4.
    patterns = ([(True, True)] * 6 + [(True, False)] * 2
                + [(False, False)] * 2)
    gate = SequentialGate().fit(two_step_episodes(patterns),
                                ask_budget=0.2)
    assert gate.estimated_error_rates == pytest.approx(
        {1: 0.2, 0: 0.4})
    assert gate.estimated_damage == pytest.approx({1: 0.75, 0: 0.0})
    assert gate.estimated_damage_known == {1: True, 0: False}
    assert gate.estimated_weights == pytest.approx({1: 0.35, 0: 0.4})
    assert gate.estimated_step_counts == {1: 10, 0: 10}
    # Thresholds are one shared base scaled by weight, so their
    # ratio is the weight ratio.
    ratio = (gate.estimated_thresholds[1]
             / gate.estimated_thresholds[0])
    assert ratio == pytest.approx(0.35 / 0.4)
    # Matched ask budget on calibration, by construction.
    assert gate.fit_info["calibration_ask_rate_estimated"] == \
        pytest.approx(0.2)
    assert gate.fit_info["calibration_ask_rate_independent"] == \
        pytest.approx(0.2)


def test_estimated_damage_floored_at_zero():
    # Second step is *less* often wrong after a wrong first step:
    # damage would be negative, so it is floored to 0 (but known).
    patterns = ([(True, False)] * 4 + [(True, True)] * 4
                + [(False, True)] * 2)
    gate = SequentialGate().fit(two_step_episodes(patterns),
                                ask_budget=0.2)
    # err first 0.2, second 0.4; P(next wrong | wrong) = 0,
    # P(next wrong | correct) = 0.5 -> damage floored to 0.
    assert gate.estimated_damage[1] == 0.0
    assert gate.estimated_damage_known[1] is True
    assert gate.estimated_weights == pytest.approx({1: 0.2, 0: 0.4})


# -- behaviour: asks shift toward the high-error position -------------------

def make_shift_episodes(n=400, seed=3):
    """First step rarely wrong (5%), second often wrong (50%),
    same confidence distribution at both positions."""
    rng = random.Random(seed)
    episodes = []
    for i in range(n):
        first_correct = (i % 20) != 0          # 5% wrong
        second_correct = (i % 2) == 0          # 50% wrong
        episodes.append(make_episode(
            [step_scores(first_correct, rng.uniform(0.05, 2.0)),
             step_scores(second_correct, rng.uniform(0.05, 2.0))],
            golds=[0, 0]))
    return episodes


def ask_rates_by_position(gate, episodes, policy):
    asks = [0, 0]
    for ep in episodes:
        for t, step in enumerate(ep.steps):
            remaining = len(ep.steps) - 1 - t
            if gate.decide_step(step.scores, remaining,
                                policy=policy) == "ask":
                asks[t] += 1
    return [a / len(episodes) for a in asks]


def test_estimated_shifts_asks_to_high_error_position():
    cal = make_shift_episodes()
    gate = SequentialGate().fit(cal, ask_budget=0.15)
    # Error rates recovered; second position weighted far heavier.
    assert gate.estimated_error_rates[1] == pytest.approx(0.05)
    assert gate.estimated_error_rates[0] == pytest.approx(0.50)
    assert gate.estimated_weights[0] > 5 * gate.estimated_weights[1]
    assert (gate.estimated_thresholds[0]
            > gate.estimated_thresholds[1])

    est_first, est_second = ask_rates_by_position(
        gate, cal, "estimated")
    ind_first, ind_second = ask_rates_by_position(
        gate, cal, "independent")
    # Same total budget, redistributed toward the error-prone step.
    assert (est_first + est_second) / 2 == pytest.approx(0.15,
                                                         abs=0.01)
    assert (ind_first + ind_second) / 2 == pytest.approx(0.15,
                                                         abs=0.01)
    assert est_second > ind_second + 0.05
    assert est_first < ind_first - 0.05
    # Position allocation does the opposite here (asks early).
    alloc_first, alloc_second = ask_rates_by_position(
        gate, cal, "allocated")
    assert alloc_first > alloc_second


def test_estimated_in_evaluate_sequential():
    cal = make_shift_episodes(seed=4)
    test = make_shift_episodes(seed=5)
    gate = SequentialGate(cost_ratio=20).fit(cal, ask_budget=0.15)
    result = evaluate_sequential(gate, test, n_boot=200)
    assert "estimated" in result["policies"]
    assert "estimated" in result["delta_vs_never_ask"]
    assert result["estimated_vs_independent"]["ci"] is not None
    assert result["estimated_vs_allocated"]["ci"] is not None
    # Matched ask rates on held-out episodes, approximately.
    ind = result["policies"]["independent"]["ask_rate"]
    est = result["policies"]["estimated"]["ask_rate"]
    assert abs(ind - est) < 0.03
    # Asking pays, and here estimated allocation beats independent.
    assert result["delta_vs_never_ask"]["estimated"]["delta"] < 0
    assert result["estimated_vs_independent"]["delta"] < 0


# -- fallback and edge cases -------------------------------------------------

def test_missing_gold_excluded_from_estimation():
    episodes = two_step_episodes(
        [(True, True)] * 4 + [(False, False)] * 2)
    # Two episodes with unknown first-step gold, one with unknown
    # second-step gold: excluded from error rates, and their pairs
    # excluded from damage.
    episodes.append(make_episode([[0.3, 0.0], [0.0, 0.4]],
                                 golds=[None, 0]))
    episodes.append(make_episode([[0.3, 0.0], [0.5, 0.0]],
                                 golds=[None, 0]))
    episodes.append(make_episode([[0.0, 0.6], [0.7, 0.0]],
                                 golds=[0, None]))
    gate = SequentialGate().fit(episodes, ask_budget=0.2)
    # First step known in 7 episodes, wrong in 3 (2 + the last one).
    assert gate.estimated_step_counts[1] == 7
    assert gate.estimated_error_rates[1] == pytest.approx(3 / 7)
    # Second step known in 8, wrong in 3 (2 + first appended).
    assert gate.estimated_step_counts[0] == 8
    assert gate.estimated_error_rates[0] == pytest.approx(3 / 8)
    # Damage pairs: only the 6 fully-known episodes count.
    # P(next wrong | wrong) = 1, P(next wrong | correct) = 0.
    assert gate.estimated_damage[1] == pytest.approx(1.0)
    assert gate.estimated_weights[1] == pytest.approx((3 / 7) * 2.0)


def test_one_step_episodes_collapse_to_independent():
    rng = random.Random(6)
    episodes = []
    for i in range(200):
        correct = (i % 4) != 0
        episodes.append(make_episode(
            [step_scores(correct, rng.uniform(0.05, 2.0))], golds=[0]))
    gate = SequentialGate().fit(episodes, ask_budget=0.15)
    assert set(gate.estimated_weights) == {0}
    assert gate.estimated_damage == {0: 0.0}
    assert gate.estimated_damage_known == {0: False}
    assert gate.estimated_error_rates[0] == pytest.approx(0.25)
    # One bucket: estimated threshold is the independent threshold.
    assert gate.estimated_thresholds[0] == pytest.approx(
        gate.independent_threshold)
    assert gate.decide_step([5.0, -5.0], remaining=0,
                            policy="estimated") == "commit"


def test_zero_error_bucket_gets_floored_weight():
    # First step never wrong: damage unestimable (no wrong group),
    # error rate 0, weight floored to half an error, 0.5 / n.
    patterns = [(True, i % 2 == 0) for i in range(100)]
    rng = random.Random(7)
    gaps = [(rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0))
            for _ in patterns]
    episodes = two_step_episodes(patterns, gaps=gaps)
    gate = SequentialGate().fit(episodes, ask_budget=0.15)
    assert gate.estimated_error_rates[1] == 0.0
    assert gate.estimated_damage[1] == 0.0
    assert gate.estimated_damage_known[1] is False
    assert gate.estimated_weights[1] == pytest.approx(0.5 / 100)
    # Finite thresholds, budget still matched, first step asks
    # essentially never.
    assert all(t == t and abs(t) != float("inf")
               for t in gate.estimated_thresholds.values())
    assert gate.fit_info["calibration_ask_rate_estimated"] == \
        pytest.approx(0.15, abs=0.01)
    first_rate, _ = ask_rates_by_position(gate, episodes,
                                          "estimated")
    assert first_rate < 0.02


def test_all_correct_calibration_still_fits():
    episodes = two_step_episodes([(True, True)] * 50)
    gate = SequentialGate().fit(episodes, ask_budget=0.1)
    assert gate.estimated_weights == pytest.approx(
        {1: 0.5 / 50, 0: 0.5 / 50})
    result = evaluate_sequential(gate, episodes, n_boot=50)
    assert result["policies"]["estimated"]["ask_rate"] == \
        pytest.approx(0.1, abs=0.02)


def test_unseen_remaining_uses_nearest_bucket():
    gate = SequentialGate().fit(make_shift_episodes(), ask_budget=0.15)
    # Fitted on 2-step episodes (remaining 0 and 1); a longer
    # episode's early step falls back to the nearest bucket.
    assert gate.threshold("estimated", 5) == \
        gate.estimated_thresholds[1]
    assert gate.decide_step([5.0, -5.0], remaining=5,
                            policy="estimated") == "commit"


def test_estimated_before_fit_and_unknown_policy():
    gate = SequentialGate()
    with pytest.raises(RuntimeError):
        gate.threshold("estimated", 0)
    gate.fit(make_shift_episodes(n=40), ask_budget=0.15)
    with pytest.raises(ValueError):
        gate.threshold("nope", 0)


def test_estimated_error_is_err_only_ablation():
    # Same hand-checked calibration as
    # test_estimated_weights_hand_checked: err {1: 0.2, 0: 0.4},
    # damage 0.75 at remaining=1. The ablation weights drop the
    # (1 + damage) factor and nothing else changes.
    patterns = ([(True, True)] * 6 + [(True, False)] * 2
                + [(False, False)] * 2)
    gate = SequentialGate().fit(two_step_episodes(patterns),
                                ask_budget=0.2)
    assert gate.estimated_error_weights == pytest.approx(
        {1: 0.2, 0: 0.4})
    assert gate.estimated_weights == pytest.approx({1: 0.35, 0: 0.4})
    ratio = (gate.estimated_error_thresholds[1]
             / gate.estimated_error_thresholds[0])
    assert ratio == pytest.approx(0.2 / 0.4)
    assert gate.fit_info[
        "calibration_ask_rate_estimated_error"] == pytest.approx(
            0.2, abs=0.01)
    result = evaluate_sequential(
        gate, two_step_episodes(patterns), n_boot=50)
    assert "estimated_error" in result["policies"]
    assert result["estimated_vs_estimated_error"]["ci"] is not None
    assert result["estimated_error_vs_independent"]["ci"] is not None
    assert gate.decide_step([5.0, -5.0], remaining=1,
                            policy="estimated_error") == "commit"
    # Refit/invalidation clears the ablation too.
    gate.signal = "top1"
    assert gate.estimated_error_thresholds == {}
    assert gate.estimated_error_weights == {}
