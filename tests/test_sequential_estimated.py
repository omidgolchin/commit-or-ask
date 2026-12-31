"""Estimated-weight sequential allocation (policy="estimated").

Weight per steps-remaining bucket, estimated from calibration only:
error_rate * (1 + damage). Damage by default
(damage_estimator="adjusted_cumulative") is cumulative excess
downstream wrongs: per-lag excess wrong probability after a wrong
commit versus a correct one, difficulty-adjusted by proxy-quintile
strata when a lag has >= 100 usable pairs with >= half covered by
usable strata (else that lag's unadjusted difference), summed over
lags, floored at 0, capped at steps remaining -- so it can exceed
1. damage_estimator="next_step" is the legacy estimator: only the
lag-1 difference, unadjusted, floored at 0. Thresholds use the
same matched-budget quantile construction as the allocated
policy: budget quantile of confidence / weight, scaled back by
weight.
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
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(two_step_episodes(patterns),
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
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(two_step_episodes(patterns),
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
                                policy=policy,
                                allow_weak_damage=True) == "ask":
                asks[t] += 1
    return [a / len(episodes) for a in asks]


def test_estimated_shifts_asks_to_high_error_position():
    cal = make_shift_episodes()
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(cal, ask_budget=0.15)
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
    gate = SequentialGate(cost_ratio=20, answer_reliability=1.0).fit(cal, ask_budget=0.15)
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
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.2)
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
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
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
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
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
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.1)
    assert gate.estimated_weights == pytest.approx(
        {1: 0.5 / 50, 0: 0.5 / 50})
    result = evaluate_sequential(gate, episodes, n_boot=50)
    assert result["policies"]["estimated"]["ask_rate"] == \
        pytest.approx(0.1, abs=0.02)


def test_unseen_remaining_uses_nearest_bucket():
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(make_shift_episodes(), ask_budget=0.15)
    # Fitted on 2-step episodes (remaining 0 and 1); a longer
    # episode's early step falls back to the nearest bucket.
    assert gate.threshold("estimated", 5,
                          allow_weak_damage=True) == \
        gate.estimated_thresholds[1]
    assert gate.decide_step([5.0, -5.0], remaining=5,
                            policy="estimated",
                            allow_weak_damage=True) == "commit"


def test_estimated_before_fit_and_unknown_policy():
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0)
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
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(two_step_episodes(patterns),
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


# -- adjusted-cumulative damage (the default) -------------------------------

def three_step_episodes(patterns):
    """patterns: list of (step1, step2, step3) correctness; gaps
    vary per episode/step so confidences are not tied."""
    episodes = []
    for i, pattern in enumerate(patterns):
        scores = [step_scores(correct, 0.11 + 0.13 * i + 0.07 * t)
                  for t, correct in enumerate(pattern)]
        episodes.append(make_episode(scores, golds=[0, 0, 0]))
    return episodes


# Hand-checked fixture, 10 episodes:
#   (F,F,T) x2, (F,T,F) x2, (T,T,T) x4, (T,F,T) x2
# remaining=2: err 4/10 = 0.4.
#   lag 1: P(step2 wrong | step1 wrong) = 2/4 = 0.5,
#          P(step2 wrong | step1 correct) = 2/6 = 1/3 -> diff 1/6.
#   lag 2: P(step3 wrong | step1 wrong) = 2/4 = 0.5,
#          P(step3 wrong | step1 correct) = 0 -> diff 0.5.
#   cumulative damage = 1/6 + 1/2 = 2/3 (10 pairs per lag, under
#   the 100-pair floor, so each lag is its unadjusted difference);
#   weight = 0.4 * (1 + 2/3) = 2/3.
# remaining=1: err 4/10 = 0.4; lag 1 diff = 0 - 2/6 < 0, floored
#   to 0 (known). remaining=0: err 2/10 = 0.2, damage 0, unknown.
CUMULATIVE_PATTERNS = ([(False, False, True)] * 2
                       + [(False, True, False)] * 2
                       + [(True, True, True)] * 4
                       + [(True, False, True)] * 2)


def test_adjusted_cumulative_hand_checked():
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(
        three_step_episodes(CUMULATIVE_PATTERNS), ask_budget=0.2)
    assert gate.damage_estimator == "adjusted_cumulative"
    assert gate.fit_info["damage_estimator"] == \
        "adjusted_cumulative"
    assert gate.estimated_error_rates == pytest.approx(
        {2: 0.4, 1: 0.4, 0: 0.2})
    assert gate.estimated_damage == pytest.approx(
        {2: 2 / 3, 1: 0.0, 0: 0.0})
    assert gate.estimated_damage_known == {2: True, 1: True,
                                           0: False}
    assert gate.estimated_weights == pytest.approx(
        {2: 2 / 3, 1: 0.4, 0: 0.2})


def test_cumulative_damage_can_exceed_one_and_caps_at_remaining():
    # Every downstream step wrong after a wrong first step, none
    # after a correct one: lag diffs 1 + 1 = 2 = steps remaining.
    patterns = [(False, False, False)] * 5 \
        + [(True, True, True)] * 5
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(three_step_episodes(patterns),
                                ask_budget=0.2)
    assert gate.estimated_damage[2] == pytest.approx(2.0)
    assert gate.estimated_weights[2] == pytest.approx(0.5 * 3.0)


def test_cumulative_lags_are_not_floored_individually():
    # Lag 1 diff = 0 - 3/6 = -0.5, lag 2 diff = 1 - 0 = 1: the
    # sum is 0.5. Flooring each lag first would give 1.0; the
    # legacy next-step estimator floors its only lag to 0.
    patterns = ([(False, True, False)] * 4
                + [(True, False, True)] * 3
                + [(True, True, True)] * 3)
    episodes = three_step_episodes(patterns)
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.2)
    assert gate.estimated_damage[2] == pytest.approx(0.5)
    legacy = SequentialGate(damage_estimator="next_step", cost_ratio=20.0, answer_reliability=1.0).fit(
        episodes, ask_budget=0.2)
    assert legacy.estimated_damage[2] == 0.0
    assert legacy.estimated_damage_known[2] is True


def test_legacy_next_step_reproduces_old_estimator():
    # Same fixture as the cumulative hand-check: legacy damage is
    # the lag-1 difference alone, floored at 0.
    gate = SequentialGate(damage_estimator="next_step", cost_ratio=20.0, answer_reliability=1.0).fit(
        three_step_episodes(CUMULATIVE_PATTERNS), ask_budget=0.2)
    assert gate.fit_info["damage_estimator"] == "next_step"
    assert gate.estimated_damage == pytest.approx(
        {2: 1 / 6, 1: 0.0, 0: 0.0})
    assert gate.estimated_damage_known == {2: True, 1: True,
                                           0: False}
    assert gate.estimated_weights == pytest.approx(
        {2: 0.4 * (1 + 1 / 6), 1: 0.4, 0: 0.2})
    # And on the original two-step hand-check.
    patterns = ([(True, True)] * 6 + [(True, False)] * 2
                + [(False, False)] * 2)
    gate = SequentialGate(damage_estimator="next_step", cost_ratio=20.0, answer_reliability=1.0).fit(
        two_step_episodes(patterns), ask_budget=0.2)
    assert gate.estimated_damage == pytest.approx({1: 0.75, 0: 0.0})
    assert gate.estimated_weights == pytest.approx({1: 0.35, 0: 0.4})


def simpson_episodes():
    """100 two-step episodes in 5 proxy (first-step gap) groups
    of 20. Within every group the second step is wrong at the
    same rate after a wrong and a correct first step (diff 0),
    but hard groups (small gap) have more wrong first steps and
    more wrong second steps, so the unadjusted difference is
    24/50 - 14/50 = 0.20. Difficulty adjustment must remove it.
    Groups (gap, wrong-first of 20, second-wrong rate):
    (0.1, 16, 3/4), (0.5, 12, 1/2), (1.0, 10, 2/5),
    (2.0, 8, 1/4), (4.0, 4, 0)."""
    groups = [(0.1, 16, 12, 3), (0.5, 12, 6, 4), (1.0, 10, 4, 4),
              (2.0, 8, 2, 3), (4.0, 4, 0, 0)]
    episodes = []
    i = 0
    for gap, n_wrong_first, down_after_wrong, down_after_correct \
            in groups:
        # (first_correct, second_correct) for the 20 in the group.
        rows = ([(False, False)] * down_after_wrong
                + [(False, True)] * (n_wrong_first
                                     - down_after_wrong)
                + [(True, False)] * down_after_correct
                + [(True, True)] * (20 - n_wrong_first
                                    - down_after_correct))
        for first, second in rows:
            episodes.append(make_episode(
                [step_scores(first, gap),
                 step_scores(second, 0.31 + 0.017 * i)],
                golds=[0, 0]))
            i += 1
    return episodes


def test_difficulty_adjustment_removes_proxy_confounding():
    episodes = simpson_episodes()
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
    # Adjusted lag-1 difference is 0 in every quintile.
    assert gate.estimated_damage[1] == pytest.approx(0.0)
    assert gate.estimated_damage_known[1] is True
    # Legacy (unadjusted) sees the confounded 0.20.
    legacy = SequentialGate(damage_estimator="next_step", cost_ratio=20.0, answer_reliability=1.0).fit(
        episodes, ask_budget=0.15)
    assert legacy.estimated_damage[1] == pytest.approx(0.20)


def test_proxy_is_mean_earlier_confidence_not_own():
    # The Simpson structure moved to step 2 of 3: the proxy for
    # remaining=1 is step 1's confidence (the mean of earlier
    # steps), while step 2's own gap is constant. Adjustment
    # still removes the confounding, so the proxy cannot be
    # step 2's own confidence.
    groups = [(0.1, 16, 12, 3), (0.5, 12, 6, 4), (1.0, 10, 4, 4),
              (2.0, 8, 2, 3), (4.0, 4, 0, 0)]
    episodes = []
    i = 0
    for gap, n_wrong, down_after_wrong, down_after_correct \
            in groups:
        rows = ([(False, False)] * down_after_wrong
                + [(False, True)] * (n_wrong - down_after_wrong)
                + [(True, False)] * down_after_correct
                + [(True, True)] * (20 - n_wrong
                                    - down_after_correct))
        for second, third in rows:
            episodes.append(make_episode(
                [step_scores(True, gap),
                 step_scores(second, 1.0),
                 step_scores(third, 0.31 + 0.017 * i)],
                golds=[0, 0, 0]))
            i += 1
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
    assert gate.estimated_damage[1] == pytest.approx(0.0)
    legacy = SequentialGate(damage_estimator="next_step", cost_ratio=20.0, answer_reliability=1.0).fit(
        episodes, ask_budget=0.15)
    assert legacy.estimated_damage[1] == pytest.approx(0.20)


def test_adjustment_fallback_when_strata_cover_too_few_pairs():
    # 100 two-step episodes, first-step gap increasing with i.
    # The 60 smallest-gap episodes all have a wrong first step,
    # the 40 largest all correct: every proxy quintile contains
    # only one conditional group, so no stratum is usable
    # (coverage 0 < 0.5) and the lag falls back to its
    # unadjusted difference: second step wrong 30/60 after a
    # wrong first step, 0/40 after a correct one -> 0.5.
    episodes = []
    for i in range(100):
        first_correct = i >= 60
        second_correct = first_correct or i % 2 == 1
        episodes.append(make_episode(
            [step_scores(first_correct, 0.05 + 0.03 * i),
             step_scores(second_correct, 0.21 + 0.019 * i)],
            golds=[0, 0]))
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
    assert gate.estimated_damage[1] == pytest.approx(0.5)
    assert gate.estimated_damage_known[1] is True


def test_small_bucket_falls_back_to_unadjusted_lag_differences():
    # 99 episodes: one short of the 100-pair adjustment floor.
    # Same Simpson structure scaled down would be adjusted at
    # 100; at 99 the unadjusted difference is used. Build it
    # directly: second step wrong 40/50 after a wrong first
    # step, 0/49 after a correct one -> damage 0.8, whatever
    # the proxy distribution (gaps all distinct, wrong-first
    # episodes get the smallest gaps, maximal confounding).
    episodes = []
    for i in range(99):
        first_correct = i >= 50
        second_correct = first_correct or i >= 40
        episodes.append(make_episode(
            [step_scores(first_correct, 0.05 + 0.03 * i),
             step_scores(second_correct, 0.21 + 0.019 * i)],
            golds=[0, 0]))
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
    assert gate.estimated_damage[1] == pytest.approx(0.8)


def test_damage_known_rules_for_unusable_lags():
    # Lag 1 unusable (step-2 gold unknown everywhere) but lag 2
    # perfectly estimable: damage is still 0, known=False.
    episodes = []
    for i in range(20):
        first_correct = i >= 10
        episodes.append(make_episode(
            [step_scores(first_correct, 0.2 + 0.05 * i),
             [0.4, 0.0],
             step_scores(first_correct, 0.3 + 0.04 * i)],
            golds=[0, None, 0]))
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
    assert gate.estimated_damage[2] == 0.0
    assert gate.estimated_damage_known[2] is False

    # Lag 1 estimable, lag 2 unusable (step-3 gold unknown):
    # the unusable lag contributes 0 and the bucket is known.
    # Step 2 wrong 8/10 after a wrong step 1, 2/10 after a
    # correct one -> damage 0.6. The remaining=1 bucket's own
    # lag-1 pairs are all unusable -> 0, known=False.
    episodes = []
    for i in range(20):
        first_correct = i >= 10
        second_wrong = (i < 8) or (10 <= i < 12)
        episodes.append(make_episode(
            [step_scores(first_correct, 0.2 + 0.05 * i),
             step_scores(not second_wrong, 0.3 + 0.04 * i),
             [0.4, 0.0]],
            golds=[0, 0, None]))
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.15)
    assert gate.estimated_damage[2] == pytest.approx(0.6)
    assert gate.estimated_damage_known[2] is True
    assert gate.estimated_damage[1] == 0.0
    assert gate.estimated_damage_known[1] is False


def test_estimated_error_ablation_unchanged_by_damage_estimator():
    episodes = three_step_episodes(CUMULATIVE_PATTERNS)
    default = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.2)
    legacy = SequentialGate(damage_estimator="next_step", cost_ratio=20.0, answer_reliability=1.0).fit(
        episodes, ask_budget=0.2)
    # Err-only weights/thresholds do not depend on the estimator;
    # the estimated weights do.
    assert default.estimated_error_weights == \
        legacy.estimated_error_weights
    assert default.estimated_error_thresholds == \
        legacy.estimated_error_thresholds
    assert default.estimated_weights != legacy.estimated_weights


def test_invalid_damage_estimator_rejected():
    for bad in ("adj_cum", "cumulative", "", None, 3):
        with pytest.raises(ValueError, match="damage_estimator"):
            SequentialGate(damage_estimator=bad, cost_ratio=20.0, answer_reliability=1.0)
    # Assignment is validated too, and a rejected assignment
    # leaves the fitted gate intact.
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(
        three_step_episodes(CUMULATIVE_PATTERNS), ask_budget=0.2)
    with pytest.raises(ValueError, match="damage_estimator"):
        gate.damage_estimator = "adj_cum_se"
    assert gate.damage_estimator == "adjusted_cumulative"
    assert gate.ask_budget == pytest.approx(0.2)
    assert gate.estimated_thresholds


def test_changing_damage_estimator_invalidates_fit():
    episodes = three_step_episodes(CUMULATIVE_PATTERNS)
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(episodes, ask_budget=0.2)
    # Reassigning the same value keeps the fit.
    gate.damage_estimator = "adjusted_cumulative"
    assert gate.ask_budget == pytest.approx(0.2)
    assert gate.estimated_thresholds
    # Changing it clears everything fitted.
    gate.damage_estimator = "next_step"
    assert gate.ask_budget is None
    assert gate.independent_threshold is None
    assert gate.allocated_thresholds == {}
    assert gate.estimated_thresholds == {}
    assert gate.estimated_error_thresholds == {}
    assert gate.estimated_weights == {}
    assert gate.estimated_damage == {}
    assert gate.fit_info == {}
    with pytest.raises(RuntimeError):
        gate.threshold("estimated", 2)
    # Refit under the legacy estimator, then change back.
    gate.fit(episodes, ask_budget=0.2)
    assert gate.fit_info["damage_estimator"] == "next_step"
    gate.damage_estimator = "adjusted_cumulative"
    assert gate.ask_budget is None
    assert gate.estimated_thresholds == {}
