"""Weak-section narrowings (2026-12-30): earned-or-abstain defaults."""
import math
import random
import warnings

import pytest

from commit_or_ask import (
    Gate, RegressionCase, RegressionGate, ScreeningGate,
    SequentialGate, check_scores, earned_penalty, evaluate_pacing,
    fuse_sources, make_episode, pacing_plan,
    score_discrimination_check,
)
from commit_or_ask.staleness import (
    age_weighted_cases, gated_age_weighted_cases)


def _episodes(patterns):
    rng = random.Random(0)
    eps = []
    for pat in patterns:
        steps, golds = [], []
        for correct in pat:
            gap = rng.uniform(0.05, 2.0)
            steps.append([gap, 0.0] if correct else [0.0, gap])
            golds.append(0)
        eps.append(make_episode(steps, golds=golds))
    return eps


def test_sequential_default_error_only_and_damage_refusal():
    # Weak/no damage: second step independent of first.
    pats = [(i % 2 == 0, i % 3 == 0) for i in range(300)]
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(_episodes(pats), ask_budget=0.15)
    assert gate.fit_info["recommended_policy"] == "estimated_error"
    assert gate.decide_step([5.0, -5.0], remaining=1) == "commit"
    with pytest.raises(ValueError, match="not earned"):
        gate.decide_step([0.1, 0.0], remaining=1, policy="estimated")
    # Knowing override still works; last step never refuses.
    assert gate.decide_step([5.0, -5.0], remaining=1,
                            policy="estimated",
                            allow_weak_damage=True) == "commit"
    assert gate.decide_step([5.0, -5.0], remaining=0,
                            policy="estimated") == "commit"


def test_sequential_strong_damage_earns_opt_in():
    # Wrong first step always poisons second; correct never does.
    pats = [(True, True)] * 150 + [(False, False)] * 150
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(_episodes(pats), ask_budget=0.15)
    assert gate.fit_info["measured_damage"] >= 0.25
    assert gate.fit_info["damage_earned"] is True
    assert gate.fit_info["recommended_policy"] == "estimated"
    assert gate.decide_step([5.0, -5.0], remaining=1,
                            policy="estimated") == "commit"


def test_disagreement_default_triage_only():
    rng = random.Random(1)
    a, b, gold = [], [], []
    for i in range(400):
        g = i % 2
        gold.append(g)
        a.append([0.9, 0.1] if g == 0 else [0.1, 0.9])
        # b dissents exactly on errors of a flipped subset
        b.append([0.1, 0.9] if g == 0 else [0.9, 0.1])
    cal = fuse_sources([a, b], fusion="primary")
    assert earned_penalty(cal, gold).verdict == "triage_only"
    assert earned_penalty(cal, gold).strength == 0.0


def test_age_weighting_deprecated():
    with pytest.warns(DeprecationWarning, match="deprecated"):
        age_weighted_cases([[0.9, 0.1]], [10], half_life=30)
    with pytest.warns(DeprecationWarning, match="deprecated"):
        gated_age_weighted_cases([[0.9, 0.1]] * 10, [0] * 10,
                                 [0] * 10, half_life=30, cost_ratio=20.0)


def _reg_cases(widths, losses):
    # prediction 0, actual = loss (under_cost=1): loss known exactly
    return [RegressionCase(0.0, -w / 2, w / 2, actual=l)
            for w, l in zip(widths, losses)]


def test_regression_signal_validity_abstains_and_earns():
    rng = random.Random(0)
    widths = [rng.uniform(0.1, 2.0) for _ in range(300)]
    anti = [3.0 - w + rng.uniform(0, 0.1) for w in widths]
    gate = RegressionGate(ask_cost=1.0, over_cost=1.0, under_cost=1.0)
    with pytest.warns(UserWarning, match="does not rank"):
        gate.fit(_reg_cases(widths, anti), ask_budget=0.10)
    assert gate.signal_validity["verdict"] == "abstain"
    assert gate.threshold == math.inf
    decision = gate.decide(_reg_cases([2.0], [0.0])[0])
    assert decision.action == "abstain_commit"
    assert decision.abstained and not decision.auto_commit
    pro = [w + rng.uniform(0, 0.1) for w in widths]
    gate2 = RegressionGate(ask_cost=1.0, over_cost=1.0, under_cost=1.0).fit(
        _reg_cases(widths, pro), ask_budget=0.10)
    assert gate2.signal_validity["verdict"] == "earned"
    assert gate2.threshold < math.inf
    # Knowing override runs the anti-ranked arm.
    gate3 = RegressionGate(ask_cost=1.0, require_valid_signal=False, over_cost=1.0, under_cost=1.0)
    gate3.fit(_reg_cases(widths, anti), ask_budget=0.10)
    assert gate3.threshold < math.inf


def test_reserve_pacing_removed():
    assert pacing_plan([10, 10], 10, "proportional") == [5, 5]
    with pytest.raises(ValueError, match="reserve was removed"):
        pacing_plan([10, 10], 10, "reserve")
    cases = [{"period": i % 2, "confidence": 0.5, "wrong": i % 3 == 0}
             for i in range(100)]
    out = evaluate_pacing(cases, budget=10, cost_ratio=20.0)
    assert "reserve" not in out["policies"]
    assert "proportional" in out["policies"]


def test_referral_insurance_price_reported():
    rng = random.Random(3)
    probs, gold = [], []
    for _ in range(2000):
        g = 1 if rng.random() < 0.2 else 0
        p = min(0.99, max(0.01, rng.gauss(0.8 if g else 0.2, 0.15)))
        probs.append(p); gold.append(g)
    gate = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                         sensitivity_floor=0.90)
    gate.fit(probs[:1000], gold[:1000])
    price = gate.fit_report["insurance_price"]
    assert price is not None
    assert price["extra_ask_rate"] >= -1e-9
    assert "Clopper-Pearson" in price["basis"]
    point = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                          sensitivity_floor=0.90, floor_mode="point")
    point.fit(probs[:1000], gold[:1000])
    assert point.fit_report["insurance_price"] is None
    nofloor = ScreeningGate(fn_cost=100.0, fp_cost=5.0, ask_cost=1.0).fit(probs[:1000], gold[:1000])
    assert nofloor.fit_report["insurance_price"] is None


def test_score_discrimination_check_earned_and_abstain():
    rng = random.Random(0)
    cases, gold = [], []
    for i in range(400):
        g = i % 2; gold.append(g)
        # confident when right, unsure when wrong (mostly)
        cases.append([3.0, 0.0] if g == 0 else [0.2, 0.0])
    # gold 1 cases: top pick 0 is wrong with low margin
    r = score_discrimination_check(cases, gold)
    assert r["verdict"] == "earned" and r["auroc"] > 0.9
    # Random scores: no discrimination
    cases2 = [[rng.uniform(0, 1), rng.uniform(0, 1)]
              for _ in range(400)]
    r2 = score_discrimination_check(cases2, gold)
    assert r2["verdict"] == "abstain"
    assert r2["error_rate_most_confident_quartile"] is not None
    # check_scores warns before pricing; Gate.fit carries verdict
    notes = check_scores(cases2, gold)
    assert any(n["code"] == "weak_discrimination" for n in notes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases2, gold)
    assert gate.fit_info["discrimination"]["verdict"] == "abstain"
