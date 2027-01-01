import random

import pytest

from commit_or_ask_labs.referral import ScreeningGate


def make(n=2000, seed=0):
    rng = random.Random(seed)
    probs, gold = [], []
    for _ in range(n):
        g = 1 if rng.random() < 0.1 else 0
        p = rng.betavariate(8, 2) if g else rng.betavariate(2, 8)
        probs.append(p)
        gold.append(g)
    return probs, gold


def test_two_thresholds_and_floor():
    probs, gold = make()
    gate = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                         sensitivity_floor=0.95).fit(probs, gold)
    assert gate.fit_report["feasible"]
    assert gate.low <= gate.high
    out = gate.evaluate(probs, gold)
    assert out["sensitivity"] >= 0.95


def test_ungradable_mandatory_ask():
    probs, gold = make()
    gate = ScreeningGate(quality_threshold=0.5, fn_cost=100.0, fp_cost=5.0, ask_cost=1.0).fit(probs, gold)
    d = gate.decide(0.99, quality=0.1)
    assert d["action"] == "ask"
    assert "ungradable" in d["reason"]


def test_infeasible_reported_not_relaxed():
    probs = [0.5] * 100
    gold = [1] * 50 + [0] * 50
    gate = ScreeningGate(sensitivity_floor=1.0, ask_capacity=0.0,
                         quality_threshold=0.5, fn_cost=100.0, fp_cost=5.0, ask_cost=1.0)
    with pytest.warns(UserWarning):
        gate.fit(probs, gold, quality=[0.0] * 100)
    assert gate.fit_report["feasible"] is False


def test_asymmetry_moves_thresholds():
    probs, gold = make()
    dear_fn = ScreeningGate(fn_cost=1000, fp_cost=1, ask_cost=1.0).fit(probs, gold)
    dear_fp = ScreeningGate(fn_cost=1, fp_cost=1000, ask_cost=1.0).fit(probs, gold)
    assert dear_fn.low <= dear_fp.low


# -- conservative floor ---------------------------------------------
from commit_or_ask_labs.referral import (
    apply_platt, binomial_lower_bound, fit_platt,
    min_positives_to_certify)


def test_binomial_lower_bound_known_values():
    # Two-sided 95% Clopper-Pearson for 3/20 is [0.032, 0.379];
    # the one-sided bound at 97.5% confidence is its lower end.
    assert binomial_lower_bound(3, 20, 0.975) == pytest.approx(
        0.032, abs=0.001)
    assert binomial_lower_bound(0, 100) == 0.0
    assert binomial_lower_bound(100, 100) == pytest.approx(
        0.05 ** 0.01)
    # Bound is below the point estimate and rises with successes.
    assert binomial_lower_bound(90, 100) < 0.90
    assert binomial_lower_bound(95, 100) > \
        binomial_lower_bound(90, 100)


def test_min_positives_to_certify():
    assert min_positives_to_certify(0.95, 0.95) == 59
    assert min_positives_to_certify(0.95, 0.90) == 45
    assert min_positives_to_certify(1.0) is None


def test_lower_bound_floor_is_conservative():
    probs, gold = make()
    point = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                          sensitivity_floor=0.95,
                          floor_mode="point").fit(probs, gold)
    bound = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                          sensitivity_floor=0.95).fit(probs, gold)
    assert bound.fit_report["feasible"]
    assert bound.fit_report["meets_floor_lower_bound"]
    assert bound.fit_report["sensitivity_lower_bound"] >= 0.95
    assert bound.fit_report["max_fn_allowed"] <= \
        point.fit_report["max_fn_allowed"]
    assert bound.low <= point.low


def test_uncertifiable_floor_declared_not_relaxed():
    # 10 positives cannot certify 95% at 95% confidence even
    # with zero misses; ask-all plus the arithmetic, not a
    # quietly point-fitted threshold.
    probs = [0.1] * 90 + [0.9] * 10
    gold = [0] * 90 + [1] * 10
    gate = ScreeningGate(sensitivity_floor=0.95, fn_cost=100.0, fp_cost=5.0, ask_cost=1.0)
    with pytest.warns(UserWarning, match="cannot be certified"):
        gate.fit(probs, gold)
    assert gate.fit_report["feasible"] is False
    assert gate.fit_report["min_positives_to_certify"] == 59
    assert gate.decide(0.01)["action"] == "ask"


def test_evaluate_reports_lower_bound():
    probs, gold = make()
    gate = ScreeningGate(sensitivity_floor=0.95, fn_cost=100.0, fp_cost=5.0, ask_cost=1.0).fit(probs, gold)
    out = gate.evaluate(probs, gold)
    assert out["sensitivity_lower_bound"] <= out["sensitivity"]
    assert out["meets_floor_lower_bound"] is True


def test_platt_fixes_saturated_probabilities():
    probs = [0.999] * 50 + [0.001] * 50
    gold = [1] * 25 + [0] * 25 + [1] * 25 + [0] * 25
    fit = fit_platt(probs, gold)
    assert fit["nll"] < fit["nll_raw"]
    calibrated = apply_platt(probs, fit)
    assert all(0.4 < p < 0.6 for p in calibrated)


def test_invalid_probs_rejected():
    with pytest.raises(ValueError, match="probabilities"):
        ScreeningGate(fn_cost=100.0, fp_cost=5.0, ask_cost=1.0).fit([1.5, 0.2], [1, 0])
