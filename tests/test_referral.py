import random

import pytest

from commit_or_ask.referral import ScreeningGate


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
    gate = ScreeningGate(quality_threshold=0.5).fit(probs, gold)
    d = gate.decide(0.99, quality=0.1)
    assert d["action"] == "ask"
    assert "ungradable" in d["reason"]


def test_infeasible_reported_not_relaxed():
    probs = [0.5] * 100
    gold = [1] * 50 + [0] * 50
    gate = ScreeningGate(sensitivity_floor=1.0, ask_capacity=0.0,
                         quality_threshold=0.5)
    with pytest.warns(UserWarning):
        gate.fit(probs, gold, quality=[0.0] * 100)
    assert gate.fit_report["feasible"] is False


def test_asymmetry_moves_thresholds():
    probs, gold = make()
    dear_fn = ScreeningGate(fn_cost=1000, fp_cost=1).fit(probs, gold)
    dear_fp = ScreeningGate(fn_cost=1, fp_cost=1000).fit(probs, gold)
    assert dear_fn.low <= dear_fp.low
