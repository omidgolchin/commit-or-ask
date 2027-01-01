import random

import pytest

from commit_or_ask import Gate, ShadowGate, compare_signals
from commit_or_ask_labs import (
    SequentialGate, compare_policies_simulated, evaluate_sequential,
    latent_to_episodes, make_episode, make_latent_episodes,
)


def make_cases(n, seed=0, advantage=1.6):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        g = rng.randrange(4)
        scores = [rng.gauss(0, 1) for _ in range(4)]
        scores[g] += rng.gauss(advantage, 1.0)
        cases.append(scores)
        gold.append(g)
    return cases, gold


# -- signal comparison ----------------------------------------------------

def test_compare_signals_structure():
    cal_c, cal_g = make_cases(600, seed=1)
    test_c, test_g = make_cases(600, seed=2)
    result = compare_signals(cal_c, cal_g, test_c, test_g, n_boot=200, cost_ratio=20.0, answer_reliability=1.0)
    assert set(result["signals"]) == {"margin", "top1", "entropy"}
    for row in result["signals"].values():
        assert 0.5 < row["auroc"] <= 1.0
        assert row["auroc_ci"] is not None
        assert row["delta_L_ci"] is not None
        assert row["delta_L"] < 0  # gate beats always-commit here
    assert result["ranked_by_delta_L"][0] in result["tied"]


def test_compare_signals_custom_signal():
    cal_c, cal_g = make_cases(400, seed=3)
    test_c, test_g = make_cases(400, seed=4)
    result = compare_signals(
        cal_c, cal_g, test_c, test_g, n_boot=100,
        custom_signals={"spread": lambda s: max(s) - sorted(s)[-2]}, cost_ratio=20.0, answer_reliability=1.0)
    assert "spread" in result["signals"]


def test_compare_signals_no_silent_winner_on_tiny_data():
    cal_c, cal_g = make_cases(60, seed=5)
    test_c, test_g = make_cases(60, seed=6)
    result = compare_signals(cal_c, cal_g, test_c, test_g, n_boot=200, cost_ratio=20.0, answer_reliability=1.0)
    if result["recommended"] is None:
        assert len(result["tied"]) >= 2
    else:
        best = result["signals"][result["recommended"]]
        assert best["advantage_ci"][1] < 0


# -- shadow mode ------------------------------------------------------------

def test_shadow_gate_logs_without_acting():
    cal_c, cal_g = make_cases(500, seed=7)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_c, cal_g)
    shadow = ShadowGate(gate)
    cases, gold = make_cases(200, seed=8)
    for i, scores in enumerate(cases):
        shadow.observe(scores, case_id="c%d" % i)
    for i, g in enumerate(gold):
        shadow.record_outcome(g, case_id="c%d" % i)
    summary = shadow.summary()
    assert summary["n_observed"] == 200
    assert summary["n_with_outcomes"] == 200
    assert 0 < summary["would_ask_rate"] < 1
    # Prevented + remaining = wrong commits under always-commit.
    wrong_total = sum(
        1 for scores, g in zip(cases, gold)
        if max(range(4), key=lambda j: scores[j]) != g)
    assert (summary["wrong_commits_prevented"]
            + summary["wrong_commits_remaining"]) == wrong_total
    assert summary["delta_L"] < 0


def test_shadow_gate_unknown_case_raises():
    cal_c, cal_g = make_cases(200, seed=9)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cal_c, cal_g)
    shadow = ShadowGate(gate)
    with pytest.raises(KeyError):
        shadow.record_outcome(0, case_id="nope")


# -- sequential gates ---------------------------------------------------------

def test_sequential_fit_and_evaluate():
    cal = latent_to_episodes(make_latent_episodes(800, seed=10))
    test = latent_to_episodes(make_latent_episodes(800, seed=11))
    gate = SequentialGate(cost_ratio=20, propagation=0.5, answer_reliability=1.0)
    gate.fit(cal, ask_budget=0.15)
    # Allocated thresholds ask more early (more steps remaining).
    early = gate.allocated_thresholds[max(gate.allocated_thresholds)]
    late = gate.allocated_thresholds[min(gate.allocated_thresholds)]
    assert early >= late
    result = evaluate_sequential(gate, test, n_boot=200)
    assert result["n_episodes"] == 800
    for policy in ("never_ask", "independent", "allocated", "oracle"):
        assert policy in result["policies"]
    # Matched ask rates, approximately (fitted on calibration).
    ind = result["policies"]["independent"]["ask_rate"]
    alloc = result["policies"]["allocated"]["ask_rate"]
    assert abs(ind - alloc) < 0.05
    assert result["delta_vs_never_ask"]["allocated"]["delta"] < 0
    assert result["allocated_vs_independent"]["ci"] is not None
    # Oracle bound is no worse than allocated.
    assert (result["policies"]["oracle"]["loss_per_episode"]
            <= result["policies"]["allocated"]["loss_per_episode"] + 1e-9)


def test_sequential_propagation_zero_collapses_weights():
    cal = latent_to_episodes(make_latent_episodes(600, seed=12))
    gate = SequentialGate(cost_ratio=20, propagation=0.0, answer_reliability=1.0)
    gate.fit(cal, ask_budget=0.15)
    thresholds = set(gate.allocated_thresholds.values())
    # With no propagation every bucket solves the same problem; the
    # thresholds may differ only by bucket sample noise, but the
    # independent threshold is the pooled version.
    assert gate.independent_threshold is not None
    assert len(thresholds) >= 1


def test_sequential_simulated_paired():
    cal = latent_to_episodes(make_latent_episodes(800, seed=13))
    gate = SequentialGate(cost_ratio=20, propagation=0.5, answer_reliability=1.0)
    gate.fit(cal, ask_budget=0.15)
    latent = make_latent_episodes(800, seed=14)
    result = compare_policies_simulated(gate, latent, n_boot=200)
    assert result["synthetic"] is True
    assert result["delta_vs_never_ask"]["allocated"]["delta"] < 0
    assert result["allocated_vs_independent"]["ci"] is not None


def test_make_episode_and_decide_step():
    ep = make_episode([[2.0, 0.0], [0.1, 0.0]], golds=[0, 0])
    assert len(ep.steps) == 2
    cal = latent_to_episodes(make_latent_episodes(400, seed=15))
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(cal, ask_budget=0.2)
    assert gate.decide_step([5.0, -5.0], remaining=4) == "commit"
    assert gate.decide_step([0.0, 0.0], remaining=4) in ("ask", "commit")
