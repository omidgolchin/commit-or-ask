"""Verification fixes 2026-12-22: EscalationGate capacity redesign
and 100k-scale bootstrap/triage paths.

Evidence and timings: experiments/verification-2026-12-22/
(escalation.md, scale.md). These tests pin behaviour, not wall
clock -- timing assertions would be flaky under CI load; the
scale paths are exercised at sizes that trigger them.
"""

import math
import random
import warnings

import pytest

from commit_or_ask import EscalationGate, Gate, compare_signals
from commit_or_ask import evaluate, review_queue, triage
from commit_or_ask.compare import _bootstrap_auroc_ci
from commit_or_ask.compare import _delong_auroc_ci
from commit_or_ask.gate import _aggregated_bootstrap_cis, _binomial


def make_cases(n, seed, k=6):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        g = rng.randrange(k)
        advantage = rng.gauss(1.8, 1.2)
        scores = [rng.gauss(0, 1) for _ in range(k)]
        scores[g] += advantage
        cases.append(scores)
        gold.append(g)
    return cases, gold


def fit_quiet(gate, cases, gold):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gate.fit(cases, gold)


# -- EscalationGate: dominated tier -------------------------------------


def test_uncapped_escalation_one_tier_always_dominated():
    cases, gold = make_cases(600, seed=1)
    for ask_price in (0.5, 1.0, 5.0):
        for esc_price in (0.5, 1.0, 5.0):
            for ask_rel, esc_rel in ((1.0, 1.0), (0.7, 0.99),
                                     (0.95, 0.8)):
                gate = fit_quiet(EscalationGate(
                    cost_ratio=20, ask_price=ask_price,
                    escalate_price=esc_price,
                    answer_reliability=ask_rel,
                    escalate_reliability=esc_rel), cases, gold)
                assert gate.dominated_tier in ("ask", "escalate")
                assert gate.fit_rates[gate.dominated_tier] == 0.0
                # Even out-of-calibration-range confidence must
                # not route to the dominated tier.
                for scores in ([0.0] * 6, [50.0] + [0.0] * 5):
                    assert gate.decide(scores).action \
                        != gate.dominated_tier


def test_ask_capacity_makes_three_actions_real():
    cal, cal_gold = make_cases(4000, seed=2)
    test, test_gold = make_cases(4000, seed=3)
    gate = EscalationGate(cost_ratio=20, ask_price=1.0,
                          escalate_price=5.0, ask_capacity=0.10, answer_reliability=1.0, escalate_reliability=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate.fit(cal, cal_gold)
    assert gate.dominated_tier is None
    assert gate.capacity_binding == {"ask": True}
    assert gate.fit_rates["ask"] <= 0.10 + 1e-12
    assert gate.fit_rates["ask"] > 0.05
    assert gate.fit_rates["escalate"] > 0.05
    assert gate.fit_rates["commit"] > 0.05
    assert not [w for w in caught if "dominated" in str(w.message)]
    result = gate.evaluate(test, test_gold)
    assert result["degeneracy"] is None
    assert result["ask_capacity"] == 0.10
    assert result["capacity_exceeded"]["ask"] is False
    # Beats every capacity-respecting two-action alternative.
    ask_only = fit_quiet(EscalationGate(
        cost_ratio=20, ask_price=1.0, escalate_price=5.0,
        ask_capacity=0.10, escalate_capacity=0.0, answer_reliability=1.0, escalate_reliability=1.0), cal, cal_gold)
    esc_only = fit_quiet(EscalationGate(
        cost_ratio=20, ask_price=1.0, escalate_price=5.0,
        ask_capacity=0.0, answer_reliability=1.0, escalate_reliability=1.0), cal, cal_gold)
    assert result["gate_loss"] < ask_only.evaluate(
        test, test_gold)["gate_loss"]
    assert result["gate_loss"] < esc_only.evaluate(
        test, test_gold)["gate_loss"]


def test_escalate_capacity_symmetric_rescue():
    cal, cal_gold = make_cases(4000, seed=4)
    # Escalate is the cheap tier (strong model); cap it and the
    # expensive ask tier takes the overflow.
    gate = fit_quiet(EscalationGate(
        cost_ratio=20, ask_price=5.0, escalate_price=1.0,
        escalate_capacity=0.10, answer_reliability=1.0, escalate_reliability=1.0), cal, cal_gold)
    assert gate.dominated_tier is None
    assert gate.capacity_binding == {"escalate": True}
    assert gate.fit_rates["escalate"] <= 0.10 + 1e-12
    assert gate.fit_rates["ask"] > 0.05


def test_capacity_on_expensive_tier_rescues_nothing():
    cal, cal_gold = make_cases(2000, seed=5)
    gate = EscalationGate(cost_ratio=20, ask_price=1.0,
                          escalate_price=5.0,
                          escalate_capacity=0.10, answer_reliability=1.0, escalate_reliability=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate.fit(cal, cal_gold)
    assert gate.dominated_tier == "escalate"
    assert gate.fit_rates["escalate"] == 0.0
    assert any("dominated" in str(w.message) for w in caught)


def test_nonbinding_capacity_warns():
    cal, cal_gold = make_cases(2000, seed=6)
    gate = EscalationGate(cost_ratio=20, ask_capacity=0.99, ask_price=1.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate.fit(cal, cal_gold)
    assert gate.dominated_tier is None
    assert gate.capacity_binding == {"ask": False}
    assert gate.fit_rates["escalate"] == 0.0
    assert any("does not bind" in str(w.message) for w in caught)
    assert any(n["code"] == "escalation_capacity_not_binding"
               for n in gate.warnings)


def test_capacity_validation_and_invalidation():
    with pytest.raises(ValueError):
        EscalationGate(ask_capacity=1.5, cost_ratio=20.0, ask_price=1.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0)
    with pytest.raises(ValueError):
        EscalationGate(escalate_capacity=-0.1, cost_ratio=20.0, ask_price=1.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0)
    cal, cal_gold = make_cases(500, seed=7)
    gate = fit_quiet(EscalationGate(ask_capacity=0.1, cost_ratio=20.0, ask_price=1.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0), cal, cal_gold)
    assert gate.ask_threshold is not None
    gate.ask_capacity = 0.2
    assert gate.ask_threshold is None  # refit required
    with pytest.raises(RuntimeError):
        gate.decide([1.0, 0.0])


def test_escalation_exact_search_matches_brute_force():
    # Tied confidences + capacities: the exact sweep must match
    # exhaustive search over threshold pairs.
    rng = random.Random(0)
    for _trial in range(60):
        n = rng.randrange(5, 50)
        cases, gold = [], []
        for _ in range(n):
            margin = rng.choice([0.0, 0.1, 0.1, 0.2, 0.5, 1.0])
            cases.append([margin, 0.0])
            gold.append(rng.choice([0, 0, 1]))
        kw = dict(
            cost_ratio=rng.choice([2, 20]),
            ask_price=rng.choice([0.5, 1, 5]),
            escalate_price=rng.choice([0.5, 1, 5]),
            answer_reliability=rng.choice([1.0, 0.8]),
            escalate_reliability=rng.choice([1.0, 0.9]),
            ask_capacity=rng.choice([None, 0.0, 0.1, 0.3, 1.0]),
            escalate_capacity=rng.choice([None, 0.0, 0.2, 0.5]),
            score_type="scores")
        gate = fit_quiet(EscalationGate(**kw), cases, gold)
        rows = [(c[0], g == 0) for c, g in zip(cases, gold)]
        candidates = [-1e-9] + sorted({c[0] for c in cases}) \
            + [float("inf")]
        best = float("inf")
        for ask_thr in candidates:
            for esc_thr in candidates:
                if esc_thr > ask_thr:
                    continue
                n_ask = sum(1 for c in cases
                            if esc_thr <= c[0] < ask_thr)
                n_esc = sum(1 for c in cases if c[0] < esc_thr)
                if kw["ask_capacity"] is not None and \
                        n_ask / n > kw["ask_capacity"] + 1e-12:
                    continue
                if kw["escalate_capacity"] is not None and \
                        n_esc / n > kw["escalate_capacity"] + 1e-12:
                    continue
                best = min(best, gate._loss(rows, ask_thr, esc_thr))
        got = gate._loss(rows, gate.ask_threshold,
                         gate.escalate_threshold)
        assert got == pytest.approx(best, abs=1e-9)


# -- scale: aggregated bootstrap ----------------------------------------


def test_binomial_sampler_distribution():
    for n, p in ((100, 0.05), (100, 0.5), (1000, 0.9)):
        rng = random.Random(42)
        draws = [_binomial(rng, n, p) for _ in range(8000)]
        mean = sum(draws) / len(draws)
        var = sum((x - mean) ** 2 for x in draws) / len(draws)
        assert mean == pytest.approx(n * p, abs=4 * math.sqrt(
            n * p * (1 - p) / len(draws)) + 0.05)
        assert var == pytest.approx(n * p * (1 - p), rel=0.12)
        # CDF spot check against the exact pmf.
        pmf = [math.comb(n, k) * p ** k * (1 - p) ** (n - k)
               for k in range(n + 1)]
        cdf, total = [], 0.0
        for value in pmf:
            total += value
            cdf.append(total)
        k = min(i for i in range(n + 1) if cdf[i] >= 0.9)
        empirical = sum(1 for x in draws if x <= k) / len(draws)
        assert empirical == pytest.approx(cdf[k], abs=0.02)


def test_aggregated_bootstrap_matches_index_bootstrap():
    rng = random.Random(1)
    values = [rng.choice([-19.0, 1.0, 0.0, 1.0])
              for _ in range(12000)]
    aggregated = _aggregated_bootstrap_cis(
        [values], [1] * len(values), 300, seed=0)[0]
    legacy_rng = random.Random(0)
    means = sorted(
        sum(legacy_rng.choices(values, k=len(values)))
        / len(values) for _ in range(300))
    legacy = (means[int(0.025 * 300)], means[int(0.975 * 300)])
    # Same bootstrap distribution: endpoints agree within Monte
    # Carlo error of 600 resamples.
    assert aggregated[0] == pytest.approx(legacy[0], abs=0.09)
    assert aggregated[1] == pytest.approx(legacy[1], abs=0.09)


def test_evaluate_large_n_interval_path():
    cal, cal_gold = make_cases(12000, seed=8, k=4)
    test, test_gold = make_cases(12000, seed=9, k=4)
    gate = fit_quiet(Gate(cost_ratio=20, answer_reliability=1.0), cal, cal_gold)
    result = evaluate(gate, test, test_gold, n_boot=200)
    row = result["by_cost_ratio"][20.0]
    lo, hi = row["delta_L_ci"]
    assert lo <= row["delta_L"] <= hi
    assert hi - lo < 1.0


def test_compare_large_n_delong_path():
    cal, cal_gold = make_cases(12000, seed=10, k=4)
    test, test_gold = make_cases(12000, seed=11, k=4)
    result = compare_signals(cal, cal_gold, test, test_gold,
                             n_boot=200, cost_ratio=20.0, answer_reliability=1.0)
    for signal in result["signals"].values():
        assert signal["auroc_ci_method"] == "delong"
        lo, hi = signal["auroc_ci"]
        assert lo <= signal["auroc"] <= hi
        dlo, dhi = signal["delta_L_ci"]
        assert dlo <= signal["delta_L"] <= dhi


def test_delong_agrees_with_bootstrap_auroc_ci():
    cases, gold = make_cases(1500, seed=12, k=4)
    from commit_or_ask.compare import _all_rows, _auroc
    rows = _all_rows(cases, gold, "logits", {})["margin"]
    boot = _bootstrap_auroc_ci(rows, 400, seed=0)
    delong = _delong_auroc_ci(rows, _auroc(rows))
    assert delong[0] == pytest.approx(boot[0], abs=0.015)
    assert delong[1] == pytest.approx(boot[1], abs=0.015)


# -- scale: triage selection --------------------------------------------


def test_triage_limit_matches_full_ranking_prefix():
    rng = random.Random(3)
    cases = []
    for _ in range(500):
        # Quantised scores force confidence ties.
        cases.append([rng.choice([0.0, 0.5, 1.0, 2.0])
                      for _ in range(4)])
    full = triage(cases)
    limited = triage(cases, limit=37)
    assert [(r["rank"], r["index"], r["confidence"])
            for r in limited] == \
        [(r["rank"], r["index"], r["confidence"])
         for r in full[:37]]
    shared = triage(cases, share=0.1)
    assert [r["index"] for r in shared] == \
        [r["index"] for r in full[:50]]
    assert triage(cases, limit=0) == []
    with pytest.raises(ValueError):
        triage(cases + [[float("nan"), 0.0]], limit=5)


def test_review_queue_audit_rows_and_ranks():
    cases, _gold = make_cases(300, seed=13, k=4)
    rows = review_queue(cases, limit=10, audit=5, seed=0, ask_cost=1.0, cost_ratio=20.0)
    assert len(rows) == 15
    assert [r["slice"] for r in rows[:10]] == ["uncertain"] * 10
    assert [r["slice"] for r in rows[10:]] == ["audit"] * 5
    full = triage(cases)
    rank_of = {r["index"]: r["rank"] for r in full}
    for row in rows:
        assert row["rank"] == rank_of[row["index"]]
    assert not ({r["index"] for r in rows[:10]}
                & {r["index"] for r in rows[10:]})
