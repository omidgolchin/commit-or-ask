"""0.7.0 fresh-context checker fixes: shared bootstrap core,
reliability sentinel defaults, regression abstain hazard."""
import math
import random
import warnings

import pytest

from commit_or_ask_labs import (
    BlackBoxSampler, RegressionCase, RegressionGate, ScreenCandidate,
    compare_ask_vs_test, evaluate_inspection, evaluate_regression,
    value_of_test,
)
from commit_or_ask._core import _bootstrap_mean_ci
from commit_or_ask.audit import _paired_bootstrap_ci
from commit_or_ask_labs.cascade import _boot_ci
from commit_or_ask.compare import _bootstrap_auroc_ci, _bootstrap_mean_ci as cmp_ci


def test_shared_bootstrap_same_ci_across_islands():
    rng = random.Random(0)
    deltas = [rng.choice([-19.0, 1.0, 0.0]) for _ in range(5000)]
    core = _bootstrap_mean_ci(deltas, 500, seed=3)
    assert core == cmp_ci(deltas, 500, seed=3)
    assert core == _boot_ci(deltas, 500, seed=3)
    assert list(core) == _paired_bootstrap_ci(deltas, 500, seed=3)
    assert core[0] <= sum(deltas) / len(deltas) <= core[1]
    assert _bootstrap_mean_ci(deltas, 0, seed=3) is None
    assert _boot_ci(deltas, 0, seed=3) == (None, None)
    with pytest.raises(ValueError):
        _bootstrap_mean_ci(deltas, -1, seed=3)


def test_bootstrap_large_n_aggregated_fast_path():
    deltas = [-19.0, 1.0, 0.0] * 40000
    ci = _bootstrap_mean_ci(deltas, 200, seed=0)
    assert ci[0] < -6.0 < ci[1]


def test_compare_auroc_aggregated_tie_groups():
    rng = random.Random(1)
    rows = [(rng.choice([0.1, 0.5, 0.9]), rng.random() < 0.7)
            for _ in range(20000)]
    ci = _bootstrap_auroc_ci(rows, 200, seed=0)
    assert ci is not None and ci[0] <= ci[1]


def test_teams_inspection_ci_uses_shared_core():
    rows = [{"p_defect": 0.9 if i % 3 else 0.1,
             "defect": i % 3 != 0} for i in range(300)]
    out = evaluate_inspection(rows, scrap_cost=10, escape_cost=100,
                              review_minutes=5,
                              inspector_minute_cost=1, review_reliability=1.0,
                              n_boot=200, seed=0)
    lo, hi = out["priced_minus_incumbent_ci"]
    assert lo <= out["priced_minus_incumbent"] <= hi
    with pytest.raises(ValueError):
        evaluate_inspection(rows, 10, 100, 5, 1, n_boot=-1)


def test_screening_perfect_free_defaults_warn():
    # 0.9.0: omitted prices raise; illustrative mode labels them.
    with pytest.raises(ValueError, match="no silent prices"):
        ScreenCandidate(mean=10.0, sd=2.0)
    cand = ScreenCandidate(mean=10.0, sd=2.0, cost=1.0)
    with pytest.raises(ValueError, match="no silent prices"):
        value_of_test(cand, tau=10.0)
    omitted = value_of_test(cand, tau=10.0, illustrative_prices=True)
    explicit = value_of_test(cand, tau=10.0, test_sd=0.0,
                             test_cost_payoff=0.0)
    assert omitted["evsi"] == explicit["evsi"] == omitted["evpi"]
    assert omitted["illustrative_prices"] is True
    assert omitted["prices_assumed"]
    assert explicit["illustrative_prices"] is False
    with pytest.raises(ValueError, match="no silent prices"):
        compare_ask_vs_test(cand, tau=10.0, test_sd=1.0,
                            test_cost_payoff=0.0,
                            expert_cost_payoff=0.0)


def test_scorefree_free_resampling_warns():
    with pytest.raises(ValueError, match="no silent prices"):
        BlackBoxSampler(lambda x: "a", n_samples=2)
    sampler = BlackBoxSampler(lambda x: "a", n_samples=2,
                              illustrative_prices=True)
    assert sampler.call_cost_in_asks == 0.0
    assert sampler.prices_assumed == {"call_cost_in_asks": 0.0}
    BlackBoxSampler(lambda x: "a", n_samples=2,
                    call_cost_in_asks=0.0)


def _reg_cases(widths, losses):
    return [RegressionCase(0.0, -w / 2, w / 2, actual=l)
            for w, l in zip(widths, losses)]


def test_regression_abstain_cannot_silently_auto_commit():
    rng = random.Random(0)
    widths = [rng.uniform(0.1, 2.0) for _ in range(300)]
    anti = [3.0 - w + rng.uniform(0, 0.1) for w in widths]
    gate = RegressionGate(ask_cost=1.0, over_cost=1.0, under_cost=1.0)
    with pytest.warns(UserWarning, match="does not rank"):
        gate.fit(_reg_cases(widths, anti))
    assert gate.abstained
    decision = gate.decide(_reg_cases([2.0], [0.0])[0])
    assert decision.action == "abstain_commit"
    assert decision.action != "commit"
    assert decision.abstained is True
    assert decision.auto_commit is False
    assert decision.signal_verdict == "abstain"
    assert decision.reason
    out = evaluate_regression(gate, _reg_cases(widths, anti),
                              n_boot=50)
    assert out["abstained"] is True
    assert out["ask_rate"] == 0.0
    assert out["delta_vs_commit"] == 0.0
    # Earned gate: plain commit/ask, auto_commit True.
    pro = [w + rng.uniform(0, 0.1) for w in widths]
    gate2 = RegressionGate(ask_cost=1.0, over_cost=1.0, under_cost=1.0).fit(
        _reg_cases(widths, pro), ask_budget=0.10)
    d2 = gate2.decide(_reg_cases([0.01], [0.0])[0])
    assert d2.action in ("commit", "ask")
    assert d2.abstained is False and d2.auto_commit is True
