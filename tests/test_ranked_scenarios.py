import math
import pytest
from commit_or_ask import (CascadeGate, CascadeCase, evaluate_cascade,
    from_deferral_scores, RegressionGate, RegressionCase,
    evaluate_regression, pacing_plan, evaluate_pacing, PacingCase)


def cascade_cases(n=100):
    return [CascadeCase([.9, .1], [.8, .2], 0),
            CascadeCase([.55, .45], [.2, .8], 1)] * (n // 2)


def test_cascade_defers_uncertain():
    g = CascadeGate().fit(cascade_cases())
    assert g.decide(CascadeCase([.95, .05], [.9, .1], 0)).action == "commit"
    d = g.decide(CascadeCase([.51, .49], [.1, .9], 1))
    assert d.action == "defer" and d.choice == 1


def test_cascade_evaluate_beats_cheap_and_random():
    cases = cascade_cases()
    r = evaluate_cascade(CascadeGate().fit(cases), cases, n_boot=50)
    assert r["delta_vs_cheap"] < 0 and r["delta_vs_random"] < 0
    assert r["loss_always_expensive"] > r["loss_cascade"]


def test_cascade_latency_budget_blocks():
    g = CascadeGate(cheap_latency=1, expensive_latency=10,
                    latency_budget=5).fit(cascade_cases())
    assert g.decide(cascade_cases()[1]).action == "commit"
    assert any("latency" in w for w in g.warnings)


def test_cascade_no_expensive_warns():
    cases = [CascadeCase([.9, .1], None, 0)] * 10
    g = CascadeGate().fit(cases)
    assert any("always-correct" in w for w in g.warnings)


def test_deferral_adapter():
    cases = from_deferral_scores([0.9, 0.1], gold=[1, 0])
    assert cases[0].confidence == pytest.approx(0.1)
    with pytest.raises(ValueError):
        from_deferral_scores([1.5])


def test_regression_gate_and_budget():
    cases = [RegressionCase(10, 9, 11, 10),
             RegressionCase(10, 0, 20, 25)] * 50
    g = RegressionGate(ask_cost=5, over_cost=2).fit(cases)
    assert g.decide(cases[0]).action == "commit"
    assert g.decide(cases[1]).action == "ask"
    r = evaluate_regression(g, cases, n_boot=50)
    assert r["delta_vs_commit"] < 0
    bg = RegressionGate(ask_cost=5).fit(cases, ask_budget=0.5)
    assert evaluate_regression(bg, cases, n_boot=0)["ask_rate"] == 0.5


def test_regression_signals_and_errors():
    c = RegressionCase(10, 8, 12, 10)
    for s in ("width", "relative_width", "tail_risk"):
        assert RegressionGate(signal=s).uncertainty(c) > 0
    with pytest.raises(ValueError):
        RegressionGate(signal="nope")
    with pytest.raises(ValueError):
        RegressionGate().uncertainty(RegressionCase(10))


def test_pacing_plan_sums():
    for s in ("equal", "proportional", "reserve"):
        alloc = pacing_plan([100, 300, 100, 50], 55, s)
        assert sum(alloc) == 55 and len(alloc) == 4
    with pytest.raises(ValueError):
        pacing_plan([1], 5, "nope")


def test_pacing_beats_front_loaded():
    cases = [PacingCase(i // 10, (i % 10) / 10, wrong=(i % 10 < 3))
             for i in range(100)]
    r = evaluate_pacing(cases, budget=10)
    assert r["policies"]["proportional"]["loss"] < \
        r["policies"]["front_loaded"]["loss"]
    assert r["policies"]["oracle_global"]["loss"] <= \
        r["policies"]["proportional"]["loss"] + 1e-9
