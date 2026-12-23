import pytest

from commit_or_ask.screening import (
    ScreenCandidate, compare_ask_vs_test, evaluate_screening,
    select_batch, value_of_test)


def cand(**kw):
    base = dict(mean=10.0, sd=2.0, cost=1.0, label="c")
    base.update(kw)
    return ScreenCandidate(**base)


def test_evsi_positive_at_threshold():
    v = value_of_test(cand(), tau=10.0)
    assert v["evsi"] == pytest.approx(v["evpi"])
    assert v["evsi"] > 0.7


def test_no_uncertainty_no_value():
    assert value_of_test(cand(sd=0.0), tau=10.0)["evsi"] == 0.0


def test_far_from_threshold_low_value():
    near = value_of_test(cand(mean=10.0), tau=10.0)["evsi"]
    far = value_of_test(cand(mean=20.0), tau=10.0)["evsi"]
    assert far < near / 10


def test_noisy_test_worth_less_than_perfect():
    perfect = value_of_test(cand(), tau=10.0, test_sd=0.0)["evsi"]
    noisy = value_of_test(cand(), tau=10.0, test_sd=2.0)["evsi"]
    assert 0 < noisy < perfect


def test_net_subtracts_cost():
    v = value_of_test(cand(), tau=10.0, test_cost_payoff=0.5)
    assert v["net"] == pytest.approx(v["evsi"] - 0.5)


def test_expert_vs_test_distinguished():
    out = compare_ask_vs_test(cand(), tau=10.0, test_sd=1.0,
                              expert_reliability=0.9)
    assert out["expert_ask"]["gross_value"] > 0
    assert out["test"]["gross_value"] > 0
    assert "label-revealing" in out["expert_ask"]["kind"]
    assert "information-creating" in out["test"]["kind"]


def test_select_batch_voi_skips_negative_net():
    cands = [cand(mean=10.0, label="near"),
             cand(mean=30.0, sd=0.1, label="sure")]
    out = select_batch(cands, tau=10.0, budget=10,
                       cost_in_payoff=0.5)
    assert out["selected"] == [0]


def test_select_batch_budget_and_group_cap():
    cands = [cand(label=str(i), group="g") for i in range(5)]
    out = select_batch(cands, tau=10.0, budget=10, max_per_group=2)
    assert len(out["selected"]) == 2


def test_evaluate_screening_voi_beats_random_on_pool():
    cands = []
    for i in range(60):
        true = 8.0 + (i % 12) * 0.5
        cands.append(ScreenCandidate(mean=true + (1 if i % 3 else -1),
                                     sd=1.5, true_value=true,
                                     label=str(i)))
    out = evaluate_screening(cands, tau=10.0, budget=10,
                             n_random=100)
    assert out["voi"]["payoff"] >= out["random_median"]["payoff"]
    assert "no_test" in out


def test_invalid_candidate():
    with pytest.raises(ValueError):
        cand(sd=-1)
