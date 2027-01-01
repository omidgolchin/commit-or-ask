import pytest

from commit_or_ask_labs.screening import (
    ScreenCandidate, compare_ask_vs_test, evaluate_screening,
    select_batch, value_of_test)


def cand(**kw):
    base = dict(mean=10.0, sd=2.0, cost=1.0, label="c")
    base.update(kw)
    return ScreenCandidate(**base)


def test_evsi_positive_at_threshold():
    v = value_of_test(cand(), tau=10.0, test_sd=0.0, test_cost_payoff=0.0)
    assert v["evsi"] == pytest.approx(v["evpi"])
    assert v["evsi"] > 0.7


def test_no_uncertainty_no_value():
    assert value_of_test(cand(sd=0.0), tau=10.0, test_sd=0.0, test_cost_payoff=0.0)["evsi"] == 0.0


def test_far_from_threshold_low_value():
    near = value_of_test(cand(mean=10.0), tau=10.0, test_sd=0.0, test_cost_payoff=0.0)["evsi"]
    far = value_of_test(cand(mean=20.0), tau=10.0, test_sd=0.0, test_cost_payoff=0.0)["evsi"]
    assert far < near / 10


def test_noisy_test_worth_less_than_perfect():
    perfect = value_of_test(cand(), tau=10.0, test_sd=0.0, test_cost_payoff=0.0)["evsi"]
    noisy = value_of_test(cand(), tau=10.0, test_sd=2.0, test_cost_payoff=0.0)["evsi"]
    assert 0 < noisy < perfect


def test_net_subtracts_cost():
    v = value_of_test(cand(), tau=10.0, test_cost_payoff=0.5, test_sd=0.0)
    assert v["net"] == pytest.approx(v["evsi"] - 0.5)


def test_expert_vs_test_distinguished():
    out = compare_ask_vs_test(cand(), tau=10.0, test_sd=1.0,
                              expert_reliability=0.9, test_cost_payoff=0.0, expert_cost_payoff=0.0)
    assert out["expert_ask"]["gross_value"] > 0
    assert out["test"]["gross_value"] > 0
    assert "label-revealing" in out["expert_ask"]["kind"]
    assert "information-creating" in out["test"]["kind"]


def test_select_batch_voi_skips_negative_net():
    cands = [cand(mean=10.0, label="near"),
             cand(mean=30.0, sd=0.1, label="sure")]
    out = select_batch(cands, tau=10.0, budget=10,
                       cost_in_payoff=0.5, test_sd=0.0)
    assert out["selected"] == [0]


def test_select_batch_budget_and_group_cap():
    cands = [cand(label=str(i), group="g") for i in range(5)]
    out = select_batch(cands, tau=10.0, budget=10, max_per_group=2, test_sd=0.0, cost_in_payoff=0.0)
    assert len(out["selected"]) == 2


def test_evaluate_screening_voi_beats_random_on_pool():
    cands = []
    for i in range(60):
        true = 8.0 + (i % 12) * 0.5
        cands.append(ScreenCandidate(mean=true + (1 if i % 3 else -1),
                                     sd=1.5, true_value=true,
                                     label=str(i), cost=1.0))
    out = evaluate_screening(cands, tau=10.0, budget=10,
                             n_random=100, test_sd=0.0, cost_in_payoff=0.0)
    assert out["voi"]["payoff"] >= out["random_median"]["payoff"]
    assert "no_test" in out


def test_invalid_candidate():
    with pytest.raises(ValueError):
        cand(sd=-1)


# --- conditional EVSI / sequential / stopping (2026-12-23) ---
import math
import random

from commit_or_ask_labs.screening import (
    ScreeningSession, batch_evsi, marginal_value_of_test,
    sequential_screen, should_stop)


def family(n=5, mean=10.0):
    return [ScreenCandidate(mean=mean, sd=math.sqrt(3.25),
                            shared_sd=1.5, group="g",
                            label=str(i), cost=1.0) for i in range(n)]


def test_marginal_includes_spillover():
    m = marginal_value_of_test(family(), 0, tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
    assert m["spillover_evsi"] > 0
    assert m["evsi"] == pytest.approx(
        m["own_evsi"] + m["spillover_evsi"])
    # Own part alone is the standalone EVSI.
    solo = value_of_test(family()[0], tau=10.0, test_sd=0.5, test_cost_payoff=0.0)
    assert m["own_evsi"] == pytest.approx(solo["evsi"])


def test_marginal_diminishes_after_mate_picked():
    cands = family()
    first = marginal_value_of_test(cands, 0, tau=10.0,
                                   test_sd=0.5, cost_in_payoff=0.0)["evsi"]
    after = marginal_value_of_test(cands, 0, tau=10.0, test_sd=0.5,
                                   selected=[1], cost_in_payoff=0.0)["evsi"]
    assert 0 < after < first


def test_batch_evsi_matches_monte_carlo():
    cands = family() + [cand(mean=9.0, sd=2.0, label="solo")]
    exact = batch_evsi(cands, [0, 1, 5], tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
    rng = random.Random(0)
    base = sum(max(c.mean - 10.0, 0.0) for c in cands)
    total, n = 0.0, 6000
    for _ in range(n):
        g = rng.gauss(0, 1)
        truths = [c.mean + c.shared_sd * g
                  + rng.gauss(0, math.sqrt(c.sd ** 2
                                           - c.shared_sd ** 2))
                  for c in cands]
        s = ScreeningSession(cands, tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
        for j in (0, 1, 5):
            s.record(j, truths[j] + rng.gauss(0, 0.5))
        total += sum(truths[i] - 10.0
                     for i, a in enumerate(s.decisions()) if a)
    assert total / n - base == pytest.approx(exact["evsi"],
                                              abs=0.15)
    assert exact["expected_payoff_after"] == pytest.approx(
        exact["baseline_expected_payoff"] + exact["evsi"])


def test_record_updates_group_mates():
    s = ScreeningSession(family(), tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
    s.record(0, 14.0)  # strong positive family signal
    assert all(m > 10.0 for m in s.means)
    assert s.posterior_sd(1) < math.sqrt(3.25)
    assert all(s.decisions())


def test_sequential_stops_when_voi_below_cost():
    out = sequential_screen(
        family(), tau=10.0, observe=lambda i, c: 12.0,
        budget=10, test_sd=0.5, cost_in_payoff=100.0)
    assert out["n_tested"] == 0
    assert out["stop_reason"] == "voi_below_cost"


def test_sequential_adapts_and_commits():
    truths = [13.0, 13.2, 12.8, 13.1, 12.9]
    out = sequential_screen(
        family(), tau=10.0,
        observe=lambda i, c: truths[i], budget=5, test_sd=0.5,
        cost_in_payoff=0.01)
    assert out["n_tested"] >= 1
    assert out["total_cost"] <= 5
    # After a strong family signal the mates commit without
    # each needing a test: stopping, not budget, ends it or
    # decisions are all accept.
    assert all(out["decisions"])


def test_should_stop_and_batch_curve():
    cands = family(10)
    assert not should_stop(cands, tau=10.0, test_sd=0.5,
                           cost_in_payoff=0.01)["stop"]
    assert should_stop(cands, tau=10.0, test_sd=0.5,
                       cost_in_payoff=100.0)["stop"]
    out = select_batch(cands, tau=10.0, budget=4, test_sd=0.5,
                       cost_in_payoff=0.01)
    curve = out["marginal_curve"]
    assert len(curve) == 4
    assert all(a >= b - 1e-9 for a, b in zip(curve, curve[1:]))
    assert out["expected_evsi_sum"] == pytest.approx(sum(curve))
    assert out["picks"][0]["spillover_evsi"] > 0


def test_correlated_greedy_diversifies_across_families():
    cands = []
    for g in range(4):
        for k in range(5):
            cands.append(ScreenCandidate(
                mean=10.0, sd=math.sqrt(3.25), shared_sd=1.5,
                group=g, label="%d-%d" % (g, k), cost=1.0))
    out = select_batch(cands, tau=10.0, budget=4, test_sd=0.5, cost_in_payoff=0.0)
    groups = [cands[i].group for i in out["selected"]]
    assert len(set(groups)) == 4  # one representative per family


def test_evaluate_screening_uses_spillover_decisions():
    # One tested mate reveals the family; untested mates must
    # be decided on the updated posterior, not the prior.
    cands = [ScreenCandidate(mean=9.0, sd=math.sqrt(3.25),
                             shared_sd=1.5, group="g",
                             true_value=13.0, label=str(i), cost=1.0)
             for i in range(5)]
    out = evaluate_screening(cands, tau=10.0, budget=1,
                             test_sd=0.1, n_random=10, cost_in_payoff=0.0)
    # Testing one (payoff 3) plus mates accepted via spillover.
    assert out["voi"]["payoff"] > 10.0
    assert out["no_test"]["payoff"] == 0.0


def test_record_contradiction_raises():
    s = ScreeningSession([cand(sd=0.0)], tau=10.0, test_sd=0.0, cost_in_payoff=0.0)
    with pytest.raises(ValueError):
        s.record(0, 99.0)


def test_batch_total_order_invariant_and_plan_record():
    cands = family()
    a = batch_evsi(cands, [0, 2, 4], tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
    b = batch_evsi(cands, [4, 0, 2], tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
    assert a["evsi"] == pytest.approx(b["evsi"])
    # Plan then record in order == record directly.
    s1 = ScreeningSession(cands, tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
    for j in (0, 2):
        s1.plan(j)
    assert s1.expected_payoff() == pytest.approx(
        batch_evsi(cands, [0, 2], tau=10.0,
                   test_sd=0.5, cost_in_payoff=0.0)["expected_payoff_after"])
    s1.record(0, 12.0)
    s1.record(2, 11.0)
    s2 = ScreeningSession(cands, tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
    s2.record(0, 12.0)
    s2.record(2, 11.0)
    assert s1.means == pytest.approx(s2.means)
    with pytest.raises(ValueError):
        s3 = ScreeningSession(cands, tau=10.0, test_sd=0.5, cost_in_payoff=0.0)
        s3.plan(0)
        s3.record(1, 12.0)  # unplanned while planned pending


def test_next_test_min_net_with_unequal_costs():
    # Best score has small net; a pricier candidate clears
    # min_net. Stopping must look at net, not only best score.
    cands = [cand(mean=10.0, sd=1.0, cost=1.0, label="cheap"),
             cand(mean=10.0, sd=8.0, cost=100.0, label="dear")]
    s = ScreeningSession(cands, tau=10.0, test_sd=0.0,
                         cost_in_payoff=0.0)
    nxt = s.next_test(min_net=1.0)
    assert nxt["index"] == 1


# --- BO bridge adapters (duck-typed fakes, no BO imports) ---
from commit_or_ask_labs.screening import (
    candidates_from_ax_predictions,
    candidates_from_botorch_posterior, candidates_from_covariance,
    candidates_from_posterior, candidates_from_skopt_gp,
    compare_acquisition_to_voi)


class FakeTensor:
    """Mimics torch tensor detach/cpu/numpy/tolist chain."""
    def __init__(self, data):
        self._data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self

    def tolist(self):
        return self._data


class FakePosterior:
    mean = FakeTensor([[72.0], [80.0], [65.0]])
    variance = FakeTensor([[81.0], [25.0], [100.0]])


def test_botorch_posterior_adapter():
    cands = candidates_from_botorch_posterior(
        FakePosterior(), labels=["a", "b", "c"], costs=1.0)
    assert [c.mean for c in cands] == [72.0, 80.0, 65.0]
    assert [c.sd for c in cands] == [9.0, 5.0, 10.0]
    out = select_batch(cands, tau=77.0, budget=2, test_sd=2.0,
                       cost_in_payoff=0.05)
    assert out["selected"]  # pricing runs on bridged candidates


def test_covariance_adapter_recovers_shared():
    cov = FakeTensor([[3.25, 2.25, 0.0],
                      [2.25, 3.25, 0.0],
                      [0.0, 0.0, 4.0]])
    cands = candidates_from_covariance(
        [10.0, 10.0, 9.0], cov, groups=["g", "g", None], costs=1.0)
    assert cands[0].shared_sd == pytest.approx(1.5)
    assert cands[2].shared_sd == 0.0
    assert cands[2].sd == pytest.approx(2.0)


class FakeGP:
    def predict(self, X, return_std=False):
        assert return_std
        return [10.0 + len(x) for x in X], [1.0] * len(X)


def test_skopt_gp_adapter():
    cands = candidates_from_skopt_gp(FakeGP(), [[0.1], [0.2, 0.3]], costs=1.0)
    assert [c.mean for c in cands] == [11.0, 12.0]
    assert all(c.sd == 1.0 for c in cands)


def test_ax_predictions_adapter():
    means = {"arm1": {"strength": 42.0}, "arm2": {"strength": 38.0}}
    covs = {"arm1": {"strength": {"strength": 9.0}},
            "arm2": {"strength": {"strength": 16.0}}}
    cands = candidates_from_ax_predictions(
        means, covariances=covs, metric="strength", costs=1.0)
    assert [c.label for c in cands] == ["arm1", "arm2"]
    assert [c.sd for c in cands] == [3.0, 4.0]
    flat = candidates_from_ax_predictions(
        {"a": 1.0}, sems={"a": 0.5}, costs=1.0)
    assert flat[0].sd == 0.5


def test_posterior_adapter_validation():
    with pytest.raises(ValueError):
        candidates_from_posterior([1.0, 2.0], sds=[1.0], costs=1.0)
    with pytest.raises(ValueError):
        candidates_from_posterior([1.0], sds=[1.0],
                                  variances=[1.0], costs=1.0)


def test_compare_acquisition_to_voi():
    cands = family(5) + [cand(mean=20.0, sd=0.1, label="sure")]
    acq = FakeTensor([0.1, 0.2, 0.3, 0.4, 0.5, 9.9])
    out = compare_acquisition_to_voi(
        cands, acq, tau=10.0, test_sd=0.5, budget=2, cost_in_payoff=0.0)
    # Acquisition wants the sure thing; VoI wants family info.
    assert out["top_acquisition"] == 5
    assert out["top_voi"] != 5
    assert not out["agree_on_top"]
    assert out["voi_batch_evsi"] >= out["acquisition_batch_evsi"]
    assert out["rows"][0]["spillover_evsi"] > 0
