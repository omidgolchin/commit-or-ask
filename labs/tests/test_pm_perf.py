"""Performance-fix regressions (2026-12-24 audit).

The three formerly-quadratic paths (setvalued per-case labels,
group thresholds, RequirementGate.fit) are checked against
brute-force rescans on small inputs; the bootstrap/random
controls are checked for n_boot=0 / n_random=0 handling and
for sane intervals on the aggregated path. No timing asserts:
wall-clock thresholds are flaky on shared machines.
"""

import random
import warnings

import pytest

from commit_or_ask_labs.action import (
    ActionCase, ActionGate, evaluate_action)
from commit_or_ask_labs.anomaly import anomaly_flags
from commit_or_ask_labs.groups import _threshold_for, fit_group_thresholds
from commit_or_ask_labs.requirements import (
    RequirementCase, RequirementGate, select_tradespace,
    TradespaceCandidate)
from commit_or_ask_labs.screening import (
    ScreenCandidate, ScreeningSession, evaluate_screening,
    select_batch, _adaptive_n_random)
from commit_or_ask_labs.sequential import (
    SequentialGate, evaluate_sequential, make_episode)
from commit_or_ask_labs.setvalued import SetCase, SetGate


# -- groups: sweep vs brute-force rescan ------------------------

def _brute_threshold(rows, ceiling):
    values = sorted(set(r["value"] for r in rows), reverse=True)
    best = None
    for t in [float("-inf")] + values + [float("inf")]:
        committed = [r for r in rows if r["value"] >= t]
        wrong_rate = sum(r["wrong"] for r in committed) / len(rows)
        ask_rate = 1.0 - len(committed) / len(rows)
        if wrong_rate <= ceiling and (
                best is None or ask_rate < best[1]):
            best = (t, ask_rate, wrong_rate, True)
    return best if best is not None else (float("inf"), 1.0, 0.0,
                                          False)


def test_group_threshold_sweep_matches_brute_force():
    rng = random.Random(7)
    for _ in range(60):
        n = rng.randrange(1, 40)
        # Few distinct values: ties are where sweeps go wrong.
        rows = [{"value": rng.choice([0.0, 0.1, 0.1, 0.5, 0.9]),
                 "wrong": rng.random() < 0.3,
                 "group": "g"} for _ in range(n)]
        for ceiling in (0.0, 0.05, 0.2, 0.5, 1.0):
            assert _threshold_for(rows, ceiling) == \
                _brute_threshold(rows, ceiling)


def test_group_fit_distinct_values():
    rng = random.Random(1)
    cases = [[rng.gauss(0, 1) for _ in range(4)]
             for _ in range(300)]
    gold = [rng.randrange(4) for _ in range(300)]
    groups = [i % 3 for i in range(300)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_group_thresholds(cases, gold, groups,
                                   ceiling=0.05)
    assert set(fit["thresholds"]) == {0, 1, 2}
    for entry in fit["per_group"].values():
        assert entry["wrong_commit_rate"] <= 0.05 + 1e-12


# -- requirements: sweep vs brute-force grid rescan -------------

def _requirement_cases(rng, n):
    cases = []
    for _ in range(n):
        scores = {"functional": rng.random(),
                  "usability": rng.random(),
                  "safety": rng.random()}
        text = rng.choice([
            "shall lift 500 kg",
            "should be fast and user-friendly where possible",
            "must stop within 2 s",
            "minimise fuel use",
        ])
        gold = rng.choice(list(scores))
        cases.append(RequirementCase(scores=scores, text=text,
                                     gold=gold))
    return cases


def test_requirement_fit_sweep_matches_brute_force():
    rng = random.Random(3)
    for safety_multiplier in (1.0, 2.0, 5.0):
        for override in (None, 1, 2):
            gate = RequirementGate(
                wrong_cost=7.0, ask_cost=1.3,
                safety_multiplier=safety_multiplier,
                vagueness_override=override)
            cases = _requirement_cases(rng, 60)
            gate.fit(cases)
            prepared = gate._prepared(cases)
            margins = sorted({round(m, 6)
                              for _, _, m, _ in prepared})
            best = None
            for t in [0.0] + margins + [1.01]:
                loss, asks, wrong = gate._loss_prepared(
                    prepared, t)
                if best is None or loss < best[0]:
                    best = (loss, t, asks, wrong)
            assert gate.threshold == best[1]
            assert gate.fit_report["calibration_loss"] == \
                pytest.approx(best[0])
            assert gate.fit_report["calibration_ask_rate"] == \
                pytest.approx(best[2] / len(cases))
            assert gate.fit_report["calibration_wrong_commits"] \
                == best[3]


def test_requirement_evaluate_reason_counts():
    rng = random.Random(5)
    gate = RequirementGate(wrong_cost=10.0, ask_cost=1.0, safety_multiplier=2.0).fit(_requirement_cases(rng, 80))
    cases = _requirement_cases(rng, 50)
    out = gate.evaluate(cases)
    brute = {}
    for case in cases:
        for reason in gate.decide(case)["reasons"]:
            key = reason.split(":")[0].split(" ")[0]
            brute[key] = brute.get(key, 0) + 1
    assert out["asks_by_reason"] == brute


def test_tradespace_seeded_stream_preserved():
    candidates = [TradespaceCandidate(mean=m, sd=1.0,
                                      feasible_prob=0.9,
                                      cost=0.1, label=str(m))
                  for m in (3.0, 2.5, 2.0)]
    out = select_tradespace(candidates, ask_cost=0.5,
                            n_sim=500, seed=11)
    rng = random.Random(11)
    wins = regret = 0.0
    for _ in range(500):
        utils = []
        for c in candidates:
            if rng.random() > c.feasible_prob:
                utils.append(-c.cost)
            else:
                utils.append(rng.gauss(c.mean, c.sd) - c.cost)
        wins += 1.0 if utils[0] >= max(utils) else 0.0
        regret += max(utils) - utils[0]
    assert out["prob_leader_best"] == wins / 500
    assert out["expected_regret"] == pytest.approx(regret / 500)


# -- setvalued: per-case labels shape ---------------------------

def test_setvalued_per_case_labels_match_flat():
    rng = random.Random(9)
    labels = list("abcdefgh")
    cases = [[rng.gauss(0, 1) for _ in range(8)]
             for _ in range(200)]
    gold = [[rng.randrange(8)] for _ in range(200)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate = SetGate(k=2, cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold_sets=gold,
                                labels=labels)
        flat = gate.decide_many(cases, labels=labels)
        per_case = gate.decide_many(
            cases, labels=[list(labels) for _ in cases])
    assert [d.action for d in flat] == \
        [d.action for d in per_case]
    assert [d.confidence for d in flat] == \
        [d.confidence for d in per_case]
    assert [d.committed_labels for d in flat] == \
        [d.committed_labels for d in per_case]


def test_setvalued_setcase_overrides_still_apply():
    cases = [SetCase([2.0, 0.0, -1.0], committed=(0,), gold=(0,),
                     labels=["a", "b", "c"], case_id="x")
             for _ in range(30)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate = SetGate(cost_ratio=20.0, answer_reliability=1.0).fit(cases)
        plain = gate.decide_many(cases)
        overridden = gate.decide_many(
            cases, labels=[["x", "y", "z"]] * 30)
    assert plain[0].committed_labels == ["a"]
    assert overridden[0].committed_labels == ["x"]


# -- action: n_boot=0, aggregated path --------------------------

def _action_cases(n):
    return [ActionCase(
        scores=[0.85, 0.15] if i % 3 else [0.55, 0.45],
        gold=0 if i % 4 else 1, wrong_costs=20.0, ask_cost=1.0, operator_reliability=1.0, escalate_reliability=1.0, delay_cost_per_s=0.0, ask_latency_s=0.0, escalate_latency_s=0.0)
        for i in range(n)]


def test_evaluate_action_n_boot_zero():
    out = evaluate_action(_action_cases(60),
                          ActionGate(calibration="off"),
                          n_boot=0)
    assert out["delta_ci95"] is None
    assert out["n_boot"] == 0
    assert out["random_matched_loss"] is not None
    assert out["random_matched_replicates"] == 200
    with pytest.raises(ValueError):
        evaluate_action(_action_cases(10),
                        ActionGate(calibration="off"), n_boot=-1)


def test_evaluate_action_aggregated_large_n():
    # >= 2000 cases with few distinct deltas: aggregated
    # multinomial resampling, interval must bracket the delta.
    out = evaluate_action(_action_cases(3000),
                          ActionGate(calibration="off"),
                          n_boot=500, seed=2)
    lo, hi = out["delta_ci95"]
    assert lo <= out["delta_vs_always_commit"] <= hi
    assert hi - lo < 2.0


def test_evaluate_action_means_match_brute_force():
    cases = _action_cases(40)
    gate = ActionGate(calibration="off")
    out = evaluate_action(cases, gate, n_boot=50, seed=1)
    commit = sum(20.0 if c.gold != 0 else 0.0 for c in cases)
    assert out["always_commit_loss"] == \
        pytest.approx(commit / len(cases))
    assert out["n"] == 40
    assert sum(out["action_rates"].values()) == pytest.approx(1.0)


# -- sequential: n_boot=0, aggregated path ----------------------

def _episodes(rng, n, steps=3):
    return [make_episode(
        [[rng.gauss(1.0, 1.0), 0.0] for _ in range(steps)],
        golds=[0] * steps) for _ in range(n)]


def test_evaluate_sequential_n_boot_zero():
    rng = random.Random(4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(_episodes(rng, 100))
        out = evaluate_sequential(gate, _episodes(rng, 50),
                                  n_boot=0)
    assert out["delta_vs_never_ask"]["independent"]["ci"] is None
    assert out["allocated_vs_independent"]["ci"] is None


def test_evaluate_sequential_aggregated_large_n():
    rng = random.Random(6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(_episodes(rng, 300))
        out = evaluate_sequential(gate, _episodes(rng, 2500),
                                  n_boot=200, seed=3)
    entry = out["delta_vs_never_ask"]["independent"]
    lo, hi = entry["ci"]
    assert lo <= entry["delta"] <= hi


# -- screening: n_random bound, family guard, fast payoff -------

def _screen_candidates(rng, n, grouped=False):
    out = []
    for i in range(n):
        out.append(ScreenCandidate(
            mean=rng.gauss(10, 2), sd=1.5,
            true_value=rng.gauss(10, 2),
            group=("fam%d" % (i // 5)) if grouped else None,
            shared_sd=0.8 if grouped else 0.0, cost=1.0))
    return out


def test_evaluate_screening_n_random_zero_and_adaptive():
    rng = random.Random(8)
    cands = _screen_candidates(rng, 100)
    out = evaluate_screening(cands, tau=10.0, budget=10,
                             n_random=0, test_sd=0.0, cost_in_payoff=0.0)
    assert out["random_median"]["payoff"] is None
    assert out["random_median"]["n_random"] == 0
    out = evaluate_screening(cands, tau=10.0, budget=10, test_sd=0.0, cost_in_payoff=0.0)
    assert out["random_median"]["n_random"] == 500
    assert _adaptive_n_random(100) == 500
    assert _adaptive_n_random(10000) == 100
    assert _adaptive_n_random(100000) == 20
    with pytest.raises(ValueError):
        evaluate_screening(cands, tau=10.0, budget=10,
                           n_random=-5, test_sd=0.0, cost_in_payoff=0.0)


def test_evaluate_screening_payoff_matches_full_session():
    # Grouped candidates: spillover must still be booked even
    # though payoffs are computed on affected candidates only.
    rng = random.Random(12)
    cands = _screen_candidates(rng, 60, grouped=True)
    out = evaluate_screening(cands, tau=10.0, budget=5,
                             strategies=("voi",), n_random=0, test_sd=0.0, cost_in_payoff=0.0)
    selected = select_batch(cands, tau=10.0, budget=5, test_sd=0.0, cost_in_payoff=0.0)["selected"]
    session = ScreeningSession(cands, tau=10.0, test_sd=0.0, cost_in_payoff=0.0)
    for i in selected:
        session.record(i, cands[i].true_value)
    brute = sum(cands[i].true_value - 10.0
                for i, accept in enumerate(session.decisions())
                if accept)
    assert out["voi"]["payoff"] == pytest.approx(brute)


def test_screening_family_guard():
    big = [ScreenCandidate(mean=10.0, sd=2.0, group="g",
                           shared_sd=1.0, cost=1.0) for _ in range(501)]
    with pytest.warns(UserWarning, match="501 members"):
        ScreeningSession(big, tau=10.0, test_sd=0.0,
                         cost_in_payoff=0.0)
    with pytest.raises(ValueError, match="dense covariance"):
        ScreeningSession(big, tau=10.0, test_sd=0.0,
                         cost_in_payoff=0.0, max_family_size=100)
    # Independent pool: no matrix, no warning, marginals work.
    pool = [ScreenCandidate(mean=10.0, sd=1.0, cost=1.0)
            for _ in range(2000)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session = ScreeningSession(pool, tau=10.0, test_sd=0.0,
                                   cost_in_payoff=0.0)
    assert session.marginal(0)["evsi"] > 0
    session.record(0, 11.0)
    assert session.posterior_sd(0) == 0.0


# -- anomaly: sparse universe + duplicates still flag -----------

def test_anomaly_sparse_universe_near_duplicate():
    # Top-6 logs over a 160-label universe: vectors stay sparse
    # (mean coverage << universe); a jittered copy must flag.
    rng = random.Random(15)
    cases, labels = [], []
    for _ in range(120):
        chosen = rng.sample(range(160), 6)
        labels.append(["c%d" % j for j in chosen])
        cases.append([rng.gauss(0, 1) for _ in range(6)])
    cases.append([v + 1e-7 for v in cases[0]])
    labels.append(list(labels[0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = anomaly_flags(cases, labels=labels,
                            reference_cases=cases[:60])
    kinds = out["rows"][-1]["kinds"]
    assert "near_duplicate_vector" in kinds or \
        "exact_duplicate_vector" in kinds
    assert out["summary"]["n"] == 121


def test_anomaly_exact_duplicate_still_flags():
    rng = random.Random(16)
    cases = [[rng.gauss(0, 1) for _ in range(8)]
             for _ in range(80)]
    cases.append(list(cases[3]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = anomaly_flags(cases, reference_cases=cases[:40])
    assert "exact_duplicate_vector" in out["rows"][-1]["kinds"]
    assert "exact_duplicate_vector" in out["rows"][3]["kinds"]
