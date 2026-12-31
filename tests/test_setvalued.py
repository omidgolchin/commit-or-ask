import math
import random
import warnings

import pytest

from commit_or_ask import (
    KNOWN_WRONG,
    SET_LOSSES,
    SET_SIGNALS,
    SetCase,
    SetGate,
    evaluate_setvalued,
    from_ranked_sets,
    set_is_wrong,
    set_signals,
    triage_setvalued,
)


def make_cases(n=400, seed=0, gold_size=2, n_candidates=6, k=2):
    """Synthetic: gold members get a score boost that varies in
    strength, so boundary signals should rank wrong sets."""
    rng = random.Random(seed)
    cases, gold_sets = [], []
    for i in range(n):
        gold = sorted(rng.sample(range(n_candidates), gold_size))
        boost = 2.5 if i % 2 == 0 else 0.4
        scores = [rng.gauss(0, 1) + (boost if j in gold else 0)
                  for j in range(n_candidates)]
        cases.append(scores)
        gold_sets.append(gold)
    return from_ranked_sets(cases, gold_sets=gold_sets, k=k)


# -- loss modes -------------------------------------------------------

def test_loss_modes_are_distinct():
    committed, gold = [0, 1], [0, 2]
    assert set_is_wrong(committed, gold, "missing") is True
    assert set_is_wrong(committed, gold, "any_false") is True
    assert set_is_wrong(committed, gold, "exact") is True
    # Extra member only: free under missing, wrong otherwise.
    assert set_is_wrong([0, 1, 2], [0, 1], "missing") is False
    assert set_is_wrong([0, 1, 2], [0, 1], "any_false") is True
    assert set_is_wrong([0, 1, 2], [0, 1], "exact") is True
    # Missing member only: free under any_false.
    assert set_is_wrong([0], [0, 1], "missing") is True
    assert set_is_wrong([0], [0, 1], "any_false") is False
    assert set_is_wrong([0], [0, 1], "exact") is True
    # Exact set, either order.
    assert set_is_wrong([1, 0], [0, 1], "exact") is False
    assert set_is_wrong([1, 0], [0, 1], "exact_ordered") is True
    assert set_is_wrong([0, 1], [0, 1], "exact_ordered") is False
    # Duplicates in a plan: set modes dedupe, ordered does not.
    assert set_is_wrong([0, 0, 1], [0, 1], "exact") is False
    assert set_is_wrong([0, 0, 1], [0, 1],
                        "exact_ordered") is True


def test_loss_empty_and_unknown_and_known_wrong():
    assert set_is_wrong([], [0], "missing") is True
    assert set_is_wrong([], [0], "any_false") is False
    assert set_is_wrong([], [], "exact") is False
    assert set_is_wrong([0], [], "missing") is False
    assert set_is_wrong([0], [], "any_false") is True
    assert set_is_wrong([0], None, "missing") is None
    assert set_is_wrong([0], KNOWN_WRONG, "exact") is True
    assert set_is_wrong([0], "!wrong", "missing") is True
    with pytest.raises(ValueError):
        set_is_wrong([0], [0], "partial_credit")
    assert SET_LOSSES == ("missing", "any_false", "exact",
                          "exact_ordered")


# -- signals ----------------------------------------------------------

def test_set_signals_topk_and_boundary():
    sig = set_signals([2.0, 1.0, 0.0, -1.0], k=2,
                      labels=["a", "b", "c", "d"])
    assert sig["committed"] == (0, 1)
    assert sig["weakest_member"] == 1
    assert sig["weakest_label"] == "b"
    assert sig["strongest_excluded"] == 2
    assert sig["strongest_excluded_label"] == "c"
    probs = [math.exp(v) for v in (2.0, 1.0, 0.0, -1.0)]
    total = sum(probs)
    probs = [p / total for p in probs]
    assert sig["weakest"] == pytest.approx(probs[1])
    assert sig["set_margin"] == pytest.approx(probs[1] - probs[2])
    assert sig["coverage"] == pytest.approx(probs[0] + probs[1])
    assert sig["outside_mass"] == pytest.approx(1 - sig["coverage"])
    assert sig["mean_member"] == pytest.approx(
        (probs[0] + probs[1]) / 2)
    assert sig["has_excluded"] is True


def test_set_signals_non_topk_plan_negative_margin():
    # Plan includes a weak step, excludes a strong candidate.
    sig = set_signals([3.0, 0.0, -2.0], committed=[0, 2],
                      labels=["a", "b", "c"])
    assert sig["weakest_member"] == 2
    assert sig["strongest_excluded"] == 1
    assert sig["set_margin"] < 0


def test_set_signals_raw_scores_and_no_excluded():
    sig = set_signals([0.9, 0.5, 0.45], k=2, score_type="scores")
    assert sig["weakest"] == pytest.approx(0.5)       # raw scale
    assert sig["set_margin"] == pytest.approx(0.05)   # raw gap
    assert 0 < sig["coverage"] < 1                    # softmax mass
    whole = set_signals([0.9, 0.5], k=2, score_type="scores")
    assert whole["has_excluded"] is False
    assert whole["strongest_excluded"] is None
    assert whole["set_margin"] == pytest.approx(0.5)  # fallback
    assert whole["coverage"] == pytest.approx(1.0)


def test_set_signals_probabilities_renormalised():
    sig = set_signals([0.6, 0.3, 0.3], k=1,
                      score_type="probabilities")
    assert sig["coverage"] == pytest.approx(0.5)
    assert sig["set_margin"] == pytest.approx(0.5 - 0.25)


def test_set_signals_validation():
    with pytest.raises(ValueError):
        set_signals([1.0, 0.0])                    # no set stated
    with pytest.raises(ValueError):
        set_signals([1.0, 0.0], k=1, committed=[0])
    capped = set_signals([1.0, 0.0], k=3)         # k caps at n
    assert capped["committed"] == (0, 1)
    assert capped["has_excluded"] is False
    with pytest.raises(ValueError):
        set_signals([1.0, 0.0], k=0)
    with pytest.raises(ValueError):
        set_signals([1.0, 0.0], committed=[])      # empty set
    with pytest.raises(ValueError):
        set_signals([1.0, float("nan")], k=1)
    with pytest.raises(ValueError):
        set_signals([1.0, 0.0], committed=["x"])   # no labels
    with pytest.raises(ValueError):
        set_signals([1.0, 0.0], committed=["z"],
                    labels=["a", "b"])             # unscored member
    with pytest.raises(ValueError):
        set_signals([1.0, 0.0], k=1, score_type="ranks")
    assert SET_SIGNALS == ("set_margin", "weakest", "coverage",
                           "mean_member")


def test_set_signals_duplicate_plan_members():
    sig = set_signals([2.0, 1.0, 0.0], committed=[0, 0, 1])
    assert sig["size"] == 3
    assert sig["distinct_size"] == 2
    assert sig["coverage"] < 1.0  # member 0 counted once


# -- adapter / SetCase -------------------------------------------------

def test_from_ranked_sets_labels_and_gold_forms():
    cases = from_ranked_sets(
        [[3.0, 0.0, 1.0], [0.0, 2.0, 1.0]],
        gold_sets=[["a", "c"], "b"],
        labels=["a", "b", "c"], k=2, case_ids=["x", "y"])
    assert cases[0].committed == (0, 2)
    assert cases[0].gold == (0, 2)
    assert cases[0].committed_labels == ["a", "c"]
    assert cases[1].gold == (1,)          # single label wrapped
    assert cases[1].case_id == "y"


def test_from_ranked_sets_committed_sets_plan_order():
    cases = from_ranked_sets(
        [[0.0, 3.0, 1.0]], committed_sets=[["c", "a"]],
        gold_sets=[["c", "a"]], labels=["a", "b", "c"])
    assert cases[0].committed == (2, 0)   # order preserved
    gate = SetGate(loss="exact_ordered", cost_ratio=5, answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cases * 4)
    assert gate.fit_info["wrong_set_rate_calibration"] == 0.0


def test_from_ranked_sets_gold_outside_collapses_with_warning():
    with pytest.warns(UserWarning, match="known-wrong"):
        cases = from_ranked_sets(
            [[3.0, 0.0], [0.0, 3.0]],
            gold_sets=[["a", "unseen"], KNOWN_WRONG],
            labels=["a", "b"], k=1)
    assert cases[0].gold == KNOWN_WRONG
    assert cases[1].gold == KNOWN_WRONG


def test_from_ranked_sets_validation():
    with pytest.raises(ValueError):
        from_ranked_sets([[1.0, 0.0]])                 # no k/sets
    with pytest.raises(ValueError):
        from_ranked_sets([[1.0, 0.0]], k=1,
                         committed_sets=[[0]])
    with pytest.raises(ValueError):
        from_ranked_sets([[1.0, 0.0]], k=1, gold_sets=[[0], [1]])
    with pytest.raises(ValueError):
        from_ranked_sets([], k=1)
    with pytest.raises(ValueError):
        SetCase([1.0, 0.0], committed=[])
    with pytest.raises(ValueError):
        SetCase([1.0, 0.0], committed=[5])
    with pytest.raises(ValueError):
        SetCase([1.0, 0.0], committed=[0], labels=["a"])


def test_setcase_label_members_and_unknown_gold():
    case = SetCase([2.0, 1.0, 0.0], committed=["a", "b"],
                   gold=None, labels=["a", "b", "c"])
    assert case.committed == (0, 1)
    assert case.gold is None
    assert case.gold_labels is None


# -- gate fit / decide --------------------------------------------------

def test_gate_fit_decide_budget_and_price():
    cal = make_cases(600, seed=1)
    gate = SetGate(signal="set_margin", loss="missing",
                   cost_ratio=20, answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal, cost_ratios=[5], ask_budget=0.10)
    assert set(gate.thresholds) == {5.0, 20.0}
    assert "ask_budget=0.1" in gate.named_thresholds
    info = gate.threshold_info["ask_budget=0.1"]
    assert info["achieved_ask_rate"] <= 0.10 + 1e-9
    assert info["loss"] == "missing"
    assert gate.fit_info["n_known"] == 600
    assert 0 < gate.fit_info["wrong_set_rate_calibration"] < 1
    decision = gate.decide(cal[0], threshold_name="ask_budget=0.1")
    assert decision.action in ("commit", "ask")
    assert decision.committed == cal[0].committed
    assert decision.signal == "set_margin"
    assert decision.question
    many = gate.decide_many(cal[:10],
                            threshold_name="ask_budget=0.1")
    assert len(many) == 10
    flag = gate.flag(cal[0], threshold_name="ask_budget=0.1")
    assert flag["flag"] == (decision.action == "ask")
    assert "flag only" in flag["flag_basis"]


def test_gate_plain_scores_with_k_and_gold_sets():
    rng = random.Random(3)
    scores, gold = [], []
    for i in range(300):
        g = sorted(rng.sample(range(5), 2))
        scores.append([rng.gauss(0, 1) + (2 if j in g else 0)
                       for j in range(5)])
        gold.append(g)
    gate = SetGate(signal="set_margin", k=2, cost_ratio=5,
                   loss="exact", answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(scores, gold_sets=gold, ask_budget=0.2)
    decision = gate.decide(scores[0],
                           threshold_name="ask_budget=0.2")
    assert len(decision.committed) == 2
    result = evaluate_setvalued(
        gate, scores, gold_sets=gold,
        threshold_names=["ask_budget=0.2"], n_boot=0)
    assert result["loss"] == "exact"
    assert result["n"] == 300


def test_gate_unfitted_and_bad_threshold_errors():
    gate = SetGate(k=1, cost_ratio=20.0, answer_reliability=1.0)
    with pytest.raises(RuntimeError):
        gate.decide([1.0, 0.0])
    with pytest.raises(ValueError):
        SetGate(signal="entropy", cost_ratio=20.0, answer_reliability=1.0)
    with pytest.raises(ValueError):
        SetGate(loss="f1", cost_ratio=20.0, answer_reliability=1.0)
    with pytest.raises(ValueError):
        SetGate(cost_ratio=0, answer_reliability=1.0)
    cal = make_cases(100, seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal, ask_budget=0.1)
    with pytest.raises(RuntimeError):
        gate.decide(cal[0], cost_ratio=99)
    with pytest.raises(RuntimeError):
        gate.decide(cal[0], threshold_name="ask_budget=0.5")
    with pytest.raises(ValueError):
        gate.decide(cal[0], cost_ratio=20,
                    threshold_name="ask_budget=0.1")
    with pytest.raises(ValueError):
        gate.decide(cal[0], committed=[0])


def test_gate_setting_change_invalidates_fit():
    cal = make_cases(100, seed=4)
    gate = SetGate(cost_ratio=5, answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal)
    assert gate.thresholds
    gate.loss = "exact"
    assert gate.thresholds == {}
    with pytest.raises(RuntimeError):
        gate.decide(cal[0])


def test_gate_unknown_and_known_wrong_gold():
    cases = from_ranked_sets(
        [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0],
         [1.0, 0.9, 0.0]],
        gold_sets=[[0], None, KNOWN_WRONG, [1]], k=1)
    gate = SetGate(signal="weakest", cost_ratio=5,
                   loss="any_false", answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cases)
    assert gate.fit_info["n"] == 4
    assert gate.fit_info["n_known"] == 3
    assert gate.fit_info["n_unknown_excluded"] == 1
    assert gate.fit_info["n_known_wrong"] == 1
    with pytest.raises(ValueError):
        SetGate(cost_ratio=20.0, answer_reliability=1.0).fit(from_ranked_sets(
            [[1.0, 0.0]], gold_sets=[None], k=1))


def test_gate_degenerate_price_door_warns():
    # Almost every set wrong, wrong set = 20 asks: ask everything.
    cases = from_ranked_sets(
        [[0.0, 1.0, 2.0]] * 50, gold_sets=[[0, 1]] * 50, k=2)
    gate = SetGate(signal="coverage", cost_ratio=20,
                   loss="missing", answer_reliability=1.0)
    with pytest.warns(UserWarning, match="asks on every"):
        gate.fit(cases, ask_budget=0.1)
    assert gate.threshold == float("inf")
    assert gate.threshold_info["cost_ratio=20"]["always_ask"]
    assert gate.decide(cases[0]).action == "ask"
    budget = gate.decide(cases[0], threshold_name="ask_budget=0.1")
    assert budget.action in ("commit", "ask")


# -- evaluate -----------------------------------------------------------

def test_evaluate_setvalued_numbers_and_controls():
    cal = make_cases(800, seed=5)
    test = make_cases(800, seed=6)
    gate = SetGate(signal="set_margin", loss="missing",
                   cost_ratio=20, answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal, cost_ratios=[5], ask_budget=0.10)
    result = evaluate_setvalued(
        gate, test, threshold_names=["ask_budget=0.1"],
        n_boot=500, seed=0)
    assert result["n"] == 800
    assert result["auroc"] > 0.6
    assert 0 < result["wrong_set_rate_always_commit"] < 1
    row = result["by_threshold"]["ask_budget=0.1"]
    assert row["delta_L"] < 0
    assert row["delta_L_ci"][0] <= row["delta_L"] <= row["delta_L_ci"][1]
    assert row["delta_L_vs_random"] < 0
    assert row["delta_L_vs_random_ci"][1] < 0.5
    assert row["ask_rate"] == pytest.approx(
        row["asks_per_100"] / 100)
    assert row["wrong_sets_per_100"] == pytest.approx(
        row["wrong_commits_per_100"])
    assert row["wrong_sets_per_100"] < 100 * result[
        "wrong_set_rate_always_commit"]
    assert row["random_gate_loss"] > row["gate_loss"]
    assert set(result["by_cost_ratio"]) == {5.0, 20.0}
    diag = result["set_diagnostics"]
    assert diag["mean_set_size"] == pytest.approx(2.0)
    assert diag["mean_gold_size"] == pytest.approx(2.0)
    assert diag["mean_missing_gold"] >= 0
    assert 0 <= diag["exact_set_rate"] <= 1
    sens = result["reliability_sensitivity"]
    assert [s["answer_reliability"] for s in sens] == [1.0, 0.9, 0.8]
    # Lower reliability cannot improve the priced saving.
    assert sens[0]["delta_L"] <= sens[-1]["delta_L"] + 1e-9


def test_evaluate_loss_mode_changes_wrong_rate():
    # Top-3 sets, single gold: missing can be right, exact never.
    rng = random.Random(7)
    scores, gold = [], []
    for _ in range(400):
        g = rng.randrange(6)
        scores.append([rng.gauss(0, 1) + (1.5 if j == g else 0)
                       for j in range(6)])
        gold.append([g])
    cases = from_ranked_sets(scores, gold_sets=gold, k=3)
    rates = {}
    for loss in ("missing", "any_false", "exact"):
        gate = SetGate(signal="coverage", loss=loss,
                       cost_ratio=5, answer_reliability=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate.fit(cases[:200], ask_budget=0.1)
        result = evaluate_setvalued(gate, cases[200:], n_boot=0)
        rates[loss] = result["wrong_set_rate_always_commit"]
    assert rates["missing"] < 0.5
    assert rates["any_false"] == 1.0
    assert rates["exact"] == 1.0


def test_evaluate_groups_bootstrap_and_errors():
    cal = make_cases(200, seed=8)
    test = make_cases(200, seed=9)
    gate = SetGate(signal="coverage", cost_ratio=5, answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal, ask_budget=0.1)
    groups = ["g%d" % (i // 20) for i in range(200)]
    result = evaluate_setvalued(
        gate, test, groups=groups,
        threshold_names=["ask_budget=0.1"], n_boot=100)
    assert result["bootstrap"]["unit"] == "group"
    assert result["bootstrap"]["n_groups"] == 10
    with pytest.raises(RuntimeError):
        evaluate_setvalued(SetGate(cost_ratio=20.0, answer_reliability=1.0), test, n_boot=0)
    with pytest.raises(RuntimeError):
        evaluate_setvalued(gate, test, cost_ratios=[99], n_boot=0)
    with pytest.raises(ValueError):
        evaluate_setvalued(gate, test, n_boot=-1)


def test_evaluate_all_signals_run():
    cal = make_cases(400, seed=10)
    test = make_cases(400, seed=11)
    for signal in SET_SIGNALS:
        gate = SetGate(signal=signal, cost_ratio=20, answer_reliability=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate.fit(cal, ask_budget=0.1)
        result = evaluate_setvalued(
            gate, test, threshold_names=["ask_budget=0.1"],
            n_boot=0)
        assert result["signal"] == signal
        assert result["auroc"] is not None


# -- triage -------------------------------------------------------------

def test_triage_setvalued_ranking_no_gold():
    cases = from_ranked_sets(
        [[3.0, 2.9, 0.0], [1.0, 0.99, 0.98], [2.0, 0.0, -2.0]],
        labels=["a", "b", "c"], k=2, case_ids=["s1", "s2", "s3"])
    rows = triage_setvalued(cases, signal="set_margin")
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert rows[0]["case_id"] == "s2"      # weakest boundary first
    assert rows[0]["committed_labels"] == ["a", "b"]
    assert rows[0]["weakest_label"] == "b"
    assert rows[0]["strongest_excluded_label"] == "c"
    assert "not a wrong-set probability" in rows[0]["caveat"]
    assert triage_setvalued(cases, signal="set_margin",
                            limit=1)[0]["case_id"] == "s2"
    assert len(triage_setvalued(cases, share=0.34)) == 2
    with pytest.raises(ValueError):
        triage_setvalued(cases, limit=1, share=0.5)
    with pytest.raises(ValueError):
        triage_setvalued(cases, signal="entropy")


def test_triage_plain_scores_and_contexts():
    rows = triage_setvalued(
        [[0.9, 0.5, 0.45], [0.9, 0.89, 0.1]], k=2,
        signal="set_margin", score_type="scores",
        labels=["x", "y", "z"], contexts=["ctx1", "ctx2"])
    assert rows[0]["context"] == "ctx1"
    assert rows[0]["confidence"] == pytest.approx(0.05)
    assert rows[1]["set_margin"] == pytest.approx(0.89 - 0.1)


def test_default_signal_is_coverage():
    # Measured 2026-12-22: coverage won the budget door on all
    # three real primary arms; set_margin inverted on saturated
    # probability scales. Default follows the measurement.
    assert SetGate(cost_ratio=20.0, answer_reliability=1.0).signal == "coverage"


def test_fit_warns_when_signal_inverted_on_calibration():
    # Saturated probabilities: right sets have a dominant top
    # member and ~0 weakest member; wrong sets are flat, so
    # weakest/set_margin rank wrong sets backwards.
    scores, gold = [], []
    for i in range(200):
        if i % 2 == 0:
            scores.append([10.0, 0.0, -1.0, -2.0])
            gold.append([0])
        else:
            scores.append([0.3, 0.2, 0.1, 0.0])
            gold.append([3])
    cases = from_ranked_sets(scores, gold_sets=gold, k=2)
    gate = SetGate(signal="weakest", loss="missing",
                   cost_ratio=5, answer_reliability=1.0)
    with pytest.warns(UserWarning, match="backwards"):
        gate.fit(cases, ask_budget=0.1)
    assert gate.fit_info["calibration_auroc"] < 0.5
    assert any(w["code"] == "signal_inverted_on_calibration"
               for w in gate.warnings)
    # Coverage reads the same cases the right way round.
    gate = SetGate(signal="coverage", loss="missing",
                   cost_ratio=5, answer_reliability=1.0)
    with warnings.catch_warnings():
        # Degenerate price door may warn; the inverted-signal
        # warning must not fire for coverage.
        warnings.simplefilter("ignore")
        gate.fit(cases, ask_budget=0.1)
    assert not any(w["code"] == "signal_inverted_on_calibration"
                   for w in gate.warnings)
    assert gate.fit_info["calibration_auroc"] > 0.5
