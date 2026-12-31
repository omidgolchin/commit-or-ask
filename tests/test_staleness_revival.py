import random

import pytest

from commit_or_ask.staleness import (
    age_gradient_test,
    age_weighted_cases,
    drift_diagnosis,
    gated_age_weighted_cases,
    period_shift_alarm,
    recalibration_plan,
)


def _make(n, error_p, seed=0, age_hi=120, gradient=0.0,
          margin_lo=0.05, margin_hi=0.9):
    rng = random.Random(seed)
    cases, gold, ages = [], [], []
    for _ in range(n):
        age = rng.uniform(0, age_hi)
        margin = rng.uniform(margin_lo, margin_hi)
        top = 0.5 + margin / 2
        p = error_p + gradient * age / age_hi
        cases.append([top, 1 - top])
        gold.append(1 if rng.random() < p else 0)
        ages.append(age)
    return cases, gold, ages


# -- (a) drift diagnosis + recalibration scheduling ----------------

def test_diagnosis_level_shift_up_recalibrates():
    ref_c, ref_g, _ = _make(2000, 0.05, seed=1)
    rec_c, rec_g, _ = _make(2000, 0.20, seed=2)
    out = drift_diagnosis(ref_c, ref_g, rec_c, rec_g, cost_ratio=20.0)
    assert out["diagnosis"] == "level_shift_error_up"
    assert out["recommendation"] == "recalibrate"
    assert "error_level_shift" in out["triggers"]
    assert out["error_rate_diff_recent_minus_reference"] > 0.1
    lo, hi = out["error_rate_diff_ci95"]
    assert lo > 0 and hi > lo
    # Cross-fitted recalibration is reported (not in-sample only).
    assert out["delta_L_recent_recalibrated_cross_fitted"] \
        is not None
    assert out["delta_L_benefit_cross_fitted"] is not None
    assert any("not a trigger" in c for c in out["caveats"])


def test_diagnosis_no_shift_monitors():
    cases, gold, _ = _make(2000, 0.10, seed=3)
    out = drift_diagnosis(cases, gold, cases, gold, cost_ratio=20.0)
    assert out["diagnosis"] == "no_level_shift_detected"
    assert out["recommendation"] == "monitor"
    assert out["triggers"] == []
    assert out["error_rate_diff_recent_minus_reference"] == 0.0


def test_diagnosis_budget_door_drift_without_error_shift():
    # Same error rate, but recent margins collapse: the stale
    # threshold asks far over budget. Recalibration is due even
    # though there is no error level shift.
    ref_c, ref_g, _ = _make(1000, 0.05, seed=4,
                            margin_lo=0.3, margin_hi=0.9)
    rec_c, rec_g, _ = _make(1000, 0.05, seed=5,
                            margin_lo=0.02, margin_hi=0.2)
    out = drift_diagnosis(ref_c, ref_g, rec_c, rec_g, cost_ratio=20.0)
    assert out["recommendation"] == "recalibrate"
    assert out["triggers"] == ["budget_door_drift"]
    assert out["diagnosis"] == "no_level_shift_detected"
    assert out["ask_rate_recent_at_stale_threshold"] > 0.5


def test_diagnosis_abstains_on_insufficient_gold():
    ref_c, ref_g, _ = _make(1000, 0.05, seed=6)
    rec_c, rec_g, _ = _make(50, 0.40, seed=7)
    out = drift_diagnosis(ref_c, ref_g, rec_c, rec_g, cost_ratio=20.0)
    assert out["recommendation"] == "abstain_insufficient_gold"
    assert out["diagnosis"] == "insufficient_gold"
    # One outcome class in recent: also abstain, however large.
    rec_c, _, _ = _make(1000, 0.0, seed=8)
    out = drift_diagnosis(ref_c, ref_g, rec_c, [0] * 1000, cost_ratio=20.0)
    assert out["recommendation"] == "abstain_insufficient_gold"
    assert any("single outcome" in r for r in out["reasons"])


def test_diagnosis_unknown_and_known_wrong_gold():
    ref_c, ref_g, _ = _make(500, 0.05, seed=9)
    rec_c, rec_g, _ = _make(500, 0.05, seed=10)
    rec_g[:100] = [None] * 100
    rec_g[100:150] = ["wrong"] * 50
    out = drift_diagnosis(ref_c, ref_g, rec_c, rec_g,
                          min_recent_gold=200, cost_ratio=20.0)
    assert out["recent"]["n_known_gold"] == 400
    assert out["recent"]["n_unknown_gold"] == 100
    assert out["recent"]["n_wrong"] >= 50


def test_recalibration_plan_learning_curve_and_floor():
    ref_c, ref_g, _ = _make(2000, 0.05, seed=11)
    rec_c, rec_g, _ = _make(2000, 0.20, seed=12)
    plan = recalibration_plan(ref_c, ref_g, rec_c, rec_g,
                              n_repeats=10, seed=0, cost_ratio=20.0)
    assert plan["schedule"] == "recalibrate_now"
    # Analytic ask-rate floor at budget 0.10 / tolerance 0.02.
    assert plan["analytic_floors"]["ask_rate_floor"] == 865
    assert plan["sufficient_n"] >= 865
    assert plan["shortfall"] == 0
    sizes = [p["n_fit"] for p in plan["learning_curve"]]
    assert sizes == sorted(sizes)
    assert all(s <= 1000 for s in sizes)  # complement exists
    # Larger fits deviate less from the budget, on average.
    first, last = plan["learning_curve"][0], \
        plan["learning_curve"][-1]
    assert last["mean_abs_ask_deviation"] \
        < first["mean_abs_ask_deviation"]
    # Deterministic under the seed.
    again = recalibration_plan(ref_c, ref_g, rec_c, rec_g,
                               n_repeats=10, seed=0, cost_ratio=20.0)
    assert again["learning_curve"] == plan["learning_curve"]
    assert again["sufficient_n"] == plan["sufficient_n"]


def test_recalibration_plan_collect_more_labels():
    ref_c, ref_g, _ = _make(2000, 0.05, seed=13)
    rec_c, rec_g, _ = _make(300, 0.30, seed=14)
    plan = recalibration_plan(ref_c, ref_g, rec_c, rec_g,
                              n_repeats=5, cost_ratio=20.0)
    assert plan["diagnosis"]["recommendation"] == "recalibrate"
    assert plan["schedule"] == "collect_more_labels"
    assert plan["sufficient_n"] > 300
    assert plan["shortfall"] == plan["sufficient_n"] - 300


def test_recalibration_plan_empirical_basis():
    # Loose tolerance + high error: floors are small, so the
    # empirical curve size binds and is named as the basis.
    ref_c, ref_g, _ = _make(1000, 0.05, seed=15)
    rec_c, rec_g, _ = _make(1000, 0.50, seed=16)
    plan = recalibration_plan(
        ref_c, ref_g, rec_c, rec_g, candidate_sizes=[400],
        tolerance_ask=0.05, n_repeats=10, cost_ratio=20.0)
    assert plan["empirical_sufficient_n"] == 400
    assert plan["sufficient_n"] == 400
    assert plan["sufficient_n_basis"] == \
        "empirical_learning_curve"


def test_recalibration_plan_monitor_and_validation():
    cases, gold, _ = _make(1000, 0.10, seed=17)
    plan = recalibration_plan(cases, gold, cases, gold,
                              n_repeats=5, cost_ratio=20.0)
    assert plan["schedule"] == "monitor"
    with pytest.raises(ValueError):
        recalibration_plan(cases, gold, cases, gold,
                           candidate_sizes=[0], cost_ratio=20.0)
    with pytest.raises(ValueError):
        recalibration_plan(cases, gold, cases, gold,
                           tolerance_ask=0, cost_ratio=20.0)
    with pytest.raises(ValueError):
        drift_diagnosis(cases, gold[:-1], cases, gold, cost_ratio=20.0)


# -- (b) gated age weighting ----------------------------------------

def test_gated_weighting_applies_on_measured_gradient():
    cases, gold, ages = _make(3000, 0.02, seed=18, gradient=0.55)
    out = gated_age_weighted_cases(cases, gold, ages,
                                   half_life=30,
                                   n_permutations=100, seed=0, cost_ratio=20.0)
    assert out["decision"] == "apply"
    assert out["failed_conditions"] == []
    expected = age_weighted_cases(cases, ages, half_life=30)
    assert out["cases"][0] == pytest.approx(expected[0])
    test = out["gradient_test"]
    assert test["gradient_oldest_minus_youngest_quartile"] > 0.2
    assert test["matched_ask_delta_L_diff_weighted_minus_plain"] < 0
    assert test["matched_ask_permutation_p"] <= 0.05
    assert test["auroc_diff_weighted_minus_plain"] > 0


def test_gated_weighting_abstains_without_gradient():
    # Error flat in age by construction (every 10th case wrong,
    # ages ascending): the between-period signature is absent
    # inside the window, so weighting must not apply.
    rng = random.Random(19)
    cases, gold, ages = [], [], []
    for i in range(2000):
        margin = rng.uniform(0.05, 0.9)
        top = 0.5 + margin / 2
        cases.append([top, 1 - top])
        gold.append(1 if i % 10 == 0 else 0)
        ages.append(i * 120 / 2000)
    out = gated_age_weighted_cases(cases, gold, ages,
                                   half_life=30,
                                   n_permutations=50, seed=0, cost_ratio=20.0)
    assert out["decision"] == "abstain"
    assert "no_within_window_gradient" in out["failed_conditions"]
    # Unweighted probabilities returned, candidate order kept.
    assert out["cases"][0] == pytest.approx(cases[0])
    assert any("abstaining" in r for r in out["reasons"])


def test_gated_weighting_abstains_insufficient_gold_and_spread():
    cases, gold, ages = _make(100, 0.02, seed=20, gradient=0.55)
    out = gated_age_weighted_cases(cases, gold, ages,
                                   half_life=30,
                                   n_permutations=20, cost_ratio=20.0)
    assert out["decision"] == "abstain"
    assert "insufficient_gold" in out["failed_conditions"]

    # Ages squeezed into one day against a 30-day half-life:
    # weighting cannot rank by age, whatever the gradient.
    cases, gold, ages = _make(2000, 0.02, seed=21, age_hi=1,
                              gradient=0.55)
    out = gated_age_weighted_cases(cases, gold, ages,
                                   half_life=30,
                                   n_permutations=20, cost_ratio=20.0)
    assert out["decision"] == "abstain"
    assert "insufficient_age_spread" in out["failed_conditions"]
    assert out["gradient_test"][
        "decay_weight_ratio_q25_over_q75"] < 1.05


def test_age_gradient_test_permutation_reproducible():
    cases, gold, ages = _make(1500, 0.05, seed=22, gradient=0.3)
    first = age_gradient_test(cases, gold, ages, half_life=30,
                              n_permutations=50, seed=7, cost_ratio=20.0)
    second = age_gradient_test(cases, gold, ages, half_life=30,
                               n_permutations=50, seed=7, cost_ratio=20.0)
    assert first["matched_ask_permutation_p"] == \
        second["matched_ask_permutation_p"]
    assert first["permuted_matched_diff_mean"] == \
        second["permuted_matched_diff_mean"]
    # No permutations: benefit cannot be verified, gate stays shut.
    none = age_gradient_test(cases, gold, ages, half_life=30,
                             n_permutations=0, cost_ratio=20.0)
    assert none["matched_ask_permutation_p"] is None
    assert "no_measured_benefit" in none["failed_conditions"]
    with pytest.raises(ValueError):
        age_gradient_test(cases, gold, ages, half_life=30,
                          alpha=1.5, cost_ratio=20.0)
    with pytest.raises(ValueError):
        gated_age_weighted_cases(cases, gold, ages[:-1],
                                 half_life=30, cost_ratio=20.0)


# -- (c) period-shift alarm ------------------------------------------

def test_alarm_fires_on_margin_shift():
    ref = [[0.95, 0.05]] * 500
    cur = [[0.60, 0.40]] * 500
    out = period_shift_alarm(ref, cur)
    assert out["alarm"] is True
    assert out["level"] == "alarm"
    assert out["ks_margin"] == pytest.approx(1.0)
    assert out["ask_rate_current"] > out["ask_rate_reference"]
    assert any("drift_diagnosis" in r for r in out["reasons"])


def test_alarm_quiet_on_identical_distribution():
    cases, _, _ = _make(1000, 0.1, seed=23)
    out = period_shift_alarm(cases, cases)
    assert out["alarm"] is False
    assert out["level"] == "no_alarm"
    assert out["ks_margin"] == 0.0
    assert out["ask_rate_diff_current_minus_reference"] == 0.0
    # No alarm is explicitly not proof of no drift.
    assert any("confident-but-stale" in c
               for c in out["caveats"])


def test_alarm_watch_below_alarm_size():
    # 7% of reference margins low, none current: KS = 0.07,
    # between watch (0.05) and alarm (0.10); ask rates equal
    # at a 1% budget threshold.
    ref = [[0.6, 0.4]] * 70 + [[0.9, 0.1]] * 930
    cur = [[0.9, 0.1]] * 1000
    out = period_shift_alarm(ref, cur, ask_budget=0.01)
    assert out["ks_margin"] == pytest.approx(0.07)
    assert out["level"] == "watch"
    assert out["alarm"] is False


def test_alarm_abstains_on_small_batch_and_label_mix():
    ref = [[0.9, 0.1]] * 500
    cur = [[0.1, 0.9]] * 50
    out = period_shift_alarm(ref, cur)
    assert out["alarm"] is None
    assert out["level"] == "abstain_insufficient_data"
    # Same width: label mix is total variation of top choice.
    out = period_shift_alarm(ref, [[0.1, 0.9]] * 500)
    assert out["label_mix_total_variation"] == pytest.approx(1.0)
    # Mixed widths: label mix not defined, alarm still works.
    out = period_shift_alarm(ref, [[0.8, 0.1, 0.1]] * 500)
    assert out["label_mix_total_variation"] is None
    with pytest.raises(ValueError):
        period_shift_alarm(ref, ref, ks_watch=0.2, ks_alarm=0.1)
    with pytest.raises(ValueError):
        period_shift_alarm([], ref)
