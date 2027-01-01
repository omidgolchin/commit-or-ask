"""Anomaly revival (2026-12-22): candidate-count-aware defaults,
clean-sample calibration, dense-bucket near-duplicate recall.

Protocol: experiments/revival-2026-12-22/anomaly/PROTOCOL.md
"""
import random
import warnings

import pytest

from commit_or_ask_labs.anomaly import (
    SMALL_CANDIDATE_MAX,
    anomaly_flags,
    calibrate_anomaly_thresholds,
    markdown_anomaly_report,
)


def _reference(n=400, dim=6, seed=0):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


def _low_cases(n=200, dim=4, seed=1):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


def test_auto_disables_near_pattern_at_low_candidate_count():
    cases = _low_cases()
    cases.append(list(cases[0]))                    # exact copy
    cases.append([x + 0.001 for x in cases[1]])     # jitter copy
    cases.append([30.0, 0.0, 0.0, 0.0])             # boosted
    with pytest.warns(UserWarning, match="small candidate"):
        result = anomaly_flags(
            cases, reference_cases=_reference(dim=4))
    summary = result["summary"]
    # Near/pattern kinds are exactly off at <= 4 candidates.
    assert summary["by_kind"]["near_duplicate_vector"]["count"] == 0
    assert summary["by_kind"]["repeated_pattern"]["count"] == 0
    # Exact hash and perfect check still run.
    assert "exact_duplicate_vector" in result["rows"][0]["kinds"]
    assert "exact_duplicate_vector" in result["rows"][-3]["kinds"]
    assert "margin_above_reference_quantile" in \
        result["rows"][-1]["kinds"]
    # The disabling is explicit in the output, never silent.
    disabled = {d["kind"]: d for d in summary["disabled_checks"]}
    assert set(disabled) == {"near_duplicate_vector",
                             "repeated_pattern"}
    for entry in disabled.values():
        assert entry["policy"] == "auto"
        assert entry["small_candidate_max"] == SMALL_CANDIDATE_MAX
        assert entry["n_cases_affected"] == len(cases)
        assert "auto-disabled" in entry["reason"]
    assert any("auto-disabled" in w for w in summary["warnings"])
    policy = summary["candidate_count_policy"]
    assert policy["policy"] == "auto"
    assert policy["n_cases_at_or_below_threshold"] == len(cases)
    assert policy["n_near_pattern_eligible"] == 0
    assert summary["parameters"]["small_candidate_policy"] == "auto"
    report = markdown_anomaly_report(result)
    assert "Disabled check: near_duplicate_vector" in report
    assert "Disabled check: repeated_pattern" in report


def test_always_reenables_and_never_disables_all():
    cases = _low_cases()
    cases.append([x + 0.001 for x in cases[1]])
    with pytest.warns(UserWarning, match="small candidate"):
        always = anomaly_flags(
            cases, reference_cases=_reference(dim=4),
            small_candidate_policy="always")
    assert always["summary"]["disabled_checks"] == []
    assert "near_duplicate_vector" in always["rows"][-1]["kinds"]

    wide = _reference(n=60, dim=6, seed=3)
    wide.append([x + 0.001 for x in wide[0]])
    with pytest.warns(UserWarning, match="disabled for all"):
        never = anomaly_flags(
            wide, reference_cases=_reference(),
            small_candidate_policy="never")
    assert never["summary"]["by_kind"][
        "near_duplicate_vector"]["count"] == 0
    assert never["summary"]["by_kind"][
        "repeated_pattern"]["count"] == 0
    assert {d["n_cases_affected"]
            for d in never["summary"]["disabled_checks"]} == {len(wide)}


def test_eligibility_is_per_case_in_mixed_batch():
    rng = random.Random(5)
    low = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(50)]
    low.append([x + 0.001 for x in low[0]])
    wide = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(50)]
    wide.append([x + 0.001 for x in wide[0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = anomaly_flags(
            low + wide, reference_cases=_reference(dim=8))
    # Wide jitter copy flags near-duplicate; low one does not.
    assert "near_duplicate_vector" in result["rows"][-1]["kinds"]
    assert "near_duplicate_vector" not in \
        result["rows"][len(low) - 1]["kinds"]
    policy = result["summary"]["candidate_count_policy"]
    assert policy["n_cases_at_or_below_threshold"] == len(low)
    assert policy["n_near_pattern_eligible"] == len(wide)


def test_calibration_recommends_always_with_low_evidence():
    clean = _reference(n=400, dim=4, seed=0)
    cal = calibrate_anomaly_thresholds(clean, target_rate=0.01)
    assert cal["meets_target"]
    assert cal["recommended_policy"] == "always"
    assert cal["n_low_candidate"] == 400
    assert cal["chosen"]["union_clean_rate"] <= 0.01
    assert cal["chosen"]["low_candidate_union_clean_rate"] <= 0.01
    # Never looser than defaults.
    assert cal["parameters"]["near_duplicate_cosine"] >= 0.999
    assert cal["parameters"]["pattern_decimals"] >= 3
    assert cal["parameters"]["min_pattern_count"] >= 3
    # Grid/path tried are monotone tightenings, first success wins.
    rates = [g["clean_rate"] for g in cal["near_grid_tried"]]
    assert rates == sorted(rates, reverse=True)
    assert cal["near_grid_tried"][-1]["clean_rate"] <= 0.005
    # Parameters pass straight through and re-enable the checks:
    # a constant-shifted copy has centred cosine exactly 1.
    cases = _low_cases()
    cases.append([x + 0.001 for x in cases[1]])
    result = anomaly_flags(cases, reference_cases=clean,
                           **cal["parameters"])
    assert result["summary"]["disabled_checks"] == []
    assert "near_duplicate_vector" in result["rows"][-1]["kinds"]


def test_calibration_failure_is_reported_not_widened():
    # Saturated repeated vectors: exact floor is the whole
    # sample, near cosine is 1.0, pattern groups exceed the
    # strictest path step. Calibration must say so.
    clean = ([[0.999, 0.0005, 0.0005]] * 100
             + [[0.0005, 0.999, 0.0005]] * 100)
    cal = calibrate_anomaly_thresholds(
        clean, score_type="probabilities", target_rate=0.01)
    assert not cal["meets_target"]
    assert cal["recommended_policy"] == "auto"
    assert cal["exact_duplicate_clean_rate"] == pytest.approx(1.0)
    assert cal["parameters"]["near_duplicate_cosine"] == 0.999999
    assert cal["parameters"]["min_pattern_count"] == 50
    assert any("exact-duplicate clean rate" in w
               for w in cal["warnings"])
    assert any("no grid point" in w for w in cal["warnings"])
    assert "not proof of gaming" in cal["caveat"]


def test_calibration_without_low_evidence_stays_auto():
    clean = _reference(n=400, dim=8, seed=2)
    cal = calibrate_anomaly_thresholds(clean, target_rate=0.01)
    assert cal["n_low_candidate"] == 0
    assert cal["recommended_policy"] == "auto"
    if cal["meets_target"]:
        assert any("not recommended" in w for w in cal["warnings"])


def test_calibration_and_policy_validation():
    with pytest.raises(ValueError):
        calibrate_anomaly_thresholds([])
    with pytest.raises(ValueError):
        calibrate_anomaly_thresholds([[1.0, 0.0]], target_rate=1.0)
    with pytest.raises(ValueError):
        calibrate_anomaly_thresholds([[1.0, 0.0]], target_rate=0.0)
    with pytest.raises(ValueError):
        calibrate_anomaly_thresholds(
            [[1.0, 0.0]], max_representatives=0)
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]],
                      small_candidate_policy="sometimes")


def test_dense_group_jittered_copies_meet_originals():
    # 1,200 clean cases sharing top/runner-up (one dense group),
    # 100 appended jittered copies. First-come representatives
    # rarely included the original; sorted neighbourhood +
    # partition tree should find most copies within budget.
    rng = random.Random(11)
    cases = []
    for _ in range(1200):
        top = 2.0 + rng.uniform(0, 0.5)
        runner = top - rng.uniform(0.2, 1.2)
        cases.append([top, runner]
                     + [rng.uniform(-1, 0.9) for _ in range(8)])
    sources = rng.sample(range(len(cases)), 100)
    copies = [[x + rng.gauss(0, 0.001) for x in cases[i]]
              for i in sources]
    result = anomaly_flags(cases + copies,
                           reference_cases=_reference(dim=10))
    detected = sum(
        "near_duplicate_vector" in row["kinds"]
        for row in result["rows"][len(cases):])
    assert detected >= 80
    diag = result["summary"]["diagnostics"]
    assert diag["near_duplicate_comparisons"] <= 8 * len(cases + copies)
    assert diag["comparison_bound_per_case"] == 8
    assert diag["buckets"] == 1
    assert diag["representative_cap_hits"] > 0


def test_comparison_budget_two_still_bounded():
    rng = random.Random(7)
    cases = [[2.0, 1.0] + [rng.uniform(-1, 0.9) for _ in range(8)]
             for _ in range(3000)]
    result = anomaly_flags(
        cases, reference_cases=_reference(n=200, dim=10),
        max_representatives=2)
    diag = result["summary"]["diagnostics"]
    assert diag["near_duplicate_comparisons"] <= 2 * 3000
    assert diag["comparison_bound_per_case"] == 2
    assert diag["neighbour_windows"] == [1, 1]
    assert diag["partition_leaf_size"] == 2
    assert diag["representative_cap_hits"] > 0


def test_runner_up_swap_copy_still_found():
    # Runner-up and third place swap under jitter; the pair
    # shares only the top candidate group, so the partition
    # generator (not the top+runner-up ordering) must pair them.
    rng = random.Random(13)
    background = [[rng.gauss(0, 1) for _ in range(6)]
                  for _ in range(60)]
    original = [3.0, 1.00, 0.99, -1.0, -2.0, -3.0]
    swapped = [3.001, 0.985, 1.005, -1.001, -1.999, -3.001]
    result = anomaly_flags(background + [original, swapped],
                           reference_cases=_reference())
    assert "near_duplicate_vector" in result["rows"][-1]["kinds"]
    assert "near_duplicate_vector" in result["rows"][-2]["kinds"]
