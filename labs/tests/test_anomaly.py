import random
import warnings

import pytest

from commit_or_ask_labs.anomaly import (
    ANOMALY_CAVEAT,
    ANOMALY_KINDS,
    anomaly_flags,
    markdown_anomaly_report,
    triage_anomalies,
)


def _reference(n=400, dim=6, seed=0):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


def _cases(n=60, dim=6, seed=1):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


def test_perfect_margin_and_top1_vs_reference():
    cases = _cases()
    cases.append([30.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # boosted winner
    result = anomaly_flags(cases, reference_cases=_reference())
    row = result["rows"][-1]
    assert row["flagged"]
    assert "margin_above_reference_quantile" in row["kinds"]
    assert "top1_above_reference_quantile" in row["kinds"]
    flag = row["flags"][0]
    assert flag["value"] > flag["cut"]
    assert flag["quantile"] == 0.995
    assert flag["n_reference"] == 400
    assert flag["reference_percentile"] == pytest.approx(1.0)
    assert "suspiciously perfect" in flag["reason"]
    summary = result["summary"]
    assert summary["reference"]["source"] == "reference_cases"
    assert summary["reference"]["cuts"][0]["margin_cut"] > 0
    assert "logit gap" in summary["reference"]["perfect_units"]
    assert "logit gap" in flag["units"]
    assert summary["flag_rate"] == pytest.approx(
        summary["n_flagged"] / summary["n"])
    assert set(summary["by_kind"]) == set(ANOMALY_KINDS)


def test_caveat_travels_everywhere():
    cases = _cases(20)
    cases.append(list(cases[0]))
    result = anomaly_flags(cases, reference_cases=_reference())
    assert result["caveat"] == ANOMALY_CAVEAT
    assert result["summary"]["caveat"] == ANOMALY_CAVEAT
    for row in result["rows"]:
        assert row["caveat"] == ANOMALY_CAVEAT
        assert "detection-only" in row["basis"]
        assert "not proof of gaming" in row["caveat"]
    report = markdown_anomaly_report(result)
    assert report.count("detection-only suspicion") >= 2
    assert "not a security control" in report
    assert "unflagged case is not thereby clean" in report
    for row in triage_anomalies(result):
        assert row["caveat"] == ANOMALY_CAVEAT
        assert row["reasons"]


def test_self_reference_is_labelled_not_silent():
    result = anomaly_flags(_cases(200))
    summary = result["summary"]
    assert summary["reference"]["source"] == \
        "same batch (self-reference)"
    assert any("own reference" in w for w in summary["warnings"])
    # By construction only a small tail trips the perfect check.
    perfect = sum(
        summary["by_kind"][k]["count"] for k in ANOMALY_KINDS[:2])
    assert perfect <= 6


def test_small_reference_skips_perfect_check_with_warning():
    cases = _cases(10)
    cases.append([30.0] + [0.0] * 5)
    cases.append(list(cases[0]))
    with pytest.warns(UserWarning, match="skipped"):
        result = anomaly_flags(cases, reference_cases=_reference(10))
    boosted = result["rows"][-2]
    assert not any(k.endswith("reference_quantile")
                   for k in boosted["kinds"])
    # Duplicate checks still ran.
    assert "exact_duplicate_vector" in result["rows"][0]["kinds"]
    assert result["summary"]["reference"]["cuts"][0][
        "margin_cut"] is None


def test_saturated_reference_gap_still_compared():
    # Reference is saturated in probability space (margin == 1.0
    # for every case), so a probability-space quantile cut would
    # be 1.0 and nothing could exceed it. The check compares
    # logit gaps instead: a case inside the reference gap range
    # does not flag, a case boosted far beyond it does, even
    # though both have probability margin exactly 1.0.
    reference = [[40.0 + (i % 5), 0.0, -1.0] for i in range(200)]
    inside = anomaly_flags([[43.0, 0.0, -1.0]],
                           reference_cases=reference)
    assert inside["rows"][0]["margin"] == 1.0
    assert not any(k.endswith("reference_quantile")
                   for k in inside["rows"][0]["kinds"])
    boosted = anomaly_flags([[60.0, 0.0, -1.0]],
                            reference_cases=reference)
    assert boosted["rows"][0]["margin"] == 1.0
    assert "margin_above_reference_quantile" in \
        boosted["rows"][0]["kinds"]


def test_exact_duplicate_label_aligned_order_free():
    labels = [["a", "b", "c"], ["c", "a", "b"], ["a", "b", "c"]]
    cases = [[2.0, 0.5, -1.0], [-1.0, 2.0, 0.5], [0.1, 0.2, 0.3]]
    result = anomaly_flags(cases, labels=labels,
                           reference_cases=_reference(200, dim=3))
    for i in (0, 1):
        assert "exact_duplicate_vector" in result["rows"][i]["kinds"]
        flag = [f for f in result["rows"][i]["flags"]
                if f["kind"] == "exact_duplicate_vector"][0]
        assert flag["group_size"] == 2
        assert flag["peer_indices"] == [1 - i]
    assert "exact_duplicate_vector" not in \
        result["rows"][2]["kinds"]
    assert result["rows"][0]["label"] == "a"
    assert result["summary"]["diagnostics"][
        "exact_duplicate_groups"] == 1


def test_near_duplicate_jittered_copy():
    cases = _cases(40)
    cases.append([x + 0.001 for x in cases[3]])
    result = anomaly_flags(cases, reference_cases=_reference())
    for i in (3, 40):
        kinds = result["rows"][i]["kinds"]
        assert "near_duplicate_vector" in kinds
        assert "exact_duplicate_vector" not in kinds
        flag = [f for f in result["rows"][i]["flags"]
                if f["kind"] == "near_duplicate_vector"][0]
        assert flag["best_cosine"] >= 0.999
        assert flag["best_peer_index"] in (3, 40)


def test_repeated_pattern_needs_min_count():
    base = [1.2344, 0.1111, -0.5, -1.0, -2.0, -3.0]
    jittered = [[x + d for x in base]
                for d in (0.0, 0.0004, -0.0004)]
    cases = _cases(30) + jittered
    result = anomaly_flags(cases, reference_cases=_reference())
    for i in (30, 31, 32):
        assert "repeated_pattern" in result["rows"][i]["kinds"]
    # A pair alone is a duplicate question, not a pattern.
    pair = anomaly_flags(_cases(30) + jittered[:2],
                         reference_cases=_reference())
    assert not any("repeated_pattern" in r["kinds"]
                   for r in pair["rows"][-2:])


def test_triage_flagged_first_then_uncertain():
    cases = _cases(50)
    cases.append([30.0] + [0.0] * 5)          # perfect
    cases.append(list(cases[0]))              # exact duplicate
    cases.append([0.0] * 6)                   # maximally uncertain
    result = anomaly_flags(cases, reference_cases=_reference())
    queue = triage_anomalies(result)
    assert queue
    assert all(r["flagged"] for r in queue)
    priorities = [r["review_priority"] for r in queue]
    assert priorities == sorted(priorities)
    # Multi-kind cases outrank single-kind cases.
    kind_counts = [len(r["kinds"]) for r in queue]
    assert kind_counts == sorted(kind_counts, reverse=True)
    full = triage_anomalies(result, include_unflagged=True)
    assert len(full) == len(cases)
    first_unflagged = next(i for i, r in enumerate(full)
                           if not r["flagged"])
    assert all(r["flagged"] for r in full[:first_unflagged])
    # The tie case is the most uncertain unflagged row, so it
    # leads the unflagged tail (unless it itself flagged).
    if not result["rows"][-1]["flagged"]:
        assert full[first_unflagged]["index"] == len(cases) - 1
    assert len(triage_anomalies(result, limit=2)) == 2
    # Score lists can be passed directly.
    direct = triage_anomalies(cases, reference_cases=_reference(),
                              limit=3)
    assert len(direct) == 3 and all(r["flagged"] for r in direct)
    with pytest.raises(ValueError):
        triage_anomalies(result, labels=["a"])


def test_comparison_bound_same_bucket_stress():
    # 3000 cases in one coarse bucket (same top candidate, same
    # quantised top1/margin) with dissimilar tails: comparisons
    # stay linear in n, nowhere near n^2 / 2.
    rng = random.Random(7)
    cases = []
    for _ in range(3000):
        tail = [rng.uniform(-1, 0.9) for _ in range(8)]
        cases.append([2.0, 1.0] + tail)
    result = anomaly_flags(cases, reference_cases=_reference(
        200, dim=10), max_representatives=2)
    diag = result["summary"]["diagnostics"]
    assert diag["near_duplicate_comparisons"] <= 2 * 3000
    assert diag["near_duplicate_comparisons"] < 3000 ** 2 / 100
    assert diag["comparison_bound_per_case"] == 2
    assert diag["representative_cap_hits"] > 0


def test_probabilities_and_scores_score_types():
    reference = [[0.5, 0.3, 0.2]] * 60 + [[0.4, 0.35, 0.25]] * 60
    result = anomaly_flags([[0.999, 0.0005, 0.0005]],
                           reference_cases=reference,
                           score_type="probabilities")
    assert "top1_above_reference_quantile" in \
        result["rows"][0]["kinds"]
    raw_ref = [[0.9, 0.85, 0.1]] * 60 + [[0.8, 0.78, 0.2]] * 60
    raw = anomaly_flags([[0.99, 0.10, 0.05]],
                        reference_cases=raw_ref, score_type="scores")
    assert "margin_above_reference_quantile" in \
        raw["rows"][0]["kinds"]
    assert raw["rows"][0]["margin"] == pytest.approx(0.89)


def test_markdown_report_shape_and_escaping():
    cases = _cases(30)
    cases.append(list(cases[0]))
    result = anomaly_flags(
        cases, labels=["a|b", "c", "d", "e", "f", "g"],
        case_ids=["id|%d" % i for i in range(len(cases))],
        reference_cases=_reference())
    report = markdown_anomaly_report(result, limit=1)
    assert "# Anomaly flags (detection only)" in report
    assert "| exact_duplicate_vector |" in report
    assert "id\\|" in report
    assert "cosine comparisons" in report
    clean = anomaly_flags([[0.0, 0.1, -0.2, 0.05, -0.1, 0.02]],
                          reference_cases=_reference())
    assert "No cases flagged" in markdown_anomaly_report(clean)
    with pytest.raises(ValueError):
        markdown_anomaly_report({"rows": []})


def test_validation_errors():
    with pytest.raises(ValueError):
        anomaly_flags([])
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], reference_cases=[])
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], quantile=1.0)
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], near_duplicate_cosine=0.0)
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], min_pattern_count=1)
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], max_representatives=0)
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], duplicate_decimals=-1)
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], score_type="bogus")
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0], [0.0, 1.0]], case_ids=["only"])
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], case_ids="abc")
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, float("nan")]])
    with pytest.raises(ValueError):
        anomaly_flags([[1.0]])  # need >= 2 candidates
    with pytest.raises(ValueError):
        anomaly_flags([[1.0, 0.0]], labels=["a", "b", "c"])


def test_original_order_and_determinism():
    cases = _cases(80)
    cases[10] = [30.0] + [0.0] * 5
    first = anomaly_flags(cases, reference_cases=_reference())
    second = anomaly_flags(cases, reference_cases=_reference())
    assert [r["index"] for r in first["rows"]] == list(range(80))
    assert [r["kinds"] for r in first["rows"]] == \
        [r["kinds"] for r in second["rows"]]
    assert first["rows"][10]["review_priority"] is not None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        anomaly_flags(cases, reference_cases=_reference())

def test_small_candidate_warning():
    import warnings as _w
    cases = [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.8, 0.1, 0.1]] * 20
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        out = anomaly_flags(cases, score_type="probabilities")
    assert any("small candidate" in str(x.message) for x in caught)
    assert any("small candidate" in w for w in out["summary"]["warnings"])
