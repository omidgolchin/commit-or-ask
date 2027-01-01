import math

import pytest

from commit_or_ask_labs import (
    QueuePolicy, ask_rate_report, candidate_log_rows, evaluate_inspection,
    from_candidate_log, from_detection_log, from_pred_sigma,
    inspection_band, inspection_decisions, intervention_budget,
    materials_decisions, sigma_validity_check, threshold_semantics_table,
    translate_threshold, write_candidate_log,
)


def test_ask_rate_report_with_and_without_gold():
    decisions = ([{"action": "commit", "correct": True}] * 8
                 + [{"action": "commit", "correct": False}]
                 + [{"action": "ask", "correct": False}] * 1)
    report = ask_rate_report(decisions)
    assert report["ask_rate"] == pytest.approx(0.1)
    assert report["errors_avoided_per_100_labelled_asks"] == 100.0
    assert report["wrong_commit_rate"] == pytest.approx(1 / 9)
    no_gold = ask_rate_report([{"action": "ask"}])
    assert no_gold["errors_avoided_per_100_labelled_asks"] is None


def test_inspection_band_priced_asymmetry():
    band = inspection_band(scrap_cost=10, escape_cost=100,
                           review_minutes=2,
                           inspector_minute_cost=1, review_reliability=1.0)
    assert band["band_exists"]
    assert band["pass_below"] == pytest.approx(0.02)
    assert band["reject_above"] == pytest.approx(0.8)
    # Symmetric F1-style cut would be 0.5; priced two-way is far lower.
    assert band["two_way_cut"] < 0.1
    expensive = inspection_band(10, 100, review_minutes=60,
                                inspector_minute_cost=10, review_reliability=1.0)
    assert not expensive["band_exists"]


def test_inspection_decisions_categories_and_capacity():
    rows = [{"id": "a", "p_defect": 0.001},
            {"id": "b", "p_defect": 0.3},
            {"id": "c", "p_defect": 0.99},
            {"id": "d", "p_defect": 0.3, "category": "cosmetic"}]
    result = inspection_decisions(
        rows, scrap_cost=10, escape_cost=100, review_minutes=2,
        inspector_minute_cost=1,
        category_costs={"cosmetic": {"escape_cost": 1,
                                     "scrap_cost": 1}}, review_reliability=1.0)
    actions = {d["id"]: d["action"] for d in result["decisions"]}
    assert actions == {"a": "pass", "b": "review",
                       "c": "reject", "d": "pass"}
    capped = inspection_decisions(
        [{"id": i, "p_defect": 0.3} for i in range(5)],
        scrap_cost=10, escape_cost=100, review_minutes=2,
        inspector_minute_cost=1, capacity_minutes=4, review_reliability=1.0)
    assert capped["counts"]["review"] == 2
    assert capped["n_capacity_downgraded"] == 3
    assert capped["review_minutes_total"] <= 4


def test_evaluate_inspection_beats_symmetric_incumbent():
    rows = []
    for i in range(200):
        p = (i % 100) / 100.0
        rows.append({"p_defect": p, "defect": (i * 37 % 100) < p * 100})
    result = evaluate_inspection(
        rows, scrap_cost=10, escape_cost=100, review_minutes=2,
        inspector_minute_cost=1, incumbent=(0.5, 0.5), n_boot=200, review_reliability=1.0)
    assert result["priced_minus_incumbent"] < 0
    assert result["loss_per_part"]["priced"] < \
        result["loss_per_part"]["always_pass"]


def test_materials_pred_sigma_and_decisions():
    rows = [{"id": "strong", "pred": 10.0, "sigma": 0.5},
            {"id": "weak", "pred": 0.0, "sigma": 0.5},
            {"id": "borderline", "pred": 5.0, "sigma": 2.0}]
    enriched = from_pred_sigma(rows, tau=5.0)
    assert enriched[0]["p_pass"] > 0.99
    assert enriched[1]["p_pass"] < 0.01
    assert enriched[2]["p_pass"] == pytest.approx(0.5)
    result = materials_decisions(rows, tau=5.0,
                                 false_commit_cost=100,
                                 missed_cost=100, test_cost=5, test_reliability=1.0)
    actions = {d["id"]: d["action"] for d in result["decisions"]}
    assert actions == {"strong": "commit", "weak": "reject",
                       "borderline": "test"}
    with pytest.raises(ValueError):
        from_pred_sigma([{"pred": 1, "sigma": 0}], tau=0)


def test_sigma_validity_earned_and_abstain():
    good = [{"pred": float(i), "sigma": 1.0,
             "outcome": float(i) + (0.1 if i % 2 else -0.1)}
            for i in range(40)]
    check = sigma_validity_check(good, tau=20.0)
    assert check["verdict"] == "earned"
    assert check["auroc_p_pass"] > 0.9
    noise = [{"pred": 20.0, "sigma": 5.0,
              "outcome": 10.0 if i % 2 else 30.0}
             for i in range(40)]
    assert sigma_validity_check(noise, tau=20.0)["verdict"] == \
        "abstain"
    few = sigma_validity_check(good[:5], tau=20.0)
    assert few["verdict"] == "abstain"


def test_queue_policy_budget_audit_separation():
    rows = [{"id": i, "expected_loss": float(i),
             "review_minutes": 1.0} for i in range(100)]
    result = QueuePolicy(budget_minutes=20, audit_share=0.25,
                         seed=1, review_reliability=1.0).select(rows)
    assert result["minutes_used"] <= 20
    assert result["audit_minutes"] == 5
    active_ids = {a["id"] for a in result["active"]}
    audit_ids = {a["id"] for a in result["audit"]}
    assert not active_ids & audit_ids
    # Active picks are the highest expected losses not in audit.
    assert min(active_ids) >= 80


def test_intervention_budget_cap_and_unpaid_refusal():
    rows = [{"id": "worth", "p_failure": 0.9,
             "intervention_minutes": 5},
            {"id": "cheap", "p_failure": 0.5,
             "intervention_minutes": 1},
            {"id": "unpaid", "p_failure": 0.001,
             "intervention_minutes": 10}]
    result = intervention_budget(rows, minute_budget=5,
                                 minute_cost=1, failure_cost=100, uplift=1.0)
    assert "unpaid" not in result["selected_ids"]
    assert result["minutes_used"] <= 5
    assert result["expected_failures_avoided"] > 0


def test_candidate_log_roundtrip(tmp_path):
    cases = [[0.7, 0.2, 0.1], [0.4, 0.6]]
    labels = [["a", "b", "c"], ["x", "y"]]
    rows = candidate_log_rows(cases, labels=labels,
                              case_ids=["c1", "c2"],
                              gold=["a", "x"])
    assert rows[0]["is_top"] and rows[0]["is_gold"]
    path = write_candidate_log(rows, tmp_path / "log.csv")
    back = from_candidate_log(path)
    assert back["cases"] == [[0.7, 0.2, 0.1], [0.6, 0.4]]  # rank order
    assert back["gold"] == ["a", "x"]
    path2 = write_candidate_log(rows, tmp_path / "log.jsonl")
    assert from_candidate_log(path2)["labels"] == [["a", "b", "c"], ["y", "x"]]


def test_detection_log_groups_best_per_class():
    rows = [{"image_id": "im1", "class": "cat", "confidence": 0.6},
            {"image_id": "im1", "class": "cat", "confidence": 0.8},
            {"image_id": "im1", "class": "dog", "confidence": 0.3},
            {"image_id": "im2", "class": "dog", "confidence": 0.9}]
    result = from_detection_log(rows)
    assert result["cases"][0] == [0.8, 0.3]
    assert "not mutually exclusive" in result["caveat"]


def test_threshold_translation_implied_price():
    translated = translate_threshold(0.75, "confidence_cut")
    assert translated["implied_max_cost_ratio"] == pytest.approx(4.0)
    verbalised = translate_threshold(75, "verbalised_0_100")
    assert verbalised["implied_max_cost_ratio"] == pytest.approx(4.0)
    coverage = translate_threshold(0.1, "coverage_target")
    assert coverage["implied_max_cost_ratio"] is None
    assert "singleton" in coverage["not_guaranteed"]
    table = threshold_semantics_table()
    assert "f1_threshold" in table and "risk_alpha" in table
    with pytest.raises(ValueError):
        translate_threshold(0.5, "vibes")


def test_checker_regressions():
    # No band: crossings collapse to two-way cut, not inverted.
    band = inspection_band(10, 100, review_minutes=60,
                           inspector_minute_cost=10, review_reliability=1.0)
    assert not band["band_exists"]
    assert band["pass_below"] == band["reject_above"] == \
        pytest.approx(band["two_way_cut"])
    # Partial gold is labelled as labelled-asks rate.
    report = ask_rate_report(
        [{"action": "ask", "correct": False}]
        + [{"action": "ask"}] * 9)
    assert report["n_labelled_asks"] == 1
    assert report["gold_coverage"] == pytest.approx(0.1)
    # Duplicate queue ids refused; minutes required.
    with pytest.raises(ValueError):
        QueuePolicy(10, review_reliability=1.0).select(
            [{"id": 1, "expected_loss": 1, "review_minutes": 1},
             {"id": 1, "expected_loss": 2, "review_minutes": 1}])
    with pytest.raises(ValueError):
        QueuePolicy(10, review_reliability=1.0).select([{"id": 1, "expected_loss": 1}])
    # Threshold ranges validated.
    with pytest.raises(ValueError):
        translate_threshold(5, "coverage_target")
    # Direction below: low pred passes.
    low = materials_decisions(
        [{"pred": 0.0, "sigma": 0.5}], tau=1.0,
        false_commit_cost=100, missed_cost=100, test_cost=5,
        direction="below", test_reliability=1.0)
    assert low["decisions"][0]["action"] == "commit"
