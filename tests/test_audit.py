"""Repo-field-study improvements (2026-12-30): scalar-log audit,
incumbent comparator, expected-loss queue, overturn tracking,
HF label/score shim, decision record, CLI audit."""

import csv
import random
import warnings
from dataclasses import dataclass

import pytest

from commit_or_ask import (
    Gate,
    assurance_sample,
    audit_scalar_log,
    expected_loss_queue,
    from_label_scores,
    from_proba,
    from_scalar_log,
    markdown_audit_report,
    review_queue,
    threshold_decision_record,
    track_overturns,
)
from commit_or_ask.cli import main


def make_log(n=600, seed=1, scale=1.0, incumbent=0.75):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        score = rng.random()
        correct = int(rng.random() < 0.45 + 0.55 * score)
        rows.append({
            "id": "t-%d" % i,
            "score": round(score * scale, 3),
            "correct": correct,
            "route": "commit" if score >= incumbent else "review",
            "error_cost": 20,
            "ask_cost": 1,
        })
    return rows


# -- scalar log parsing -------------------------------------------------------


def test_from_scalar_log_aliases_and_unknown():
    rows = [
        {"case_id": "a", "confidence": 0.9, "correct": "yes"},
        {"case_id": "b", "confidence": 0.4, "correct": "wrong"},
        {"case_id": "c", "confidence": 0.7, "correct": ""},
        {"case_id": "d", "confidence": 0.6,
         "prediction": "spam", "gold": "spam"},
    ]
    parsed = from_scalar_log(rows)
    assert parsed["n"] == 4
    assert parsed["n_known"] == 3
    assert parsed["n_unknown"] == 1
    assert [r["correct"] for r in parsed["rows"]] == \
        [True, False, None, True]
    assert parsed["rows"][0]["id"] == "a"


def test_from_scalar_log_percent_scale():
    parsed = from_scalar_log(make_log(scale=100.0))
    assert parsed["score_scale"] == 100.0
    assert all(0.0 <= r["score"] <= 1.0 for r in parsed["rows"])


def test_from_scalar_log_errors():
    with pytest.raises(ValueError, match="no score column"):
        from_scalar_log([{"id": 1, "correct": 1}])
    with pytest.raises(ValueError, match="correct"):
        from_scalar_log([{"score": 0.5, "correct": "maybe"}])
    with pytest.raises(ValueError, match="score_scale"):
        from_scalar_log([{"score": 500, "correct": 1}])
    with pytest.raises(ValueError, match="outside"):
        from_scalar_log([{"score": -0.1, "correct": 1}])


def test_from_scalar_log_csv_and_jsonl(tmp_path):
    rows = make_log(n=50)
    csv_path = tmp_path / "log.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert from_scalar_log(str(csv_path))["n"] == 50
    jsonl_path = tmp_path / "log.jsonl"
    import json
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in rows))
    assert from_scalar_log(str(jsonl_path))["n"] == 50


# -- audit + incumbent comparator ----------------------------------------------


def test_audit_priced_beats_or_matches_incumbent_table():
    result = audit_scalar_log(make_log(), incumbent_threshold=0.75, cost_ratio=20.0, answer_reliability=1.0)
    assert result["discrimination"]["verdict"] == "earned"
    table = result["table"]
    for key in ("incumbent", "priced", "always_commit",
                "always_ask", "random_matched"):
        assert key in table
    # Priced threshold fitted on calibration; on test it must at
    # least beat random asking at the same ask rate here.
    assert table["priced"]["mean_loss"] < \
        table["random_matched"]["mean_loss"]
    assert result["difference"]["bootstrap_95"] is not None
    assert result["queue"]
    assert result["assurance_sample"]
    assert all(r["score"] >= result["priced_threshold"]
               for r in result["assurance_sample"])
    text = markdown_audit_report(result)
    assert "incumbent constant" in text
    assert "expected loss avoided" in text


def test_audit_percent_incumbent():
    result = audit_scalar_log(make_log(scale=100.0),
                              incumbent_threshold=75, cost_ratio=20.0, answer_reliability=1.0)
    assert result["score_scale"] == 100.0
    assert result["incumbent_threshold"] == pytest.approx(0.75)


def test_audit_refuses_when_score_does_not_discriminate():
    rng = random.Random(3)
    rows = [{"id": i, "score": rng.random(),
             "correct": int(rng.random() < 0.7)}
            for i in range(800)]
    result = audit_scalar_log(rows, incumbent_threshold=0.8, cost_ratio=20.0, answer_reliability=1.0)
    assert result["discrimination"]["verdict"] == "abstain"
    assert result["recommendation"].startswith(
        "do not price a gate from this score yet")


def test_audit_in_sample_small_log_labelled():
    result = audit_scalar_log(make_log(n=30),
                              incumbent_threshold=0.75, cost_ratio=20.0, answer_reliability=1.0)
    assert result["in_sample"] is True
    assert "in-sample" in result["split"]
    assert "In-sample" in markdown_audit_report(result)


def test_audit_too_few_known_errors():
    rows = [{"score": 0.9, "correct": ""} for _ in range(50)]
    with pytest.raises(ValueError, match="known correctness"):
        audit_scalar_log(rows, cost_ratio=20.0, answer_reliability=1.0)


def test_audit_per_row_costs_move_threshold():
    # Cheap errors: committing is fine, priced threshold low.
    cheap = [dict(r, error_cost=1) for r in make_log()]
    dear = [dict(r, error_cost=200) for r in make_log()]
    low = audit_scalar_log(cheap, cost_ratio=20.0, answer_reliability=1.0)["priced_threshold"]
    high = audit_scalar_log(dear, cost_ratio=20.0, answer_reliability=1.0)["priced_threshold"]
    assert high > low


def test_audit_budget_door():
    result = audit_scalar_log(make_log(), budget=0.10, cost_ratio=20.0, answer_reliability=1.0)
    assert "budget" in result["table"]
    assert result["table"]["budget"]["ask_rate"] < 0.25


def test_audit_grouped_split():
    rows = make_log()
    for i, row in enumerate(rows):
        row["group"] = "site-%d" % (i % 4)
    result = audit_scalar_log(rows, incumbent_threshold=0.75, cost_ratio=20.0, answer_reliability=1.0)
    assert "grouped split" in result["split"]


# -- expected-loss queue --------------------------------------------------------


def test_expected_loss_queue_cost_beats_uncertainty():
    rows = [
        {"id": "borderline-cheap", "score": 0.81, "correct": True,
         "error_cost": 2, "ask_cost": 1},
        {"id": "confident-dear", "score": 0.99, "correct": True,
         "error_cost": 100, "ask_cost": 1},
        {"id": "unsure-cheap", "score": 0.30, "correct": False,
         "error_cost": 2, "ask_cost": 1},
    ]
    queue = expected_loss_queue(rows, limit=None, cost_ratio=20.0, answer_reliability=1.0)
    # 0.01*100-1 = 0 vs 0.19*2-1 < 0 vs 0.70*2-1 = 0.4:
    # unsure-cheap first, confident-dear second, borderline last.
    assert [r["id"] for r in queue] == [
        "unsure-cheap", "confident-dear", "borderline-cheap"]
    assert queue[0]["pays"] is True
    assert queue[-1]["pays"] is False
    assert "uncalibrated proxy" in queue[0]["caveat"]


def test_expected_loss_queue_calibration_basis_and_threshold():
    calibration = from_scalar_log(make_log())["rows"]
    queue = expected_loss_queue(
        calibration, calibration_rows=calibration,
        threshold=0.75, limit=10, cost_ratio=20.0, answer_reliability=1.0)
    assert len(queue) == 10
    assert all(r["score"] < 0.75 for r in queue)
    assert "binned empirical" in queue[0]["caveat"]
    savings = [r["expected_loss_avoided"] for r in queue]
    assert savings == sorted(savings, reverse=True)


def test_review_queue_expected_loss_order():
    cases = [[0.99, 0.01], [0.55, 0.45], [0.80, 0.20]]
    queue = review_queue(
        cases, labels=["a", "b"], limit=3,
        order="expected_loss", error_costs=[1000, 1, 1],
        ask_cost=1.0, score_type="probabilities", cost_ratio=20.0)
    # Confident but catastrophic-if-wrong case ranks first.
    assert queue[0]["index"] == 0
    assert queue[0]["ordering"] == "expected_loss"
    assert "uncalibrated" in queue[0]["caveat"]
    with pytest.raises(ValueError, match="order"):
        review_queue(cases, order="recency", ask_cost=1.0, cost_ratio=20.0)


# -- assurance / overturns -------------------------------------------------------


def test_assurance_sample_and_overturn_tracking():
    rows = from_scalar_log(make_log())["rows"]
    sample = assurance_sample(rows, threshold=0.75, n=40, seed=0)
    assert len(sample) == 40
    assert all(r["score"] >= 0.75 for r in sample)
    assert all(r["slice"] == "assurance" for r in sample)
    outcomes = {r["id"]: r["correct"] for r in sample}
    report = track_overturns(sample, outcomes, alpha=0.50)
    assert report["n_labelled"] == 40
    assert report["overturns"] == sum(
        1 for r in sample if not r["correct"])
    assert report["wilson_95"] is not None
    assert report["verdict"] in ("within", "inconclusive",
                                 "exceeds")
    assert report["by_score_quartile"]


def test_track_overturns_unknown_excluded_and_verdicts():
    sample = [{"id": i, "score": 0.9} for i in range(100)]
    clean = track_overturns(sample, [True] * 100, alpha=0.05)
    assert clean["overturn_rate"] == 0.0
    assert clean["verdict"] == "within"
    rotten = track_overturns(sample, [False] * 50 + [True] * 50,
                             alpha=0.05)
    assert rotten["verdict"] == "exceeds"
    partial = track_overturns(sample, [True] * 10 + [None] * 90)
    assert partial["n_unknown"] == 90
    assert partial["n_labelled"] == 10


# -- HF shape shim ----------------------------------------------------------------


@dataclass
class LabelScore:
    label: str
    score: float


def test_from_label_scores_hf_shapes():
    batch = [
        [{"label": "spam", "score": 0.9},
         {"label": "ham", "score": 0.1}],
        [LabelScore("ham", 0.7), LabelScore("spam", 0.3)],
        {"labels": ["spam", "ham"], "scores": [0.6, 0.4]},
        {"spam": 0.2, "ham": 0.8},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases, gold, labels, groups = from_label_scores(
            batch, gold=["spam", "ham", "ham", "ham"])
    assert cases[0] == [0.9, 0.1]
    assert labels[1] == ["ham", "spam"]
    assert gold == [0, 0, 1, 1]


def test_from_label_scores_single_case_pipeline_shape():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = from_label_scores(
            [{"label": "spam", "score": 0.9},
             {"label": "ham", "score": 0.1}], gold="spam")
    assert len(result.cases) == 1
    assert result.gold == [0]


def test_from_label_scores_bare_vector_needs_classes():
    with pytest.raises(ValueError, match="classes"):
        from_label_scores([[0.9, 0.1], [0.2, 0.8]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = from_label_scores(
            [[0.9, 0.1]], classes=["spam", "ham"], gold=["spam"])
    assert result.labels == [["spam", "ham"]]


def test_from_label_scores_collapsed_warns():
    with pytest.warns(UserWarning, match="collapsed"):
        result = from_label_scores(
            [("spam", 0.9), ("ham", 0.8)], gold=["spam", "ham"],
            warn_truncation=False)
    assert result.cases[0] == pytest.approx([0.9, 0.1])
    assert result.labels[0][1] == "__other__"


def test_from_label_scores_top1_only_refused():
    with pytest.raises(ValueError, match="top-1-only|at least two"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from_label_scores([[{"label": "spam", "score": 0.9}]])


def test_from_proba_requires_classes_and_validates():
    with pytest.raises(ValueError, match="classes"):
        from_proba([[0.9, 0.1]])
    result = from_proba([[0.9, 0.1], [0.2, 0.8]],
                        classes=["spam", "ham"],
                        gold=["spam", "ham"])
    assert result.gold == [0, 1]
    with pytest.raises(ValueError, match="not among|corruption"):
        from_proba([[0.9, 0.1]], classes=["spam", "ham"],
                   gold=["eggs"])
    with pytest.raises(ValueError, match="negative"):
        from_proba([[1.1, -0.1]], classes=["spam", "ham"])


# -- decision record + CLI ---------------------------------------------------------


def test_threshold_decision_record_audit_and_gate():
    result = audit_scalar_log(make_log(), incumbent_threshold=0.75, cost_ratio=20.0, answer_reliability=1.0)
    record = threshold_decision_record(
        result, owner="review-team", date="2026-12-30",
        version="0.6.0")
    assert "Threshold decision record" in record
    assert "Incumbent threshold: 0.75" in record
    assert "Discrimination: earned" in record
    assert "review-team" in record

    gate = Gate(score_type="probabilities", cost_ratio=20.0, answer_reliability=1.0)
    cases = [[0.9, 0.1], [0.55, 0.45]] * 50
    gold = [0, 1] * 50
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cases, gold)
    gate_record = threshold_decision_record(gate)
    assert "Signal: margin" in gate_record
    assert "cost ratio 20" in gate_record
    with pytest.raises(ValueError, match="fitted Gate"):
        threshold_decision_record(Gate(cost_ratio=20.0, answer_reliability=1.0))


def test_cli_audit(tmp_path, capsys):
    rows = make_log()
    path = tmp_path / "log.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    queue_out = tmp_path / "queue.csv"
    record_out = tmp_path / "record.md"
    code = main(["audit", str(path), "--incumbent", "0.75",
                 "--cost-ratio", "20", "--answer-reliability", "1",
                 "--queue-out", str(queue_out),
                 "--decision-record", str(record_out)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Threshold audit" in out
    assert "incumbent constant" in out
    queue_rows = list(csv.DictReader(open(queue_out)))
    assert queue_rows
    assert "expected_loss_avoided" in queue_rows[0]
    assert "Threshold decision record" in record_out.read_text()


# -- checker-defect regressions (2026-12-30 fresh-context review) ----------


def test_audit_rejects_bad_prices_and_scale_mixup():
    rows = make_log()
    for kwargs in ({"cost_ratio": -20}, {"cost_ratio": float("nan")},
                   {"error_cost": -1}, {"ask_cost": float("inf")},
                   {"incumbent_threshold": 75},
                   {"n_boot": 2.5}):
        with pytest.raises(ValueError):
            audit_scalar_log(rows, **kwargs)


def test_audit_queue_and_assurance_prefer_unknown_rows():
    rows = make_log(n=400)
    for i in range(60):
        rows.append({"id": "u-%d" % i, "score": 0.95,
                     "correct": "", "error_cost": 100,
                     "ask_cost": 1})
    result = audit_scalar_log(rows, incumbent_threshold=0.75, cost_ratio=20.0, answer_reliability=1.0)
    assert "unknown-correctness" in result["queue_basis"]
    assert "unknown-correctness" in result["assurance_basis"]
    assert result["assurance_sample"]
    assert all(str(r["id"]).startswith("u-")
               for r in result["assurance_sample"])


def test_review_queue_expected_loss_validation():
    cases = [[0.9, 0.1], [0.6, 0.4]]
    with pytest.raises(ValueError, match="limit or share"):
        review_queue(cases, limit=1, share=0.5,
                     order="expected_loss", ask_cost=1.0, cost_ratio=20.0)
    with pytest.raises(ValueError):
        review_queue(cases, limit=-1, order="expected_loss", ask_cost=1.0, cost_ratio=20.0)
    with pytest.raises(ValueError, match="finite"):
        review_queue(cases, order="expected_loss",
                     error_costs=[float("nan"), 1.0], ask_cost=1.0, cost_ratio=20.0)


def test_collapsed_confidence_range_and_numeric_labels():
    with pytest.raises(ValueError, match="outside"):
        from_label_scores([("spam", 90)], warn_truncation=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = from_label_scores(
            [[(10, 0.9), (20, 0.1)]], gold=[10], complete=True)
    assert result.labels == [[10, 20]]
    with pytest.raises(ValueError, match="flat row"):
        from_proba([0.9, 0.1], classes=["a", "b"])
    with pytest.raises(ValueError, match="not a string"):
        from_proba([[0.9, 0.1]], classes="ab")


def test_scalar_log_header_and_correct_spellings():
    parsed = from_scalar_log(
        [{" Score ": 0.9, "Correct": "1.0"},
         {" Score ": 0.2, "Correct": "0.0"}])
    assert [r["correct"] for r in parsed["rows"]] == [True, False]
