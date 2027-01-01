"""Interop adapters: fake shapes of MAPIE/crepes/netcal/
alibi-detect/Evidently/modAL/SHAP/Ragas outputs, duck-typed.
No wrapped library is installed or imported."""
import warnings

import pytest

from commit_or_ask import Gate, review_queue
from commit_or_ask_labs import (
    active_learning_indices, apply_calibrator, attach_explanations,
    drift_verdict, from_conformal_pvalues, from_evaluation_scores,
    from_prediction_intervals, from_prediction_sets, from_rejection_mask,
    modal_query_strategy,
)

LABELS = ["cat", "dog", "fox"]


def test_mapie_3d_sets_alpha_index():
    # (n, classes, alphas) booleans, MAPIE predict 2nd output
    sets = [[[True, True], [False, True], [False, False]],
            [[False, False], [True, True], [True, False]]]
    out = from_prediction_sets(sets, LABELS, alpha_index=0,
                               gold=["cat", "fox"],
                               scores=[[0.7, 0.2, 0.1],
                                       [0.1, 0.5, 0.4]], cost_ratio=20.0)
    assert [r["action"] for r in out.rows] == ["commit", "ask"]
    assert out.rows[1]["question"] == "dog or fox?"
    assert out.summary["empirical_coverage"] == 1.0
    assert out.summary["ask_rate"] == 0.5
    assert len(out.set_cases) == 2
    out1 = from_prediction_sets(sets, LABELS, alpha_index=1, cost_ratio=20.0)
    assert out1.rows[0]["size"] == 2
    with pytest.raises(ValueError, match="alpha_index"):
        from_prediction_sets(sets, LABELS, alpha_index=5, cost_ratio=20.0)


def test_crepes_binary_and_label_sets():
    binary = [[1, 0, 0], [0, 0, 0], [1, 1, 0]]
    out = from_prediction_sets(binary, LABELS,
                               gold=[0, 1, 2], cost_ratio=10)
    assert [r["action"] for r in out.rows] == [
        "commit", "ask", "ask"]
    assert out.summary["empty_rate"] == pytest.approx(1 / 3)
    assert out.summary["empirical_coverage"] == pytest.approx(1 / 3)
    labelled = from_prediction_sets(
        [["cat"], ["dog", "fox"]], LABELS, cost_ratio=20.0)
    assert labelled.rows[1]["set"] == ["dog", "fox"]


def test_prediction_sets_validation():
    with pytest.raises(ValueError, match="duplicate"):
        from_prediction_sets([[1, 0]], ["a", "a"], cost_ratio=20.0)
    with pytest.raises(ValueError, match="not among labels"):
        from_prediction_sets([["zebra"]], LABELS, cost_ratio=20.0)


def test_conformal_pvalues_to_gate():
    result = from_conformal_pvalues(
        [[0.9, 0.05, 0.02], [0.4, 0.35, 0.3]], LABELS,
        gold=["cat", "dog"])
    cases, gold, labels, groups = result
    gate = Gate(score_type="scores", cost_ratio=5, answer_reliability=1.0)
    gate.fit(cases * 20, gold * 20)
    assert gate.decide(cases[0]).action in ("commit", "ask")
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        from_conformal_pvalues([[1.5, 0.1, 0.1]], LABELS)


class FakeNetcal:
    """netcal shape: transform(confidences) -> calibrated."""
    def transform(self, confidences):
        return [[min(1.0, c * 0.5 + 0.25) for c in row]
                for row in confidences]


def test_apply_calibrator_netcal_shape():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = apply_calibrator(
            [[0.9, 0.1], [0.6, 0.4]], FakeNetcal(),
            labels=["a", "b"], gold=["a", "b"])
    for row in out.cases:
        assert sum(row) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="from_predict_proba"):
        apply_calibrator([[0.9, 0.1]], object())
    with pytest.raises(ValueError, match="confidences"):
        apply_calibrator([[2.0, 0.1]], FakeNetcal())


def test_drift_verdict_alibi_and_evidently():
    v = drift_verdict({"meta": {}, "data": {
        "is_drift": 1, "p_val": [0.001], "threshold": 0.05}})
    assert v["drifted"] and v["source"] == "alibi-detect"
    assert "recalibrate" in v["next_step"]
    v = drift_verdict({"metrics": [{"value": {
        "dataset_drift": False, "drift_share": 0.1}}]})
    assert not v["drifted"] and v["source"] == "evidently"
    with pytest.raises(ValueError, match="no drift verdict"):
        drift_verdict({"metrics": []})


def test_active_learning_indices_and_modal_strategy():
    cases = [[0.99, 0.01], [0.55, 0.45], [0.8, 0.2]] * 10
    gold = [0, 0, 0] * 10
    gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
    gate.fit(cases, gold)
    indices, rows = active_learning_indices(gate, cases, 3)
    assert len(indices) == 3 and rows[0]["index"] == indices[0]

    class FakeClf:
        def predict_proba(self, X):
            return [[0.55, 0.45]] * len(X)
    strategy = modal_query_strategy(
        gate, lambda clf, X: clf.predict_proba(X))
    idx, picked = strategy(FakeClf(), ["x", "y", "z"],
                           n_instances=2)
    assert len(idx) == len(picked) == 2


def test_attach_explanations_shap_and_lime_shapes():
    rows = review_queue([[0.55, 0.45], [0.9, 0.1]],
                        labels=["a", "b"],
                        case_ids=["c1", "c2"], ask_cost=1.0, cost_ratio=20.0)
    out = attach_explanations(
        rows, {"c1": [0.1, -0.8, 0.3],
               "c2": [("age", 0.2), ("income", -0.5)]},
        feature_names=["age", "income", "debt"], top=2)
    by_id = {r["case_id"]: r for r in out}
    assert by_id["c1"]["explanation"][0][0] == "income"
    assert "income" in by_id["c1"]["explanation_text"]
    assert by_id["c2"]["explanation"][0][0] == "income"
    assert "explanation" not in rows[0]  # inputs unmutated


def test_prediction_intervals_straddle_asks():
    out = from_prediction_intervals(
        [(0.0, 1.0), (2.0, 3.0), (0.5, 2.5)], threshold=1.5,
        gold=[0.5, 0.5, 2.0], cost_ratio=10)
    assert [r["action"] for r in out.rows] == [
        "commit", "commit", "ask"]
    assert out.summary["empirical_coverage"] == pytest.approx(2 / 3)
    assert out.summary["loss_interval_rule"] == pytest.approx(
        (0 + 10 + 1) / 3)


def test_rejection_mask_priced():
    out = from_rejection_mask(
        [0.99, 0.6, 0.55], [False, True, False],
        choices=["a", "a", "a"], gold=["a", "b", "b"],
        cost_ratio=10)
    assert out.summary["ask_rate"] == pytest.approx(1 / 3)
    assert out.summary["loss_reject_rule"] == pytest.approx(
        (0 + 1 + 10) / 3)
    assert out.summary["loss_always_commit"] == pytest.approx(
        20 / 3)


def test_evaluation_scores_ragas_shape():
    records = [{"user_input": "q1", "faithfulness": 0.95,
                "human_ok": True},
               {"user_input": "q2", "faithfulness": 0.4,
                "human_ok": False}]
    out = from_evaluation_scores(
        records, "faithfulness", gold="human_ok",
        provenance="ragas faithfulness, judge X")
    assert out.cases[0] == [0.95, pytest.approx(0.05)]
    assert out.gold == [0, 1]
    assert out.groups == ["ragas faithfulness, judge X"] * 2
    with pytest.warns(UserWarning, match="provenance"):
        from_evaluation_scores(records, "faithfulness")
    with pytest.raises(ValueError, match="outside"):
        from_evaluation_scores(
            [{"faithfulness": 7}], "faithfulness",
            provenance="x")
