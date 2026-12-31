"""Real-data fixes (2026-12-22): BANKING77 / AG News / FEVER reports.

Each test names the defect it guards. Performance tests assert
the algorithmic shape (rank AUROC equals pairwise on ties;
threshold sweeps equal brute force), not wall-clock, so they
cannot flake on a throttled machine.
"""
import csv
import json
import math
import random
import warnings

import pytest

from commit_or_ask import (
    KNOWN_WRONG,
    EscalationGate,
    Gate,
    apply_temperature,
    auroc,
    build_report,
    check_scores,
    compare_signals,
    evaluate,
    fit_temperature,
    flag_cases,
    from_dataframe,
    from_jsonl,
    from_predict_proba,
    from_topk,
    grouped_split,
    markdown_report,
    quick_report,
    read_logged_scores,
    review_queue,
    signals,
    triage,
    write_logged_scores,
)
from commit_or_ask.cli import main as cli_main
from commit_or_ask.gate import _auroc_rows, _best_threshold_rows


def make_cases(n, seed=0, k=4, spread=1.0):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        g = rng.randrange(k)
        scores = [rng.gauss(0, spread) for _ in range(k)]
        scores[g] += 1.2
        cases.append(scores)
        gold.append(g)
    return cases, gold


# -- 1. performance: rank AUROC + sweeps equal brute force ---------------

def test_rank_auroc_matches_pairwise_with_ties():
    rng = random.Random(1)
    rows = [(rng.choice([0.1, 0.2, 0.2, 0.5, 0.9]),
             rng.random() < 0.6) for _ in range(300)]
    wrong = [c for c, ok in rows if not ok]
    right = [c for c, ok in rows if ok]
    pairwise = sum(1.0 if w < r else 0.5 if w == r else 0.0
                   for w in wrong for r in right) \
        / (len(wrong) * len(right))
    assert _auroc_rows(rows) == pytest.approx(pairwise)
    assert _auroc_rows([(0.1, True), (0.2, True)]) is None


def test_threshold_sweep_matches_brute_force():
    rng = random.Random(2)
    rows = [(rng.choice([0.1, 0.3, 0.3, 0.7, 0.99]),
             rng.random() < 0.7) for _ in range(200)]
    for ratio, reliability in [(5, 1.0), (20, 1.0), (100, 0.8)]:
        ask = 1.0 + (1 - reliability) * ratio
        candidates = sorted(set(c for c, _ in rows))
        candidates = [candidates[0] - 1e-9] + candidates \
            + [float("inf")]
        best_t, best_loss = None, None
        for t in candidates:
            loss = sum(ask if c < t else (0.0 if ok else ratio)
                       for c, ok in rows) / len(rows)
            if best_loss is None or loss < best_loss - 1e-12:
                best_t, best_loss = t, loss
        assert _best_threshold_rows(rows, ratio, reliability) \
            == best_t


def test_fit_evaluate_compare_at_scale_shape():
    cal_c, cal_g = make_cases(800, seed=3)
    test_c, test_g = make_cases(800, seed=4)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(
        cal_c, cal_g, cost_ratios=[5, 20, 100], ask_budget=0.1,
        selective_risk_ceiling=0.05, wrong_commit_ceiling=0.02)
    result = evaluate(gate, test_c, test_g, n_boot=200,
                      threshold_names=list(gate.named_thresholds))
    assert result["auroc"] == pytest.approx(
        auroc(gate, test_c, test_g))
    compared = compare_signals(cal_c, cal_g, test_c, test_g,
                               n_boot=100, cost_ratio=20.0, answer_reliability=1.0)
    assert compared["signals"]["margin"]["auroc_ci"] is not None


def test_grouped_split_many_groups_fast_shape_and_names():
    n = 2000
    cases = [[1.0, 0.0]] * n
    gold = [0] * n
    groups = ["g%d" % (i % 1840) for i in range(n)]
    split = grouped_split(cases, gold, groups, seed=0,
                          labels=["a", "b"],
                          case_ids=["c%d" % i for i in range(n)])
    assert split["calibration_share"] == pytest.approx(0.5,
                                                        abs=0.02)
    assert not (set(split["calibration_groups"])
                & set(split["test_groups"]))
    assert split["calibration"]["labels"][0] == ["a", "b"]
    assert split["calibration"]["case_ids"]


# -- 2. labels shape -------------------------------------------------------

CASES = [[3.0, 0.0, 0.0], [1.0, 0.9, 0.0], [0.5, 0.4, 0.3]]
FLAT = ["a", "b", "c"]


def test_flat_labels_broadcast_everywhere():
    assert triage(CASES, labels=FLAT)[0]["label"] in FLAT
    assert flag_cases(CASES, labels=FLAT, share=0.34)[0]["label"]
    rows = review_queue(CASES, labels=FLAT, limit=2, ask_cost=1.0, cost_ratio=20.0)
    assert all(r["labels"] == FLAT for r in rows)
    # Per-case shape still works, mixed with None.
    rows = triage(CASES, labels=[FLAT, None, FLAT])
    assert rows
    # Ambiguous n == n_candidates: scalars are flat, not per-case.
    rows = triage(CASES, labels=FLAT)
    assert all(r["question"].endswith("?") for r in rows)


def test_labels_error_hints_both_shapes():
    with pytest.raises(ValueError, match="flat shared"):
        triage(CASES, labels=["a", "b"])
    with pytest.raises(ValueError, match="per-case"):
        triage(CASES, labels=[FLAT, FLAT])
    with pytest.raises(ValueError, match="flat shared"):
        triage(CASES, labels="abc")


def test_quick_report_flat_labels_not_silently_ignored():
    cases, gold = make_cases(200, seed=5, k=3)
    text = quick_report(cases, gold=gold, labels=["x", "y", "z"],
                        n_boot=10, cost_ratio=20.0, answer_reliability=1.0)
    assert "Candidates: x, y, z" in text
    with pytest.raises(ValueError, match="flat shared"):
        quick_report(cases, gold=gold, labels=["x", "y"],
                     n_boot=10, cost_ratio=20.0, answer_reliability=1.0)
    text = quick_report(CASES, labels=FLAT, cost_ratio=20.0, answer_reliability=1.0)
    assert "a or b" in text or "b or c" in text or "a or c" in text


# -- 3. case_id preservation + review context ------------------------------

def test_case_ids_through_adapters(tmp_path):
    path = tmp_path / "log.csv"
    write_logged_scores(CASES, [0, 0, 1], FLAT, str(path),
                        case_ids=["id-1", "id-2", "id-3"],
                        groups=["g1", "g1", "g2"])
    result = read_logged_scores(str(path))
    cases, gold, labels, groups = result  # 4-tuple still unpacks
    assert result.case_ids == ["id-1", "id-2", "id-3"]
    assert gold == [0, 0, 1] and groups == ["g1", "g1", "g2"]

    result = from_jsonl([json.dumps(
        {"case_id": "j1", "scores": [2.0, 1.0],
         "labels": ["a", "b"], "gold": "a"})])
    assert result.case_ids == ["j1"]

    rows = [{"case_id": "d1", "candidate": "a", "score": 2.0,
             "gold": "a"},
            {"case_id": "d1", "candidate": "b", "score": 1.0,
             "gold": "a"}]
    assert from_dataframe(rows).case_ids == ["d1"]

    result = from_topk([[("a", 2.0), ("b", 1.0)]], gold=["a"],
                       case_ids=["t1"], complete=True)
    assert result.case_ids == ["t1"]

    class Est:
        classes_ = ["a", "b"]

        def predict_proba(self, X):
            return [[0.8, 0.2]] * len(X)

    result = from_predict_proba(Est(), [1, 2], gold=["a", "b"],
                                case_ids=["p1", "p2"])
    assert result.case_ids == ["p1", "p2"]


def test_cli_triage_queue_carries_case_id(tmp_path, capsys):
    path = tmp_path / "log.csv"
    cases, gold = make_cases(60, seed=6, k=3)
    write_logged_scores(cases, gold, FLAT, str(path),
                        case_ids=["case-%d" % i for i in range(60)])
    out = tmp_path / "queue.csv"
    assert cli_main(["triage", str(path), "--limit", "5",
                     "--out", str(out)]) == 0
    with open(out) as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(r["case_id"].startswith("case-")
                        for r in rows)


def test_review_queue_contexts_in_exports(tmp_path):
    contexts = ["claim one", {"claim": "two", "evidence": "e"},
                "claim three"]
    rows = review_queue(CASES, labels=FLAT, limit=3,
                        case_ids=["i1", "i2", "i3"],
                        contexts=contexts, ask_cost=1.0, cost_ratio=20.0)
    assert {r["context"] if isinstance(r["context"], str)
            else r["context"]["claim"] for r in rows}
    for name in ("q.csv", "q.jsonl", "q.md"):
        path = tmp_path / name
        review_queue(CASES, labels=FLAT, limit=3,
                     case_ids=["i1", "i2", "i3"],
                     contexts=contexts, out=str(path), ask_cost=1.0, cost_ratio=20.0)
        text = path.read_text()
        assert "claim" in text and "i1" in text or "i2" in text
    with pytest.raises(ValueError, match="contexts"):
        review_queue(CASES, contexts="one string", ask_cost=1.0, cost_ratio=20.0)


# -- 4. degeneracy warnings -------------------------------------------------

def test_priced_always_ask_flagged_and_warned():
    # Weak signal, high price: asking everything is cheapest.
    cases = [[0.1, 0.0], [0.0, 0.1]] * 50
    gold = [0, 0] * 50  # 50% error, margin tiny
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cases, gold)
    info = gate.threshold_info["cost_ratio=20"]
    assert info["always_ask"] is True
    assert info["ask_rate"] == 1.0
    assert "always-asking" in info["degeneracy"]
    assert any("asks on every" in str(w.message) for w in caught)
    result = evaluate(gate, cases, gold, n_boot=0)
    row = result["by_cost_ratio"][20.0]
    assert row["always_ask"] is True and row["degeneracy"]
    assert "Degenerate door" in markdown_report(result)


def test_escalation_dominated_tier_warns():
    cases, gold = make_cases(400, seed=7)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate = EscalationGate(cost_ratio=20.0, ask_price=1.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0).fit(cases, gold)  # defaults
    assert gate.dominated_tier == "escalate"
    assert gate.fit_rates["escalate"] == 0.0
    assert any("dominated" in str(w.message) for w in caught)
    result = gate.evaluate(cases, gold)
    assert result["dominated_tier"] == "escalate"
    assert result["degeneracy"]
    # Cheaper escalate flips domination onto ask.
    gate2 = EscalationGate(ask_price=5.0, escalate_price=1.0, cost_ratio=20.0, answer_reliability=1.0, escalate_reliability=1.0)
    assert gate2.dominated_tier == "ask"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate2.fit(cases, gold)
    assert gate2.fit_rates["ask"] == 0.0


# -- 5. markdown context type ------------------------------------------------

def test_markdown_context_string_is_one_block():
    cases, gold = make_cases(200, seed=8)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    result = evaluate(gate, cases, gold, n_boot=0)
    text = markdown_report(result, context="one line of context")
    assert "one line of context" in text
    assert "\no\nn\ne\n" not in text
    text = markdown_report(result, context=["line one", "line two"])
    assert "line one\nline two" in text
    with pytest.raises(TypeError, match="context"):
        markdown_report(result, context=42)
    with pytest.raises(TypeError, match="context"):
        markdown_report(result, context=["ok", 42])


# -- 6. report honesty --------------------------------------------------------

def test_grouped_bootstrap_unit_and_n_groups_in_markdown():
    cases, gold = make_cases(400, seed=9)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    groups = ["topic-%d" % (i % 4) for i in range(400)]
    text = build_report(gate, cases, gold, groups=groups,
                        n_boot=50)
    assert "whole groups" in text and "4 groups" in text
    assert "few clusters" in text
    assert "priced at cost ratio 20" in text  # per-group price
    text = build_report(gate, cases, gold, n_boot=50)
    assert "single cases" in text


def test_adaptive_threshold_precision():
    # Distinct tiny cuts must not render identically (AG News).
    result = {
        "n": 100, "n_total": 100, "n_unknown_excluded": 0,
        "n_known_wrong": 0, "error_rate_always_commit": 0.15,
        "auroc": 0.8, "answer_reliability": 1.0,
        "bootstrap": {"n_boot": 0, "unit": "case",
                      "n_groups": None,
                      "single_group_fallback": False},
        "by_cost_ratio": {
            5.0: {"threshold": 0.00079, "asks_per_100": 10.0,
                  "wrong_commits_per_100": 5.0,
                  "selective_risk": 0.05, "gate_loss": 0.5,
                  "always_commit_loss": 0.75,
                  "random_gate_loss": 0.7, "delta_L": -0.25,
                  "delta_L_ci": None},
            20.0: {"threshold": 0.00145, "asks_per_100": 20.0,
                   "wrong_commits_per_100": 2.0,
                   "selective_risk": 0.02, "gate_loss": 0.4,
                   "always_commit_loss": 3.0,
                   "random_gate_loss": 2.0, "delta_L": -2.6,
                   "delta_L_ci": None},
        },
        "by_threshold": {},
    }
    text = markdown_report(result)
    assert "0.00079" in text and "0.00145" in text


# -- 7. grouped split warning in CLI/quick ------------------------------------

def test_cli_grouped_split_warns_and_names_groups(tmp_path, capsys):
    cases, gold = make_cases(200, seed=10, k=3)
    path = tmp_path / "log.csv"
    write_logged_scores(
        cases, gold, FLAT, str(path),
        groups=["World", "Sports", "Business", "SciTech"] * 50)
    assert cli_main(["evaluate", str(path), "--cost-ratio", "20", "--answer-reliability", "1", "--n-boot", "10"]) == 0
    captured = capsys.readouterr()
    assert "split unit" in captured.err
    assert "split unit" in captured.out
    assert "Calibration groups" in captured.out
    assert "Test groups" in captured.out


def test_quick_report_grouped_split_warns_and_names():
    cases, gold = make_cases(200, seed=11, k=3)
    groups = ["short", "long"] * 100
    text = quick_report(cases, gold=gold, groups=groups,
                        labels=FLAT, n_boot=10, cost_ratio=20.0, answer_reliability=1.0)
    assert "WARNING: group is the split unit" in text
    assert "Calibration groups (1):" in text
    assert "Test groups (1):" in text


# -- 8. saturation by margin share; from_topk complete -------------------------

def test_check_scores_margin_share_saturation():
    # FEVER shape: max range < 50, but >10% margins > 0.99.
    cases = [[12.0, 0.0, 0.0]] * 30 + [[1.0, 0.5, 0.0]] * 70
    codes = [n["code"] for n in check_scores(cases)]
    assert "score_scale_saturated" in codes
    note = [n for n in check_scores(cases)
            if n["code"] == "score_scale_saturated"][0]
    assert "margin > 0.99" in note["message"]
    assert "fit_temperature" in note["message"]
    # Clean spread: no saturation note.
    cases, gold = make_cases(200, seed=12)
    codes = [n["code"] for n in check_scores(cases, gold)]
    assert "score_scale_saturated" not in codes


def test_from_topk_complete_suppresses_truncation_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from_topk([[("a", 2.0), ("b", 1.0), ("c", 0.0)]],
                  gold=["a"], complete=True)
    assert not caught
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from_topk([[("a", 2.0), ("b", 1.0)]], gold=["a"])
    assert caught


# -- A. temperature -------------------------------------------------------------

def test_fit_and_apply_temperature():
    # Overconfident scores: gold often not the saturated winner.
    rng = random.Random(13)
    cases, gold = [], []
    for _ in range(500):
        g = rng.randrange(3)
        scores = [rng.gauss(0, 6) for _ in range(3)]
        scores[g] += 4.0
        cases.append(scores)
        gold.append(g)
    fit = fit_temperature(cases, gold)
    assert fit["temperature"] > 1.0
    assert fit["nll"] < fit["nll_at_1"]
    scaled = apply_temperature(cases, fit["temperature"])
    assert scaled[0][0] == pytest.approx(
        cases[0][0] / fit["temperature"])
    # Top candidate unchanged by scaling.
    for before, after in zip(cases, scaled):
        assert signals(before)["choice"] \
            == signals(after)["choice"]
    with pytest.raises(ValueError):
        fit_temperature(cases, [None] * len(cases))
    with pytest.raises(ValueError, match="list of score lists"):
        apply_temperature([1.0, 2.0], 2.0)
    assert fit["at_grid_boundary"] is False


def test_fit_temperature_extends_past_grid_boundary():
    # Cosine-scale scores: the NLL optimum sits far below the
    # default grid's 0.05 floor. It must be found, not silently
    # returned as the boundary value.
    rng = random.Random(0)
    cases, gold = [], []
    for _ in range(800):
        g = rng.randrange(4)
        scores = [rng.gauss(0, 0.02) for _ in range(4)]
        scores[g] += 0.03
        cases.append(scores)
        gold.append(g)
    fit = fit_temperature(cases, gold)
    assert fit["temperature"] < 0.05
    assert fit["at_grid_boundary"] is False
    # A user-supplied grid is respected, but a boundary optimum
    # on it is flagged and warned about, not passed off as optimal.
    with pytest.warns(UserWarning, match="grid boundary"):
        bounded = fit_temperature(cases, gold,
                                  temperatures=[0.5, 1.0, 2.0])
    assert bounded["temperature"] == 0.5
    assert bounded["at_grid_boundary"] is True


# -- B. write_logged_scores ------------------------------------------------------

def test_write_logged_scores_roundtrip_and_topk(tmp_path):
    cases = [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0],
             [2.0, 1.0, 0.0]]
    gold = [0, 1, KNOWN_WRONG, None]
    path = tmp_path / "log.csv"
    write_logged_scores(cases, gold, FLAT, str(path),
                        groups=["g", "g", "h", "h"],
                        case_ids=["a", "b", "c", "d"])
    result = read_logged_scores(str(path))
    assert result.cases == cases
    assert result.gold == gold
    assert result.labels == [FLAT] * 4
    assert result.case_ids == ["a", "b", "c", "d"]

    # top_k: gold outside the logged top-2 reads back KNOWN_WRONG.
    path2 = tmp_path / "topk.csv"
    write_logged_scores([[3.0, 2.0, 1.0]], [2], FLAT, str(path2),
                        top_k=2)
    result = read_logged_scores(str(path2))
    assert result.gold == [KNOWN_WRONG]
    assert result.labels == [["a", "b"]]

    # JSONL round-trips through from_jsonl.
    path3 = tmp_path / "log.jsonl"
    write_logged_scores(cases, gold, FLAT, str(path3),
                        case_ids=["a", "b", "c", "d"])
    result = from_jsonl(str(path3))
    assert result.cases == cases and result.gold == gold
    assert result.case_ids == ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="top_k"):
        write_logged_scores(cases, gold, FLAT, str(path), top_k=1)


# -- C. score_type="scores" --------------------------------------------------------

def test_scores_type_raw_margin_no_probability_warning():
    cosines = [[0.30, 0.28, 0.10], [0.05, 0.20, 0.01]] * 30
    gold = [0, 1] * 30
    sig = signals(cosines[0], score_type="scores")
    assert sig["margin"] == pytest.approx(0.02)
    assert sig["top1"] == pytest.approx(0.30)
    notes = check_scores(cosines, gold, score_type="scores")
    assert notes == []
    # Same data as logits warns (the AG News false positive).
    codes = [n["code"] for n in check_scores(cosines, gold)]
    assert "looks_like_probabilities" in codes
    gate = Gate(score_type="scores", cost_ratio=20, answer_reliability=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate.fit(cosines, gold)
    assert not [w for w in caught
                if "probabilities" in str(w.message)]
    assert gate.threshold < 1.0  # raw cosine-gap units


# -- D. answer-reliability sensitivity ----------------------------------------------

def test_reliability_sensitivity_rows():
    cases, gold = make_cases(400, seed=14)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cases, gold)
    result = evaluate(gate, cases, gold, n_boot=0)
    rows = result["reliability_sensitivity"]
    assert [r["answer_reliability"] for r in rows] == [1.0, 0.9, 0.8]
    # Less reliable answers can only shrink the saving here.
    assert rows[0]["delta_L"] <= rows[1]["delta_L"] \
        <= rows[2]["delta_L"]
    text = markdown_report(result)
    assert "Answer-reliability sensitivity" in text
    result = evaluate(gate, cases, gold, n_boot=0,
                      reliability_sensitivity=None)
    assert result["reliability_sensitivity"] == []
    result = evaluate(gate, cases, gold, n_boot=0,
                      reliability_sensitivity=(1.0, 0.5))
    assert [r["answer_reliability"]
            for r in result["reliability_sensitivity"]] == [1.0, 0.5]
