"""Tests for the 0.3.0 friction-lifters: adapters, CLI, report,
grouped split, partial gold, label-next, cost worksheet."""

import json
import random

import pytest

from commit_or_ask import (
    KNOWN_WRONG,
    Gate,
    build_report,
    cost_worksheet,
    evaluate,
    from_dataframe,
    from_jsonl,
    from_predict_proba,
    from_topk,
    grouped_split,
    markdown_report,
    rank_label_next,
    read_logged_scores,
)
from commit_or_ask.cli import main as cli_main


def make_cases(n, seed=0, clear_share=0.7):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        correct = rng.randrange(6)
        boost = 2.4 if rng.random() < clear_share else 0.5
        scores = [rng.gauss(0, 1) for _ in range(6)]
        scores[correct] += boost
        cases.append(scores)
        gold.append(correct)
    return cases, gold


# -- adapters ---------------------------------------------------------------


def test_from_topk_shapes_and_partial_gold():
    logs = [
        [("wrench", 2.4), ("hammer", 0.3)],
        {"hammer": 1.9, "wrench": 0.2},
        [{"label": "saw", "score": 0.1}, {"candidate": "drill",
                                          "prob": 0.9}],
        [("wrench", 0.4), ("hammer", 0.5)],
    ]
    cases, gold, labels, groups = from_topk(
        logs, gold=["wrench", "hammer", "pliers", None],
        groups=["a", "a", "b", "b"])
    assert cases[0] == [2.4, 0.3]
    assert gold[0] == 0 and gold[1] == 0
    # Gold label absent from top-k: top pick known wrong.
    assert gold[2] == KNOWN_WRONG
    assert gold[3] is None
    assert labels[2] == ["saw", "drill"]
    assert groups == ["a", "a", "b", "b"]
    with pytest.raises(ValueError):
        from_topk([[("only", 1.0)]])


def test_from_jsonl_flexible_keys(tmp_path):
    lines = [
        json.dumps({"candidates": [{"label": "a", "score": 2.0},
                                   {"label": "b", "score": 0.1}],
                    "gold": "a", "group": "g1"}),
        json.dumps({"topk": [["a", 0.2], ["b", 1.8]],
                    "answer": "b"}),
        json.dumps({"scores": [0.1, 0.9], "labels": ["a", "b"],
                    "correct": "!wrong"}),
        json.dumps({"candidates": {"a": 3.0, "b": 0.0}}),
        "",
    ]
    cases, gold, labels, groups = from_jsonl(lines)
    assert gold == [0, 1, KNOWN_WRONG, None]
    assert groups[0] == "g1"
    path = tmp_path / "logs.jsonl"
    path.write_text("\n".join(lines))
    assert from_jsonl(str(path))[1] == gold
    with pytest.raises(ValueError):
        from_jsonl([json.dumps({"nope": 1})])


def test_from_dataframe_duck_typed():
    rows = [
        {"case_id": "c1", "candidate": "wrench", "score": 2.1,
         "gold": "wrench", "group": "g1"},
        {"case_id": "c1", "candidate": "hammer", "score": 0.3,
         "gold": "wrench", "group": "g1"},
        {"case_id": "c2", "candidate": "wrench", "score": 0.2,
         "gold": "!wrong", "group": "g2"},
        {"case_id": "c2", "candidate": "hammer", "score": 1.9,
         "gold": "!wrong", "group": "g2"},
    ]

    class FakeFrame:
        columns = ["case_id", "candidate", "score", "gold", "group"]

        def to_dict(self, orient):
            assert orient == "records"
            return rows

    for frame in (FakeFrame(), rows):
        cases, gold, labels, groups = from_dataframe(frame)
        assert cases == [[2.1, 0.3], [0.2, 1.9]]
        assert gold == [0, KNOWN_WRONG]
        assert groups == ["g1", "g2"]

    class ColumnFrame:
        columns = ["case", "cand", "s"]

        def __getitem__(self, name):
            return {"case": ["x", "x"], "cand": ["a", "b"],
                    "s": [1.0, 0.0]}[name]

    cases, gold, labels, groups = from_dataframe(
        ColumnFrame(), case="case", candidate="cand", score="s")
    assert cases == [[1.0, 0.0]] and gold == [None]


def test_from_predict_proba_duck_typed():
    class FakeEstimator:
        classes_ = ["billing", "login", "shipping"]

        def predict_proba(self, X):
            return [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1],
                    [0.3, 0.3, 0.4]]

    cases, gold, labels, groups = from_predict_proba(
        FakeEstimator(), X=[1, 2, 3],
        gold=["billing", "shipping", None])
    assert cases[0] == [0.8, 0.1, 0.1]
    assert gold == [0, 2, None]
    assert labels[0] == ["billing", "login", "shipping"]
    gate = Gate(score_type="probabilities", cost_ratio=20.0, answer_reliability=1.0).fit(cases * 20,
                                                [0, 2, 2] * 20)
    assert gate.decide([0.9, 0.05, 0.05]).action == "commit"
    with pytest.raises(ValueError):
        from_predict_proba(object(), X=[1])


# -- grouped split ------------------------------------------------------------


def test_grouped_split_no_leakage():
    cases, gold = make_cases(800, seed=40)
    groups = ["family-%d" % (i % 10) for i in range(800)]
    split = grouped_split(cases, gold, groups, calibration_share=0.5,
                          seed=0, labels=[list(range(6))] * 800)
    cal, test = split["calibration"], split["test"]
    assert not set(cal["groups"]) & set(test["groups"])
    assert len(cal["cases"]) + len(test["cases"]) == 800
    assert 0.3 <= split["calibration_share"] <= 0.7
    assert cal["labels"] and test["labels"]
    # Same seed, same split.
    again = grouped_split(cases, gold, groups, seed=0)
    assert again["calibration"]["indices"] == cal["indices"]
    with pytest.raises(ValueError):
        grouped_split(cases, gold, ["one"] * 800)


# -- partial gold ---------------------------------------------------------------


def test_partial_gold_fit_and_evaluate():
    cal_cases, cal_gold = make_cases(1000, seed=41)
    test_cases, test_gold = make_cases(1000, seed=42)
    # Mark some gold unknown, some known-wrong where top pick is wrong.
    for i in range(0, 1000, 10):
        cal_gold[i] = None
    for i in range(5, 1000, 10):
        top = max(range(6), key=lambda j: cal_cases[i][j])
        if top != cal_gold[i]:
            cal_gold[i] = KNOWN_WRONG
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold)
    assert gate.fit_info["n_unknown_excluded"] == 100
    assert gate.fit_info["n_known_wrong"] > 0
    assert gate.fit_info["n_known"] == 900

    for i in range(0, 1000, 10):
        test_gold[i] = None
    result = evaluate(gate, test_cases, test_gold, cost_ratios=[20],
                      n_boot=100)
    assert result["n"] == 900
    assert result["n_total"] == 1000
    assert result["n_unknown_excluded"] == 100
    assert result["by_cost_ratio"][20.0]["delta_L"] < 0
    with pytest.raises(ValueError):
        Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cal_cases[:10], [None] * 10)


def test_partial_gold_csv_marker(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text(
        "case_id,candidate,score,gold,group\n"
        "c1,wrench,2.1,!wrong,g1\n"
        "c1,hammer,0.3,!wrong,g1\n"
        "c2,wrench,0.2,,g1\n"
        "c2,hammer,1.9,,g1\n")
    cases, gold, labels, groups = read_logged_scores(str(path))
    assert gold == [KNOWN_WRONG, None]


# -- label-next -----------------------------------------------------------------


def test_rank_label_next_near_threshold_first():
    cal_cases, cal_gold = make_cases(1000, seed=43)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold)
    pool, _ = make_cases(300, seed=44)
    ranked = rank_label_next(gate, pool, limit=10)
    assert len(ranked) == 10
    values = [row["value"] for row in ranked]
    assert values == sorted(values, reverse=True)
    # Top-ranked case is closer to the threshold than the median case.
    all_ranked = rank_label_next(gate, pool)
    assert (all_ranked[0]["distance_to_threshold"]
            <= all_ranked[len(all_ranked) // 2]
            ["distance_to_threshold"])
    with_labels = rank_label_next(gate, pool[:5],
                                  labels=[list("abcdef")] * 5)
    assert " or " in with_labels[0]["question"]
    # Unfitted gate: most unsure first.
    unsure_first = rank_label_next(Gate(cost_ratio=20.0, answer_reliability=1.0), [[5.0, 0.0], [0.1, 0.1]])
    assert unsure_first[0]["index"] == 1


# -- cost worksheet ---------------------------------------------------------------


def test_cost_worksheet_minutes_and_sensitivity():
    sheet = cost_worksheet(wrong_commit_minutes=4.0,
                           ask_minutes=1.0 / 3.0)
    assert sheet["cost_ratio"] == pytest.approx(12.0)
    assert sheet["sensitivity"] is None

    cases, gold = make_cases(1000, seed=45)
    gate = Gate(cost_ratio=20, answer_reliability=1.0)
    sheet = cost_worksheet(4.0, 1.0 / 3.0, gate=gate,
                           cases=cases, gold=gold)
    table = sheet["sensitivity"]
    assert [row["cost_ratio"] for row in table] == \
        pytest.approx([3.0, 6.0, 12.0, 24.0, 48.0])
    asks = [row["asks_per_100"] for row in table]
    assert asks == sorted(asks)  # pricier wrong commits, more asks
    assert gate.threshold is None  # passed gate not mutated
    with pytest.raises(ValueError):
        cost_worksheet(0, 1.0)


# -- report -----------------------------------------------------------------------


def test_markdown_report_contents():
    cal_cases, cal_gold = make_cases(1000, seed=46)
    test_cases, test_gold = make_cases(1000, seed=47)
    groups = ["shift-a"] * 500 + ["shift-b"] * 500
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold,
                                   ask_budget=0.10)
    text = build_report(gate, test_cases, test_gold,
                        cost_ratios=(20.0,), groups=groups,
                        threshold_names=["ask_budget=0.1"],
                        title="Test report", n_boot=200)
    for fragment in ("# Test report", "delta_L", "asks /100",
                     "Risk-coverage curve", "Per group", "shift-a",
                     "Sample size", "Honest limits",
                     "ask_budget=0.1"):
        assert fragment in text
    result = evaluate(gate, test_cases, test_gold,
                      cost_ratios=[20], n_boot=0)
    assert "Gate vs always committing" in markdown_report(result)


# -- CLI ----------------------------------------------------------------------------


def _write_csv(path, n=400, seed=48):
    cases, gold = make_cases(n, seed=seed)
    lines = ["case_id,candidate,score,gold,group"]
    for i, (scores, g) in enumerate(zip(cases, gold)):
        for j, score in enumerate(scores):
            lines.append("c%d,cand%d,%.3f,cand%d,group-%d"
                         % (i, j, score, g, i % 4))
    path.write_text("\n".join(lines) + "\n")


def test_cli_evaluate_and_report(tmp_path, capsys):
    csv_path = tmp_path / "logged.csv"
    _write_csv(csv_path)
    assert cli_main(["evaluate", str(csv_path),
                     "--budget", "0.10", "--cost-ratio", "20", "--answer-reliability", "1", "--n-boot", "100"]) == 0
    out = capsys.readouterr().out
    assert "Commit-or-ask report" in out
    assert "ask_budget=0.1" in out
    assert "delta_L" in out

    assert cli_main(["evaluate", str(csv_path),
                     "--cost-ratio", "20", "--answer-reliability", "1", "--n-boot", "100"]) == 0
    assert "cost ratio 20" in capsys.readouterr().out

    assert cli_main(["evaluate", str(csv_path),
                     "--risk-ceiling", "0.05", "--cost-ratio", "20", "--answer-reliability", "1",
                     "--n-boot", "100"]) == 0
    assert "selective_risk<=0.05" in capsys.readouterr().out

    out_path = tmp_path / "report.md"
    assert cli_main(["report", str(csv_path), "--budget", "0.10", "--cost-ratio", "20", "--answer-reliability", "1",
                     "--out", str(out_path),
                     "--n-boot", "100"]) == 0
    assert "Honest limits" in out_path.read_text()

    jsonl_path = tmp_path / "logged.jsonl"
    cases, gold = make_cases(200, seed=49)
    jsonl_path.write_text("\n".join(
        json.dumps({"scores": scores, "gold": g,
                    "group": "g%d" % (i % 2)})
        for i, (scores, g) in enumerate(zip(cases, gold))))
    assert cli_main(["evaluate", str(jsonl_path), "--cost-ratio", "20", "--answer-reliability", "1",
                     "--n-boot", "50"]) == 0
    assert "delta_L" in capsys.readouterr().out


def test_single_group_bootstrap_not_degenerate():
    cal_cases, cal_gold = make_cases(500, seed=50)
    test_cases, test_gold = make_cases(500, seed=51)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cal_cases, cal_gold)
    result = evaluate(gate, test_cases, test_gold, cost_ratios=[20],
                      groups=["only"] * 500, n_boot=200)
    lo, hi = result["by_cost_ratio"][20.0]["delta_L_ci"]
    assert lo < hi
