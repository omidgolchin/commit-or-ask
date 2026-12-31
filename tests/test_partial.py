"""Partial-use modes: value before gold/threshold/pipeline change."""
import csv
import json

import pytest

from commit_or_ask import (
    Gate,
    export_review_queue,
    flag_cases,
    from_jsonl,
    quick_report,
    read_logged_scores,
    review_queue,
    triage,
    uncertainty_curve,
    wrap_predict,
)
from commit_or_ask.cli import main as cli_main

CASES = [[3.0, 0.0, 0.0], [1.0, 0.9, 0.0], [0.5, 0.4, 0.3],
         [2.0, 0.0, 0.0], [0.1, 0.1, 0.1]]
LABELS = [["a", "b", "c"]] * len(CASES)


def test_triage_ranks_most_uncertain_first_no_gold():
    rows = triage(CASES, labels=LABELS)
    assert [r["index"] for r in rows] == [4, 2, 1, 3, 0]
    assert rows[0]["rank"] == 1
    assert rows[0]["question"]  # top-two question present
    assert triage(CASES, limit=2)[-1]["index"] == 2
    assert len(triage(CASES, share=0.4)) == 2
    with pytest.raises(ValueError):
        triage(CASES, limit=1, share=0.5)
    with pytest.raises(ValueError):
        triage([])


def test_flag_cases_below_and_share_with_basis():
    rows = flag_cases(CASES, below=0.1)
    assert [r["flag"] for r in rows] == [False, True, True,
                                         False, True]
    assert all("caller-stated" in r["flag_basis"] for r in rows)
    with pytest.raises(ValueError):
        flag_cases(CASES)  # no default cut: state the workload
    rows = flag_cases(CASES, share=0.2)
    assert sum(r["flag"] for r in rows) == 1
    assert rows[4]["flag"] is True
    assert "relative cut" in rows[0]["flag_basis"]
    assert rows[0]["flagged_share"] == pytest.approx(0.2)
    # Ties at boundary: all flagged, actual share reported.
    tied = [[1.0, 0.0]] * 4 + [[3.0, 0.0]]
    rows = flag_cases(tied, share=0.2)
    assert sum(r["flag"] for r in rows) == 4
    assert rows[0]["flagged_share"] == pytest.approx(0.8)
    assert not any(r["flag"] for r in flag_cases(CASES, share=0))
    with pytest.raises(ValueError):
        flag_cases(CASES, below=0.1, share=0.2)


def test_gate_flag_only():
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(CASES * 4, [0, 0, 0, 0, 0] * 4)
    out = gate.flag([0.1, 0.1, 0.1], labels=["a", "b", "c"])
    assert set(out) >= {"flag", "confidence", "threshold",
                        "question"}
    assert "no action taken" in out["flag_basis"]


def test_review_queue_and_exports(tmp_path):
    rows = review_queue(CASES, labels=LABELS, limit=3, ask_cost=1.0, cost_ratio=20.0)
    assert [r["index"] for r in rows] == [4, 2, 1]
    for name in ("q.csv", "q.jsonl", "q.md"):
        path = tmp_path / name
        review_queue(CASES, labels=LABELS, limit=3, out=str(path), ask_cost=1.0, cost_ratio=20.0)
        text = path.read_text()
        assert "confidence" in text
    with open(tmp_path / "q.csv") as fh:
        read = list(csv.DictReader(fh))
    assert read[0]["index"] == "4"
    assert json.loads(read[0]["scores"]) == CASES[4]
    lines = (tmp_path / "q.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["rank"] == 1
    with pytest.raises(ValueError):
        export_review_queue(rows, str(tmp_path / "q.txt"))


def test_uncertainty_curve_threshold_free():
    curve = uncertainty_curve(CASES * 20)
    assert curve["n"] == 100
    point = [p for p in curve["points"] if p["share"] == 0.2][0]
    assert point["flagged_share"] >= 0.2
    assert point["mean_confidence_flagged"] < \
        point["mean_confidence_unflagged"]
    assert curve["quantiles"][0.5] >= curve["quantiles"][0.05]
    assert "not calibrated" in curve["note"]


def test_quick_report_no_gold_never_invents_delta():
    text = quick_report(CASES, labels=LABELS, cost_ratio=20.0, answer_reliability=1.0)
    assert "no gold" in text
    assert "delta_L" not in text.split("Next step")[0]
    assert "Most uncertain" in text
    text = quick_report(CASES, gold=[0, None, None, None, None],
                        budget=0.1, cost_ratio=20.0, answer_reliability=1.0)
    assert "too few" in text and "budget" in text


def test_quick_report_with_gold_full_discipline():
    cases, gold = [], []
    for i in range(200):
        clear = i % 2 == 0
        cases.append([3.0, 0.0] if clear else [0.2, 0.1])
        gold.append(0 if clear or i % 4 == 1 else 1)
    text = quick_report(cases, gold=gold, budget=0.1, n_boot=10, cost_ratio=20.0, answer_reliability=1.0)
    assert "Calibration" in text and "delta_L" in text


def test_quick_report_sources(tmp_path):
    # top-k logs
    text = quick_report([[("a", 2.0), ("b", 1.9)],
                         [("a", 3.0), ("b", 0.0)]], cost_ratio=20.0, answer_reliability=1.0)
    assert "top-k" in text
    # CSV path with gold
    path = tmp_path / "log.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "candidate", "score", "gold",
                    "group"])
        for i in range(40):
            w.writerow([f"c{i}", "a", 2.0, "a", "g1"])
            w.writerow([f"c{i}", "b", 0.0, "a", "g1"])
    assert "Triage" in quick_report(str(path), cost_ratio=20.0, answer_reliability=1.0) or \
        "Commit-or-ask" in quick_report(str(path), cost_ratio=20.0, answer_reliability=1.0)
    out = tmp_path / "r.md"
    quick_report(CASES, out=str(out), cost_ratio=20.0, answer_reliability=1.0)
    assert out.read_text().startswith("# Triage")


def test_wrap_predict_unchanged_and_logs():
    sentinel = [2.0, 0.0, 0.0]
    wrapped = wrap_predict(lambda x: sentinel,
                           labels=["a", "b", "c"])
    assert wrapped("anything") is sentinel
    assert wrapped.summary()["n_logged"] == 1
    assert wrapped.records[0]["label"] == "a"
    assert wrapped.records[0]["flag"] is None  # none invented

    flagged = wrap_predict(lambda x: [0.1, 0.1], flag_below=0.5)
    flagged(1)
    assert flagged.records[0]["flag"] is True

    shapes = [
        lambda x: ("a", [2.0, 0.0]),
        lambda x: {"a": 2.0, "b": 0.0},
        lambda x: [("a", 2.0), ("b", 0.0)],
        lambda x: {"scores": [2.0, 0.0], "labels": ["a", "b"]},
        lambda x: ([2.0, 0.0], ["a", "b"]),
    ]
    for fn in shapes:
        w = wrap_predict(fn)
        w(1)
        assert w.records[0]["label"] == "a", fn


def test_wrap_predict_sinks_round_trip(tmp_path):
    jsonl = tmp_path / "scores.jsonl"
    w = wrap_predict(lambda x: [2.0, 1.0], sink=str(jsonl),
                     labels=["a", "b"])
    w(1); w(2)
    cases, gold, labels, groups = from_jsonl(str(jsonl))
    assert cases == [[2.0, 1.0]] * 2 and gold == [None, None]

    csv_path = tmp_path / "scores.csv"
    w = wrap_predict(lambda x: [2.0, 1.0], sink=str(csv_path),
                     labels=["a", "b"])
    w(1); w(2)
    cases, gold, labels, groups = read_logged_scores(str(csv_path))
    assert len(cases) == 2 and gold == [None, None]

    seen = []
    w = wrap_predict(lambda x: [1.0, 0.0], sink=seen.append)
    w(1)
    assert len(seen) == 1 and len(w.records) == 1
    with pytest.raises(ValueError):
        wrap_predict(lambda x: [1.0, 0.0], sink="x.txt")


def test_wrap_predict_logging_failure_never_breaks_pipeline():
    def bad_sink(record):
        raise RuntimeError("disk full")
    w = wrap_predict(lambda x: [2.0, 0.0], sink=bad_sink)
    with pytest.warns(UserWarning):
        assert w(1) == [2.0, 0.0]
    assert w.log_errors == 1
    strict = wrap_predict(lambda x: "no scores here", strict=True)
    with pytest.raises(ValueError):
        strict(1)
    # predict's own exception propagates, not logged.
    def boom(x):
        raise KeyError("model down")
    w = wrap_predict(boom)
    with pytest.raises(KeyError):
        w(1)
    assert w.summary()["n_logged"] == 0


def test_cli_triage_curve_and_nogold_evaluate(tmp_path, capsys):
    path = tmp_path / "log.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "candidate", "score", "gold",
                    "group"])
        for i in range(6):
            w.writerow([f"c{i}", "a", 1.0 + i * 0.1, "", ""])
            w.writerow([f"c{i}", "b", 1.0, "", ""])
    assert cli_main(["triage", str(path), "--limit", "2"]) == 0
    assert "Review queue" in capsys.readouterr().out
    out = tmp_path / "q.csv"
    assert cli_main(["triage", str(path), "--share", "0.5",
                     "--out", str(out)]) == 0
    assert out.exists()
    assert cli_main(["curve", str(path)]) == 0
    assert "threshold-free" in capsys.readouterr().out
    # evaluate with no gold degrades to triage, does not fail.
    assert cli_main(["evaluate", str(path), "--illustrative-prices"]) == 0
    assert "no gold" in capsys.readouterr().out


def test_review_queue_audit_slice_and_caveat_travels(tmp_path):
    rows = review_queue(CASES, labels=LABELS, limit=2, audit=2,
                        seed=1, ask_cost=1.0, cost_ratio=20.0)
    assert [r["slice"] for r in rows] == ["uncertain"] * 2 + \
        ["audit"] * 2
    assert all("not an error probability" in r["caveat"]
               for r in rows)
    out = tmp_path / "q.csv"
    review_queue(CASES, labels=LABELS, limit=2, audit=1,
                 out=str(out), ask_cost=1.0, cost_ratio=20.0)
    text = out.read_text()
    assert "caveat" in text and "audit" in text


def test_wrap_predict_keep_records_false(tmp_path):
    path = tmp_path / "s.jsonl"
    w = wrap_predict(lambda x: [2.0, 0.0], sink=str(path),
                     keep_records=False)
    w(1); w(2)
    assert w.records == []
    assert w.summary()["n_logged"] == 2
    assert len(path.read_text().splitlines()) == 2
