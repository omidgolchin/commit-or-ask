"""Cross-platform and cold-user regression tests (2026-12-22).

Windows/macOS failure modes simulated on any OS: uppercase file
extensions (Excel/Windows), UTF-16 and Windows-1252 CSV exports,
CRLF/BOM inputs, non-ASCII labels in reports, paths with spaces,
and the sequential entry point a README-only user hits first.
"""

import csv
import json
import os
import subprocess
import sys

import pytest

from commit_or_ask import (
    from_jsonl, quick_report, read_logged_scores, review_queue,
    wrap_predict, write_logged_scores,
)
from commit_or_ask_labs import (
    SequentialGate, evaluate_sequential, make_episode,
)
from commit_or_ask.cli import main as cli_main


def _write_log(path, n=30, encoding="utf-8", newline=""):
    with open(path, "w", newline=newline, encoding=encoding) as fh:
        writer = csv.writer(fh)
        writer.writerow(["case_id", "candidate", "score", "gold",
                         "group"])
        for i in range(n):
            for label, score in (("café", 2.0), ("hammer", 0.1)):
                writer.writerow(["case %d" % i, label, score,
                                 "café", "shift-ü"])
    return path


def test_uppercase_extensions_everywhere(tmp_path):
    jsonl = tmp_path / "log.JSONL"
    jsonl.write_text(
        "\n".join(json.dumps(
            {"case_id": "c%d" % i, "scores": [2, 0],
             "labels": ["a", "b"], "gold": "a"})
            for i in range(30)) + "\n", encoding="utf-8")
    assert cli_main(["evaluate", str(jsonl), "--cost-ratio", "20", "--answer-reliability", "1",
                     "--n-boot", "10"]) == 0
    assert "Commit-or-ask report" in quick_report(jsonl, n_boot=10, cost_ratio=20.0, answer_reliability=1.0)

    written = tmp_path / "w.JSONL"
    write_logged_scores([[2, 0]] * 3, [0] * 3, ["a", "b"], written)
    assert written.read_text(encoding="utf-8").startswith("{")

    for name in ("sink.CSV", "sink.JSONL"):
        sink = tmp_path / name
        predict = wrap_predict(lambda x: [2, 0], sink=str(sink),
                               labels=["a", "b"])
        assert predict(1) == [2, 0]
        assert sink.exists()


def test_excel_encodings_csv(tmp_path):
    utf16 = _write_log(tmp_path / "unicode.csv", encoding="utf-16")
    cases, gold, labels, groups = read_logged_scores(utf16)
    assert labels[0] == ["café", "hammer"]
    assert gold[0] == 0

    ansi = _write_log(tmp_path / "ansi.csv", encoding="cp1252")
    with pytest.warns(UserWarning, match="Windows-1252"):
        cases, gold, labels, groups = read_logged_scores(ansi)
    assert labels[0] == ["café", "hammer"]


def test_crlf_bom_and_spaces_in_paths(tmp_path):
    path = _write_log(tmp_path / "my log.CSV",
                      encoding="utf-8-sig")
    assert b"\r\n" in path.read_bytes()
    cases, gold, labels, groups = read_logged_scores(path)
    assert len(cases) == 30 and labels[0][0] == "café"

    out = tmp_path / "rep ort.md"
    assert cli_main(["report", str(path), "--out", str(out), "--cost-ratio", "20", "--answer-reliability", "1",
                     "--n-boot", "10"]) == 0
    raw = out.read_bytes()
    # Encoding must not crash on non-ASCII group names, and line
    # endings are deterministic LF on every platform.
    assert "shift-ü".encode("utf-8") in raw
    assert b"\r\n" not in raw
    raw.decode("utf-8")


def test_jsonl_bom_crlf_and_cp1252(tmp_path):
    path = tmp_path / "b.jsonl"
    path.write_bytes(
        b'\xef\xbb\xbf{"scores":[2,0],"labels":["a","b"],'
        b'"gold":"a"}\r\n'
        b'{"scores":[0,2],"labels":["a","b"],"gold":"b"}\r\n')
    assert from_jsonl(path)[1] == [0, 1]

    ansi = tmp_path / "ansi.jsonl"
    ansi.write_bytes(
        '{"scores":[2,0],"labels":["café","b"],'
        '"gold":"café"}\n'.encode("cp1252"))
    with pytest.warns(UserWarning, match="Windows-1252"):
        assert from_jsonl(ansi)[2] == [["café", "b"]]


def test_triage_missing_out_dir_names_output(tmp_path, capsys):
    path = _write_log(tmp_path / "log.csv")
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["triage", str(path), "--out",
                  str(tmp_path / "no dir" / "q.csv")])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "cannot write output" in err
    assert "input file not found" not in err


def test_python_dash_m_entry_point(tmp_path):
    path = _write_log(tmp_path / "log.csv")
    # PYTHONPATH=src so the test also passes in the
    # not-installed workflow (pyproject sets pythonpath for
    # pytest itself, but that does not reach subprocesses).
    env = dict(os.environ)
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    env["PYTHONPATH"] = os.path.abspath(src)
    proc = subprocess.run(
        [sys.executable, "-m", "commit_or_ask", "curve", str(path)],
        capture_output=True, text=True, encoding="utf-8", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "Uncertainty curve" in proc.stdout


def test_sequential_bad_episodes_teach_make_episode():
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0)
    with pytest.raises(TypeError, match="make_episode"):
        gate.fit([[([2.0, 0.0], 0)]] * 10)
    with pytest.raises(TypeError, match="make_episode"):
        gate.fit(None)
    episodes = [make_episode([[2.0, 0.1], [0.2, 0.9]],
                              golds=[0, 1]) for _ in range(30)]
    gate.fit(episodes, ask_budget=0.15)
    assert gate.decide_step([0.1, 0.2], remaining=1) in (
        "commit", "ask")
    with pytest.raises(TypeError, match="make_episode"):
        evaluate_sequential(gate, [[([2.0, 0.0], 0)]])


def test_review_queue_unicode_round_trip(tmp_path):
    out = tmp_path / "queue q.csv"
    rows = review_queue([[2.0, 0.0], [0.1, 0.0]],
                        labels=["café", "hammer"], out=out, ask_cost=1.0, cost_ratio=20.0)
    assert len(rows) == 2
    assert "café" in out.read_text(encoding="utf-8")
