"""Regression tests for the fresh-context checker defects.

Each test names the defect it guards: CLI cost-ratio dropping,
top-k truncation claims, adapter gold corruption, stale thresholds
after refit/mutation, validation gaps, ties/oracle/reliability
accounting, and the low-severity cleanups.
"""

import json
import random
import warnings
from pathlib import Path

import pytest

from commit_or_ask import (
    KNOWN_WRONG,
    EscalationGate,
    Gate,
    SequentialGate,
    ShadowGate,
    auroc,
    check_scores,
    compare_policies_simulated,
    compare_signals,
    cost_worksheet,
    evaluate,
    from_dataframe,
    from_jsonl,
    from_predict_proba,
    from_topk,
    group_report,
    grouped_split,
    latent_to_episodes,
    make_episode,
    make_latent_episodes,
    markdown_report,
    n_for_selective_risk,
    n_for_wrong_commit_reduction,
    rank_label_next,
    read_logged_scores,
    risk_coverage,
    shift_check,
)
from commit_or_ask.cli import main as cli_main


def make_cases(n, seed=0, clear_share=0.7):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        correct = rng.randrange(4)
        boost = 2.4 if rng.random() < clear_share else 0.5
        scores = [rng.gauss(0, 1) for _ in range(4)]
        scores[correct] += boost
        cases.append(scores)
        gold.append(correct)
    return cases, gold


class FakeNumpyInt:
    """Duck-typed numpy-integer stand-in (zero-dep test)."""

    def __init__(self, value):
        self._value = value

    def __index__(self):
        return self._value

    def __float__(self):
        return float(self._value)


# -- HIGH 1: CLI keeps the chosen cost ratio -------------------------------


def _write_csv(path, n=400, seed=48):
    cases, gold = make_cases(n, seed=seed)
    lines = ["case_id,candidate,score,gold,group"]
    for i, (scores, g) in enumerate(zip(cases, gold)):
        for j, score in enumerate(scores):
            lines.append("c%d,cand%d,%.3f,cand%d,group-%d"
                         % (i, j, score, g, i % 4))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_cli_chosen_cost_ratio_shown_and_prices_budget(tmp_path, capsys):
    csv_path = _write_csv(tmp_path / "logged.csv")
    assert cli_main(["evaluate", str(csv_path), "--cost-ratio", "7", "--answer-reliability", "1",
                     "--budget", "0.10", "--n-boot", "50"]) == 0
    out = capsys.readouterr().out
    # Chosen ratio row present, budget row priced at it, stated.
    assert "| cost ratio 7 |" in out
    assert "ask_budget=0.1 (priced at cost ratio 7)" in out
    assert "Budget/target rows are priced at cost ratio 7" in out
    # Context: calibration n, split, signal, score type; no raw path.
    assert "Calibration:" in out and "Signal: margin" in out
    assert "Score type: logits" in out
    assert str(csv_path) not in out
    assert out.startswith("# Commit-or-ask report\n")


def test_cli_doors_combine_and_clean_errors(tmp_path, capsys):
    csv_path = _write_csv(tmp_path / "logged.csv")
    # Budget + risk ceiling + wrong-commit ceiling + price together.
    assert cli_main(["evaluate", str(csv_path), "--budget", "0.10",
                     "--risk-ceiling", "0.05",
                     "--wrong-commit-ceiling", "0.05",
                     "--cost-ratio", "7", "--answer-reliability", "1", "--n-boot", "20"]) == 0
    out = capsys.readouterr().out
    for fragment in ("ask_budget=0.1", "selective_risk<=0.05",
                     "wrong_commit<=0.05", "| cost ratio 7 |"):
        assert fragment in out
    # Clean errors, no traceback: missing file, bad values.
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["evaluate", str(tmp_path / "nope.csv"), "--illustrative-prices"])
    assert excinfo.value.code == 2
    assert "not found" in capsys.readouterr().err
    for argv in (["evaluate", str(csv_path), "--cost-ratio", "-3"],
                 ["evaluate", str(csv_path), "--budget", "1.5"],
                 ["evaluate", str(csv_path), "--split", "1"],
                 ["evaluate", str(csv_path), "--n-boot", "-1"],
                 ["evaluate", str(csv_path),
                  "--answer-reliability", "2"]):
        with pytest.raises(SystemExit):
            cli_main(argv)
        capsys.readouterr()


# -- HIGH 2: top-k truncation ----------------------------------------------


def test_topk_warning_all_signals_and_inflation():
    for signal in ("margin", "top1", "entropy"):
        notes = check_scores([[2.0, 1.0, 0.0]], signal=signal, top_k=3)
        codes = [n["code"] for n in notes]
        assert any("top_k" in code for code in codes), signal
        message = " ".join(n["message"] for n in notes)
        assert "survive" not in message or "no signal" in message.lower()
    # The inflation is real: renormalised margin exceeds full margin.
    from commit_or_ask import signals
    probs_full = [0.5, 0.3, 0.2]
    margin_full = signals(probs_full, "probabilities")["margin"]
    margin_top2 = signals(probs_full[:2], "probabilities")["margin"]
    assert margin_top2 > margin_full


def test_topk_reachable_from_gate_fit_and_adapters_warn():
    cases, gold = make_cases(200, seed=1)
    gate = Gate(top_k=2, cost_ratio=20.0, answer_reliability=1.0)
    with pytest.warns(UserWarning, match="truncated"):
        gate.fit(cases, gold)
    assert any("top_k" in n["code"] for n in gate.warnings)
    gate2 = Gate(cost_ratio=20.0, answer_reliability=1.0)
    with pytest.warns(UserWarning, match="truncated"):
        gate2.fit(cases, gold, top_k=2)
    assert gate2.top_k == 2
    with pytest.warns(UserWarning, match="truncated"):
        from_topk([[("a", 2.0), ("b", 1.0)]], gold=["a"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_topk([[("a", 2.0), ("b", 1.0)]], gold=["a"],
                  warn_truncation=False)
    with pytest.warns(UserWarning, match="truncated"):
        from_jsonl([json.dumps({"topk": [["a", 2.0], ["b", 1.0]],
                                "gold": "a"})])


# -- HIGH 3: adapter gold corruption ----------------------------------------


def test_adapter_gold_nan_float_numpy_and_duplicates():
    nan = float("nan")
    cases, gold, labels, _ = from_topk(
        [[("a", 2.0), ("b", 1.0)]] * 4,
        gold=[nan, None, 1.0, FakeNumpyInt(0)],
        warn_truncation=False)
    assert gold == [None, None, 1, 0]
    with pytest.raises(ValueError):
        from_topk([[("a", 2.0), ("a", 1.0)]], gold=["a"],
                  warn_truncation=False)
    with pytest.raises(ValueError):  # out-of-range index gold
        from_topk([[("a", 2.0), ("b", 1.0)]], gold=[5],
                  warn_truncation=False)
    with pytest.raises(ValueError):  # non-integral float gold
        from_topk([[("a", 2.0), ("b", 1.0)]], gold=[0.5],
                  warn_truncation=False)
    # DataFrame: NaN gold on one row must not erase the label.
    rows = [
        {"case_id": "c1", "candidate": "a", "score": 2.0,
         "gold": "a", "group": "g"},
        {"case_id": "c1", "candidate": "b", "score": 1.0,
         "gold": nan, "group": nan},
    ]
    assert from_dataframe(rows)[1] == [0]
    rows[1]["gold"] = "b"
    with pytest.raises(ValueError, match="conflicting"):
        from_dataframe(rows)


def test_predict_proba_gold_not_in_classes_is_error():
    class Est:
        classes_ = ["x", "y"]

        def predict_proba(self, X):
            return [[0.8, 0.2], [0.3, 0.7]]

    with pytest.raises(ValueError, match="not among"):
        from_predict_proba(Est(), [1, 2], gold=["x", "zzz"])
    # NaN / float / numpy-int gold still accepted.
    _, gold, _, _ = from_predict_proba(
        Est(), [1, 2], gold=[float("nan"), FakeNumpyInt(1)])
    assert gold == [None, 1]
    with pytest.raises(ValueError):  # duplicate classes
        from_predict_proba(Est(), [1], labels=["x", "x"])


def test_gate_gold_validation():
    cases, gold = make_cases(100, seed=2)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, [float(g) for g in gold])  # integral floats
    assert gate.threshold is not None
    with pytest.raises(ValueError):
        Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, [99] * len(cases))
    with pytest.raises(ValueError):
        Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, ["cand0"] * len(cases))
    # NaN gold is unknown, not wrong.
    gold_nan = list(gold)
    gold_nan[:50] = [float("nan")] * 50
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold_nan)
    assert gate.fit_info["n_unknown_excluded"] == 50


# -- HIGH 4: refit clears, mutation invalidates -----------------------------


def test_refit_clears_stale_thresholds():
    cases, gold = make_cases(300, seed=3)
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cases, gold, cost_ratios=[5, 20],
                                   ask_budget=0.1)
    assert "ask_budget=0.1" in gate.named_thresholds
    gate.fit(cases, gold)  # no budget door this time
    assert gate.named_thresholds == {}
    assert set(gate.thresholds) == {20.0}
    with pytest.raises(RuntimeError):
        gate.decide(cases[0], threshold_name="ask_budget=0.1")
    # Failed refit leaves the gate unfitted, not stale.
    with pytest.raises(ValueError):
        gate.fit(cases, [None] * len(cases))
    assert gate.thresholds == {} and gate.threshold is None


def test_mutation_after_fit_invalidates():
    cases, gold = make_cases(300, seed=4)
    for attr, value in (("signal", "top1"), ("cost_ratio", 7.0),
                        ("score_type", "probabilities"),
                        ("answer_reliability", 0.8), ("top_k", 2)):
        gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
        setattr(gate, attr, value)
        assert gate.thresholds == {}, attr
        with pytest.raises(RuntimeError):
            gate.decide(cases[0])
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    gate.signal = "margin"  # same value: no invalidation
    assert gate.thresholds
    with pytest.raises(ValueError):
        gate.signal = "bogus"
    with pytest.raises(ValueError):
        gate.cost_ratio = float("nan")
    # Escalation and sequential gates behave the same way.
    esc = EscalationGate(cost_ratio=20.0, ask_price=1.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0).fit(cases, gold)
    esc.ask_price = 2.0
    assert esc.ask_threshold is None
    cal = latent_to_episodes(make_latent_episodes(100, seed=5))
    seq = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(cal)
    seq.propagation = 0.0
    assert seq.ask_budget is None and seq.estimated_thresholds == {}


# -- MEDIUM: ties, achieved rates, oracle, reliability ----------------------


def test_budget_ties_undershoot_surfaced():
    # Half the cases tie at one confidence: budget 0.4 cannot be
    # met by asking the tied group (that would be 0.5).
    cases = [[2.0, 0.0]] * 50 + [[0.1, 0.0]] * 50
    gold = [0] * 100
    gate = Gate(cost_ratio=20, answer_reliability=1.0).fit(cases, gold, ask_budget=0.4)
    info = gate.threshold_info["ask_budget=0.4"]
    assert info["achieved_ask_rate"] <= 0.4
    assert info["budget_undershoot"] == pytest.approx(
        0.4 - info["achieved_ask_rate"])
    assert info["feasible"] is True
    assert info["only_always_ask"] is False
    assert info["priced_at_cost_ratio"] == 20.0


def test_ceiling_only_always_ask_flagged():
    cases = [[0.1, 0.0], [0.0, 0.1]] * 50
    gold = [1, 0] * 50  # top pick always wrong
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold, wrong_commit_ceiling=0.0)
    info = gate.threshold_info["wrong_commit<=0"]
    assert info["only_always_ask"] is True
    assert info["achieved_ask_rate"] == 1.0
    assert info["feasible"] is True  # met, but only by always asking


def test_sequential_oracle_global_cap_and_achieved_rates():
    # 2-step episodes: per-episode rounding at 0.15 would give the
    # oracle zero asks; the global cap gives it the budget.
    def two_step(n, seed):
        rng = random.Random(seed)
        eps = []
        for _ in range(n):
            steps = []
            for _ in range(2):
                g = rng.randrange(3)
                scores = [rng.gauss(0, 1) for _ in range(3)]
                scores[g] += 0.8
                steps.append((scores, g))
            eps.append(make_episode([s for s, _ in steps],
                                    [g for _, g in steps]))
        return eps

    from commit_or_ask import evaluate_sequential
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(two_step(300, 7), ask_budget=0.15)
    result = evaluate_sequential(gate, two_step(300, 8), n_boot=20)
    oracle_rate = result["achieved_ask_rates"]["oracle"]
    assert 0.10 <= oracle_rate <= 0.15 + 1e-9
    assert "cap" in result["oracle_note"]
    assert set(result["achieved_ask_rates"]) == {
        "never_ask", "independent", "allocated", "estimated",
        "estimated_error", "oracle"}


def test_shadow_prevented_is_reliability_expectation():
    cases, gold = make_cases(400, seed=9)
    gate = Gate(cost_ratio=20, answer_reliability=0.5).fit(cases, gold)
    shadow = ShadowGate(gate)
    for i, scores in enumerate(cases):
        shadow.observe(scores, case_id=i)
    for i, g in enumerate(gold):
        shadow.record_outcome(g, case_id=i)
    summary = shadow.summary()
    assert summary["wrong_commits_prevented"] == pytest.approx(
        0.5 * summary["wrong_commits_prevented_count"])
    assert summary["answer_reliability"] == 0.5


def test_shadow_duplicate_none_and_deep_copy():
    cases, gold = make_cases(200, seed=10)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    shadow = ShadowGate(gate)
    shadow.observe(cases[0], case_id="a")
    with pytest.raises(ValueError, match="duplicate"):
        shadow.observe(cases[1], case_id="a")
    shadow.record_outcome(None, case_id="a")  # unknown, not an outcome
    summary = shadow.summary()
    assert summary["n_with_outcomes"] == 0
    assert summary["delta_L"] is None
    shadow.record_outcome(gold[0], case_id="a")
    log = shadow.log
    log[0]["gold"] = 99
    assert shadow.log[0]["gold"] == gold[0]


# -- MEDIUM: validation everywhere -------------------------------------------


def test_validation_prices_enums_and_lengths():
    cases, gold = make_cases(100, seed=11)
    for kwargs in ({"cost_ratio": 0}, {"cost_ratio": float("inf")},
                   {"cost_ratio": float("nan")},
                   {"signal": "bogus"}, {"score_type": "bogus"},
                   {"answer_reliability": 1.5}, {"top_k": 0}):
        with pytest.raises(ValueError):
            Gate(**kwargs)
    with pytest.raises(ValueError):
        EscalationGate(ask_price=-1, cost_ratio=20.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0)
    with pytest.raises(ValueError):
        EscalationGate(escalate_price=float("inf"), cost_ratio=20.0, ask_price=1.0, answer_reliability=1.0, escalate_reliability=1.0)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    with pytest.raises(ValueError):
        auroc(gate, cases, gold[:-1])
    with pytest.raises(ValueError):
        risk_coverage(gate, cases[:-1], gold)
    with pytest.raises(ValueError):
        shift_check(gate, cases, gold[:-1], cases, gold)
    with pytest.raises(ValueError):
        EscalationGate(cost_ratio=20.0, ask_price=1.0, escalate_price=5.0, answer_reliability=1.0, escalate_reliability=1.0).fit(cases, gold).evaluate(cases, gold[:-1])
    with pytest.raises(ValueError):
        compare_signals(cases, gold[:-1], cases, gold, cost_ratio=20.0, answer_reliability=1.0)
    with pytest.raises(ValueError):
        make_episode([[2.0, 0.0], [1.0, 0.0]], golds=[0])
    with pytest.raises(ValueError):
        evaluate(gate, cases, gold, cost_ratios=[float("nan")])
    with pytest.raises(ValueError):
        evaluate(gate, cases, gold, n_boot=-1)
    with pytest.raises(ValueError):
        compare_signals(cases, gold, cases, gold, n_boot=-5, cost_ratio=20.0, answer_reliability=1.0)
    # n_boot=0 is the documented "no interval" switch.
    result = evaluate(gate, cases, gold, cost_ratios=[20], n_boot=0)
    assert result["by_cost_ratio"][20.0]["delta_L_ci"] is None


def test_check_scores_nan_negative_per_case_scale_and_row():
    notes = check_scores([[float("nan"), 1.0], [2.0, 1.0]])
    assert "non_finite_scores" in [n["code"] for n in notes]
    notes = check_scores([[-0.2, 0.9]], score_type="probabilities")
    assert "negative_probabilities" in [n["code"] for n in notes]
    # First row sums to 1, second does not: message names case 1.
    notes = check_scores([[0.6, 0.4], [0.6, 0.6]],
                         score_type="probabilities")
    note = next(n for n in notes
                if n["code"] == "probabilities_not_summing")
    assert "case 1" in note["message"] and "1.200" in note["message"]
    # Per-case scale: large offsets between cases are fine.
    notes = check_scores([[100.0, 99.0], [-100.0, -101.0]])
    assert "score_scale_saturated" not in [n["code"] for n in notes]
    notes = check_scores([[100.0, 0.0]])
    assert "score_scale_saturated" in [n["code"] for n in notes]
    with pytest.raises(ValueError):
        check_scores([[2.0, 1.0]], gold=[0, 1])
    with pytest.raises(ValueError):
        check_scores([[2.0, 1.0]], signal="bogus")


def test_bootstrap_single_group_fallback_flagged():
    cal_c, cal_g = make_cases(300, seed=12)
    test_c, test_g = make_cases(300, seed=13)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cal_c, cal_g)
    result = evaluate(gate, test_c, test_g, cost_ratios=[20],
                      groups=["only"] * 300, n_boot=50)
    assert result["bootstrap"]["single_group_fallback"] is True
    assert result["bootstrap"]["unit"] == "case"
    assert "single" in markdown_report(result).lower()
    result = evaluate(gate, test_c, test_g, cost_ratios=[20],
                      groups=["a", "b"] * 150, n_boot=50)
    assert result["bootstrap"]["single_group_fallback"] is False
    assert result["bootstrap"]["unit"] == "group"


def test_group_report_includes_all_unknown_group():
    cases, gold = make_cases(200, seed=14)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    groups = ["known"] * 100 + ["mystery"] * 100
    gold2 = list(gold)
    gold2[100:] = [None] * 100
    report = group_report(gate, cases, gold2, groups)
    assert report["mystery"]["n"] == 0
    assert report["mystery"]["n_total"] == 100
    assert report["mystery"]["delta_L"] is None
    # Report renders None rates without crashing.
    result = evaluate(gate, cases, gold, cost_ratios=[20], n_boot=0)
    text = markdown_report(result, groups=report)
    assert "mystery" in text and "n/a" in text


def test_shift_check_small_batch_caveat():
    cal_c, cal_g = make_cases(500, seed=15)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cal_c, cal_g)
    result = shift_check(gate, cal_c, cal_g, cal_c[:10], cal_g[:10],
                         n_boot=100)
    assert result["small_batch"] is True
    assert result["caveats"]


def test_compare_signals_selection_bias_and_all_signals():
    cal_c, cal_g = make_cases(400, seed=16)
    test_c, test_g = make_cases(400, seed=17)
    result = compare_signals(cal_c, cal_g, test_c, test_g, n_boot=100, cost_ratio=20.0, answer_reliability=1.0)
    assert "Selection bias" in result["note"]
    assert set(result["advantage_vs"]) == (
        set(result["signals"]) - {result["ranked_by_delta_L"][0]})
    if result["recommended"] is not None:
        for entry in result["advantage_vs"].values():
            assert entry["ci"] is not None and entry["ci"][1] < 0
    with pytest.raises(ValueError):
        compare_signals(cal_c, cal_g, test_c, test_g,
                        custom_signals={"margin": lambda s: 0.0}, cost_ratio=20.0, answer_reliability=1.0)


def test_grouped_split_closer_to_target():
    # Groups of 30/30/40, target 50%: best achievable is 60 or 40;
    # greedy-by-closeness + swaps must not land on 30 or 70+.
    cases = [[2.0, 1.0]] * 100
    gold = [0] * 100
    groups = ["a"] * 30 + ["b"] * 30 + ["c"] * 40
    for seed in range(5):
        split = grouped_split(cases, gold, groups,
                              calibration_share=0.5, seed=seed)
        assert abs(split["calibration_share"] - 0.5) <= 0.1 + 1e-9


# -- LOW ---------------------------------------------------------------------


def test_named_threshold_docstring_format_and_decide_both():
    cases, gold = make_cases(200, seed=18)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold, ask_budget=0.10)
    assert "ask_budget=0.1" in gate.named_thresholds  # %g format
    with pytest.raises(ValueError):
        gate.decide(cases[0], cost_ratio=20,
                    threshold_name="ask_budget=0.1")


def test_read_logged_scores_bom_conflicts_clean_errors(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_bytes(
        b"\xef\xbb\xbfcase_id,candidate,score,gold,group\n"
        b"c1,a,2.0,a,g1\nc1,b,1.0,a,g1\n"
        b"c2,a,0.5,missing,g1\nc2,b,1.5,missing,g1\n")
    cases, gold, labels, groups = read_logged_scores(str(path))
    assert gold == [0, KNOWN_WRONG]  # absent gold -> known-wrong
    path.write_text("case_id,candidate,score,gold\n"
                    "c1,a,2.0,a\nc1,b,1.0,b\n")
    with pytest.raises(ValueError, match="conflicting"):
        read_logged_scores(str(path))
    path.write_text("case_id,candidate\nc1,a\n")
    with pytest.raises(ValueError, match="missing required"):
        read_logged_scores(str(path))
    path.write_text("case_id,candidate,score\nc1,a,oops\nc1,b,1.0\n")
    with pytest.raises(ValueError, match="row 2"):
        read_logged_scores(str(path))


def test_from_jsonl_path_and_clean_errors(tmp_path):
    path = tmp_path / "logs.jsonl"
    path.write_text(json.dumps(
        {"scores": [2.0, 1.0], "labels": ["a", "b"], "gold": "a"}))
    assert from_jsonl(Path(path))[1] == [0]
    with pytest.raises(ValueError, match="line 2"):
        from_jsonl(['{"scores": [2.0, 1.0]}', "not json"])


def test_report_markdown_escaping():
    cases, gold = make_cases(200, seed=19)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    result = evaluate(gate, cases, gold, cost_ratios=[20], n_boot=0)
    groups = group_report(gate, cases, gold,
                          ["a|b\nc"] * 100 + ["d"] * 100)
    text = markdown_report(result, groups=groups,
                           title="Report | draft\nv2")
    assert "a\\|b c" in text
    assert text.splitlines()[0] == "# Report \\| draft v2"


def test_decide_step_default_estimated_and_validation():
    cal = latent_to_episodes(make_latent_episodes(200, seed=20))
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(cal, ask_budget=0.15)
    action = gate.decide_step([5.0, -5.0], remaining=2)
    assert action == "commit" and isinstance(action, str)
    assert gate.decide_step([5.0, -5.0], remaining=2,
                            policy="estimated") == action
    with pytest.raises(ValueError):
        gate.decide_step([5.0, -5.0], remaining=-1)
    with pytest.raises(ValueError):
        gate.decide_step([5.0, -5.0], remaining=1.5)


def test_rank_label_next_and_worksheet_and_sample_size_validation():
    cases, gold = make_cases(200, seed=21)
    gate = Gate(cost_ratio=20.0, answer_reliability=1.0).fit(cases, gold)
    assert rank_label_next(gate, cases, limit=0) == []
    with pytest.raises(ValueError):
        rank_label_next(gate, cases, limit=-1)
    with pytest.raises(ValueError):
        rank_label_next(gate, cases, labels=[["a"]] * 3)
    with pytest.raises(ValueError):
        cost_worksheet(float("inf"), 1.0)
    with pytest.raises(ValueError):
        cost_worksheet(4.0, 1.0, cases=cases)  # gold missing
    with pytest.raises(ValueError):
        cost_worksheet(4.0, 1.0, cases=cases, gold=gold,
                       ratios=[-2.0])
    with pytest.raises(ValueError):
        n_for_selective_risk(risk=float("nan"))
    with pytest.raises(ValueError):
        n_for_selective_risk(z=0)
    with pytest.raises(ValueError):
        n_for_wrong_commit_reduction(alpha=1.5)
    with pytest.raises(ValueError):
        n_for_wrong_commit_reduction(power=0)


def test_empty_latent_and_episode_errors():
    with pytest.raises(ValueError):
        make_latent_episodes(0)
    with pytest.raises(ValueError):
        make_latent_episodes(10, n_steps=0)
    with pytest.raises(ValueError):
        make_latent_episodes(10, difficulty=0)
    with pytest.raises(ValueError):
        latent_to_episodes([])
    cal = latent_to_episodes(make_latent_episodes(50, seed=22))
    gate = SequentialGate(cost_ratio=20.0, answer_reliability=1.0).fit(cal)
    with pytest.raises(ValueError):
        compare_policies_simulated(gate, [])
    with pytest.raises(ValueError):
        make_episode([])
