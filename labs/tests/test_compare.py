"""Comparing rules, scores from repeats and rechecking a cutoff."""
import csv
import json
import random
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from commit_or_ask_labs import (compare_rules, read_decision_log,
                                recheck_cutoff, score_from_repeats,
                                score_log_from_repeats, write_comparison)
from commit_or_ask_labs.cli import main
from commit_or_ask_labs.compare import _holm, _knowno_asks


def _rows(n, seed, setting="lab", shift=0.0, groups=50):
    """Scores that are honest probabilities, then moved up by shift."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        chance = rng.choice((0.3, 0.6, 0.9, 0.99))
        rows.append({"score": min(1.0, chance + shift),
                     "correct": int(rng.random() < chance),
                     "group": "%s-%d" % (setting, i % groups),
                     "setting": setting})
    return rows


def _cost(result, rule, setting="lab"):
    return next(r for r in result["table"]
                if r["rule"] == rule and r["setting"] == setting)


def test_costs_match_a_hand_count():
    """Ten cases, 0.80 fixed: 4 asks, 6 acts of which 1 is wrong."""
    scores = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.5, 0.5, 0.5, 0.5]
    right = [1, 1, 1, 1, 1, 0, 0, 0, 1, 1]
    rows = [{"score": s, "correct": r, "group": i}
            for i, (s, r) in enumerate(zip(scores, right))]
    result = compare_rules(rows, cost_ratio=5, answer_reliability=1.0,
                           draws=50)
    fixed = _cost(result, "fixed", "all")
    assert fixed["cost"] == pytest.approx((4 * 1 + 1 * 5) / 10)
    assert fixed["asks_per_100"] == pytest.approx(40)
    assert fixed["mistakes_per_100"] == pytest.approx(10)
    assert _cost(result, "always_act", "all")["cost"] == pytest.approx(1.5)
    assert _cost(result, "always_ask", "all")["cost"] == 1.0


def test_unreliable_answers_make_asking_dearer():
    result = compare_rules(_rows(300, 0), cost_ratio=10,
                           answer_reliability=0.9, draws=50)
    assert _cost(result, "always_ask")["cost"] == pytest.approx(2.0)


def test_honest_scores_make_the_textbook_rule_hard_to_beat():
    result = compare_rules(_rows(2500, 1, groups=250), cost_ratio=20,
                           answer_reliability=1.0, draws=200)
    best = _cost(result, "hindsight")["cost"]
    assert _cost(result, "textbook")["cost"] == pytest.approx(best, abs=0.03)
    assert _cost(result, "fitted")["cost"] == pytest.approx(best, abs=0.03)


def test_overconfident_scores_break_the_raw_rule_not_the_fitted_one():
    result = compare_rules(_rows(2000, 2, shift=0.09, groups=200),
                           cost_ratio=20, answer_reliability=1.0, draws=200)
    raw, fitted = _cost(result, "textbook"), _cost(result, "fitted")
    assert raw["cost"] > fitted["cost"] + 0.1
    assert raw["more_low"] > 0 and raw["p_corrected"] < 0.05
    assert _cost(result, "textbook_calibrated")["cost"] < raw["cost"] - 0.1


def test_other_settings_are_judged_by_the_rule_fitted_elsewhere():
    """Fitted where 0.9 is safe, then used where scores are inflated."""
    rows = _rows(600, 3, "home") + _rows(600, 4, "away", shift=0.09)
    moved = compare_rules(rows, 20, 1.0, fit_settings="home", draws=50)
    own = compare_rules(rows, 20, 1.0, draws=50)
    assert _cost(moved, "fitted", "away")["cost"] > \
        _cost(own, "fitted", "away")["cost"] + 0.1
    assert _cost(moved, "fitted", "home")["cost"] == \
        _cost(own, "fitted", "home")["cost"]


def test_no_group_is_split_between_fitting_and_judging():
    """Each group's answer is fixed, so a leak would look like skill."""
    rng = random.Random(0)
    rows = []
    for g in range(60):
        right = int(rng.random() < 0.5)
        rows += [{"score": g / 60, "correct": right, "group": g}] * 10
    result = compare_rules(rows, 2, 1.0, draws=50)
    assert _cost(result, "fitted", "all")["cost"] > 0.9


def test_same_rule_gives_no_gap():
    rows = [{"score": 0.5, "correct": 0, "group": i} for i in range(40)]
    result = compare_rules(rows, 20, 1.0, draws=50)
    ask = _cost(result, "always_ask", "all")
    assert ask["more_than_fitted"] == 0 and ask["p"] == 1.0


def test_knowno_needs_options_and_asks_when_two_are_left():
    rng = random.Random(1)
    rows = []
    for i in range(300):
        clear = rng.random() < 0.6
        options = [0.9, 0.05, 0.05] if clear else [0.5, 0.45, 0.05]
        rows.append({"option_scores": json.dumps(options), "group": i,
                     "right_option": 0 if clear else rng.choice((0, 1))})
    result = compare_rules(rows, 20, 1.0, draws=50)
    knowno = _cost(result, "knowno", "all")
    assert knowno["mistakes_per_100"] == 0
    assert knowno["asks_per_100"] == pytest.approx(
        100 * sum("0.45" in r["option_scores"] for r in rows) / 300)
    without = compare_rules(_rows(300, 0), 20, 1.0, draws=50)
    assert "knowno" not in {r["rule"] for r in without["table"]}
    assert "knowno_left_out" in {w["code"] for w in without["warnings"]}


def test_warnings_tell_an_agent_what_is_missing():
    rows = [{"score": 0.9, "correct": i % 2} for i in range(50)]
    result = compare_rules(rows, 20, 1.0, draws=50)
    codes = {w["code"] for w in result["warnings"]}
    assert {"no_limit_on_questions", "no_groups", "one_setting", "small_fit",
            "few_score_levels", "one_score_dominates",
            "perfect_answers"} <= codes


def test_scores_outside_zero_to_one_drop_the_probability_rules():
    rows = [{"score": 10 * r["score"], "correct": r["correct"],
             "group": r["group"]} for r in _rows(300, 5)]
    result = compare_rules(rows, 20, 1.0, draws=50)
    assert not {"textbook", "limited_risk"} & {
        r["rule"] for r in result["table"]}


@pytest.mark.parametrize("row, message", [
    ({"correct": 1}, "no 'score'"),
    ({"score": 0.9}, "no 'correct'"),
    ({"score": 0.9, "correct": "maybe"}, "must be 1 or 0"),
    ({"score": "nan", "correct": 1}, "finite"),
    ({"option_scores": [0.9, 0.1]}, "right_option"),
    ({"option_scores": [0.9, 0.1], "right_option": 2}, "does not exist"),
])
def test_bad_rows_are_named(row, message):
    with pytest.raises(ValueError, match=message):
        compare_rules([row], 20, 1.0)


def test_prices_are_never_silent():
    with pytest.raises(ValueError, match="cost_ratio"):
        compare_rules(_rows(100, 0), answer_reliability=1.0)


def test_group_zero_is_a_group():
    rows = [{"score": 0.9, "correct": 1, "group": i % 10} for i in range(50)]
    assert _cost(compare_rules(rows, 20, 1.0, draws=50), "fitted", "all")[
        "groups"] == 10


def test_files_are_complete_and_agree(tmp_path):
    rows = _rows(300, 6, "a & b") + _rows(300, 7, "c<d")
    result = compare_rules(rows, 20, 1.0, draws=50)
    names = write_comparison(result, tmp_path)
    assert names == ["chart.svg", "report.md", "result.json", "table.csv",
                     "table.tex"]
    ET.parse(tmp_path / "chart.svg")
    with open(tmp_path / "table.csv", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == len(result["table"])
    assert float(table[0]["cost"]) == result["table"][0]["cost"]
    assert json.loads((tmp_path / "result.json").read_text())["n"] == 600
    assert "a \\& b" in (tmp_path / "table.tex").read_text()


# --- real units, a limit on questions, your own method ----------------

TEN = [{"score": s, "correct": r, "group": i, "mine": m}
       for i, (s, r, m) in enumerate(
           [(0.9, 1, "act"), (0.9, 1, "act"), (0.9, 1, "ask"),
            (0.9, 0, "act"), (0.7, 1, "act"), (0.7, 1, "ask"),
            (0.5, 0, "ask"), (0.5, 1, "ask"), (0.3, 0, "ask"),
            (0.3, 0, "ask")])]


def test_costs_in_minutes_are_the_same_result_times_the_question():
    """A question of 2 minutes and a mistake of 40 is a ratio of 20."""
    rows = _rows(400, 10)
    plain = compare_rules(rows, 20, 0.9, draws=50)
    timed = compare_rules(rows, answer_reliability=0.9, mistake_cost=40,
                          question_cost=2, unit="minutes", draws=50)
    assert timed["unit"] == "minutes" and timed["cost_ratio"] == 20
    for a, b in zip(plain["table"], timed["table"]):
        assert b["cost"] == pytest.approx(2 * a["cost"])
        assert b["asks_per_100"] == pytest.approx(a["asks_per_100"])
    assert "a question costs 2 and a wrong action 40" in timed["methods"]


@pytest.mark.parametrize("prices, message", [
    ({"cost_ratio": 5, "mistake_cost": 5, "question_cost": 1}, "not both"),
    ({"mistake_cost": 5}, "go together"),
    ({"mistake_cost": 5, "question_cost": 0}, "above 0"),
    ({"cost_ratio": 5, "unit": "minutes"}, "unit needs"),
])
def test_unclear_prices_are_refused(prices, message):
    with pytest.raises(ValueError, match=message):
        compare_rules(TEN, answer_reliability=1.0, draws=50, **prices)


def test_a_limit_on_questions_by_hand():
    """Three questions for ten cases, one mistake costs 5.

    0.80 wants six: the two at 0.3 go first and the two at 0.5 share the
    last place, so half a mistake is left there, plus the one at 0.9.
    Always asking asks each case with a chance of 0.3, and 4 of 10 are
    wrong.
    """
    result = compare_rules(TEN, 5, 1.0, max_asks_per_100=30, draws=50)
    fixed = _cost(result, "fixed", "all")
    assert fixed["asks_per_100"] == pytest.approx(30)
    assert fixed["cost"] == pytest.approx((3 * 1 + 1.5 * 5) / 10)
    always = _cost(result, "always_ask", "all")
    assert always["asks_per_100"] == pytest.approx(30)
    assert always["cost"] == pytest.approx((3 * 1 + 4 * 0.7 * 5) / 10)
    assert _cost(result, "always_act", "all")["cost"] == pytest.approx(2.0)


@pytest.mark.parametrize("limit", [None, 0, 7, 30, 100])
def test_nothing_beats_hindsight(limit):
    result = compare_rules(_rows(500, 11), 5, 1.0, max_asks_per_100=limit,
                           draws=50)
    floor = _cost(result, "hindsight")["cost"]
    for row in result["table"]:
        assert row["cost"] >= floor - 1e-9
        assert row["asks_per_100"] <= (100 if limit is None else limit) + 1e-9


def test_your_own_method_is_charged_as_it_stands():
    """It asks 6 times and its four actions hold one mistake."""
    result = compare_rules(TEN, 5, 1.0, own_methods="mine", draws=50)
    mine = _cost(result, "mine", "all")
    assert mine["label"] == "Your method: mine"
    assert mine["cost"] == pytest.approx((6 * 1 + 1 * 5) / 10)
    assert mine["more_than_fitted"] is not None
    with pytest.raises(ValueError, match="row 0 has no 'other'"):
        compare_rules(TEN, 5, 1.0, own_methods=["other"], draws=50)
    with pytest.raises(ValueError, match="must be \"ask\" or \"act\""):
        compare_rules([{**TEN[0], "mine": "maybe"}], 5, 1.0,
                      own_methods="mine", draws=50)


# --- repeats -----------------------------------------------------------

def test_agreement_is_the_share_of_the_most_common_answer():
    found = score_from_repeats(["mug", "cup", "mug", "mug"])
    assert (found["answer"], found["score"]) == ("mug", 0.75)
    assert score_from_repeats(["mug", "mug"], stated=0.5)["score"] == 0.75


def test_act_on_scores_one_answer():
    found = score_from_repeats(["unsafe", "clear", "unsafe"], act_on="clear")
    assert found["answer"] == "clear"
    assert found["score"] == pytest.approx(1 / 3)


def test_a_failed_call_lowers_agreement():
    rows = [{"id": 1, "answer": a, "truth": "mug"} for a in ("mug", "mug", "")]
    assert score_log_from_repeats(rows)["rows"][0]["score"] == \
        pytest.approx(2 / 3)


def test_repeats_become_a_decision_log(tmp_path):
    path = tmp_path / "answers.csv"
    rng = random.Random(0)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer", "truth", "stated", "group"])
        for case in range(60):
            for _ in range(3):
                writer.writerow([case, rng.choice(["a", "a", "b"]), "a", 0.6,
                                 case % 12])
    rows = read_decision_log(path)
    assert len(rows) == 60 and rows[0]["repeats"] == 3
    compare_rules(rows, 5, 1.0, draws=50)


def test_one_answer_is_not_enough():
    with pytest.raises(ValueError, match="several times"):
        score_log_from_repeats([{"id": 1, "answer": "a", "truth": "a"}])


# --- a new place -------------------------------------------------------

def _pairs(n, seed, accuracy_high, accuracy_low=0.3):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        high = rng.random() < 0.6
        out.append((0.9 if high else 0.4, rng.random() < (
            accuracy_high if high else accuracy_low)))
    return out


def test_a_cutoff_that_still_works_is_kept():
    result = recheck_cutoff(_pairs(500, 0, 0.995), _pairs(300, 1, 0.995),
                             20, 1.0)
    assert result["verdict"] == "keep_cutoff"
    assert result["old_cutoff"] == 0.9


def test_a_cutoff_that_stops_working_is_not():
    result = recheck_cutoff(_pairs(500, 0, 0.995), _pairs(300, 1, 0.5),
                             20, 1.0)
    assert result["verdict"] == "keep_asking"
    assert result["old_cutoff_here"]["cost_per_case"] > 1


def test_too_strict_a_cutoff_is_refitted():
    result = recheck_cutoff([], _pairs(300, 1, 0.995), 20, 1.0, cutoff=0.95)
    assert result["verdict"] == "refit" and result["new_cutoff"] == 0.9


def test_few_good_cases_ask_for_more_labels():
    new = [(0.9, True)] * 12 + [(0.4, False)] * 8
    result = recheck_cutoff(_pairs(500, 0, 0.995), new, 20, 1.0)
    assert result["verdict"] == "more_labels"
    assert result["labels_needed"] > 20
    enough = new * (result["labels_needed"] // 20 + 1)
    assert recheck_cutoff(_pairs(500, 0, 0.995), enough, 20, 1.0)[
        "verdict"] == "keep_cutoff"


# --- the command -------------------------------------------------------

def test_command_line(tmp_path, capsys):
    log = tmp_path / "log.csv"
    rows = _rows(300, 8, "old") + _rows(300, 9, "new")
    with open(log, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["conf", "ok", "group", "setting"])
        writer.writerows([r["score"], r["correct"], r["group"], r["setting"]]
                         for r in rows)
    common = [str(log), "--columns", "score=conf,correct=ok",
              "--cost-ratio", "20", "--answer-reliability", "1", "--json"]
    assert main(["compare", *common, "--fit-setting", "old", "--draws", "50",
                 "--out", str(tmp_path / "out")]) == 0
    assert json.loads(capsys.readouterr().out)["fit_settings"] == ["old"]
    minutes = [str(log), "--columns", "score=conf,correct=ok,mine=ok",
               "--answer-reliability", "1", "--mistake-cost", "40",
               "--question-cost", "2", "--json"]
    assert main(["compare", *minutes, "--unit", "minutes", "--own-method",
                 "mine", "--max-asks-per-100", "25", "--draws", "50"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert (found["unit"], found["own_methods"]) == ("minutes", ["mine"])
    assert main(["recheck-cutoff", *minutes, "--old", "old",
                 "--new", "new"]) == 0
    assert json.loads(capsys.readouterr().out)["model"]["cost_ratio"] == 20
    recheck = ["recheck-cutoff", *common, "--old", "old", "--new"]
    assert main([*recheck, "new"]) == 0
    assert "verdict" in json.loads(capsys.readouterr().out)["model"]
    assert main([*recheck, "x"]) == 2
    assert "no rows for setting 'x'" in capsys.readouterr().err


def test_the_guide_matches_the_example():
    """Numbers in docs/compare.md come from examples/compare_from_log.py."""
    example = Path(__file__).parents[1] / "examples" / "compare_from_log.py"
    result = runpy.run_path(str(example))["main"](draws=20)
    guide = (Path(__file__).parents[1] / "docs" / "compare.md").read_text(
        encoding="utf-8")
    for rule, label in (("fitted", "Fitted cutoff"),
                        ("fixed", "Fixed cutoff 0.80"),
                        ("textbook", "Textbook rule, raw score"),
                        ("textbook_calibrated", "Textbook rule, calibrated"),
                        ("limited_risk", "Limited-risk cutoff"),
                        ("hindsight", "Best cutoff in hindsight")):
        costs = ["%.2f" % r["cost"] for r in result["table"]
                 if r["rule"] == rule]
        assert "| %s | %s |" % (label, " | ".join(costs)) in \
            guide.replace("**", "")
    limited = {r["rule"]: "%.2f" % r["cost"]
               for r in runpy.run_path(str(example))["main"](
                   draws=5, max_asks_per_100=50)["table"]
               if r["setting"] == "household" and r["rule"] != "always_act"}
    always = limited.pop("always_ask")
    assert len(set(limited.values())) == 1
    assert ("always asking costs %s per case and every rule that uses the score"
            "\ncosts %s" % (always, limited["fitted"])) in guide


def test_knowno_asks_unless_exactly_one_option_is_left():
    assert _knowno_asks([0.6, 0.4], 0.5) is False
    assert _knowno_asks([0.6, 0.4], 0.3) is True
    assert _knowno_asks([0.6, 0.4], 0.7) is True
    assert _knowno_asks([0.5, 0.4], 0.5) is False


def test_holm_by_hand():
    """Sorted p 0.01, 0.02, 0.03, 0.5 times 4, 3, 2, 1, never falling."""
    table = [{"p": p} for p in (0.03, 0.5, 0.01, None, 0.02)]
    _holm(table)
    assert [r.get("p_corrected") for r in table] == pytest.approx(
        [0.06, 0.5, 0.04, None, 0.06])
