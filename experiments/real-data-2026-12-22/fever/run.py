"""commit-or-ask on real public data: FEVER claim verification (new source;
HotpotQA was the previous real-data test, not reused here).

Data: FEVER (Thorne et al. 2018), gold-evidence redistribution
copenlu/fever_gold_evidence on Hugging Face, licence CC BY-SA 3.0
(annotations incorporate Wikipedia material; card also lists GPL-3.0),
dataset revision a6b8d891d393e97a4efac791afffb2d7de5e57c6.
Downloaded 2026-12-22 via the HF datasets-server rows API as systematic
pages of 100 (train 60 pages spread over 228,277 rows; validation
30 pages over 15,935; test 10 pages over 16,039). Cached under data/
(git-ignored); delete the cache to re-download. $0, CPU only.

Model: hand-rolled multinomial Naive Bayes (no sklearn on this machine),
claim/evidence interaction features, uniform class prior, Laplace
alpha=1. Scores fed to the gate are NB log-joints (logits).
Two feature variants were compared on validation during setup
(all-token 54.9% vs interaction 56.7% accuracy at alpha=1); the
interaction set was retained, so validation accuracy is mildly
selection-optimistic. Gate numbers are conditional on these scores.

Writes REPORT.md next to this script; artefacts under data/.
Run: python3 run.py   (uses ../../src via sys.path, no install needed)
"""
import collections
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SRC = os.path.join(HERE, "..", "..", "..", "src")
sys.path.insert(0, SRC)
os.makedirs(DATA, exist_ok=True)

import commit_or_ask as coa
from commit_or_ask import (
    EscalationGate, Gate, ShadowGate, auroc, build_report, check_scores,
    clarification_question, compare_signals, confidence, cost_worksheet,
    evaluate, export_review_queue, flag_cases, from_dataframe, from_jsonl,
    from_predict_proba, from_topk, group_report, grouped_split,
    n_for_selective_risk, n_for_wrong_commit_reduction, quick_report,
    rank_label_next, read_logged_scores, review_queue, risk_coverage,
    shift_check, signals, to_probabilities, triage, uncertainty_curve,
    wrap_predict,
)

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
SEED = 20261222
R = {}          # results for the report
PROBES = []     # (name, outcome) exact error/friction probes
FEATURES = []   # (feature, how exercised, numbers, verdict)


def timed(fn):
    t = time.time()
    out = fn()
    return out, time.time() - t


def probe(name, fn):
    """Run fn, capture exact exception type+message or a short result."""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = fn()
        warn = "; ".join(str(w.message) for w in caught)
        outcome = "OK: %s" % (out,)
        if warn:
            outcome += " | warning: %s" % warn
    except Exception as exc:  # noqa: BLE001 - probing on purpose
        outcome = "%s: %s" % (type(exc).__name__, exc)
    PROBES.append((name, outcome))
    return outcome


def feat(name, how, numbers, verdict):
    FEATURES.append((name, how, numbers, verdict))


# ---------------------------------------------------------------- data
def fetch_pages(split, total, pages):
    rows = []
    for i in range(pages):
        offset = int(i * total / pages)
        q = urllib.parse.urlencode({
            "dataset": "copenlu/fever_gold_evidence", "config": "default",
            "split": split, "offset": offset, "length": 100})
        url = "https://datasets-server.huggingface.co/rows?" + q
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = json.load(resp)
        rows.extend(x["row"] for x in payload["rows"])
    return rows


def load_data():
    cache = os.path.join(DATA, "fever_sample.json")
    if os.path.exists(cache):
        with open(cache) as fh:
            return json.load(fh), 0.0, True
    t = time.time()
    data = {
        "train": fetch_pages("train", 228277, 60),
        "validation": fetch_pages("validation", 15935, 30),
        "test": fetch_pages("test", 16039, 10),
    }
    with open(cache, "w") as fh:
        json.dump(data, fh)
    return data, time.time() - t, False


# ---------------------------------------------------------------- model
STOP = set("the a an of to in and or is was were are be been by for "
           "with on at as it its he she they his her their this that "
           "from".split())
NEG = {"not", "no", "never", "none", "without"}
TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def toks(text):
    return TOK.findall(text.lower().replace("-lrb-", " ")
                       .replace("-rrb-", " "))


def evidence_text(row):
    return " ".join(ev[2] for ev in row["evidence"] if len(ev) > 2)


def features(row):
    claim = toks(row["claim"])
    evid = toks(evidence_text(row))
    cs = [t for t in claim if t not in STOP]
    es = [t for t in evid if t not in STOP]
    cset, eset = set(cs), set(es)
    shared = cset & eset
    f = collections.Counter()
    for t in cs:
        f["C_" + t] += 1
    for t in shared:
        f["S_" + t] += 2
    for t in cset - eset:
        f["CO_" + t] += 1
    f["OVL_%d" % min(9, int(10 * len(shared) / max(1, len(cset))))] += 3
    if any(t in NEG for t in claim):
        f["NEG_C"] += 2
    if any(t in NEG for t in evid):
        f["NEG_E"] += 2
    cnum = {t for t in claim if any(ch.isdigit() for ch in t)}
    enum = {t for t in evid if any(ch.isdigit() for ch in t)}
    if cnum and cnum <= enum:
        f["NUM_MATCH"] += 3
    if cnum and not cnum <= enum:
        f["NUM_MISMATCH"] += 3
    f["NEV_%d" % min(3, len(row["evidence"]))] += 1
    return f


class NB:
    """Multinomial NB, uniform prior, predict_log_proba-style scores."""

    classes_ = LABELS

    def __init__(self, alpha=1.0, min_df=3):
        self.alpha, self.min_df = alpha, min_df

    def fit(self, rows):
        df = collections.Counter()
        docs = []
        for row in rows:
            f = features(row)
            docs.append((f, row["label"]))
            for k in f:
                df[k] += 1
        self.vocab = {k for k, v in df.items() if v >= self.min_df}
        count = {l: collections.Counter() for l in LABELS}
        total = {l: 0.0 for l in LABELS}
        for f, label in docs:
            for k, v in f.items():
                if k in self.vocab:
                    count[label][k] += v
                    total[label] += v
        v_size = len(self.vocab)
        self.logp = {
            l: {k: math.log((count[l][k] + self.alpha)
                            / (total[l] + self.alpha * v_size))
                for k in self.vocab}
            for l in LABELS}
        return self

    def scores(self, row):
        f = features(row)
        out = []
        for label in LABELS:
            s = math.log(1.0 / 3.0)
            lp = self.logp[label]
            for k, v in f.items():
                if k in lp:
                    s += v * lp[k]
            out.append(s)
        return out

    def predict_proba(self, rows):
        out = []
        for row in rows:
            s = self.scores(row)
            m = max(s)
            p = [math.exp(x - m) for x in s]
            out.append([x / sum(p) for x in p])
        return out


def accuracy(cases, gold):
    return sum(max(range(3), key=lambda i: s[i]) == g
               for s, g in zip(cases, gold)) / len(gold)


def split_by_claim(rows, cases, gold):
    """Calibration/test split grouped by original_id (the same claim
    appears with several evidence sets), stratified by label."""
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["original_id"], []).append(i)
    by_label = collections.defaultdict(list)
    for oid, idx in groups.items():
        by_label[rows[idx[0]]["label"]].append(idx)
    rng = random.Random(SEED)
    cal_idx, test_idx = [], []
    for label, idx_lists in sorted(by_label.items()):
        rng.shuffle(idx_lists)
        target = sum(len(x) for x in idx_lists) // 2
        n = 0
        for idx in idx_lists:
            if n < target:
                cal_idx.extend(idx)
                n += len(idx)
            else:
                test_idx.extend(idx)
    cal_idx.sort()
    test_idx.sort()
    pick = lambda idx, seq: [seq[i] for i in idx]  # noqa: E731
    return (pick(cal_idx, rows), pick(cal_idx, cases), pick(cal_idx, gold),
            pick(test_idx, rows), pick(test_idx, cases),
            pick(test_idx, gold))


def main():
    data, download_s, cached = load_data()
    R["download_s"] = download_s
    R["cached"] = cached
    for split, rows in data.items():
        R["n_" + split] = len(rows)
        R["labels_" + split] = dict(collections.Counter(
            r["label"] for r in rows))
    R["n_shift_sample"] = len(data["test"])

    nb, fit_s = timed(lambda: NB().fit(data["train"]))
    R["nb_fit_s"] = fit_s
    R["vocab"] = len(nb.vocab)

    def scored(rows):
        cases = [nb.scores(r) for r in rows]
        gold = [LABELS.index(r["label"]) for r in rows]
        return cases, gold

    val_cases, val_gold = scored(data["validation"])
    shift_rows = data["test"]
    shift_cases, shift_gold = scored(shift_rows)
    (cal_rows, cal_cases, cal_gold,
     test_rows, test_cases, test_gold) = split_by_claim(
        data["validation"], val_cases, val_gold)
    R["n_cal"], R["n_test"] = len(cal_cases), len(test_cases)
    R["acc_cal"] = accuracy(cal_cases, cal_gold)
    R["acc_test"] = accuracy(test_cases, test_gold)
    R["acc_shift"] = accuracy(shift_cases, shift_gold)
    R["majority_test"] = max(collections.Counter(test_gold).values()) \
        / len(test_gold)
    confusion = collections.Counter()
    for s, g in zip(test_cases, test_gold):
        confusion[(LABELS[g], LABELS[max(range(3), key=lambda i: s[i])])] += 1
    R["confusion"] = {l: [confusion[(l, p)] for p in LABELS]
                      for l in LABELS}
    per_case_labels = [list(LABELS) for _ in test_cases]
    cal_labels = [list(LABELS) for _ in cal_cases]
    test_groups_page = [r["evidence"][0][0] if r["evidence"] else None
                        for r in test_rows]
    cal_groups_page = [r["evidence"][0][0] if r["evidence"] else None
                       for r in cal_rows]

    # ------------------------------------------------ check_scores first
    notes = check_scores(cal_cases, cal_gold, score_type="logits")
    R["check_logits"] = notes
    probs_cal = [to_probabilities(s) for s in cal_cases]
    R["check_probs_as_logits"] = check_scores(
        probs_cal, cal_gold, score_type="logits")
    R["check_probs"] = check_scores(
        probs_cal, cal_gold, score_type="probabilities")
    negated = [[-x for x in s] for s in cal_cases]
    R["check_inverted"] = check_scores(negated, cal_gold)
    R["check_topk2"] = check_scores(
        [sorted(s, reverse=True)[:2] for s in cal_cases], cal_gold,
        top_k=2)
    margins = sorted(signals(s)["margin"] for s in test_cases)
    R["margin_gt_099"] = sum(m > 0.99 for m in margins) / len(margins)
    R["margin_median"] = margins[len(margins) // 2]
    ranges = [max(s) - min(s) for s in cal_cases]
    R["score_range_max"] = max(ranges)
    R["score_range_median"] = sorted(ranges)[len(ranges) // 2]
    R["lowest_score_accuracy"] = sum(
        min(range(3), key=lambda i: s[i]) == g
        for s, g in zip(cal_cases, cal_gold)) / len(cal_gold)
    feat("check_scores",
         "NB log-joints (logits); same scores as probabilities; "
         "probabilities misdeclared as logits; negated scores; top-2 "
         "truncation with top_k=2",
         "logits: %s | probs-as-logits: %s | probs: %s | inverted: %s "
         "| top_k=2: %s" % (
             [n["code"] for n in notes],
             [n["code"] for n in R["check_probs_as_logits"]],
             [n["code"] for n in R["check_probs"]],
             [n["code"] for n in R["check_inverted"]],
             [n["code"] for n in R["check_topk2"]]),
         "partial: probabilities-as-logits and top-k caught, but "
         "saturation NOT flagged (max per-case score range %.1f < 50 "
         "cutoff, yet %.0f%% of margins >0.99) and inverted scores "
         "NOT flagged (lowest-score accuracy %.3f does not clear the "
         "2/n_candidates bar for a weak model)"
         % (R["score_range_max"], 100 * R["margin_gt_099"],
            R["lowest_score_accuracy"]))

    # ------------------------------------------------ signals
    example = min(range(len(test_cases)),
                  key=lambda i: signals(test_cases[i])["margin"])
    sig = signals(test_cases[example])
    R["signal_example"] = sig
    R["conf_example"] = {name: confidence(test_cases[example], name)
                         for name in ("margin", "top1", "entropy")}
    R["clarify_example"] = clarification_question(
        test_cases[example], LABELS)
    feat("signals / confidence / clarification_question",
         "most-uncertain test case (original_id %s) + all test margins"
         % test_rows[example]["original_id"],
         "margin %.3f top1 %.3f entropy %.3f; confidence margin/top1/"
         "entropy %s; question %r; test margin median %.3f"
         % (sig["margin"], sig["top1"], sig["entropy"],
            {k: round(v, 3) for k, v in R["conf_example"].items()},
            R["clarify_example"]["question"], R["margin_median"]),
         "works; question is label-only (no claim/evidence context a "
         "human would need to answer it)")

    # ------------------------------------------------ Gate: all doors
    gate = Gate(signal="margin", cost_ratio=20.0, score_type="logits")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, gate_fit_s = timed(lambda: gate.fit(
            cal_cases, cal_gold, cost_ratios=[2, 5, 20, 100],
            ask_budget=0.10, selective_risk_ceiling=0.25,
            wrong_commit_ceiling=0.10))
    R["gate_fit_s"] = gate_fit_s
    R["gate_fit_warnings"] = [str(w.message) for w in caught]
    R["thresholds"] = {str(k): v for k, v in gate.thresholds.items()}
    R["named_thresholds"] = dict(gate.named_thresholds)
    R["threshold_info"] = gate.threshold_info
    R["fit_info"] = gate.fit_info
    feat("Gate.fit doors (price/budget/target)",
         "calibration n=%d; cost_ratios 2/5/20/100 + ask_budget=0.10 + "
         "selective_risk<=0.25 + wrong_commit<=0.10 in one fit"
         % len(cal_cases),
         "thresholds %s; named %s; calibration achieved: %s; fit %.1fs"
         % ({k: round(v, 3) for k, v in gate.thresholds.items()},
            {k: round(v, 3) for k, v in gate.named_thresholds.items()},
            {k: "ask %.3f selrisk %s wrong %.3f feasible %s" % (
                v["achieved_ask_rate"],
                ("%.3f" % v["achieved_selective_risk"])
                if v["achieved_selective_risk"] is not None else None,
                v["achieved_wrong_commit_rate"], v["feasible"])
             for k, v in gate.threshold_info.items()},
            gate_fit_s),
         "works; fit is O(n^2) in calibration size (see scaling)")

    decisions = gate.decide_many(test_cases)
    R["decide_ask_rate"] = sum(d.action == "ask" for d in decisions) \
        / len(decisions)
    one = gate.decide(test_cases[example], labels=LABELS)
    flag_one = gate.flag(test_cases[example], labels=LABELS)
    budget_decisions = gate.decide_many(
        test_cases, threshold_name="ask_budget=0.1")
    R["budget_ask_rate_test"] = sum(
        d.action == "ask" for d in budget_decisions) / len(decisions)
    feat("Gate.decide / decide_many / flag / clarify",
         "test n=%d at cost 20 and at ask_budget=0.1; single-case "
         "decide/flag/clarify on most-uncertain case" % len(test_cases),
         "ask rate %.3f (price door), %.3f (budget door, fitted for "
         "0.10 on calibration); example Decision %s; flag %s; clarify %r"
         % (R["decide_ask_rate"], R["budget_ask_rate_test"], one,
            flag_one["flag"], gate.clarify(test_cases[example],
                                           LABELS)["question"]),
         "works; decide_many has no labels parameter, so Decision.label "
         "is always None there (single decide takes labels)")

    # ------------------------------------------------ evaluate
    result, eval_s = timed(lambda: evaluate(
        gate, test_cases, test_gold,
        threshold_names=sorted(gate.named_thresholds),
        n_boot=1000, seed=SEED))
    R["evaluate"] = result
    R["evaluate_s"] = eval_s
    result_grouped, _ = timed(lambda: evaluate(
        gate, test_cases, test_gold, cost_ratios=[20],
        groups=test_groups_page, n_boot=200, seed=SEED))
    R["evaluate_grouped_bootstrap"] = result_grouped["bootstrap"]
    R["evaluate_grouped_ci"] = result_grouped["by_cost_ratio"][20.0][
        "delta_L_ci"]
    R["auroc_test"] = auroc(gate, test_cases, test_gold)
    curve = risk_coverage(gate, test_cases, test_gold)
    R["risk_coverage_points"] = [
        min(curve, key=lambda p: abs(p["coverage"] - c))
        for c in (0.5, 0.7, 0.9, 1.0)]
    rows_txt = "; ".join(
        "%s: delta_L %.3f CI %s asks/100 %.1f wrong/100 %.1f "
        "selrisk %s random %.3f" % (
            name, s["delta_L"],
            ("[%.3f, %.3f]" % s["delta_L_ci"]) if s["delta_L_ci"] else None,
            s["asks_per_100"], s["wrong_commits_per_100"],
            ("%.3f" % s["selective_risk"])
            if s["selective_risk"] is not None else None,
            s["random_gate_loss"])
        for name, s in list(
            ("cost %g" % k, v) for k, v in
            sorted(result["by_cost_ratio"].items()))
        + list(sorted(result["by_threshold"].items())))
    feat("evaluate (+auroc, risk_coverage, grouped bootstrap)",
         "held-out test n=%d, n_boot=1000; grouped bootstrap by "
         "evidence page (n_boot=200)" % len(test_cases),
         "AUROC %.3f; error rate %.3f; %s; grouped bootstrap %s CI %s; "
         "evaluate %.1fs" % (R["auroc_test"],
                             result["error_rate_always_commit"], rows_txt,
                             result_grouped["bootstrap"],
                             R["evaluate_grouped_ci"], eval_s),
         "works; page groups are mostly singletons (%d groups / %d "
         "cases) so 'grouped' interval is near case-level"
         % (len(set(test_groups_page)), len(test_cases)))

    # independent recomputation of headline numbers
    thr = gate.thresholds[20.0]
    asked = [signals(s)["margin"] < thr for s in test_cases]
    wrong_top = [max(range(3), key=lambda i: s[i]) != g
                 for s, g in zip(test_cases, test_gold)]
    manual_delta = sum((1.0 if a else (20.0 if w else 0.0))
                       - (20.0 if w else 0.0)
                       for a, w in zip(asked, wrong_top)) / len(asked)
    confs = [signals(s)["margin"] for s in test_cases]
    order = sorted(range(len(confs)), key=lambda i: confs[i])
    ranks = [0.0] * len(confs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and confs[order[j + 1]] == confs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    n_wrong = sum(wrong_top)
    n_right = len(wrong_top) - n_wrong
    manual_auroc = 1.0 - (sum(r for r, w in zip(ranks, wrong_top) if w)
                          - n_wrong * (n_wrong + 1) / 2.0) \
        / (n_wrong * n_right)
    R["manual"] = {
        "delta_L_cost20": manual_delta,
        "lib_delta_L_cost20": result["by_cost_ratio"][20.0]["delta_L"],
        "auroc": manual_auroc, "lib_auroc": R["auroc_test"],
        "ask_rate": sum(asked) / len(asked),
        "accuracy": 1.0 - n_wrong / len(wrong_top),
    }
    assert abs(manual_delta
               - result["by_cost_ratio"][20.0]["delta_L"]) < 1e-9
    assert abs(manual_auroc - R["auroc_test"]) < 1e-9

    return locals()


def part2(ctx):
    gate, cal_cases, cal_gold = ctx["gate"], ctx["cal_cases"], ctx["cal_gold"]
    test_cases, test_gold = ctx["test_cases"], ctx["test_gold"]
    test_rows, cal_rows = ctx["test_rows"], ctx["cal_rows"]
    per_case_labels = ctx["per_case_labels"]
    test_groups_page = ctx["test_groups_page"]
    shift_cases, shift_gold = ctx["shift_cases"], ctx["shift_gold"]
    nb = ctx["nb"]

    # ------------------------------------------------ group / shift
    by_class = group_report(gate, test_cases, test_gold,
                            [LABELS[g] for g in test_gold])
    by_evidence = group_report(
        gate, test_cases, test_gold,
        ["1 evidence sentence" if len(r["evidence"]) == 1
         else ">1 evidence sentences" for r in test_rows])
    by_class_budget = group_report(
        gate, test_cases, test_gold, [LABELS[g] for g in test_gold],
        threshold_name="ask_budget=0.1")
    R["group_by_class_budget"] = by_class_budget
    R["group_by_class"] = by_class
    R["group_by_evidence"] = by_evidence
    feat("group_report",
         "test grouped by gold class (diagnostic only) and by evidence "
         "sentence count (deployment-visible)",
         "by class: %s | by evidence: %s" % (
             {k: "n=%d ask/100 %.1f wrong/100 %.1f delta_L %.3f" % (
                 v["n"], v["asks_per_100"], v["wrong_commits_per_100"],
                 v["delta_L"]) for k, v in sorted(by_class.items())},
             {k: "n=%d ask/100 %.1f wrong/100 %.1f delta_L %.3f" % (
                 v["n"], v["asks_per_100"], v["wrong_commits_per_100"],
                 v["delta_L"]) for k, v in sorted(by_evidence.items())}),
         "works, but at the primary door every group asks 100%% "
         "(always-ask degeneracy; delta_L differences only reflect "
         "class error rates). At the budget door: %s"
         % {k: "ask/100 %.1f wrong/100 %.1f delta_L %.3f" % (
             v["asks_per_100"], v["wrong_commits_per_100"], v["delta_L"])
            for k, v in sorted(by_class_budget.items())})

    shift_same = shift_check(gate, cal_cases, cal_gold,
                             test_cases, test_gold, n_boot=500, seed=SEED)
    shift_new = shift_check(gate, cal_cases, cal_gold,
                            shift_cases, shift_gold, n_boot=500, seed=SEED)
    R["shift_same"] = {k: shift_same[k] for k in
                       ("alarm", "reasons", "caveats", "small_batch")}
    R["shift_new"] = {k: shift_new[k] for k in
                      ("alarm", "reasons", "caveats", "small_batch")}
    R["shift_new_cal"] = {k: shift_new["calibration"][k] for k in
                          ("n", "asks_per_100", "delta_L", "auroc")}
    R["shift_new_new"] = {k: shift_new["new"][k] for k in
                          ("n", "asks_per_100", "delta_L", "auroc")}
    feat("shift_check",
         "calibration vs held-out validation half (same distribution) "
         "and vs FEVER test-split sample n=%d" % len(shift_cases),
         "same-distribution alarm=%s reasons=%s | test-split alarm=%s "
         "reasons=%s; asks/100 cal %.1f -> new %.1f, AUROC %.3f -> %.3f"
         % (shift_same["alarm"], shift_same["reasons"],
            shift_new["alarm"], shift_new["reasons"],
            shift_new["calibration"]["asks_per_100"],
            shift_new["new"]["asks_per_100"],
            shift_new["calibration"]["auroc"], shift_new["new"]["auroc"]),
         "works as documented; calibration delta_L is in-sample, so "
         "read reasons, not just the alarm bit")

    # ------------------------------------------------ build_report
    report_md, report_s = timed(lambda: build_report(
        gate, test_cases, test_gold, cost_ratios=[2, 5, 20, 100],
        groups=[LABELS[g] for g in test_gold],
        threshold_names=sorted(gate.named_thresholds),
        shift=shift_new, n_boot=500, seed=SEED,
        context=["FEVER gold-evidence sample, NB scores, calibration "
                 "n=%d, test n=%d." % (len(cal_cases), len(test_cases))]))
    with open(os.path.join(DATA, "build_report.md"), "w") as fh:
        fh.write(report_md)
    R["build_report_chars"] = len(report_md)
    feat("build_report / markdown_report",
         "test + gold-class groups + shift result + all named doors, "
         "n_boot=500; written to data/build_report.md",
         "%d chars, %.1fs; contains delta_L table, risk-coverage, "
         "per-group, shift status, sample-size and limits sections"
         % (len(report_md), report_s),
         "works; per-group rows do not state the price they are "
         "priced at (primary cost ratio) in the table, and passing "
         "groups for the table also switches the delta_L bootstrap "
         "to whole-group resampling (here 3 gold-class groups, so "
         "report CIs differ from evaluate() case-bootstrap CIs)")

    # ------------------------------------------------ partial use
    tri = triage(test_cases, labels=per_case_labels,
                 case_ids=[r["original_id"] for r in test_rows],
                 limit=100)
    tri_err = [test_gold[r["index"]] != r["choice"] for r in tri]
    R["triage_top100_error"] = sum(tri_err) / len(tri_err)
    feat("triage",
         "test n=%d, limit=100, per-case labels + case_ids"
         % len(test_cases),
         "top-100 most-uncertain error rate %.3f vs base %.3f; first "
         "row confidence %.3f question %r"
         % (R["triage_top100_error"],
            ctx["result"]["error_rate_always_commit"],
            tri[0]["confidence"], tri[0]["question"]),
         "works: ranking concentrates errors; rows carry no claim/"
         "evidence payload for the reviewer")

    flagged_share = flag_cases(test_cases, labels=per_case_labels,
                               share=0.20)
    flagged_below = flag_cases(test_cases, labels=per_case_labels,
                               below=gate.thresholds[20.0])
    R["flag_share"] = flagged_share[0]["flagged_share"]
    R["flag_below"] = flagged_below[0]["flagged_share"]
    feat("flag_cases",
         "share=0.20 and below=fitted cost-20 threshold, test set",
         "share door flagged %.3f (ties included); below door flagged "
         "%.3f (= gate ask rate %.3f); basis stated on rows: %r"
         % (R["flag_share"], R["flag_below"], R["decide_ask_rate"],
            flagged_share[0]["flag_basis"]),
         "works; share can exceed request when margins tie (saturated "
         "NB margins) and the row says so")

    queue = review_queue(test_cases, labels=per_case_labels,
                         case_ids=[r["original_id"] for r in test_rows],
                         limit=50, audit=25, seed=SEED)
    q_unc = [r for r in queue if r["slice"] == "uncertain"]
    q_aud = [r for r in queue if r["slice"] == "audit"]
    err = lambda rows: sum(  # noqa: E731
        test_gold[r["index"]] != r["choice"] for r in rows) / len(rows)
    R["queue_uncertain_error"] = err(q_unc)
    R["queue_audit_error"] = err(q_aud)
    exported = {}
    for ext in ("csv", "jsonl", "md"):
        path = os.path.join(DATA, "review_queue." + ext)
        exported[ext] = export_review_queue(queue, path)
    with open(exported["csv"]) as fh:
        queue_csv_rows = list(csv.DictReader(fh))
    R["queue_csv_case_ids_filled"] = sum(
        1 for r in queue_csv_rows if r["case_id"])
    feat("review_queue + export_review_queue",
         "limit=50 + audit=25, exported csv/jsonl/md to data/",
         "uncertain slice error %.3f, audit slice error %.3f; audit "
         "ranks in export: %s...; csv case_id filled %d/%d"
         % (R["queue_uncertain_error"], R["queue_audit_error"],
            [r["rank"] for r in q_aud[:5]],
            R["queue_csv_case_ids_filled"], len(queue_csv_rows)),
         "works when case_ids are passed explicitly; audit rows keep "
         "their global rank (non-contiguous in the file)")

    curve_u = uncertainty_curve(test_cases)
    R["uncertainty_curve"] = curve_u["points"]
    feat("uncertainty_curve",
         "test set, default shares",
         "; ".join("share %.2f cut %.3f flagged %.3f"
                   % (p["share"], p["threshold"], p["flagged_share"])
                   for p in curve_u["points"]),
         "works; flagged share exceeds requested share at ties")

    quick_gold, quick_s = timed(lambda: quick_report(
        test_cases + cal_cases, gold=test_gold + cal_gold,
        labels=per_case_labels + ctx["cal_labels"], budget=0.10,
        n_boot=500, seed=SEED, out=os.path.join(DATA, "quick_report.md")))
    quick_nogold = quick_report(test_cases, labels=per_case_labels,
                                budget=0.10)
    R["quick_gold_has_delta"] = "Gate vs always committing" in quick_gold
    R["quick_nogold_has_delta"] = \
        "Gate vs always committing" in quick_nogold
    feat("quick_report",
         "all validation scores with gold (budget=0.10) and test "
         "scores without gold",
         "with gold: %d chars, gate table present=%s, %.1fs; without "
         "gold: %d chars, gate table present=%s (triage report, budget "
         "noted as unpriceable)"
         % (len(quick_gold), R["quick_gold_has_delta"], quick_s,
            len(quick_nogold), R["quick_nogold_has_delta"]),
         "works; no invented delta_L without gold, as documented")

    # wrap_predict around the NB predict call site
    sink_path = os.path.join(DATA, "wrap_sink.jsonl")
    if os.path.exists(sink_path):
        os.remove(sink_path)
    wrapped = wrap_predict(lambda row: (LABELS[max(
        range(3), key=lambda i: nb.scores(row)[i])], nb.scores(row)),
        sink=sink_path, labels=LABELS, gate=gate)
    wrapped_rows = test_rows[:300]
    returns = [wrapped(r) for r in wrapped_rows]
    wrap_summary = wrapped.summary()
    sink_cases, sink_gold, sink_labels, _ = from_jsonl(sink_path)
    R["wrap_summary"] = wrap_summary
    R["wrap_roundtrip_n"] = len(sink_cases)
    feat("wrap_predict",
         "NB predict returning (label, scores), 300 test rows, fitted "
         "gate flagging, JSONL sink; sink read back with from_jsonl",
         "summary %s; round-trip cases %d, gold all None=%s; return "
         "values unchanged (labels match NB argmax)"
         % (wrap_summary, len(sink_cases),
            all(g is None for g in sink_gold)),
         "works; flat labels list here vs per-case labels in "
         "triage/flag/review (inconsistent conventions)")

    # ------------------------------------------------ shadow + escalation
    shadow = ShadowGate(gate, cost_ratio=20.0)
    for i, s in enumerate(test_cases):
        shadow.observe(s, labels=LABELS, case_id=test_rows[i]["original_id"]
                       if False else i)
    for i, g in enumerate(test_gold):
        shadow.record_outcome(g, case_id=i)
    shadow_summary = shadow.summary()
    R["shadow"] = shadow_summary
    shadow_b = ShadowGate(gate, threshold_name="ask_budget=0.1")
    for i, s in enumerate(test_cases):
        shadow_b.observe(s, labels=LABELS, case_id=i)
    for i, g in enumerate(test_gold):
        shadow_b.record_outcome(g, case_id=i)
    R["shadow_budget"] = shadow_b.summary()
    feat("ShadowGate",
         "observe all test cases, record outcomes, summary",
         "would-ask %.3f, prevented %s, wasted %d, remaining %d, "
         "delta_L %.3f (evaluate said %.3f)"
         % (shadow_summary["would_ask_rate"],
            shadow_summary["wrong_commits_prevented_count"],
            shadow_summary["asks_wasted_on_correct"],
            shadow_summary["wrong_commits_remaining"],
            shadow_summary["delta_L"],
            ctx["result"]["by_cost_ratio"][20.0]["delta_L"]),
         "works; delta_L matches evaluate() exactly on same cases. "
         "At the budget door: would-ask %.3f prevented %s wasted %d "
         "delta_L %.3f"
         % (R["shadow_budget"]["would_ask_rate"],
            R["shadow_budget"]["wrong_commits_prevented_count"],
            R["shadow_budget"]["asks_wasted_on_correct"],
            R["shadow_budget"]["delta_L"]))

    esc = EscalationGate(signal="margin", cost_ratio=20.0, ask_price=1.0,
                         escalate_price=5.0, answer_reliability=0.9,
                         escalate_reliability=0.99)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        esc.fit(cal_cases, cal_gold)
    esc_result = esc.evaluate(test_cases, test_gold)
    R["escalation"] = esc_result
    esc_example = esc.decide(test_cases[ctx["example"]], labels=LABELS)
    feat("EscalationGate",
         "ask=human review (price 1, reliability 0.9), escalate=senior "
         "review (price 5, reliability 0.99), wrong commit 20",
         "thresholds ask %.3f escalate %.3f; test commit %.3f ask %.3f "
         "escalate %.3f wrong/100 %.1f delta_L %.3f; example %s"
         % (esc.ask_threshold, esc.escalate_threshold,
            esc_result["commit_rate"], esc_result["ask_rate"],
            esc_result["escalate_rate"],
            esc_result["wrong_commits_per_100"], esc_result["delta_L"],
            esc_example.action),
         "works; no interval on delta_L (unlike evaluate) and no "
         "validation that escalate_price > ask_price (probe below)")

    # ------------------------------------------------ compare signals
    def top_minus_nei(scores):
        p = to_probabilities(scores)
        return max(p[0], p[1]) - p[2]

    comparison, compare_s = timed(lambda: compare_signals(
        cal_cases, cal_gold, test_cases, test_gold, cost_ratio=2.0,
        custom_signals={"top_minus_nei": top_minus_nei},
        n_boot=50, seed=SEED))
    R["compare"] = comparison
    R["compare_s_nboot50"] = compare_s
    feat("compare_signals (+custom)",
         "margin/top1/entropy + custom top_minus_nei, cost 2 (at "
         "cost 20 every signal degenerates to always-ask, delta_L "
         "identical), n_boot=50 (default is 1000)",
         "%s; ranked %s; recommended %s tied %s; %.1fs at n_boot=50 "
         "-> ~%.0fs extrapolated at default n_boot=1000"
         % ({k: "AUROC %.3f delta_L %.3f ask %.3f" % (
             v["auroc"], v["delta_L"], v["ask_rate"])
             for k, v in comparison["signals"].items()},
            comparison["ranked_by_delta_L"], comparison["recommended"],
            comparison["tied"], compare_s, compare_s * 20),
         "works and refuses a winner when intervals overlap; default "
         "bootstrap is minutes-scale at this n (AUROC bootstrap is "
         "O(n_boot * n_wrong * n_right)); custom signal sees scores "
         "only, no claim/evidence features")
    return locals()


def part3(ctx):
    gate, cal_cases, cal_gold = ctx["gate"], ctx["cal_cases"], ctx["cal_gold"]
    test_cases, test_gold = ctx["test_cases"], ctx["test_gold"]
    test_rows, cal_rows = ctx["test_rows"], ctx["cal_rows"]
    nb = ctx["nb"]

    # ------------------------------------------------ adapters
    topk_input = [[(LABELS[i], s[i]) for i in range(3)]
                  for s in test_cases[:200]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tk_cases, tk_gold, tk_labels, _ = from_topk(
            topk_input, gold=[LABELS[g] for g in test_gold[:200]])
    R["from_topk_warning"] = str(caught[0].message) if caught else None
    tk2 = from_topk(topk_input, gold=[LABELS[g] for g in test_gold[:200]],
                    warn_truncation=False)
    assert tk_cases == tk2[0] and tk_gold == test_gold[:200]

    jsonl_path = os.path.join(DATA, "scores.jsonl")
    with open(jsonl_path, "w") as fh:
        for j, (row, s, g) in enumerate(zip(test_rows, test_cases,
                                            test_gold)):
            fh.write(json.dumps({
                "case_id": "%s#%d" % (row["original_id"], j),
                "scores": s,
                "labels": LABELS, "gold": LABELS[g],
                "group": row["evidence"][0][0] if row["evidence"] else None,
            }) + "\n")
    jl_cases, jl_gold, jl_labels, jl_groups = from_jsonl(jsonl_path)
    assert jl_cases == test_cases and jl_gold == test_gold

    # original_id alone is NOT a unique case id in FEVER gold-evidence
    # (same claim, several evidence sets): from_dataframe rejects it.
    dup_rows = []
    for row, s, g in zip(test_rows, test_cases, test_gold):
        for i, label in enumerate(LABELS):
            dup_rows.append({
                "case_id": row["original_id"], "candidate": label,
                "score": s[i], "gold": LABELS[g], "group": None})
    probe("from_dataframe with case_id=original_id (duplicated claim)",
          lambda: from_dataframe(dup_rows))
    long_rows = []
    for j, (row, s, g) in enumerate(zip(test_rows, test_cases,
                                        test_gold)):
        for i, label in enumerate(LABELS):
            long_rows.append({
                "case_id": "%s#%d" % (row["original_id"], j),
                "candidate": label,
                "score": s[i], "gold": LABELS[g],
                "group": row["evidence"][0][0] if row["evidence"] else None})
    df_cases, df_gold, df_labels, df_groups = from_dataframe(long_rows)
    df_note = "list-of-dicts"
    try:
        import pandas as pd
        pdf_cases, pdf_gold, _, _ = from_dataframe(pd.DataFrame(long_rows))
        assert pdf_cases == df_cases and pdf_gold == df_gold
        df_note = "list-of-dicts and pandas DataFrame"
    except ImportError:
        pass
    assert df_gold == test_gold

    pp_cases, pp_gold, pp_labels, _ = from_predict_proba(
        nb, test_rows, gold=[LABELS[g] for g in test_gold])
    prob_gate = Gate(signal="margin", cost_ratio=20.0,
                     score_type="probabilities")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob_gate.fit([to_probabilities(s) for s in cal_cases], cal_gold)
    prob_result = evaluate(prob_gate, pp_cases, pp_gold, n_boot=0)
    R["prob_gate_delta"] = prob_result["by_cost_ratio"][20.0]["delta_L"]
    feat("adapters: from_topk / from_jsonl / from_dataframe / "
         "from_predict_proba",
         "complete 3-candidate lists via topk; scores+labels+gold+group "
         "JSONL; long-format table (%s); NB as sklearn-style estimator"
         % df_note,
         "all round-trip exactly (asserted); from_topk warning on "
         "complete lists: %r...; probabilities gate delta_L %.3f vs "
         "logits gate %.3f (same margins, as expected)"
         % ((R["from_topk_warning"] or "")[:80],
            R["prob_gate_delta"],
            ctx["result"]["by_cost_ratio"][20.0]["delta_L"]),
         "works; from_topk warns about truncation even when the list "
         "is the complete candidate set (must know warn_truncation="
         "False); case_id in JSONL/table input is dropped by every "
         "adapter (tuple has no case ids)")

    # grouped_split: correctness on a subset + timing ladder (real groups)
    ladder = {}
    for n in (200, 500, 1000):
        subset_rows = (cal_rows + test_rows)[:n]
        subset_cases = (cal_cases + test_cases)[:n]
        subset_gold = (cal_gold + test_gold)[:n]
        subset_groups = [r["original_id"] for r in subset_rows]
        split, secs = timed(lambda: grouped_split(
            subset_cases, subset_gold, subset_groups, seed=SEED,
            labels=[list(LABELS) for _ in subset_cases]))
        cal_g = {subset_groups[i] for i in split["calibration"]["indices"]}
        test_g = {subset_groups[i] for i in split["test"]["indices"]}
        assert not (cal_g & test_g)
        ladder[n] = (secs, split["calibration_share"],
                     len(set(subset_groups)))
    R["grouped_split_ladder"] = ladder
    feat("adapters: grouped_split",
         "grouped by original_id on real subsets n=200/500/1000 "
         "(full n=%d not run: see timing)" % (len(cal_cases)
                                              + len(test_cases)),
         "; ".join("n=%d (%d groups): %.2fs, achieved share %.3f, no "
                   "group leakage (asserted)" % (n, g, s, share)
                   for n, (s, share, g) in sorted(ladder.items())),
         "correct but superlinear: ~%.0fx time for 5x cases; at full "
         "validation size this is minutes, and CLI/quick_report "
         "auto-select grouped split whenever a group column exists"
         % (ladder[1000][0] / max(ladder[200][0], 1e-9)))

    worksheet = cost_worksheet(30.0, 1.5, gate=gate,
                               cases=cal_cases, gold=cal_gold)
    R["cost_worksheet"] = worksheet
    ranked_next = rank_label_next(gate, test_cases,
                                  labels=ctx["per_case_labels"], limit=10)
    ranked_unfitted = rank_label_next(Gate(), test_cases[:100], limit=5)
    R["rank_label_next_top"] = ranked_next[:3]
    feat("adapters: cost_worksheet / rank_label_next",
         "wrong verdict = 30 min rework, human ask = 1.5 min; label-next "
         "on test with fitted and unfitted gate",
         "cost_ratio %.1f (%s); sensitivity %s; top label-next value "
         "%.3f at confidence %.3f (threshold %.3f); unfitted ranking "
         "distance_to_threshold=%s"
         % (worksheet["cost_ratio"], worksheet["reading"],
            [(round(x["cost_ratio"], 1), round(x["asks_per_100"], 1),
              round(x["wrong_commits_per_100"], 1))
             for x in worksheet["sensitivity"]],
            ranked_next[0]["value"], ranked_next[0]["confidence"],
            gate.thresholds[20.0],
            ranked_unfitted[0]["distance_to_threshold"]),
         "works; sensitivity is calibration-read (stated in output)")

    R["n_for"] = {
        "selective_risk": n_for_selective_risk(),
        "wrong_commit_reduction": n_for_wrong_commit_reduction(
            p_before=ctx["result"]["error_rate_always_commit"],
            p_after=ctx["result"]["by_threshold"]["ask_budget=0.1"][
                "wrong_commit_rate"]),
    }
    feat("n_for_selective_risk / n_for_wrong_commit_reduction",
         "defaults; and wrong-commit rate before/after budget door",
         "%s; %s" % (R["n_for"]["selective_risk"],
                     R["n_for"]["wrong_commit_reduction"]),
         "works (bonus helpers, not in the assigned list)")

    # ------------------------------------------------ logged CSV + CLI
    def write_logged(path, rows, cases, gold, with_group):
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case_id", "candidate", "score", "gold", "group"])
            for j, (row, s, g) in enumerate(zip(rows, cases, gold)):
                group = (row["evidence"][0][0]
                         if with_group and row["evidence"] else "")
                for i, label in enumerate(LABELS):
                    w.writerow(["%s#%d" % (row["original_id"], j),
                                label, repr(s[i]),
                                LABELS[g], group])

    all_rows = cal_rows + test_rows
    all_cases = cal_cases + test_cases
    all_gold = cal_gold + test_gold
    nogroup_csv = os.path.join(DATA, "logged_scores.csv")
    group_csv = os.path.join(DATA, "logged_scores_grouped.csv")
    write_logged(nogroup_csv, all_rows, all_cases, all_gold, False)
    write_logged(group_csv, all_rows[:800], all_cases[:800],
                 all_gold[:800], True)
    read_cases, read_gold, read_labels, read_groups = \
        read_logged_scores(nogroup_csv)
    assert read_cases == all_cases and read_gold == all_gold
    feat("read_logged_scores",
         "logged CSV written from validation scores (case_id="
         "original_id#row; original_id alone duplicates), read back",
         "exact round-trip (asserted); returned tuple is (cases, gold, "
         "labels, groups) -- case_ids are not returned",
         "works for scores; case identity is lost at this boundary, "
         "which propagates to CLI triage/queue exports")

    env = dict(os.environ, PYTHONPATH=os.path.abspath(SRC))

    def cli(*args):
        t = time.time()
        proc = subprocess.run(
            [sys.executable, "-m", "commit_or_ask.cli", *args],
            capture_output=True, text=True, env=env, timeout=600)
        return proc, time.time() - t

    version, _ = cli("--version")
    cli_eval, cli_eval_s = cli("evaluate", nogroup_csv, "--budget", "0.10",
                               "--wrong-commit-ceiling", "0.10",
                               "--n-boot", "500")
    cli_report_path = os.path.join(DATA, "cli_report.md")
    cli_report, _ = cli("report", nogroup_csv, "--cost-ratio", "20",
                        "--out", cli_report_path, "--n-boot", "200")
    cli_queue_path = os.path.join(DATA, "cli_queue.csv")
    cli_triage, _ = cli("triage", nogroup_csv, "--limit", "20",
                        "--out", cli_queue_path)
    cli_curve, _ = cli("curve", nogroup_csv)
    with open(cli_queue_path) as fh:
        cli_queue_rows = list(csv.DictReader(fh))
    R["cli"] = {
        "version": version.stdout.strip(),
        "eval_rc": cli_eval.returncode, "eval_s": cli_eval_s,
        "eval_has_delta": "delta_L" in cli_eval.stdout,
        "eval_stderr": cli_eval.stderr.strip()[:300],
        "report_rc": cli_report.returncode,
        "report_stdout": cli_report.stdout.strip(),
        "triage_rc": cli_triage.returncode,
        "triage_stdout": cli_triage.stdout.strip(),
        "queue_case_ids_filled": sum(1 for r in cli_queue_rows
                                     if r["case_id"]),
        "queue_rows": len(cli_queue_rows),
        "curve_rc": cli_curve.returncode,
        "curve_first_lines": cli_curve.stdout.splitlines()[:3],
    }
    # grouped CLI on 800 cases: auto grouped split timing
    cli_grouped, cli_grouped_s = cli("evaluate", group_csv,
                                     "--n-boot", "0")
    nogroup800 = os.path.join(DATA, "logged_scores_800.csv")
    write_logged(nogroup800, all_rows[:800], all_cases[:800],
                 all_gold[:800], False)
    cli_plain800, cli_plain800_s = cli("evaluate", nogroup800,
                                       "--n-boot", "0")
    R["cli_grouped_s"] = cli_grouped_s
    R["cli_plain800_s"] = cli_plain800_s
    R["cli_grouped_rc"] = cli_grouped.returncode
    feat("CLI evaluate/report/triage/curve (+--version)",
         "python -m commit_or_ask.cli (console script not installed "
         "here; PYTHONPATH=src) on logged CSV n=%d; grouped CSV n=800 "
         "vs same 800 without group" % len(all_cases),
         "%s; evaluate rc=%d delta_L in output=%s %.1fs stderr=%r; "
         "report rc=%d %r; triage rc=%d queue case_id filled %d/%d; "
         "curve rc=%d; grouped-800 evaluate %.1fs vs ungrouped-800 "
         "%.1fs (grouped_split auto-selected from group column)"
         % (R["cli"]["version"], cli_eval.returncode,
            R["cli"]["eval_has_delta"], cli_eval_s,
            R["cli"]["eval_stderr"][:120], cli_report.returncode,
            R["cli"]["report_stdout"], cli_triage.returncode,
            R["cli"]["queue_case_ids_filled"], R["cli"]["queue_rows"],
            cli_curve.returncode, cli_grouped_s, cli_plain800_s),
         "works end-to-end; triage queue case_id column is empty "
         "(identity lost in read_logged_scores) so queue rows cannot "
         "be joined back to claims; group column silently switches "
         "to the superlinear grouped split")

    # ------------------------------------------------ error probes
    probe("n_for_wrong_commit_reduction with p_after=0 (always-ask)",
          lambda: n_for_wrong_commit_reduction(p_before=0.42,
                                               p_after=0.0))
    probe("Gate.decide before fit",
          lambda: Gate().decide(test_cases[0], labels=LABELS))
    probe("evaluate at unfitted cost ratio 7",
          lambda: evaluate(gate, test_cases, test_gold,
                           cost_ratios=[7], n_boot=0))
    probe("flag_cases with no cut",
          lambda: flag_cases(test_cases[:10]))
    probe("triage limit+share together",
          lambda: triage(test_cases[:10], limit=5, share=0.1))
    probe("triage with flat candidate labels (wrap_predict style)",
          lambda: triage(test_cases[:10], labels=LABELS, limit=3))
    probe("quick_report with flat candidate labels",
          lambda: len(quick_report(test_cases[:100],
                                   gold=test_gold[:100], labels=LABELS,
                                   n_boot=0)))
    probe("from_topk duplicate candidate label",
          lambda: from_topk([[("SUPPORTS", 1.0), ("SUPPORTS", 0.5)]]))
    shadow2 = ShadowGate(gate)
    shadow2.observe(test_cases[0], case_id="x")
    probe("ShadowGate duplicate case_id",
          lambda: shadow2.observe(test_cases[1], case_id="x"))
    probe("ShadowGate record_outcome unknown id",
          lambda: shadow2.record_outcome(0, case_id="nope"))
    probe("export_review_queue to .txt",
          lambda: export_review_queue(ctx["queue"][:2],
                                      os.path.join(DATA, "q.txt")))
    probe("EscalationGate decide before fit",
          lambda: EscalationGate().decide(test_cases[0]))
    def cheap_escalate():
        e = EscalationGate(cost_ratio=20.0, ask_price=5.0,
                           escalate_price=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e.fit(cal_cases[:500], cal_gold[:500])
        r = e.evaluate(test_cases[:500], test_gold[:500])
        return ("ask_threshold %.3f escalate_threshold %.3f ask_rate "
                "%.3f escalate_rate %.3f (no validation error)"
                % (e.ask_threshold, e.escalate_threshold, r["ask_rate"],
                   r["escalate_rate"]))
    probe("EscalationGate escalate cheaper than ask", cheap_escalate)
    probe("wrap_predict strict, predict returns a string",
          lambda: wrap_predict(lambda: "SUPPORTS", strict=True)())
    probe("wrap_predict non-strict, predict returns a string",
          lambda: wrap_predict(lambda: "SUPPORTS")())
    bad_csv = os.path.join(DATA, "bad.csv")
    with open(bad_csv, "w") as fh:
        fh.write("case_id,candidate,score,gold,group\n"
                 "1,SUPPORTS,not-a-number,SUPPORTS,\n"
                 "1,REFUTES,0.1,SUPPORTS,\n")
    for name, args in (
            ("CLI missing input file",
             ("evaluate", os.path.join(DATA, "nope.csv"))),
            ("CLI triage --share 1.5",
             ("triage", nogroup_csv, "--share", "1.5")),
            ("CLI evaluate malformed score CSV",
             ("evaluate", bad_csv))):
        proc, _ = cli(*args)
        PROBES.append((name, "exit %d; stderr: %s"
                       % (proc.returncode,
                          proc.stderr.strip().splitlines()[-1]
                          if proc.stderr.strip() else "(empty)")))
    feat("error handling (probes)",
         "%d deliberate misuse probes, exact messages in report table"
         % len(PROBES),
         "see probe table",
         "errors are specific and actionable; two silent cases: flat "
         "labels in quick_report and escalate<ask pricing (see probes)")
    return locals()


def esc(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_report(ctx):
    ev = R["evaluate"]
    primary = ev["by_cost_ratio"][20.0]
    budget = ev["by_threshold"].get("ask_budget=0.1", {})
    lines = []
    add = lines.append
    add("# commit-or-ask on FEVER claim verification — real-data test")
    add("")
    add("Date: 2026-12-22. Library version %s (src layout, zero-dep). "
        "New real source (HotpotQA was tested previously; not reused). "
        "$0, CPU only. Script: `run.py`; artefacts under `data/` "
        "(git-ignored). No src/tests/README/docs modified."
        % coa.__version__)
    add("")
    add("## Data")
    add("")
    add("- Source: FEVER (Thorne et al. 2018), gold-evidence "
        "redistribution `copenlu/fever_gold_evidence` on Hugging Face, "
        "revision `a6b8d891d393e97a4efac791afffb2d7de5e57c6`, "
        "downloaded 2026-12-22 via the datasets-server rows API "
        "(systematic pages of 100; %s)."
        % ("cache reused, first download took ~90s for 100 pages"
           if R["cached"] else "download %.0fs" % R["download_s"]))
    add("- Licence: CC BY-SA 3.0 (FEVER annotations incorporate "
        "Wikipedia material under Wikipedia/CC BY-SA terms; the "
        "dataset card also lists GPL-3.0). Data itself is not "
        "committed (`data/` is git-ignored); only aggregate numbers "
        "and this report are.")
    add("- Sample: train n=%d %s; validation n=%d %s; test-split "
        "sample n=%d %s. Labels are the 3 FEVER classes SUPPORTS / "
        "REFUTES / NOT ENOUGH INFO; each row carries gold evidence "
        "sentence(s) (for NEI, a related sentence). Note the "
        "redistribution's test split is labelled, unlike the original "
        "FEVER shared-task test."
        % (R["n_train"], R["labels_train"], R["n_validation"],
           R["labels_validation"], R["n_shift_sample"],
           R["labels_test"]))
    add("- Split discipline: NB trained on train sample only; "
        "validation split calibration n=%d / test n=%d grouped by "
        "`original_id` (same claim recurs with different evidence "
        "sets) and stratified by label; FEVER test-split sample used "
        "only as a shift batch. Thresholds fitted on calibration "
        "only, evaluated held-out."
        % (R["n_cal"], R["n_test"]))
    add("")
    add("## Model producing candidate scores")
    add("")
    add("Hand-rolled multinomial Naive Bayes (sklearn not installed "
        "on this machine): claim tokens, shared claim/evidence tokens "
        "(x2), claim-only tokens, overlap-ratio bucket, negation and "
        "number-match flags, evidence count; vocab %d (min_df=3), "
        "uniform prior, Laplace alpha=1. Scores are NB log-joints "
        "(logits). Two feature variants were compared on validation "
        "during setup (all-token 54.9%% vs interaction 56.7%%); the "
        "interaction set was retained, so validation accuracy is "
        "mildly selection-optimistic and gate numbers are conditional "
        "on these scores." % R["vocab"])
    add("")
    add("- Accuracy: calibration %.3f, test %.3f (majority baseline "
        "%.3f), FEVER test-split sample %.3f."
        % (R["acc_cal"], R["acc_test"], R["majority_test"],
           R["acc_shift"]))
    add("- Test confusion (rows gold, cols predicted, order %s): %s"
        % (LABELS, R["confusion"]))
    add("- NB overconfidence: %.0f%% of test margins >0.99, median "
        "margin %.3f, yet check_scores does not flag saturation "
        "(max per-case log-joint range %.1f, below its 50 cutoff)."
        % (100 * R["margin_gt_099"], R["margin_median"],
           R["score_range_max"]))
    add("")
    add("## Headline gate result (held-out test, margin signal)")
    add("")
    add("Always-commit error rate %.1f/100. Signal AUROC %.3f "
        "(independent rank-based recomputation %.3f; manual delta_L "
        "recomputation matches evaluate() to <1e-9, asserted in "
        "run.py)." % (100 * ev["error_rate_always_commit"],
                      R["auroc_test"], R["manual"]["auroc"]))
    add("")
    add("| door | threshold | asks/100 | wrong commits/100 | "
        "selective risk | delta_L [95% CI] | random-gate loss |")
    add("|---|---|---|---|---|---|---|")
    for ratio, s in sorted(ev["by_cost_ratio"].items()):
        add("| cost ratio %g | %.3f | %.1f | %.1f | %s | %.3f [%s] | "
            "%.3f |" % (ratio, s["threshold"], s["asks_per_100"],
                        s["wrong_commits_per_100"],
                        ("%.3f" % s["selective_risk"])
                        if s["selective_risk"] is not None else "n/a",
                        s["delta_L"],
                        ("%.3f, %.3f" % s["delta_L_ci"])
                        if s["delta_L_ci"] else "n/a",
                        s["random_gate_loss"]))
    for name, s in sorted(ev["by_threshold"].items()):
        add("| %s (priced at %g) | %.3f | %.1f | %.1f | %s | %.3f "
            "[%s] | %.3f |" % (
                name, s["priced_at_cost_ratio"], s["threshold"],
                s["asks_per_100"], s["wrong_commits_per_100"],
                ("%.3f" % s["selective_risk"])
                if s["selective_risk"] is not None else "n/a",
                s["delta_L"],
                ("%.3f, %.3f" % s["delta_L_ci"])
                if s["delta_L_ci"] else "n/a", s["random_gate_loss"]))
    add("")
    add("Reading: at cost ratio 20 the priced gate asks on %.0f%% of "
        "claims — it degenerates to always-ask (threshold %.10f, "
        "selective risk undefined), and neither fit, evaluate nor "
        "the report warns about that degeneracy. With a %.0f%% error "
        "rate and a wrong verdict priced at 20 human reviews that is "
        "the loss-minimising answer, but delta_L %.3f is then just "
        "the price of asking everything, not evidence the signal "
        "works. The budget door (ask 10%% on calibration, %.1f/100 "
        "achieved on test) is the deployable version: delta_L %.3f "
        "[%.3f, %.3f], wrong commits %.1f/100 vs %.1f/100 always-"
        "commit. At cost ratio 2 the gate is inconclusive: delta_L "
        "%.3f CI [%.3f, %.3f] touches 0. Target doors miss their "
        "ceilings slightly on test (selective risk %.3f vs 0.25 "
        "target; wrong commits %.1f/100 vs 10/100 target) — "
        "calibration-fitted ceilings drift, as documented."
        % (primary["asks_per_100"], primary["threshold"],
           100 * ev["error_rate_always_commit"], primary["delta_L"],
           budget.get("asks_per_100", float("nan")),
           budget.get("delta_L", float("nan")),
           budget["delta_L_ci"][0], budget["delta_L_ci"][1],
           budget["wrong_commits_per_100"],
           100 * ev["error_rate_always_commit"],
           ev["by_cost_ratio"][2.0]["delta_L"],
           ev["by_cost_ratio"][2.0]["delta_L_ci"][0],
           ev["by_cost_ratio"][2.0]["delta_L_ci"][1],
           ev["by_threshold"]["selective_risk<=0.25"]["selective_risk"],
           ev["by_threshold"]["wrong_commit<=0.1"]
           ["wrong_commits_per_100"]))
    add("")
    add("## Per-feature results")
    add("")
    add("| feature | exercised how | numbers | verdict / friction |")
    add("|---|---|---|---|")
    for name, how, numbers, verdict in FEATURES:
        add("| %s | %s | %s | %s |" % (esc(name), esc(how), esc(numbers),
                                       esc(verdict)))
    add("| sequential (SequentialGate etc.) | not exercised | — | "
        "N/A: FEVER is one verdict per claim–evidence pair; there is "
        "no action-dependent next state, no per-step gold, and no "
        "contamination channel. Multi-sentence evidence rows are not "
        "multi-hop steps. Building episodes would fabricate the "
        "sequential structure the module prices. |")
    add("")
    add("## Error / misuse probes (exact messages)")
    add("")
    add("| probe | outcome |")
    add("|---|---|")
    for name, outcome in PROBES:
        add("| %s | %s |" % (esc(name), esc(outcome)))
    add("")
    add("## Defects and friction, ranked")
    add("")
    ladder = R["grouped_split_ladder"]
    add("1. **grouped_split is superlinear and auto-selected by "
        "CLI/quick_report.** Real FEVER groups (original_id): "
        "n=200 %.2fs, n=500 %.2fs, n=1000 %.2fs. CLI evaluate on 800 "
        "grouped cases took %.1fs vs %.1fs ungrouped. A user who logs "
        "a mostly-unique group id (case/page/claim id — the natural "
        "FEVER grouping) gets a CLI run extrapolating to ~1 min "
        "at n=3000 and ~15 min at n=10000 (power-law fit to the "
        "ladder, labelled extrapolation) with no "
        "warning. The local-improvement swap loop is the likely "
        "cause. Highest severity: silent hang on realistic input."
        % (ladder[200][0], ladder[500][0], ladder[1000][0],
           R["cli_grouped_s"], R["cli_plain800_s"]))
    add("2. **Review queue cannot be worked or joined back; "
        "claim identity is fragile.** original_id alone is not "
        "unique (same claim, several evidence sets) and "
        "from_dataframe/read_logged_scores reject it as case_id "
        "(probe table), so a row suffix had to be invented. "
        "read_logged_scores and every adapter drop case_id; CLI "
        "triage queue export has case_id filled %d/%d rows, and queue "
        "rows carry only labels/scores/question — no claim, no "
        "evidence. For FEVER the human is asked %r with nothing to "
        "judge. Passing case_ids explicitly to review_queue fixes "
        "identity but there is still no payload/context field."
        % (R["cli"]["queue_case_ids_filled"], R["cli"]["queue_rows"],
           R["clarify_example"]["question"]))
    add("3. **Priced door degenerates to always-ask with no warning.** "
        "At cost ratio 20 (wrong verdict 30 min vs 1.5 min review) "
        "the fitted threshold %.10f asks on %.0f%% of test claims; "
        "selective risk is None/n-a and delta_L looks spectacular "
        "precisely because asking everything is priced as cheap. "
        "Named doors expose only_always_ask in threshold_info, but "
        "priced thresholds have no equivalent flag, and evaluate/"
        "build_report/CLI do not call out ask_rate=1. A weak model "
        "(AUROC %.3f) plus a high price is exactly when a user needs "
        "that warning; the budget door is the usable one here."
        % (primary["threshold"], primary["asks_per_100"],
           R["auroc_test"]))
    add("4. **EscalationGate's middle tier is mathematically "
        "dominated.** Ask and escalate losses are flat per case "
        "(price + (1-reliability)·cost_ratio), independent of "
        "confidence, so whichever effective price is lower always "
        "wins and the other tier is never used: here ask loss 3.0 "
        "vs escalate 5.2 gave escalate_rate %.3f with threshold "
        "-inf; the cheap-escalate probe collapses the ask tier "
        "instead (ask_rate 0.000). Three actions are advertised, "
        "two are reachable under the stated loss model, and price "
        "order is not validated."
        % R["escalation"]["escalate_rate"])
    add("5. **compare_signals default bootstrap is minutes-scale.** "
        "n_boot=50 took %.1fs at n_test=%d with 4 signals; default "
        "n_boot=1000 extrapolates to ~%.0fs. AUROC bootstrap is "
        "O(n_boot·n_wrong·n_right); Gate.fit is O(n_cal²) (%.1fs at "
        "n=%d) and auroc() O(n_wrong·n_right). Fine at demo size, "
        "painful at ordinary logged-data size; no progress signal or "
        "documented scaling."
        % (R["compare_s_nboot50"], R["n_test"],
           R["compare_s_nboot50"] * 20, R["gate_fit_s"], R["n_cal"]))
    add("6. **Constant-label convention inconsistency.** "
        "wrap_predict takes flat labels; triage/flag_cases/"
        "review_queue require the same label list repeated per case "
        "(flat list errors, see probes); quick_report silently "
        "accepts flat labels and ignores/misaligns them; "
        "decide_many has no labels parameter at all. For a fixed "
        "3-class verdict this is the first friction a classifier "
        "user hits.")
    add("7. **Saturated NB scores make share/budget cuts tie-heavy.** "
        "%.0f%% of margins >0.99: flag share and uncertainty-curve "
        "flagged shares exceed requests, thresholds sit at ~1, and "
        "check_scores does not warn: its saturation cutoff is a "
        "per-case score range of 50, this model's max range is %.1f. "
        "No calibration/temperature helper or guidance connects "
        "margin saturation to door choice."
        % (100 * R["margin_gt_099"], R["score_range_max"]))
    add("8. **EscalationGate evaluate has no interval.** "
        "delta_L is a point estimate only, unlike Gate evaluate; "
        "and escalate_price < ask_price fits silently (probe "
        "table, see defect 4).")
    add("9. **build_report per-group table does not state its price.** "
        "Group rows are priced at the primary cost ratio even when "
        "the report's ratio grid differs; the markdown table has no "
        "priced-at column (evaluate's by_threshold rows do state it).")
    add("10. **from_topk truncation warning fires on complete "
        "candidate lists.** A 3-class classifier's full output "
        "adapted via from_topk warns about renormalisation distortion "
        "that does not apply; user must discover warn_truncation="
        "False. Minor false alarm, but it trains users to ignore "
        "the warning where it matters.")
    add("11. **Smaller items.** review_queue audit rows keep global "
        "ranks (non-contiguous in exports); compare_signals custom "
        "signals receive scores only, so a domain signal (evidence "
        "overlap) cannot be compared without pre-baking it into "
        "scores; clarification question is label-only grammar "
        "(%r) with no claim context; grouped bootstrap with "
        "mostly-singleton page groups is labelled 'group' while "
        "being near case-level (n_groups=%d/%d)."
        % (R["clarify_example"]["question"],
           R["evaluate_grouped_bootstrap"]["n_groups"], R["n_test"]))
    add("")
    add("## Inconclusive / inconsistent")
    add("")
    add("- compare_signals: recommended=%s, tied=%s at n_boot=50 — "
        "margin/top1/entropy are near-equivalent transforms on "
        "3-class saturated scores, so no winner is the honest "
        "result, not a failure. A larger n_boot would narrow "
        "intervals at the cost in defect 5."
        % (R["compare"]["recommended"], R["compare"]["tied"]))
    add("- shift_check same-distribution alarm=%s; FEVER test-split "
        "alarm=%s (reasons in per-feature table). Calibration "
        "delta_L is in-sample, so an alarm against a fresh batch "
        "partly measures calibration optimism; the reasons text "
        "must be read, as documented."
        % (R["shift_same"]["alarm"], R["shift_new"]["alarm"]))
    add("- No internal inconsistencies found: shadow delta_L = "
        "evaluate delta_L; probabilities-gate delta_L = logits-gate "
        "delta_L (%.3f); adapter round-trips exact; manual delta_L/"
        "AUROC recomputation matches (asserted)."
        % R["prob_gate_delta"])
    add("")
    add("## Reproduce")
    add("")
    add("`python3 run.py` in this directory (uses `../../../src` via "
        "sys.path; console-script CLI exercised as `python -m "
        "commit_or_ask.cli` with PYTHONPATH=src because the package "
        "is not installed in this environment). First run downloads "
        "~100 pages from HF datasets-server (~90s observed) into "
        "`data/fever_sample.json`; later runs reuse the cache. "
        "Artefacts (logged CSVs, queues, reports, wrap sink) are "
        "written under `data/` and stay out of git.")
    add("")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write(text)
    return text


if __name__ == "__main__":
    started = time.time()
    ctx = main()
    ctx.update(part2(ctx))
    ctx.update(part3(ctx))
    report = write_report(ctx)
    with open(os.path.join(DATA, "results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    print("REPORT.md written: %d chars" % len(report))
    print("test accuracy %.3f AUROC %.3f delta_L@20 %.3f CI %s"
          % (R["acc_test"], R["auroc_test"],
             R["evaluate"]["by_cost_ratio"][20.0]["delta_L"],
             R["evaluate"]["by_cost_ratio"][20.0]["delta_L_ci"]))
    print("features exercised: %d (+sequential N/A), probes: %d"
          % (len(FEATURES), len(PROBES)))
    print("total %.1fs" % (time.time() - started))
