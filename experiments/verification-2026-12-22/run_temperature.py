"""Temperature scaling benefit across 4 real sources.

Protocol: PROTOCOL.md (frozen pre-run, decision rule stated there).
T fitted on calibration half only (library fit_temperature), gate
refit on scaled calibration, all endpoints held-out, paired
bootstrap over cases. Sources: BANKING77 NB top-10 logged, FEVER
NB logged, AG News centroid cosines logged + NB reconstructed with
the original run.py recipe, HotpotQA hop-2 cosines (single gold,
exported by run_hotpot_ablation.py into gitignored data/).
"""
import csv
import json
import math
import os
import random
import re
import sys
import warnings
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
warnings.filterwarnings("ignore")

from commit_or_ask import (  # noqa: E402
    Gate, apply_temperature, fit_temperature, read_logged_scores)

SEED = 20261222


def split(cases, gold):
    """Seeded stratified 50/50 split by gold value."""
    rng = random.Random(SEED)
    by = {}
    for i, g in enumerate(gold):
        by.setdefault(str(g), []).append(i)
    cal, test = [], []
    for idx in by.values():
        rng.shuffle(idx)
        cal += idx[:len(idx) // 2]
        test += idx[len(idx) // 2:]
    return sorted(cal), sorted(test)


def probs(scores):
    s = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def margins_top1(scores):
    p = np.sort(probs(scores), axis=1)
    return p[:, -1] - p[:, -2], p[:, -1]


def auroc_error(margin, correct):
    """P(error case has lower margin than correct case), ties 0.5."""
    score = -margin
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    sorted_score = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    err = ~correct
    n_err, n_ok = err.sum(), correct.sum()
    return float((ranks[err].sum() - n_err * (n_err + 1) / 2)
                 / (n_err * n_ok))


def ece(top1, correct, bins=10):
    out = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (top1 >= lo) & (top1 < hi if b < bins - 1 else top1 <= hi)
        if m.sum():
            out += m.mean() * abs(correct[m].mean() - top1[m].mean())
    return float(out)


def boot_mean_ci(diffs, seed=0, n_boot=2000):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(0, n_boot, 250):
        idx = rng.integers(0, len(d), size=(250, len(d)))
        means.append(d[idx].mean(axis=1))
    m = np.concatenate(means)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def boot_auroc_diff(margin_a, margin_b, correct, seed=0, n_boot=1000):
    rng = np.random.default_rng(seed)
    n = len(correct)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if correct[idx].all() or (~correct[idx]).all():
            continue
        diffs.append(auroc_error(margin_b[idx], correct[idx])
                     - auroc_error(margin_a[idx], correct[idx]))
    return [float(np.quantile(diffs, 0.025)),
            float(np.quantile(diffs, 0.975))]


def evaluate_source(name, cases, gold, score_kind):
    keep = [i for i, c in enumerate(cases) if len(c) >= 2]
    n_excluded = len(cases) - len(keep)
    cases = [cases[i] for i in keep]
    gold = [gold[i] for i in keep]
    cal_i, test_i = split(cases, gold)
    cal = [cases[i] for i in cal_i]
    cal_gold = [gold[i] for i in cal_i]
    test = [cases[i] for i in test_i]
    test_gold = [gold[i] for i in test_i]
    fit = fit_temperature(cal, cal_gold)
    temp = fit["temperature"]
    arms = {}
    per_case = {}
    for arm, cal_s, test_s in (
            ("unscaled", cal, test),
            ("scaled", apply_temperature(cal, temp),
             apply_temperature(test, temp))):
        gate = Gate(cost_ratio=20.0)
        gate.fit(cal_s, cal_gold, cost_ratios=[20], ask_budget=0.10)
        thr_budget = gate.named_thresholds["ask_budget=0.1"]
        thr_cost = gate.thresholds[20.0]
        width = max(len(c) for c in test_s)
        scores = np.full((len(test_s), width), -1e30)
        for i, c in enumerate(test_s):
            scores[i, :len(c)] = c
        gold_arr = np.array(
            [g if isinstance(g, int) else -1 for g in test_gold])
        correct = (scores.argmax(axis=1) == gold_arr)
        margin, top1 = margins_top1(scores)
        known = gold_arr >= 0
        p = probs(scores)
        nll = -np.log(np.maximum(
            p[np.arange(len(scores)), np.maximum(gold_arr, 0)], 1e-300))
        entry = {
            "accuracy": float(correct.mean()),
            "auroc_margin": auroc_error(margin, correct),
            "nll_known_gold": float(nll[known].mean()),
            "ece_top1": ece(top1, correct),
            "share_margin_gt_0.99": float((margin > 0.99).mean()),
            "threshold_budget10": float(thr_budget) if math.isfinite(thr_budget) else "inf",
            "threshold_cost20": float(thr_cost) if math.isfinite(thr_cost) else "inf",
        }
        losses = {}
        for door, thr in (("budget10", thr_budget),
                          ("cost20", thr_cost)):
            asked = margin < thr
            loss = np.where(asked, 1.0,
                            np.where(correct, 0.0, 20.0))
            losses[door] = loss
            entry["delta_L_" + door] = float(
                loss.mean() - 20.0 * (~correct).mean())
            entry["ask_rate_" + door] = float(asked.mean())
            entry["wrong_commits_per_100_" + door] = float(
                ((~asked) & (~correct)).mean() * 100)
        arms[arm] = entry
        per_case[arm] = {"margin": margin, "correct": correct,
                         "nll": nll, "known": known, "losses": losses}
    contrasts = {}
    for door in ("budget10", "cost20"):
        d = (per_case["scaled"]["losses"][door]
             - per_case["unscaled"]["losses"][door])
        contrasts["delta_L_" + door + "_scaled_minus_unscaled"] = {
            "delta": float(d.mean()), "ci": boot_mean_ci(d)}
    known = per_case["unscaled"]["known"]
    d_nll = (per_case["scaled"]["nll"][known]
             - per_case["unscaled"]["nll"][known])
    contrasts["nll_scaled_minus_unscaled"] = {
        "delta": float(d_nll.mean()), "ci": boot_mean_ci(d_nll, seed=1)}
    contrasts["auroc_scaled_minus_unscaled"] = {
        "delta": arms["scaled"]["auroc_margin"]
        - arms["unscaled"]["auroc_margin"],
        "ci": boot_auroc_diff(per_case["unscaled"]["margin"],
                              per_case["scaled"]["margin"],
                              per_case["unscaled"]["correct"])}
    out = {"score_kind": score_kind, "n_excluded_lt2_candidates": n_excluded, "n_cal": len(cal),
           "n_test": len(test), "temperature_fit": fit,
           "arms": arms, "contrasts": contrasts}
    print("%s T=%.4g dL_budget=%+.4f %s dL_cost=%+.4f %s "
          "dAUROC=%+.4f dNLL=%+.4f sat %.3f->%.3f"
          % (name, temp,
             contrasts["delta_L_budget10_scaled_minus_unscaled"]["delta"],
             [round(x, 4) for x in contrasts[
                 "delta_L_budget10_scaled_minus_unscaled"]["ci"]],
             contrasts["delta_L_cost20_scaled_minus_unscaled"]["delta"],
             [round(x, 4) for x in contrasts[
                 "delta_L_cost20_scaled_minus_unscaled"]["ci"]],
             contrasts["auroc_scaled_minus_unscaled"]["delta"],
             contrasts["nll_scaled_minus_unscaled"]["delta"],
             arms["unscaled"]["share_margin_gt_0.99"],
             arms["scaled"]["share_margin_gt_0.99"]), flush=True)
    return out


def logged(path):
    result = read_logged_scores(path)
    cases, gold, labels, groups = result
    return cases, gold


def ag_nb_scores():
    """Reconstruct AG News NB log-joints (original run.py recipe)."""
    cache = os.path.join(REPO, "experiments", "real-data-2026-12-22",
                         "agnews", "data", "verification_nb.npy")
    data = os.path.join(REPO, "experiments", "real-data-2026-12-22",
                        "agnews", "data")
    if os.path.exists(cache):
        arr = np.load(cache)
        return arr[:, :4].tolist(), arr[:, 4].astype(int).tolist()
    from scipy import sparse
    token = re.compile(r"[a-z0-9]+")

    def read(name):
        texts, gold = [], []
        with open(os.path.join(data, name), newline="",
                  encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                gold.append(int(row[0]) - 1)
                texts.append(row[1] + " " + row[2])
        return texts, gold

    train_texts, train_gold = read("train.csv")
    test_texts, test_gold = read("test.csv")
    df = Counter()
    for text in train_texts:
        df.update(set(token.findall(text.lower())))
    vocab = {t: i for i, t in enumerate(
        sorted(t for t, c in df.items() if c >= 5))}

    def matrix(texts):
        rows, cols, vals = [], [], []
        for i, text in enumerate(texts):
            for tok, n in Counter(
                    token.findall(text.lower())).items():
                j = vocab.get(tok)
                if j is not None:
                    rows.append(i); cols.append(j); vals.append(n)
        return sparse.csr_matrix(
            (vals, (rows, cols)), shape=(len(texts), len(vocab)),
            dtype=np.float64)

    x_train, x_test = matrix(train_texts), matrix(test_texts)
    y = np.array(train_gold)
    log_theta = np.zeros((4, len(vocab)))
    for c in range(4):
        counts = np.asarray(x_train[y == c].sum(axis=0)).ravel()
        log_theta[c] = np.log((counts + 0.1)
                              / (counts.sum() + 0.1 * len(vocab)))
    scores = np.asarray(x_test @ log_theta.T) + math.log(0.25)
    np.save(cache, np.column_stack([scores, test_gold]))
    return scores.tolist(), test_gold


def main():
    results = {"protocol": "PROTOCOL.md frozen 2026-12-22",
               "split": "seeded stratified 50/50 of logged pool, "
                        "seed %d (new split)" % SEED,
               "sources": {}}
    base = os.path.join(REPO, "experiments", "real-data-2026-12-22")
    cases, gold = logged(os.path.join(
        base, "banking77", "data", "logged_top10_pooled.csv"))
    results["sources"]["banking77_nb_top10"] = evaluate_source(
        "banking77", cases, gold,
        "NB log-joints, top-10 truncated (known-wrong excluded "
        "from NLL fit)")
    cases, gold = logged(os.path.join(
        base, "fever", "data", "logged_scores.csv"))
    results["sources"]["fever_nb"] = evaluate_source(
        "fever", cases, gold, "NB log-joints, 3 classes")
    cases, gold = logged(os.path.join(
        base, "agnews", "data", "logged_scores.csv"))
    results["sources"]["agnews_centroid_cosine_as_logits"] = \
        evaluate_source("agnews_centroid", cases, gold,
                        "TF-IDF centroid cosines treated as logits "
                        "(score_type='scores' would make scaling a "
                        "pure rescaling)")
    cases, gold = ag_nb_scores()
    results["sources"]["agnews_nb"] = evaluate_source(
        "agnews_nb", cases, gold,
        "NB log-joints reconstructed, official test pool")
    hop2_path = os.path.join(REPO, "experiments", "hotpotqa",
                             "data", "hop2_cases.json")
    if os.path.exists(hop2_path):
        rows = json.load(open(hop2_path))
        results["sources"]["hotpotqa_hop2_cosine_as_logits"] = \
            evaluate_source(
                "hotpotqa_hop2", [r["scores"] for r in rows],
                [r["gold"] for r in rows],
                "TF-IDF cosines, hop2 after oracle gold hop1, "
                "9 candidates, single gold")
    else:
        results["sources"]["hotpotqa_hop2_cosine_as_logits"] = \
            "MISSING: run run_hotpot_ablation.py first"
    with open(os.path.join(HERE, "temperature_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote temperature_results.json")


if __name__ == "__main__":
    main()
