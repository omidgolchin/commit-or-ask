"""commit-or-ask on real data: AG News topic classification.

One real public dataset, $0 CPU, no sklearn (not installed here):
TF-IDF centroid (primary scores) + multinomial Naive Bayes (second
score set, for saturation / cross-model shift probes), both plain
numpy/scipy sparse. Exercises as many library features as feasible
and records per-feature status, key numbers, exact errors/warnings
and timings into results.json. REPORT.md is written from that output.

Data: AG News (Zhang, Zhao & LeCun 2015 construction of the AG
corpus). CSVs downloaded from the GitHub raw URLs the Hugging Face
card for fancyzhx/ag_news originally pointed at; counts checked
against the card (120,000 train / 7,600 test). Licence: HF card
declares "unknown"; original AG corpus terms are non-commercial
research use. Data files stay in data/ (gitignored); no article
text is written to any artefact or report.

Run:  python3 run.py        (from this directory; src/ is added)
"""
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
import warnings
from collections import Counter
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

import numpy as np
from scipy import sparse

import commit_or_ask as coa
from commit_or_ask import (
    EscalationGate, Gate, ShadowGate, auroc, build_report,
    check_scores, clarification_question, compare_signals,
    confidence, cost_worksheet, evaluate, export_review_queue,
    flag_cases, from_dataframe, from_jsonl, from_predict_proba,
    from_topk, group_report, grouped_split, markdown_report,
    n_for_selective_risk, n_for_wrong_commit_reduction,
    quick_report, rank_label_next, read_logged_scores,
    review_queue, risk_coverage, shift_check, signals,
    to_probabilities, triage, uncertainty_curve, wrap_predict,
)

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
SEED = 20261222
URLS = {
    "train.csv": "https://raw.githubusercontent.com/mhjabreel/"
                 "CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "test.csv": "https://raw.githubusercontent.com/mhjabreel/"
                "CharCnn_Keras/master/data/ag_news_csv/test.csv",
}
EXPECTED_SHA256 = {
    "train.csv": "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538"
                 "e0f3f29a5c6f6b672e",
    "test.csv": "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb"
                "2c40d548c3c85699",
}

RESULTS = {"meta": {}, "features": {}, "numbers": {}, "probes": {}}


def record(name, fn):
    """Run one feature block; record status, seconds, exact error."""
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = fn()
            status = "ok"
        except Exception as exc:  # recorded, not swallowed silently
            out = None
            status = "ERROR %s: %s" % (type(exc).__name__, exc)
    RESULTS["features"][name] = {
        "status": status,
        "seconds": round(time.perf_counter() - t0, 3),
        "warnings": [str(w.message) for w in caught],
        "summary": out,
    }
    print("%-28s %s" % (name, status), flush=True)
    return out


def clean(obj):
    """JSON-safe copy: tuples->lists, inf/nan->strings, numpy->py."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return clean(obj.item())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------- data
def download():
    info = {}
    for fn, url in URLS.items():
        path = os.path.join(DATA, fn)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        blob = open(path, "rb").read()
        sha = hashlib.sha256(blob).hexdigest()
        info[fn] = {"url": url, "bytes": len(blob), "sha256": sha,
                    "sha_matches_expected": sha == EXPECTED_SHA256[fn]}
    return info


def read_csv(path):
    texts, gold = [], []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            gold.append(int(row[0]) - 1)          # CSV labels are 1-4
            texts.append(row[1] + " " + row[2])   # title + description
    return texts, gold


TOKEN = re.compile(r"[a-z][a-z0-9]+")


def tokenize(text):
    return TOKEN.findall(text.lower())


def build_matrix(texts, vocab):
    rows, cols, vals = [], [], []
    for i, text in enumerate(texts):
        for tok, n in Counter(tokenize(text)).items():
            j = vocab.get(tok)
            if j is not None:
                rows.append(i); cols.append(j); vals.append(n)
    return sparse.csr_matrix(
        (vals, (rows, cols)), shape=(len(texts), len(vocab)),
        dtype=np.float64)


def main():
    RESULTS["meta"] = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "library_version": coa.__version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sklearn": "not installed (checked); models are numpy/scipy",
        "dataset": "AG News topic classification (4 classes)",
        "hf_card": "fancyzhx/ag_news (train 120000, test 7600)",
        "licence": "HF card: unknown; original AG corpus: "
                   "non-commercial research use. Data kept in "
                   "data/ (gitignored), no text in artefacts.",
        "seed": SEED,
    }
    RESULTS["meta"]["download"] = download()
    train_texts, train_gold = read_csv(os.path.join(DATA, "train.csv"))
    test_texts, test_gold = read_csv(os.path.join(DATA, "test.csv"))
    RESULTS["numbers"]["n_train"] = len(train_texts)
    RESULTS["numbers"]["n_test_official"] = len(test_texts)
    RESULTS["numbers"]["train_label_counts"] = dict(
        Counter(LABELS[g] for g in train_gold))
    RESULTS["numbers"]["test_label_counts"] = dict(
        Counter(LABELS[g] for g in test_gold))

    # Vocabulary from train only, df >= 5.
    df = Counter()
    for text in train_texts:
        df.update(set(tokenize(text)))
    vocab = {}
    for tok, c in sorted(df.items()):
        if c >= 5:
            vocab[tok] = len(vocab)
    RESULTS["numbers"]["vocab_size_df>=5"] = len(vocab)
    Xtr = build_matrix(train_texts, vocab)
    Xte = build_matrix(test_texts, vocab)
    ytr = np.array(train_gold)
    yte = np.array(test_gold)

    # TF-IDF centroid scores (cosine similarities, primary).
    idf = np.log((1 + len(train_texts)) /
                 (1 + np.array([df[t] for t in
                                sorted(vocab, key=vocab.get)],
                               dtype=float))) + 1.0

    def tfidf(X):
        X = X.copy()
        X.data = 1.0 + np.log(X.data)
        X = X.multiply(idf).tocsr()
        norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
        norms[norms == 0] = 1.0
        return X.multiply(1.0 / norms[:, None]).tocsr()

    Xtr_t, Xte_t = tfidf(Xtr), tfidf(Xte)
    centroids = np.zeros((4, len(vocab)))
    for c in range(4):
        centroids[c] = np.asarray(
            Xtr_t[ytr == c].mean(axis=0)).ravel()
        centroids[c] /= np.linalg.norm(centroids[c])
    centroid_scores = np.asarray(Xte_t @ centroids.T)

    # Multinomial NB log-joint scores (second score set).
    alpha = 0.1
    log_theta = np.zeros((4, len(vocab)))
    for c in range(4):
        counts = np.asarray(Xtr[ytr == c].sum(axis=0)).ravel()
        log_theta[c] = np.log((counts + alpha) /
                              (counts.sum() + alpha * len(vocab)))
    nb_scores = np.asarray(Xte @ log_theta.T) + np.log(0.25)

    for name, scores in [("centroid", centroid_scores),
                         ("nb", nb_scores)]:
        pred = scores.argmax(axis=1)
        RESULTS["numbers"][name + "_test_accuracy"] = float(
            (pred == yte).mean())
        RESULTS["numbers"][name + "_per_class_accuracy"] = {
            LABELS[c]: float((pred[yte == c] == c).mean())
            for c in range(4)}
        RESULTS["numbers"][name + "_score_range"] = [
            float(scores.min()), float(scores.max())]

    # Stratified half/half split of the official test set:
    # calibration (fit thresholds) vs held-out test (measure).
    rng = random.Random(SEED)
    cal_idx, test_idx = [], []
    for c in range(4):
        idx = [i for i, g in enumerate(test_gold) if g == c]
        rng.shuffle(idx)
        cal_idx += idx[:len(idx) // 2]
        test_idx += idx[len(idx) // 2:]
    cal_idx.sort(); test_idx.sort()

    def cases(scores, idx):
        return [list(map(float, scores[i])) for i in idx]

    cal = cases(centroid_scores, cal_idx)
    test = cases(centroid_scores, test_idx)
    cal_gold = [test_gold[i] for i in cal_idx]
    test_gold_split = [test_gold[i] for i in test_idx]
    cal_nb = cases(nb_scores, cal_idx)
    test_nb = cases(nb_scores, test_idx)
    labels_per_case = [list(LABELS) for _ in test]
    test_topics = [LABELS[g] for g in test_gold_split]
    test_ids = ["agnews-test-%d" % i for i in test_idx]
    lengths = [len(tokenize(test_texts[i])) for i in test_idx]
    RESULTS["numbers"]["n_calibration"] = len(cal)
    RESULTS["numbers"]["n_heldout"] = len(test)
    RESULTS["numbers"]["centroid_cal_accuracy"] = float(np.mean(
        [max(range(4), key=lambda j: s[j]) == g
         for s, g in zip(cal, cal_gold)]))
    RESULTS["numbers"]["centroid_heldout_accuracy"] = float(np.mean(
        [max(range(4), key=lambda j: s[j]) == g
         for s, g in zip(test, test_gold_split)]))

    # ------------------------------------------------------------ gate
    gate = Gate(signal="margin", cost_ratio=20, score_type="logits")

    def fit_doors():
        gate.fit(cal, cal_gold, cost_ratios=[5, 20, 100],
                 ask_budget=0.10, selective_risk_ceiling=0.05,
                 wrong_commit_ceiling=0.05)
        return {"thresholds_by_cost": clean(gate.thresholds),
                "named_thresholds": clean(gate.named_thresholds),
                "threshold_info": clean(gate.threshold_info),
                "fit_warnings": clean(gate.warnings)}
    record("gate_fit_all_doors", fit_doors)

    def strict_targets():
        g = Gate(cost_ratio=20).fit(
            cal, cal_gold, selective_risk_ceiling=0.01,
            wrong_commit_ceiling=0.01)
        return clean(g.threshold_info)
    record("gate_strict_targets_1pct", strict_targets)

    def decide_family():
        d = gate.decide(test[0], labels=LABELS)
        many = gate.decide_many(test[:500])
        return {
            "one_decision": clean(vars(d)),
            "clarify": gate.clarify(test[0], labels=LABELS),
            "clarification_question_fn": clarification_question(
                test[0], LABELS),
            "signals_fn": clean(signals(test[0])),
            "confidence_margin": confidence(test[0], "margin"),
            "confidence_entropy": confidence(test[0], "entropy"),
            "to_probabilities": to_probabilities(test[0]),
            "decide_many_500_ask_rate": float(np.mean(
                [x.action == "ask" for x in many])),
            "flag_one": clean(gate.flag(test[0], labels=LABELS)),
            "decide_budget_door": clean(vars(gate.decide(
                test[0], labels=LABELS,
                threshold_name="ask_budget=0.1"))),
        }
    record("decide_clarify_signals_flag", decide_family)

    ev = {}

    def do_evaluate():
        ev["main"] = evaluate(
            gate, test, test_gold_split, cost_ratios=[5, 20, 100],
            threshold_names=["ask_budget=0.1",
                             "selective_risk<=0.05",
                             "wrong_commit<=0.05"],
            n_boot=1000, seed=SEED)
        return clean({k: ev["main"][k] for k in
                      ("n", "error_rate_always_commit", "auroc",
                       "bootstrap")}) | {
            "by_cost_ratio": clean(ev["main"]["by_cost_ratio"]),
            "by_threshold": clean(ev["main"]["by_threshold"])}
    record("evaluate_doors_bootstrap", do_evaluate)

    def evaluate_variants():
        rel = evaluate(gate, test, test_gold_split,
                       cost_ratios=[20], n_boot=200, seed=SEED,
                       answer_reliability=0.8)
        grouped = evaluate(gate, test, test_gold_split,
                           cost_ratios=[20], n_boot=200, seed=SEED,
                           groups=test_topics)
        g_rel = Gate(cost_ratio=20, answer_reliability=0.8).fit(
            cal, cal_gold, cost_ratios=[20])
        ev_rel = evaluate(g_rel, test, test_gold_split,
                          cost_ratios=[20], n_boot=0)
        return {
            "reliability_override_0.8_delta_L":
                rel["by_cost_ratio"][20.0]["delta_L"],
            "reliability_override_ask_rate":
                rel["by_cost_ratio"][20.0]["ask_rate"],
            "grouped_bootstrap_topic_groups": {
                "bootstrap": grouped["bootstrap"],
                "delta_L_ci": clean(
                    grouped["by_cost_ratio"][20.0]["delta_L_ci"]),
                "note": "only 4 topic clusters: interval is a "
                        "mechanics check, not cluster inference"},
            "refit_reliability_0.8": {
                "threshold": g_rel.thresholds[20.0],
                "delta_L": ev_rel["by_cost_ratio"][20.0]["delta_L"],
                "ask_rate": ev_rel["by_cost_ratio"][20.0]["ask_rate"]},
        }
    record("evaluate_reliability_grouped", evaluate_variants)

    def independent_recompute():
        # Recompute delta_L / ask rate / AUROC from raw scores,
        # without library code, and compare.
        thr = gate.thresholds[20.0]
        losses, asks, wrong = [], 0, 0
        confs, correct = [], []
        for s, g in zip(test, test_gold_split):
            p = np.exp(np.array(s) - max(s)); p /= p.sum()
            top2 = np.sort(p)[-2:]
            conf = float(top2[1] - top2[0])
            ok = int(np.argmax(s)) == g
            confs.append(conf); correct.append(ok)
            if conf < thr:
                asks += 1; losses.append(1.0 - (0 if ok else 20.0))
            else:
                wrong += (not ok)
                losses.append(0.0)
        # Rank-based AUROC (low conf predicts wrong).
        order = np.argsort(confs)
        ranks = np.empty(len(confs), float)
        ranks[order] = np.arange(1, len(confs) + 1)
        # average ranks for ties
        srt = np.array(confs)[order]
        i = 0
        while i < len(srt):
            j = i
            while j + 1 < len(srt) and srt[j + 1] == srt[i]:
                j += 1
            if j > i:
                ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
            i = j + 1
        wrong_mask = ~np.array(correct)
        n_w, n_r = wrong_mask.sum(), (~wrong_mask).sum()
        auroc_manual = 1.0 - (ranks[wrong_mask].sum()
                              - n_w * (n_w + 1) / 2) / (n_w * n_r)
        lib = ev["main"]["by_cost_ratio"][20.0]
        return {
            "manual_delta_L": float(np.mean(losses)),
            "library_delta_L": lib["delta_L"],
            "manual_ask_rate": asks / len(test),
            "library_ask_rate": lib["ask_rate"],
            "manual_wrong_commits_per_100": 100 * wrong / len(test),
            "library_wrong_commits_per_100":
                lib["wrong_commits_per_100"],
            "manual_auroc": float(auroc_manual),
            "library_auroc": ev["main"]["auroc"],
            "auroc_fn": auroc(gate, test, test_gold_split),
        }
    record("independent_recompute", independent_recompute)

    def risk_cov():
        curve = risk_coverage(gate, test, test_gold_split)
        picks = {}
        for target in (0.5, 0.8, 0.9, 0.95, 1.0):
            pt = min(curve, key=lambda r: abs(r["coverage"] - target))
            picks[str(target)] = clean(pt)
        return {"n_points": len(curve), "picks": picks}
    record("risk_coverage_auroc", risk_cov)

    def reports():
        shift = shift_check(gate, cal, cal_gold, test,
                            test_gold_split, n_boot=200, seed=SEED)
        md = build_report(
            gate, test, test_gold_split, cost_ratios=[5, 20, 100],
            groups=test_topics,
            threshold_names=["ask_budget=0.1",
                             "selective_risk<=0.05"],
            shift=shift, title="AG News centroid scores",
            n_boot=200, seed=SEED,
            context=["TF-IDF centroid cosine scores, AG News "
                     "official test split halved stratified."])
        with open(os.path.join(DATA, "build_report.md"), "w") as fh:
            fh.write(md)
        md2 = markdown_report(ev["main"], title="AG News (markdown_"
                              "report direct)")
        with open(os.path.join(DATA, "markdown_report.md"), "w") as fh:
            fh.write(md2)
        return {"build_report_chars": len(md),
                "build_report_head": md.splitlines()[:12],
                "markdown_report_chars": len(md2),
                "files": ["data/build_report.md",
                          "data/markdown_report.md"]}
    record("build_report_markdown_report", reports)

    # ------------------------------------------------- partial modes
    def do_triage():
        rows = triage(test, labels=labels_per_case,
                      groups=test_topics, case_ids=test_ids, limit=50)
        top = rows[0]
        # How wrong are the 50 most uncertain, really? (gold check
        # the library deliberately does not do in triage)
        err = np.mean([max(range(4), key=lambda j: test[r["index"]][j])
                       != test_gold_split[r["index"]] for r in rows])
        return {"n": len(rows), "top_row_keys": sorted(top),
                "top_confidence": top["confidence"],
                "top_question": top["question"],
                "error_rate_in_top50": float(err),
                "base_error_rate": float(np.mean(
                    [max(range(4), key=lambda j: s[j]) != g
                     for s, g in zip(test, test_gold_split)]))}
    record("triage", do_triage)

    def do_flag():
        share = flag_cases(test, labels=labels_per_case,
                           case_ids=test_ids, share=0.2)
        below = flag_cases(test, below=gate.thresholds[20.0])
        return {
            "share0.2_flagged": sum(r["flag"] for r in share),
            "share0.2_flagged_share": share[0]["flagged_share"],
            "share_basis": share[0]["flag_basis"],
            "below_threshold_flagged": sum(r["flag"] for r in below),
            "below_basis": below[0]["flag_basis"],
            "error_rate_flagged_share": float(np.mean(
                [max(range(4), key=lambda j: test[i][j])
                 != test_gold_split[i]
                 for i, r in enumerate(share) if r["flag"]])),
            "error_rate_unflagged_share": float(np.mean(
                [max(range(4), key=lambda j: test[i][j])
                 != test_gold_split[i]
                 for i, r in enumerate(share) if not r["flag"]])),
        }
    record("flag_cases", do_flag)

    def do_review_queue():
        rows = review_queue(test, labels=labels_per_case,
                            groups=test_topics, case_ids=test_ids,
                            limit=50, audit=25, seed=SEED,
                            out=os.path.join(DATA, "queue.csv"))
        export_review_queue(rows, os.path.join(DATA, "queue.jsonl"))
        export_review_queue(rows, os.path.join(DATA, "queue.md"))
        return {"n_rows": len(rows),
                "slices": dict(Counter(r["slice"] for r in rows)),
                "audit_ranks": [r["rank"] for r in rows
                                if r["slice"] == "audit"][:5],
                "row_keys": sorted(rows[0]),
                "has_article_text_field": any(
                    "text" in k for k in rows[0]),
                "files": ["data/queue.csv", "data/queue.jsonl",
                          "data/queue.md"]}
    record("review_queue_export", do_review_queue)

    def do_curve():
        return clean(uncertainty_curve(test))
    record("uncertainty_curve", do_curve)

    # Logged-scores CSVs for quick_report / CLI / adapters.
    def write_logged(path, idx, gold=True, group=True):
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case_id", "candidate", "score", "gold",
                        "group"])
            for i in idx:
                for j, lab in enumerate(LABELS):
                    w.writerow(["agnews-test-%d" % i, lab,
                                "%.6f" % centroid_scores[i][j],
                                LABELS[test_gold[i]] if gold else "",
                                LABELS[test_gold[i]] if group else ""])
    all_idx = list(range(len(test_texts)))
    write_logged(os.path.join(DATA, "logged_scores.csv"), all_idx)
    write_logged(os.path.join(DATA, "logged_nogroup.csv"), all_idx,
                 group=False)
    write_logged(os.path.join(DATA, "logged_nogold.csv"), all_idx,
                 gold=False, group=False)

    def do_quick():
        with_gold = quick_report(test, gold=test_gold_split,
                                 labels=labels_per_case,
                                 budget=0.10, n_boot=200, seed=SEED)
        no_gold = quick_report(test, labels=labels_per_case,
                               n_boot=200, seed=SEED)
        from_csv = quick_report(
            os.path.join(DATA, "logged_nogroup.csv"),
            budget=0.10, n_boot=200, seed=SEED)
        with open(os.path.join(DATA, "quick_report.md"), "w") as fh:
            fh.write(with_gold)
        return {"with_gold_head": with_gold.splitlines()[:10],
                "no_gold_head": no_gold.splitlines()[:10],
                "no_gold_mentions_delta_L": "delta" in no_gold.lower(),
                "from_csv_head": from_csv.splitlines()[:10]}
    record("quick_report", do_quick)

    def do_wrap():
        # Wrap the centroid scorer as a predict function over texts.
        def predict(text):
            x = tfidf(build_matrix([text], vocab))
            return list(map(float, np.asarray(x @ centroids.T)[0]))

        sink = os.path.join(DATA, "wrap_scores.jsonl")
        if os.path.exists(sink):
            os.remove(sink)
        wrapped = wrap_predict(predict, sink=sink, labels=LABELS,
                               gate=gate)
        outs = [wrapped(test_texts[i]) for i in test_idx[:200]]
        same = all(o == predict(test_texts[i])
                   for o, i in zip(outs[:5], test_idx[:5]))
        cases2, gold2, labels2, groups2 = from_jsonl(sink)
        return {"summary": clean(wrapped.summary()),
                "return_unchanged_first5": same,
                "read_back_cases": len(cases2),
                "read_back_gold_all_none": all(g is None
                                               for g in gold2),
                "read_back_labels0": labels2[0]}
    record("wrap_predict", do_wrap)

    # ------------------------------------------------- shadow/escalate
    def do_shadow():
        shadow = ShadowGate(gate, cost_ratio=20)
        for s, cid in zip(test, test_ids):
            shadow.observe(s, labels=LABELS, case_id=cid)
        # Outcomes arrive for only 90% (rest never labelled).
        for i, g in enumerate(test_gold_split):
            if i % 10 != 0:
                shadow.record_outcome(g, case_id=test_ids[i])
        summ = shadow.summary()
        lib = ev["main"]["by_cost_ratio"][20.0]
        return {"summary": clean(summ),
                "evaluate_delta_L_full": lib["delta_L"],
                "note": "shadow delta on 90% with outcomes; compare "
                        "evaluate on same subset if needed"}
    record("shadow_gate", do_shadow)

    def do_escalation():
        out = {}
        # (a) defaults: ask price 1 reliable, escalate 5 reliable.
        esc = EscalationGate(cost_ratio=20).fit(cal, cal_gold)
        out["default_reliable_ask"] = clean(
            esc.evaluate(test, test_gold_split))
        # (b) unreliable ask: effective ask = 1 + 0.2*20 = 5,
        # escalate price 4 reliable -> escalate cheaper than ask.
        esc2 = EscalationGate(cost_ratio=20, ask_price=1.0,
                              answer_reliability=0.8,
                              escalate_price=4.0).fit(cal, cal_gold)
        out["unreliable_ask_cheap_escalate"] = clean(
            esc2.evaluate(test, test_gold_split))
        # (c) mildly unreliable ask: effective 1+0.05*20 = 2,
        # escalate 5 reliable.
        esc3 = EscalationGate(cost_ratio=20, ask_price=1.0,
                              answer_reliability=0.95,
                              escalate_price=5.0).fit(cal, cal_gold)
        out["mildly_unreliable_ask"] = clean(
            esc3.evaluate(test, test_gold_split))
        out["one_decision"] = clean(vars(esc3.decide(
            test[0], labels=LABELS)))
        out["plain_gate_delta_L_cost20"] = \
            ev["main"]["by_cost_ratio"][20.0]["delta_L"]
        return out
    record("escalation_gate", do_escalation)

    # ------------------------------------------------- compare/shift
    def do_compare():
        def raw_gap(scores):
            s = sorted(scores, reverse=True)
            return s[0] - s[1]
        res = compare_signals(
            cal, cal_gold, test, test_gold_split, cost_ratio=20,
            custom_signals={"raw_cosine_gap": raw_gap},
            n_boot=25, seed=SEED)  # default 1000 infeasible here: perf note
        t0 = time.perf_counter()
        auroc(gate, test, test_gold_split)
        one_auroc = time.perf_counter() - t0
        out = clean(res)
        out["perf"] = {
            "one_auroc_seconds_n3800": one_auroc,
            "extrapolated_default_compare_seconds":
                "4 signals x 1000 boot x one pairwise AUROC "
                "= %.0f s, before delta_L bootstraps"
                % (4 * 1000 * one_auroc)}
        return out
    record("compare_signals", do_compare)

    def do_shift():
        out = {}
        out["control_cal_to_heldout"] = clean(shift_check(
            gate, cal, cal_gold, test, test_gold_split,
            n_boot=200, seed=SEED))
        # Topic shift: new batch is only Business + Sci/Tech.
        keep = [i for i, g in enumerate(test_gold_split)
                if g in (2, 3)]
        out["topic_shift_business_scitech"] = clean(shift_check(
            gate, cal, cal_gold, [test[i] for i in keep],
            [test_gold_split[i] for i in keep],
            n_boot=200, seed=SEED))
        # Length shift: shortest quartile of held-out texts.
        cut = sorted(lengths)[len(lengths) // 4]
        keep = [i for i, n in enumerate(lengths) if n <= cut]
        out["short_text_quartile"] = clean(shift_check(
            gate, cal, cal_gold, [test[i] for i in keep],
            [test_gold_split[i] for i in keep],
            n_boot=200, seed=SEED))
        out["short_text_cut_tokens"] = cut
        # Cross-model shift: centroid-calibrated threshold read on
        # NB log-scores for the same held-out cases.
        out["cross_model_nb_scores"] = clean(shift_check(
            gate, cal, cal_gold, test_nb, test_gold_split,
            n_boot=200, seed=SEED))
        # Small batch.
        out["small_batch_20"] = clean(shift_check(
            gate, cal, cal_gold, test[:20], test_gold_split[:20],
            n_boot=200, seed=SEED))
        return out
    record("shift_check", do_shift)

    def do_group():
        by_topic = group_report(gate, test, test_gold_split,
                                test_topics, cost_ratio=20)
        # rank-based length quartile
        order = sorted(range(len(lengths)),
                       key=lambda i: lengths[i])
        quartiles = [None] * len(lengths)
        for rank, i in enumerate(order):
            quartiles[i] = "len_q%d" % (4 * rank // len(lengths))
        by_len = group_report(gate, test, test_gold_split, quartiles,
                              threshold_name="ask_budget=0.1")
        return {"by_gold_topic": clean(by_topic),
                "by_length_quartile_budget_door": clean(by_len)}
    record("group_report", do_group)

    # ------------------------------------------------- check_scores
    def do_check():
        proba = [to_probabilities(s) for s in test]
        return {
            "centroid_clean": check_scores(test, test_gold_split),
            "nb_log_scores": check_scores(test_nb, test_gold_split),
            "proba_declared_logits": check_scores(
                proba, test_gold_split, score_type="logits"),
            "proba_declared_probabilities": check_scores(
                proba, test_gold_split, score_type="probabilities"),
            "centroid_declared_probabilities": check_scores(
                test, test_gold_split, score_type="probabilities"),
            "negated_centroid": check_scores(
                [[-v for v in s] for s in test], test_gold_split),
            "top2_truncated": check_scores(
                [sorted(s, reverse=True)[:2] for s in test],
                test_gold_split, top_k=2),
            "entropy_top2": check_scores(
                [sorted(s, reverse=True)[:2] for s in test],
                test_gold_split, signal="entropy", top_k=2),
        }
    record("check_scores", do_check)

    # ------------------------------------------------- adapters
    def do_adapters():
        out = {}
        cases_r, gold_r, labels_r, groups_r = read_logged_scores(
            os.path.join(DATA, "logged_scores.csv"))
        out["read_logged_scores"] = {
            "n_cases": len(cases_r), "gold0": gold_r[0],
            "labels0": labels_r[0], "group0": groups_r[0],
            "score_roundtrip_max_err": float(max(
                abs(cases_r[i][j] - centroid_scores[i][j])
                for i in range(0, len(cases_r), 977)
                for j in range(4)))}
        # top-2 logs: gold absent -> known-wrong
        topk = []
        for s in test:
            order = np.argsort(s)[::-1][:2]
            topk.append([(LABELS[j], float(s[j])) for j in order])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tc, tg, tl, tgr = from_topk(
                topk, gold=[LABELS[g] for g in test_gold_split])
        out["from_topk2"] = {
            "n": len(tc),
            "known_wrong_count": sum(1 for g in tg
                                     if g == coa.KNOWN_WRONG),
            "warnings": [str(w.message) for w in caught]}
        def top2_gold(s, g):
            order = list(np.argsort(s)[::-1][:2])
            return order.index(g) if g in order else coa.KNOWN_WRONG
        g_topk = Gate(cost_ratio=20, top_k=2).fit(
            [sorted(s, reverse=True)[:2] for s in cal],
            [top2_gold(s, g) for s, g in zip(cal, cal_gold)],
            cost_ratios=[20])
        out["topk2_gate"] = clean(evaluate(
            g_topk, tc, tg, cost_ratios=[20], n_boot=0))
        # long-format DataFrame
        import pandas as pd
        frame = pd.DataFrame([
            {"case_id": test_ids[i], "candidate": LABELS[j],
             "score": test[i][j], "gold": LABELS[test_gold_split[i]],
             "group": test_topics[i]}
            for i in range(len(test)) for j in range(4)])
        fc, fg, fl, fgr = from_dataframe(frame)
        out["from_dataframe"] = {"n": len(fc), "gold0": fg[0],
                                 "labels0": fl[0]}
        # predict_proba duck-typed estimator (centroid softmax)
        class CentroidProba:
            classes_ = np.array(LABELS)
            def predict_proba(self, idx):
                return np.array([to_probabilities(
                    list(map(float, centroid_scores[i])))
                    for i in idx])
        pc, pg, pl, pgr = from_predict_proba(
            CentroidProba(), test_idx,
            gold=[LABELS[g] for g in test_gold_split])
        g_proba = Gate(cost_ratio=20,
                       score_type="probabilities").fit(
            [to_probabilities(s) for s in cal], cal_gold,
            cost_ratios=[20])
        out["from_predict_proba"] = {
            "n": len(pc), "labels0": pl[0],
            "proba_gate_threshold": g_proba.thresholds[20.0],
            "logits_gate_threshold": gate.thresholds[20.0],
            "proba_gate_evaluate": clean(evaluate(
                g_proba, pc, pg, cost_ratios=[20], n_boot=0))}
        # grouped_split on order blocks (AG has no batch metadata)
        blocks = ["block-%d" % (i // 190) for i in test_idx]
        split = grouped_split(test, test_gold_split, blocks,
                              calibration_share=0.5, seed=SEED,
                              labels=labels_per_case)
        out["grouped_split_order_blocks"] = {
            "calibration_share_achieved": split["calibration_share"],
            "n_cal": len(split["calibration"]["cases"]),
            "n_test": len(split["test"]["cases"]),
            "group_overlap": sorted(
                set(split["calibration"]["groups"]) &
                set(split["test"]["groups"]))}
        # grouped_split by gold topic: 4 huge groups
        split_t = grouped_split(test, test_gold_split, test_topics,
                                calibration_share=0.5, seed=SEED)
        out["grouped_split_by_topic"] = {
            "calibration_share_achieved":
                split_t["calibration_share"],
            "cal_topics": sorted(set(
                split_t["calibration"]["groups"])),
            "test_topics": sorted(set(split_t["test"]["groups"]))}
        # rank_label_next fitted + unfitted
        ranked = rank_label_next(gate, test, labels=labels_per_case,
                                 limit=10)
        ranked_unfitted = rank_label_next(Gate(), test, limit=10)
        out["rank_label_next"] = {
            "fitted_top": clean(ranked[:3]),
            "unfitted_top": clean(ranked_unfitted[:3]),
            "fitted_top_error_rate": float(np.mean(
                [max(range(4), key=lambda j: test[r["index"]][j])
                 != test_gold_split[r["index"]] for r in ranked]))}
        # cost worksheet: 60 min rework vs 3 min ask -> ratio 20
        out["cost_worksheet"] = clean(cost_worksheet(
            60, 3, gate=gate, cases=cal, gold=cal_gold))
        out["sample_size_helpers"] = {
            "n_for_selective_risk_default": n_for_selective_risk(),
            "n_for_selective_risk_5pct_pm1": n_for_selective_risk(
                risk=0.05, half_width=0.01, coverage=0.85),
            "n_for_wrong_commit_reduction_default":
                n_for_wrong_commit_reduction(),
            "n_for_wrong_commit_12_to_6pct":
                n_for_wrong_commit_reduction(0.12, 0.06)}
        return out
    record("adapters_and_helpers", do_adapters)

    # ------------------------------------------------- gold variants
    def do_gold_variants():
        # 20% unknown gold; of known-wrong top picks, half recorded
        # as KNOWN_WRONG with gold identity hidden.
        gold_v = []
        for i, (s, g) in enumerate(zip(test, test_gold_split)):
            top = max(range(4), key=lambda j: s[j])
            if i % 5 == 0:
                gold_v.append(None)
            elif top != g and i % 2 == 0:
                gold_v.append(coa.KNOWN_WRONG)
            else:
                gold_v.append(g)
        res = evaluate(gate, test, gold_v, cost_ratios=[20],
                       n_boot=0)
        return {"n": res["n"], "n_total": res["n_total"],
                "n_unknown_excluded": res["n_unknown_excluded"],
                "n_known_wrong": res["n_known_wrong"],
                "delta_L": res["by_cost_ratio"][20.0]["delta_L"],
                "full_gold_delta_L":
                    ev["main"]["by_cost_ratio"][20.0]["delta_L"]}
    record("known_wrong_unknown_gold", do_gold_variants)

    def do_numpy_inputs():
        g = Gate(cost_ratio=20).fit(
            np.array(cal), np.array(cal_gold), cost_ratios=[20])
        d = g.decide(np.array(test[0]), labels=LABELS)
        return {"threshold": g.thresholds[20.0],
                "matches_list_fit": abs(g.thresholds[20.0]
                                        - gate.thresholds[20.0]) < 1e-12,
                "decide_numpy": clean(vars(d))}
    record("numpy_inputs", do_numpy_inputs)

    # ------------------------------------------------- CLI
    def run_cli(args):
        env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "commit_or_ask.cli"] + args,
            capture_output=True, text=True, env=env, cwd=HERE)
        return {"args": args, "returncode": proc.returncode,
                "seconds": round(time.perf_counter() - t0, 2),
                "stdout_head": proc.stdout.splitlines()[:14],
                "stdout_chars": len(proc.stdout),
                "stderr": proc.stderr.strip()[:2000]}

    def do_cli():
        out = {}
        out["evaluate_nogroup_all_doors"] = run_cli([
            "evaluate", "data/logged_nogroup.csv", "--budget", "0.10",
            "--cost-ratio", "20", "--risk-ceiling", "0.05",
            "--wrong-commit-ceiling", "0.05", "--n-boot", "200",
            "--seed", str(SEED)])
        out["evaluate_with_topic_group"] = run_cli([
            "evaluate", "data/logged_scores.csv", "--budget", "0.10",
            "--n-boot", "200", "--seed", str(SEED)])
        out["report_to_file"] = run_cli([
            "report", "data/logged_nogroup.csv", "--budget", "0.10",
            "--n-boot", "200", "--out", "data/cli_report.md"])
        out["triage"] = run_cli([
            "triage", "data/logged_nogroup.csv", "--limit", "50",
            "--out", "data/cli_queue.csv"])
        out["curve"] = run_cli(["curve", "data/logged_nogroup.csv"])
        out["evaluate_nogold_degrades"] = run_cli([
            "evaluate", "data/logged_nogold.csv", "--budget", "0.10"])
        out["error_missing_file"] = run_cli([
            "evaluate", "data/does_not_exist.csv"])
        out["error_bad_budget"] = run_cli([
            "evaluate", "data/logged_nogroup.csv",
            "--budget", "1.5"])
        out["version"] = run_cli(["--version"])
        return out
    record("cli", do_cli)

    # ------------------------------------------------- friction probes
    def probe(name, fn):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = fn()
            RESULTS["probes"][name] = {
                "result": clean(out),
                "warnings": [str(w.message) for w in caught]}
        except Exception as exc:
            RESULTS["probes"][name] = {
                "error": "%s: %s" % (type(exc).__name__, exc)}
        print("probe %-34s %s" % (name, RESULTS["probes"][name]
                                  .get("error", "ok")))

    # Flat label list where per-case labels are expected, and back.
    probe("triage_flat_labels", lambda: triage(
        test[:10], labels=LABELS, limit=3))
    probe("review_queue_flat_labels", lambda: review_queue(
        test[:10], labels=LABELS, limit=3))
    probe("quick_report_flat_labels", lambda: quick_report(
        test[:200], gold=test_gold_split[:200], labels=LABELS,
        n_boot=0).splitlines()[:3])
    probe("decide_per_case_labels", lambda: vars(gate.decide(
        test[0], labels=[LABELS])))
    probe("flag_cases_no_cut", lambda: flag_cases(test[:10]))
    probe("evaluate_unfitted_ratio", lambda: evaluate(
        gate, test, test_gold_split, cost_ratios=[7], n_boot=0))
    probe("decide_unknown_threshold_name", lambda: gate.decide(
        test[0], threshold_name="ask_budget=0.5"))
    probe("shadow_duplicate_case_id", lambda: _shadow_dup(gate, test))
    probe("shadow_record_unknown_id", lambda: _shadow_unknown(gate,
                                                             test))
    probe("wrap_predict_bad_sink_strict", lambda: _wrap_bad(test))
    probe("gate_fit_on_test_no_guard", lambda: Gate(
        cost_ratio=20).fit(test, test_gold_split,
                           cost_ratios=[20]).thresholds)
    probe("entropy_gate", lambda: _signal_gate(
        "entropy", cal, cal_gold, test, test_gold_split))
    probe("top1_gate", lambda: _signal_gate(
        "top1", cal, cal_gold, test, test_gold_split))
    probe("nb_gate_saturated", lambda: _nb_gate(
        cal_nb, cal_gold, test_nb, test_gold_split))
    probe("markdown_report_context_as_string", lambda:
          markdown_report(ev["main"], context="one line").splitlines()[:8])
    probe("centroid_scores_x20", lambda: _scaled_gate(cal, cal_gold,
                                                      test,
                                                      test_gold_split,
                                                      20.0))
    probe("nb_scores_div20", lambda: _scaled_gate(cal_nb, cal_gold,
                                                  test_nb,
                                                  test_gold_split,
                                                  0.05))
    probe("console_script_on_path", lambda: {
        "which": __import__("shutil").which("commit-or-ask")})

    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(clean(RESULTS), fh, indent=1)
    print("wrote results.json")


def _scaled_gate(cal, cal_gold, test, test_gold, factor):
    cal_s = [[v * factor for v in s] for s in cal]
    test_s = [[v * factor for v in s] for s in test]
    g = Gate(cost_ratio=20).fit(cal_s, cal_gold, cost_ratios=[20])
    res = evaluate(g, test_s, test_gold, cost_ratios=[20], n_boot=0)
    row = res["by_cost_ratio"][20.0]
    return {"factor": factor, "threshold": g.thresholds[20.0],
            "auroc": res["auroc"], "delta_L": row["delta_L"],
            "ask_rate": row["ask_rate"],
            "check_scores": check_scores(test_s, test_gold)}


def _shadow_dup(gate, test):
    s = ShadowGate(gate)
    s.observe(test[0], case_id="dup")
    s.observe(test[1], case_id="dup")
    s.record_outcome(0, case_id="dup")
    return {"log_len": len(s.log),
            "outcomes_recorded": [e["gold_recorded"] for e in s.log]}


def _shadow_unknown(gate, test):
    s = ShadowGate(gate)
    s.observe(test[0], case_id="a")
    return s.record_outcome(0, case_id="missing")


def _wrap_bad(test):
    def predict(_x):
        return [0.5, 0.2, 0.2, 0.1]
    wrapped = wrap_predict(predict, sink="/nonexistent-dir/x.jsonl",
                           strict=True)
    return wrapped("anything")


def _signal_gate(signal, cal, cal_gold, test, test_gold):
    g = Gate(signal=signal, cost_ratio=20).fit(
        cal, cal_gold, cost_ratios=[20])
    res = evaluate(g, test, test_gold, cost_ratios=[20], n_boot=0)
    row = res["by_cost_ratio"][20.0]
    return {"threshold": g.thresholds[20.0], "auroc": res["auroc"],
            "delta_L": row["delta_L"], "ask_rate": row["ask_rate"]}


def _nb_gate(cal, cal_gold, test, test_gold):
    g = Gate(cost_ratio=20).fit(cal, cal_gold, cost_ratios=[5, 20, 100],
                                ask_budget=0.10)
    res = evaluate(g, test, test_gold, cost_ratios=[5, 20, 100],
                   threshold_names=["ask_budget=0.1"], n_boot=0)
    return {"thresholds": clean(g.thresholds),
            "threshold_info": clean(g.threshold_info),
            "auroc": res["auroc"],
            "by_cost_ratio": clean(res["by_cost_ratio"]),
            "by_threshold": clean(res["by_threshold"]),
            "fit_warnings": clean(g.warnings)}


if __name__ == "__main__":
    main()
