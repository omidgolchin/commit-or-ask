"""Multisource validation: does pricing source conflict help?

Protocol: PROTOCOL.md (frozen 2026-12-22, before this run).
Instrument: BANKING77, two different classifier families trained
on the same 80% of train.csv -- multinomial Naive Bayes
(unigrams+bigrams) and TF-IDF cosine kNN (unigrams, k=15).
Gate thresholds fitted on the held-out 20% of train
(calibration); evaluated on the untouched official test split.
Headline: fused mean_prob margin-only vs the same fusion plus
disagreement penalty strength 1.0, budget door primary, paired
bootstrap interval on the difference. $0, CPU, pure Python.

Run:  python run.py   (data read from ../real-data-2026-12-22/)
Writes results.json and REPORT.md next to this file.
"""
import csv
import heapq
import json
import math
import random
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
DATA = REPO / "experiments" / "real-data-2026-12-22" / "banking77" / "data"

from commit_or_ask import Gate, evaluate, to_probabilities  # noqa: E402
from commit_or_ask.multisource import (  # noqa: E402
    disagreement_report, fuse_sources)

SEED = 20261222
TOKEN = re.compile(r"[a-z0-9']+")


def tokens(text):
    return TOKEN.findall(text.lower())


def read_split(fname):
    with open(DATA / fname, newline="", encoding="utf-8") as fh:
        return [(r["text"], r["category"])
                for r in csv.DictReader(fh)]


# ------------------------------------------------------------- sources
class NaiveBayes:
    """Multinomial NB, alpha=1, unigrams+bigrams, min_df=2.
    Scores are unnormalised log posteriors (logits), 77/case."""

    def fit(self, data, labels):
        self.labels = labels
        idx = {lab: i for i, lab in enumerate(labels)}
        df = Counter()
        docs = []
        for text, lab in data:
            toks = tokens(text)
            feats = toks + [a + " " + b
                            for a, b in zip(toks, toks[1:])]
            docs.append((feats, idx[lab]))
            df.update(set(feats))
        self.vocab = {w for w, c in df.items() if c >= 2}
        counts = [Counter() for _ in labels]
        totals = [0] * len(labels)
        priors = Counter()
        for feats, y in docs:
            priors[y] += 1
            for w in feats:
                if w in self.vocab:
                    counts[y][w] += 1
                    totals[y] += 1
        v = len(self.vocab)
        self.logprior = [math.log(priors[i] / len(data))
                         for i in range(len(labels))]
        self.default = [math.log(1.0 / (totals[i] + v))
                        for i in range(len(labels))]
        self.logp = [{w: math.log((c + 1.0) / (totals[i] + v))
                      for w, c in counts[i].items()}
                     for i in range(len(labels))]
        return self

    def scores(self, text):
        toks = tokens(text)
        feats = [w for w in toks + [a + " " + b for a, b
                                    in zip(toks, toks[1:])]
                 if w in self.vocab]
        out = []
        for i in range(len(self.labels)):
            lp, d = self.logp[i], self.default[i]
            out.append(self.logprior[i]
                       + sum(lp.get(w, d) for w in feats))
        return out


class KnnTfidf:
    """TF-IDF cosine kNN, unigrams, min_df=2, max_df=0.5, k=15.

    Probabilities are cosine-weighted label vote shares among
    the k nearest training documents; uniform when no training
    document shares a token with the query.
    """

    def __init__(self, k=15):
        self.k = k

    def fit(self, data, labels):
        self.labels = labels
        idx = {lab: i for i, lab in enumerate(labels)}
        docs = [(tokens(text), idx[lab]) for text, lab in data]
        df = Counter()
        for toks, _ in docs:
            df.update(set(toks))
        self.idf = {w: math.log((1 + len(docs)) / (1 + c)) + 1.0
                    for w, c in df.items()
                    if 2 <= c <= 0.5 * len(docs)}
        self.doc_labels = []
        self.index = defaultdict(list)  # term -> [(doc, weight)]
        for doc_id, (toks, y) in enumerate(docs):
            vec = self._vector(toks)
            self.doc_labels.append(y)
            for w, weight in vec.items():
                self.index[w].append((doc_id, weight))
        self._sims = [0.0] * len(docs)
        return self

    def _vector(self, toks):
        counts = Counter(w for w in toks if w in self.idf)
        vec = {w: (1.0 + math.log(c)) * self.idf[w]
               for w, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            return {}
        return {w: v / norm for w, v in vec.items()}

    def probabilities(self, text):
        query = self._vector(tokens(text))
        sims = self._sims
        touched = []
        for w, weight in query.items():
            for doc_id, doc_weight in self.index.get(w, ()):
                if sims[doc_id] == 0.0:
                    touched.append(doc_id)
                sims[doc_id] += weight * doc_weight
        neighbours = heapq.nlargest(
            self.k, ((sims[d], d) for d in touched))
        for doc_id in touched:
            sims[doc_id] = 0.0
        if not neighbours:
            return [1.0 / len(self.labels)] * len(self.labels)
        votes = [0.0] * len(self.labels)
        for sim, doc_id in neighbours:
            votes[self.doc_labels[doc_id]] += sim
        total = sum(votes)
        return [v / total for v in votes]


# ------------------------------------------------------------- helpers
def margin(case):
    ordered = sorted(case, reverse=True)
    return ordered[0] - ordered[1]


def choice(case):
    return max(range(len(case)), key=lambda i: case[i])


def auroc_from_margins(margins, correct):
    """P(wrong case has lower margin than a correct case)."""
    rows = sorted(zip(margins, correct))
    n_wrong = sum(1 for _, c in rows if not c)
    n_right = len(rows) - n_wrong
    if not n_wrong or not n_right:
        return None
    rank_sum_wrong = 0.0
    i = 0
    while i < len(rows):
        j = i
        wrong_in_tie = 0
        while j < len(rows) and rows[j][0] == rows[i][0]:
            if not rows[j][1]:
                wrong_in_tie += 1
            j += 1
        rank_sum_wrong += wrong_in_tie * (i + 1 + j) / 2.0
        i = j
    return ((n_wrong * n_right + n_wrong * (n_wrong + 1) / 2.0
             - rank_sum_wrong) / (n_wrong * n_right))


def run_arm(name, cal_cases, cal_gold, test_cases, test_gold):
    gate = Gate(score_type="probabilities", signal="margin",
                cost_ratio=20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate.fit(cal_cases, cal_gold, ask_budget=0.10)
        result = evaluate(gate, test_cases, test_gold,
                          threshold_names=["ask_budget=0.1"],
                          n_boot=1000, seed=SEED)
    price = result["by_cost_ratio"][20.0]
    budget = result["by_threshold"]["ask_budget=0.1"]
    arm = {
        "name": name,
        "error_rate": result["error_rate_always_commit"],
        "auroc": result["auroc"],
        "price_door": {
            "threshold": gate.thresholds[20.0],
            "delta_L": price["delta_L"],
            "delta_L_ci": price["delta_L_ci"],
            "ask_rate": price["ask_rate"],
            "wrong_commits_per_100":
                price["wrong_commits_per_100"],
            "degeneracy": price["degeneracy"],
        },
        "budget_door": {
            "threshold": gate.named_thresholds["ask_budget=0.1"],
            "delta_L": budget["delta_L"],
            "delta_L_ci": budget["delta_L_ci"],
            "ask_rate": budget["ask_rate"],
            "wrong_commits_per_100":
                budget["wrong_commits_per_100"],
            "degeneracy": budget["degeneracy"],
        },
        "warnings": [str(w.message) for w in caught],
    }
    print("%-28s err %.4f auroc %.4f budget dL %+.4f "
          "(ask %.3f) price dL %+.4f (ask %.3f)"
          % (name, arm["error_rate"], arm["auroc"],
             budget["delta_L"], budget["ask_rate"],
             price["delta_L"], price["ask_rate"]), flush=True)
    return arm, gate


def paired_bootstrap(plain_cases, pen_cases, gold, plain_gate,
                     pen_gate, n_boot=2000):
    """Paired intervals: penalised minus margin-only, same cases.

    Thresholds frozen from calibration; always-commit loss
    cancels in the difference, so per-case gate losses suffice.
    """
    n = len(gold)
    doors = {}
    for door, plain_thr, pen_thr in (
            ("budget",
             plain_gate.named_thresholds["ask_budget=0.1"],
             pen_gate.named_thresholds["ask_budget=0.1"]),
            ("price", plain_gate.thresholds[20.0],
             pen_gate.thresholds[20.0])):
        diffs = []
        for plain, pen, g in zip(plain_cases, pen_cases, gold):
            losses = []
            for case, thr in ((plain, plain_thr), (pen, pen_thr)):
                if margin(case) < thr:
                    losses.append(1.0)
                elif choice(case) != g:
                    losses.append(20.0)
                else:
                    losses.append(0.0)
            diffs.append(losses[1] - losses[0])
        doors[door] = diffs
    plain_margins = [margin(c) for c in plain_cases]
    pen_margins = [margin(c) for c in pen_cases]
    correct = [choice(c) == g for c, g in zip(plain_cases, gold)]
    rng = random.Random(SEED)
    boot = {"budget": [], "price": [], "auroc": []}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        for door in ("budget", "price"):
            boot[door].append(
                sum(doors[door][i] for i in idx) / n)
        sample_correct = [correct[i] for i in idx]
        plain_auroc = auroc_from_margins(
            [plain_margins[i] for i in idx], sample_correct)
        pen_auroc = auroc_from_margins(
            [pen_margins[i] for i in idx], sample_correct)
        if plain_auroc is not None and pen_auroc is not None:
            boot["auroc"].append(pen_auroc - plain_auroc)
    out = {}
    for key, values in boot.items():
        values.sort()
        out[key] = {
            "diff": (sum(doors[key]) / n if key in doors else
                     auroc_from_margins(pen_margins, correct)
                     - auroc_from_margins(plain_margins, correct)),
            "ci95": [values[int(0.025 * len(values))],
                     values[int(0.975 * len(values)) - 1]],
            "n_boot": len(values),
        }
    return out


# ------------------------------------------------------------- main
def main():
    labels = json.loads((DATA / "categories.json").read_text())
    train_rows = read_split("train.csv")
    test_rows = read_split("test.csv")
    label_index = {lab: i for i, lab in enumerate(labels)}

    rng = random.Random(SEED)
    by_label = defaultdict(list)
    for row in train_rows:
        by_label[row[1]].append(row)
    classifier_train, calibration = [], []
    for lab in labels:
        rows = by_label[lab][:]
        rng.shuffle(rows)
        n_cal = max(1, round(0.2 * len(rows)))
        calibration.extend(rows[:n_cal])
        classifier_train.extend(rows[n_cal:])
    print("classifier-train %d calibration %d test %d"
          % (len(classifier_train), len(calibration),
             len(test_rows)), flush=True)

    nb = NaiveBayes().fit(classifier_train, labels)
    knn = KnnTfidf(k=15).fit(classifier_train, labels)

    def source_scores(rows):
        nb_logits = [nb.scores(text) for text, _ in rows]
        knn_probs = [knn.probabilities(text) for text, _ in rows]
        gold = [label_index[lab] for _, lab in rows]
        return nb_logits, knn_probs, gold

    cal_nb, cal_knn, cal_gold = source_scores(calibration)
    test_nb, test_knn, test_gold = source_scores(test_rows)
    cal_nb_probs = [to_probabilities(s) for s in cal_nb]
    test_nb_probs = [to_probabilities(s) for s in test_nb]

    fused = {}
    for fusion in ("mean_prob", "geometric", "rank", "primary"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cal_fused = fuse_sources(
                [cal_nb, cal_knn], fusion=fusion,
                score_types=["logits", "probabilities"])
            test_fused = fuse_sources(
                [test_nb, test_knn], fusion=fusion,
                score_types=["logits", "probabilities"])
        fused[fusion] = (cal_fused, test_fused,
                         [str(w.message) for w in caught])

    arms = {}
    gates = {}
    arm_defs = [
        ("nb_only", cal_nb_probs, test_nb_probs),
        ("knn_only", cal_knn, test_knn),
        ("mean_prob_margin_only",
         fused["mean_prob"][0].cases, fused["mean_prob"][1].cases),
        ("mean_prob_penalised_s1",
         fused["mean_prob"][0].penalised(1.0),
         fused["mean_prob"][1].penalised(1.0)),
        ("geometric_penalised_s1",
         fused["geometric"][0].penalised(1.0),
         fused["geometric"][1].penalised(1.0)),
        ("rank_penalised_s1",
         fused["rank"][0].penalised(1.0),
         fused["rank"][1].penalised(1.0)),
        ("primary_nb_penalised_s1",
         fused["primary"][0].penalised(1.0),
         fused["primary"][1].penalised(1.0)),
        ("mean_prob_penalised_s0.5",
         fused["mean_prob"][0].penalised(0.5),
         fused["mean_prob"][1].penalised(0.5)),
        ("mean_prob_penalised_s2",
         fused["mean_prob"][0].penalised(2.0),
         fused["mean_prob"][1].penalised(2.0)),
    ]
    for name, cal_cases, test_cases in arm_defs:
        arms[name], gates[name] = run_arm(
            name, cal_cases, cal_gold, test_cases, test_gold)

    headline = paired_bootstrap(
        fused["mean_prob"][1].cases,
        fused["mean_prob"][1].penalised(1.0),
        test_gold, gates["mean_prob_margin_only"],
        gates["mean_prob_penalised_s1"])
    print("headline budget diff %+.4f CI [%+.4f, %+.4f]; "
          "price diff %+.4f CI [%+.4f, %+.4f]; "
          "auroc diff %+.4f CI [%+.4f, %+.4f]"
          % (headline["budget"]["diff"], *headline["budget"]["ci95"],
             headline["price"]["diff"], *headline["price"]["ci95"],
             headline["auroc"]["diff"], *headline["auroc"]["ci95"]),
          flush=True)

    # Conflict descriptives on test, fused mean_prob.
    test_fused = fused["mean_prob"][1]
    report = disagreement_report(test_fused, gold=test_gold, bins=5)
    disagree_idx = [i for i, ch in enumerate(
        test_fused.source_choices) if ch[0] != ch[1]]
    agree_idx = [i for i in range(len(test_gold))
                 if i not in set(disagree_idx)]
    def error_on(idx, choices):
        return (sum(1 for i in idx if choices[i] != test_gold[i])
                / len(idx)) if idx else None
    nb_choices = [ch[0] for ch in test_fused.source_choices]
    knn_choices = [ch[1] for ch in test_fused.source_choices]
    descriptives = {
        "source_top_agreement_rate":
            report["pairwise_top_agreement"][0][1],
        "mean_disagreement": report["mean_disagreement"],
        "auroc_disagreement": report["auroc_disagreement"],
        "nb_error_rate": error_on(range(len(test_gold)), nb_choices),
        "knn_error_rate": error_on(
            range(len(test_gold)), knn_choices),
        "fused_error_rate": report["error_rate"],
        "agree": {"n": len(agree_idx),
                  "fused_error_rate": error_on(
                      agree_idx, test_fused.fused_choices)},
        "disagree": {
            "n": len(disagree_idx),
            "fused_error_rate": error_on(
                disagree_idx, test_fused.fused_choices),
            "nb_error_rate": error_on(disagree_idx, nb_choices),
            "knn_error_rate": error_on(disagree_idx, knn_choices),
            "exactly_one_source_right_rate": (
                sum(1 for i in disagree_idx
                    if (nb_choices[i] == test_gold[i])
                    != (knn_choices[i] == test_gold[i]))
                / len(disagree_idx)) if disagree_idx else None,
            "both_wrong_rate": (
                sum(1 for i in disagree_idx
                    if nb_choices[i] != test_gold[i]
                    and knn_choices[i] != test_gold[i])
                / len(disagree_idx)) if disagree_idx else None,
        },
        "bins": report["bins"],
        "subsets": report["subsets"],
        "fusion_warnings": fused["mean_prob"][2],
    }

    results = {
        "protocol": "PROTOCOL.md frozen 2026-12-22 before run",
        "seed": SEED,
        "n_classifier_train": len(classifier_train),
        "n_calibration": len(calibration),
        "n_test": len(test_rows),
        "arms": arms,
        "headline_penalised_minus_margin_only": headline,
        "descriptives": descriptives,
    }
    (HERE / "results.json").write_text(
        json.dumps(results, indent=2) + "\n")
    (HERE / "REPORT.md").write_text(make_report(results))
    print("wrote results.json and REPORT.md")


def fmt(x, digits=4):
    return "n/a" if x is None else "%.*f" % (digits, x)


def make_report(r):
    arms = r["arms"]
    head = r["headline_penalised_minus_margin_only"]
    desc = r["descriptives"]
    budget = head["budget"]
    helps = budget["diff"] < 0 and budget["ci95"][1] < 0
    lines = [
        "# Multisource (conflicting evidence) validation",
        "",
        "Protocol frozen before the run: `PROTOCOL.md`. "
        "BANKING77, Naive Bayes (unigrams+bigrams) + TF-IDF "
        "cosine kNN (k=15), both trained on %d rows; gate "
        "thresholds fitted on %d calibration rows; evaluated on "
        "the untouched official test split (%d rows). "
        "Gate(score_type=\"probabilities\", signal=\"margin\"), "
        "cost_ratio=20, ask_budget=0.10."
        % (r["n_classifier_train"], r["n_calibration"],
           r["n_test"]),
        "",
        "## Conflict descriptives (test)",
        "",
        "- Source top-choice agreement: %s; mean disagreement "
        "%s; disagreement alone as an error detector: AUROC %s."
        % (fmt(desc["source_top_agreement_rate"]),
           fmt(desc["mean_disagreement"]),
           fmt(desc["auroc_disagreement"])),
        "- Error rates: NB %s, kNN %s, fused mean_prob %s."
        % (fmt(desc["nb_error_rate"]), fmt(desc["knn_error_rate"]),
           fmt(desc["fused_error_rate"])),
        "- Sources agree (%d cases): fused error %s. Sources "
        "disagree on the top choice (%d cases): fused error %s, "
        "NB error %s, kNN error %s; exactly one source right on "
        "%s of disagreeing cases, both wrong on %s."
        % (desc["agree"]["n"], fmt(desc["agree"]["fused_error_rate"]),
           desc["disagree"]["n"],
           fmt(desc["disagree"]["fused_error_rate"]),
           fmt(desc["disagree"]["nb_error_rate"]),
           fmt(desc["disagree"]["knn_error_rate"]),
           fmt(desc["disagree"]["exactly_one_source_right_rate"]),
           fmt(desc["disagree"]["both_wrong_rate"])),
        "",
        "| disagreement bin | n | mean disagreement | "
        "mean margin | error rate |",
        "|---|---|---|---|---|",
    ]
    for b in desc["bins"]:
        lines.append("| [%.1f, %.1f%s | %d | %s | %s | %s |"
                     % (b["lo"], b["hi"],
                        "]" if b["hi"] == 1.0 else ")",
                        b["n"], fmt(b["mean_disagreement"]),
                        fmt(b["mean_margin"]),
                        fmt(b["error_rate"])))
    lines += [
        "",
        "## Arms (test; delta_L negative is good, priced at "
        "cost_ratio=20)",
        "",
        "| arm | error | AUROC | budget delta_L (ask rate) | "
        "price delta_L (ask rate) |",
        "|---|---|---|---|---|",
    ]
    for name, arm in arms.items():
        lines.append(
            "| %s | %s | %s | %+.4f (%.3f) | %+.4f (%.3f) |"
            % (name, fmt(arm["error_rate"]), fmt(arm["auroc"]),
               arm["budget_door"]["delta_L"],
               arm["budget_door"]["ask_rate"],
               arm["price_door"]["delta_L"],
               arm["price_door"]["ask_rate"]))
    degeneracies = [
        "%s %s door: %s" % (name, door, arm[door + "_door"]
                             ["degeneracy"])
        for name, arm in arms.items()
        for door in ("budget", "price")
        if arm[door + "_door"]["degeneracy"]]
    lines += ["", "## Headline: penalised minus margin-only "
              "(mean_prob, strength 1.0)", ""]
    lines.append(
        "- Budget door delta_L difference: %+.4f, paired 95%% "
        "interval [%+.4f, %+.4f] (2,000 resamples, thresholds "
        "frozen). Negative means penalising conflict saves loss "
        "at the same ask budget."
        % (budget["diff"], budget["ci95"][0], budget["ci95"][1]))
    lines.append(
        "- Price door delta_L difference: %+.4f, paired 95%% "
        "interval [%+.4f, %+.4f]."
        % (head["price"]["diff"], head["price"]["ci95"][0],
           head["price"]["ci95"][1]))
    lines.append(
        "- AUROC difference: %+.4f, paired 95%% interval "
        "[%+.4f, %+.4f]."
        % (head["auroc"]["diff"], head["auroc"]["ci95"][0],
           head["auroc"]["ci95"][1]))
    lines += ["", "## Verdict (protocol decision rule)", ""]
    if helps:
        lines.append(
            "Disagreement penalisation helps here: the budget-"
            "door difference is negative with its interval "
            "excluding 0. That licenses trying it on other "
            "source pairs, not a general claim -- one dataset, "
            "two sources trained on the same split.")
    else:
        lines.append(
            "Not demonstrated here: by the frozen rule (budget-"
            "door difference negative with paired interval "
            "excluding 0), explicit disagreement penalisation "
            "did not beat the fused margin alone on this "
            "testbed. The fused margin already prices part of "
            "the conflict, and these sources share training "
            "data, so their errors are correlated exactly where "
            "a conflict signal would need independence. This "
            "does not rule out less-correlated sources "
            "(different data, retriever + classifier, model + "
            "rules); it says the penalty is not free value on "
            "top of fusion for sources like these.")
    if degeneracies:
        lines += ["", "Degenerate doors (reported, not hidden):"]
        lines += ["- " + d for d in degeneracies]
    lines += [
        "",
        "## Limits",
        "",
        "One dataset; both sources trained on the same split "
        "(correlated errors); fusion rule, equal weights and "
        "strength 1.0 chosen in advance, not learned; kNN vote "
        "shares are coarse (k=15); bootstrap intervals hold "
        "thresholds fixed (test sampling noise, not calibration "
        "noise). Strength 0.5/2.0 arms are sensitivity only -- "
        "picking the best-looking strength from this table "
        "would be test-set tuning.",
        "",
        "Reproduce: `python run.py` (reads BANKING77 from "
        "`../real-data-2026-12-22/banking77/data/`).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
