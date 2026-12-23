"""Multisource validation extension: AG News, FEVER, HotpotQA.

Protocol: PROTOCOL.md (frozen 2026-12-22, before this run).
Mirrors experiments/multisource-2026-12-22/ (BANKING77): two
diverse sources per dataset, fused mean_prob margin-only vs the
same fusion plus disagreement penalty strength 1.0 (predeclared),
Gate(score_type="probabilities", signal="margin"), cost_ratio=20,
ask_budget=0.10, thresholds fitted on calibration only, paired
bootstrap 2,000 resamples seed 20261222, decision rule: budget-door
delta_L difference negative with 95% interval excluding 0.
$0, CPU. numpy/scipy sparse for AG News / FEVER kNN and Naive
Bayes; pyarrow only to read the HotpotQA parquet (as in the
earlier HotpotQA run).

Run:  python run.py
Writes results.json and REPORT.md next to this file.
"""
import csv
import json
import math
import random
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
EXP = REPO / "experiments"

from commit_or_ask import Gate, evaluate, to_probabilities  # noqa: E402
from commit_or_ask.multisource import fuse_sources  # noqa: E402

SEED = 20261222
TOKEN = re.compile(r"[a-z0-9']+")
TOKEN_SIMPLE = re.compile(r"[a-z0-9]+")
T0 = time.time()


def log(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)


def tokens(text):
    return TOKEN.findall(text.lower())


# ------------------------------------------------------------- helpers
def margin(case):
    ordered = sorted(case, reverse=True)
    return ordered[0] - ordered[1]


def choice(case):
    return max(range(len(case)), key=lambda i: case[i])


def auroc_from_margins(margins, correct):
    """P(wrong case has lower margin than a correct case), ties 0.5.

    Same definition as the BANKING77 run's rank formula.
    """
    margins = np.asarray(margins, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    n_wrong = int((~correct).sum())
    n_right = int(correct.sum())
    if not n_wrong or not n_right:
        return None
    ranks = rankdata(margins)  # ascending, average ranks for ties
    rank_sum_wrong = float(ranks[~correct].sum())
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
    log("  %-28s err %.4f auroc %.4f budget dL %+.4f "
        "(ask %.3f) price dL %+.4f (ask %.3f)"
        % (name, arm["error_rate"], arm["auroc"],
           budget["delta_L"], budget["ask_rate"],
           price["delta_L"], price["ask_rate"]))
    return arm, gate


def paired_bootstrap(plain_cases, pen_cases, correct, plain_gate,
                     pen_gate, n_boot=2000):
    """Paired intervals: penalised minus margin-only, same cases.

    Thresholds frozen from calibration; always-commit loss
    cancels in the difference, so per-case gate losses suffice.
    `correct` is the fused choice's correctness per test case
    (plain and penalised choices are identical: shrinking toward
    uniform preserves argmax). Resampling: numpy default_rng
    seeded 20261222 (same seed and percentile method as the
    BANKING77 run; different generator stream).
    """
    n = len(correct)
    plain_margins = np.array([margin(c) for c in plain_cases])
    pen_margins = np.array([margin(c) for c in pen_cases])
    correct = np.asarray(correct, dtype=bool)
    diffs = {}
    for door, plain_thr, pen_thr in (
            ("budget",
             plain_gate.named_thresholds["ask_budget=0.1"],
             pen_gate.named_thresholds["ask_budget=0.1"]),
            ("price", plain_gate.thresholds[20.0],
             pen_gate.thresholds[20.0])):
        def losses(margins, thr):
            return np.where(margins < thr, 1.0,
                            np.where(correct, 0.0, 20.0))
        diffs[door] = losses(pen_margins, pen_thr) \
            - losses(plain_margins, plain_thr)
    rng = np.random.default_rng(SEED)
    boot = {"budget": [], "price": [], "auroc": []}
    done = 0
    while done < n_boot:
        take = min(250, n_boot - done)
        idx = rng.integers(0, n, size=(take, n))
        for door in ("budget", "price"):
            boot[door].extend(
                (diffs[door][idx].mean(axis=1)).tolist())
        for row in idx:
            sample_correct = correct[row]
            plain_auroc = auroc_from_margins(
                plain_margins[row], sample_correct)
            pen_auroc = auroc_from_margins(
                pen_margins[row], sample_correct)
            if plain_auroc is not None and pen_auroc is not None:
                boot["auroc"].append(pen_auroc - plain_auroc)
        done += take
    out = {}
    for key, values in boot.items():
        values = sorted(values)
        out[key] = {
            "diff": (float(diffs[key].mean()) if key in diffs else
                     auroc_from_margins(pen_margins, correct)
                     - auroc_from_margins(plain_margins, correct)),
            "ci95": [values[int(0.025 * len(values))],
                     values[int(0.975 * len(values)) - 1]],
            "n_boot": len(values),
        }
    return out


# ------------------------------------------------- sparse text sources
def count_matrix(token_lists, vocab):
    rows, cols, vals = [], [], []
    for i, toks in enumerate(token_lists):
        for tok, c in Counter(toks).items():
            j = vocab.get(tok)
            if j is not None:
                rows.append(i)
                cols.append(j)
                vals.append(c)
    return sparse.csr_matrix(
        (vals, (rows, cols)),
        shape=(len(token_lists), len(vocab)), dtype=np.float64)


def tfidf_normalised(X, idf):
    X = X.copy()
    X.data = 1.0 + np.log(X.data)
    X = X.multiply(idf).tocsr()
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    norms[norms == 0] = 1.0
    return X.multiply(1.0 / norms[:, None]).tocsr()


class KnnTfidfSparse:
    """TF-IDF cosine kNN, unigrams, min_df=2, max_df=0.5, k=15.

    Same source definition as the BANKING77 run's inverted-index
    kNN (sublinear TF, idf log((1+N)/(1+df))+1, cosine-weighted
    label vote shares, uniform when no neighbour has positive
    similarity), computed with sparse matrix products.
    """

    def __init__(self, k=15):
        self.k = k

    def fit(self, token_lists, labels, n_labels):
        self.n_labels = n_labels
        self.train_labels = np.asarray(labels)
        df = Counter()
        for toks in token_lists:
            df.update(set(toks))
        n = len(token_lists)
        self.vocab = {w: i for i, w in enumerate(sorted(
            w for w, c in df.items() if 2 <= c <= 0.5 * n))}
        self.idf = np.array([
            math.log((1 + n) / (1 + df[w])) + 1.0
            for w in sorted(self.vocab, key=self.vocab.get)])
        X = count_matrix(token_lists, self.vocab)
        self.X_train = tfidf_normalised(X, self.idf)
        return self

    def probabilities(self, token_lists):
        Xq = tfidf_normalised(
            count_matrix(token_lists, self.vocab), self.idf)
        out = []
        for start in range(0, Xq.shape[0], 500):
            # Sparse x sparse, densified per chunk only: densifying
            # the whole training matrix first OOM-killed a rerun.
            sims = (Xq[start:start + 500]
                    @ self.X_train.T).toarray()
            top = np.argpartition(
                -sims, self.k, axis=1)[:, :self.k]
            for r in range(sims.shape[0]):
                votes = np.zeros(self.n_labels)
                for doc_id in top[r]:
                    sim = sims[r, doc_id]
                    if sim > 0:
                        votes[self.train_labels[doc_id]] += sim
                total = votes.sum()
                if total == 0:
                    out.append([1.0 / self.n_labels]
                               * self.n_labels)
                else:
                    out.append((votes / total).tolist())
        return out


# ------------------------------------------------------------- AG News
def build_agnews():
    data = EXP / "real-data-2026-12-22" / "agnews" / "data"

    def read(fname):
        texts, gold = [], []
        with open(data / fname, newline="", encoding="utf-8",
                  errors="replace") as fh:
            for row in csv.reader(fh):
                gold.append(int(row[0]) - 1)
                texts.append(row[1] + " " + row[2])
        return texts, gold

    train_texts, train_gold = read("train.csv")
    test_texts, test_gold = read("test.csv")
    rng = random.Random(SEED)
    cal_idx, clf_idx = [], []
    for c in range(4):
        idx = [i for i, g in enumerate(train_gold) if g == c]
        rng.shuffle(idx)
        clf_idx.extend(idx[:5000])
        cal_idx.extend(idx[5000:6000])
    clf_texts = [train_texts[i] for i in clf_idx]
    clf_gold = [train_gold[i] for i in clf_idx]
    cal_texts = [train_texts[i] for i in cal_idx]
    cal_gold = [train_gold[i] for i in cal_idx]
    log("AG News: classifier-train %d calibration %d test %d"
        % (len(clf_texts), len(cal_texts), len(test_texts)))

    def feats(text):
        toks = tokens(text)
        return toks + [a + " " + b for a, b in zip(toks, toks[1:])]

    clf_feats = [feats(t) for t in clf_texts]
    df = Counter()
    for f in clf_feats:
        df.update(set(f))
    vocab = {w: i for i, w in enumerate(sorted(
        w for w, c in df.items() if c >= 2))}
    log("AG News NB vocab (uni+bigram, min_df=2): %d" % len(vocab))
    X_clf = count_matrix(clf_feats, vocab)
    y = np.asarray(clf_gold)
    log_theta = np.zeros((4, len(vocab)))
    for c in range(4):
        counts = np.asarray(X_clf[y == c].sum(axis=0)).ravel()
        log_theta[c] = np.log((counts + 1.0)
                              / (counts.sum() + len(vocab)))
    log_prior = np.log([np.mean(y == c) for c in range(4)])

    def nb_scores(texts):
        X = count_matrix([feats(t) for t in texts], vocab)
        return (np.asarray(X @ log_theta.T) + log_prior).tolist()

    knn = KnnTfidfSparse(k=15).fit(
        [tokens(t) for t in clf_texts], clf_gold, 4)
    log("AG News kNN vocab (unigram, min_df=2, max_df=0.5): %d"
        % len(knn.vocab))
    return {
        "key": "agnews",
        "title": "AG News (4 classes)",
        "source_a": "Naive Bayes (unigrams+bigrams)",
        "source_b": "TF-IDF cosine kNN (k=15)",
        "n_classifier_train": len(clf_texts),
        "cal_a": nb_scores(cal_texts),
        "test_a": nb_scores(test_texts),
        "cal_b": knn.probabilities([tokens(t) for t in cal_texts]),
        "test_b": knn.probabilities(
            [tokens(t) for t in test_texts]),
        "score_types": ["logits", "probabilities"],
        "cal_gold": cal_gold,
        "test_gold": test_gold,
        "gold_is_set": False,
        "setup": ("Seeded stratified subsample of train.csv: "
                  "20,000 classifier-train (5,000/class) / 4,000 "
                  "calibration (1,000/class), disjoint; evaluated "
                  "on the full official test split (7,600). "
                  "Source A: multinomial Naive Bayes, alpha=1, "
                  "unigrams+bigrams, min_df=2. Source B: TF-IDF "
                  "cosine kNN, unigrams, min_df=2, max_df=0.5, "
                  "k=15, cosine-weighted vote shares."),
    }


# --------------------------------------------------------------- FEVER
FEVER_LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
FEVER_STOP = set("the a an of to in and or is was were are be been "
                 "by for with on at as it its he she they his her "
                 "their this that from".split())
FEVER_NEG = {"not", "no", "never", "none", "without"}
FEVER_TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def fever_toks(text):
    return FEVER_TOK.findall(text.lower().replace("-lrb-", " ")
                              .replace("-rrb-", " "))


def fever_evidence_text(row):
    return " ".join(ev[2] for ev in row["evidence"]
                    if len(ev) > 2)


def fever_features(row):
    # Copied from experiments/real-data-2026-12-22/fever/run.py.
    claim = fever_toks(row["claim"])
    evid = fever_toks(fever_evidence_text(row))
    cs = [t for t in claim if t not in FEVER_STOP]
    es = [t for t in evid if t not in FEVER_STOP]
    cset, eset = set(cs), set(es)
    shared = cset & eset
    f = Counter()
    for t in cs:
        f["C_" + t] += 1
    for t in shared:
        f["S_" + t] += 2
    for t in cset - eset:
        f["CO_" + t] += 1
    f["OVL_%d" % min(9, int(10 * len(shared)
                             / max(1, len(cset))))] += 3
    if any(t in FEVER_NEG for t in claim):
        f["NEG_C"] += 2
    if any(t in FEVER_NEG for t in evid):
        f["NEG_E"] += 2
    cnum = {t for t in claim if any(ch.isdigit() for ch in t)}
    enum = {t for t in evid if any(ch.isdigit() for ch in t)}
    if cnum and cnum <= enum:
        f["NUM_MATCH"] += 3
    if cnum and not cnum <= enum:
        f["NUM_MISMATCH"] += 3
    f["NEV_%d" % min(3, len(row["evidence"]))] += 1
    return f


class FeverNB:
    """Interaction-feature NB, alpha=1, min_df=3, uniform prior.
    Copied from experiments/real-data-2026-12-22/fever/run.py."""

    def fit(self, rows):
        df = Counter()
        docs = []
        for row in rows:
            f = fever_features(row)
            docs.append((f, row["label"]))
            for k in f:
                df[k] += 1
        self.vocab = {k for k, v in df.items() if v >= 3}
        count = {lab: Counter() for lab in FEVER_LABELS}
        total = {lab: 0.0 for lab in FEVER_LABELS}
        for f, label in docs:
            for k, v in f.items():
                if k in self.vocab:
                    count[label][k] += v
                    total[label] += v
        v_size = len(self.vocab)
        self.logp = {
            lab: {k: math.log((count[lab][k] + 1.0)
                              / (total[lab] + v_size))
                  for k in self.vocab}
            for lab in FEVER_LABELS}
        return self

    def scores(self, row):
        f = fever_features(row)
        out = []
        for label in FEVER_LABELS:
            s = math.log(1.0 / 3.0)
            lp = self.logp[label]
            for k, v in f.items():
                if k in lp:
                    s += v * lp[k]
            out.append(s)
        return out


def build_fever():
    path = (EXP / "real-data-2026-12-22" / "fever" / "data"
            / "fever_sample.json")
    data = json.loads(path.read_text())
    train_rows, val_rows = data["train"], data["validation"]
    label_index = {lab: i for i, lab in enumerate(FEVER_LABELS)}

    # Calibration/test split grouped by original_id, stratified by
    # label, half/half, seed 20261222 (as in fever/run.py).
    groups = {}
    for i, row in enumerate(val_rows):
        groups.setdefault(row["original_id"], []).append(i)
    by_label = defaultdict(list)
    for oid, idx in groups.items():
        by_label[val_rows[idx[0]]["label"]].append(idx)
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
    cal_rows = [val_rows[i] for i in cal_idx]
    test_rows = [val_rows[i] for i in test_idx]
    log("FEVER: train %d calibration %d test %d"
        % (len(train_rows), len(cal_rows), len(test_rows)))

    nb = FeverNB().fit(train_rows)
    log("FEVER NB vocab (interaction features, min_df=3): %d"
        % len(nb.vocab))

    def pooled(row):
        return TOKEN_SIMPLE.findall(
            (row["claim"] + " " + fever_evidence_text(row)).lower())

    knn = KnnTfidfSparse(k=15).fit(
        [pooled(r) for r in train_rows],
        [label_index[r["label"]] for r in train_rows], 3)
    log("FEVER kNN vocab (unigram, min_df=2, max_df=0.5): %d"
        % len(knn.vocab))
    return {
        "key": "fever",
        "title": "FEVER (3 classes, gold evidence given)",
        "source_a": "interaction-feature Naive Bayes",
        "source_b": "TF-IDF cosine kNN (k=15)",
        "n_classifier_train": len(train_rows),
        "cal_a": [nb.scores(r) for r in cal_rows],
        "test_a": [nb.scores(r) for r in test_rows],
        "cal_b": knn.probabilities([pooled(r) for r in cal_rows]),
        "test_b": knn.probabilities([pooled(r) for r in test_rows]),
        "score_types": ["logits", "probabilities"],
        "cal_gold": [label_index[r["label"]] for r in cal_rows],
        "test_gold": [label_index[r["label"]] for r in test_rows],
        "gold_is_set": False,
        "setup": ("Sources trained on the 6,000-row train sample; "
                  "validation sample split calibration/test "
                  "grouped by original_id and stratified by label "
                  "(seed 20261222). Source A: interaction-feature "
                  "Naive Bayes as in fever/run.py (claim tokens, "
                  "shared claim/evidence tokens x2, claim-only "
                  "tokens, overlap bucket, negation/number flags; "
                  "alpha=1, min_df=3, uniform prior). Source B: "
                  "TF-IDF cosine kNN (k=15) over pooled "
                  "claim+evidence text, unigrams, min_df=2, "
                  "max_df=0.5. Both see the gold evidence."),
    }


# ------------------------------------------------------------ HotpotQA
def hotpot_shares(question, docs):
    """Two lexical retrievers over the candidate paragraphs.

    A: TF-IDF cosine (sublinear TF, idf log((1+N)/(1+df))+1 over
    candidates), clipped at 0, renormalised to shares.
    B: BM25 (k1=1.5, b=0.75, idf log(1+(N-df+0.5)/(df+0.5)),
    summed over unique query terms), clipped at 0, renormalised.
    Uniform shares when a retriever scores everything 0.
    """
    n = len(docs)
    doc_tf = [Counter(TOKEN_SIMPLE.findall(d.lower()))
              for d in docs]
    doc_len = [sum(tf.values()) for tf in doc_tf]
    avg_len = sum(doc_len) / n if n else 0.0
    df = Counter()
    for tf in doc_tf:
        df.update(tf.keys())
    query_tf = Counter(TOKEN_SIMPLE.findall(question.lower()))

    def idf_a(term):
        return math.log((1 + n) / (1 + df.get(term, 0))) + 1.0

    def vec(tf):
        v = {t: (1.0 + math.log(c)) * idf_a(t)
             for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    qv = vec(query_tf)
    scores_a = []
    for tf in doc_tf:
        dv = vec(tf)
        scores_a.append(sum(qv.get(t, 0.0) * x
                            for t, x in dv.items()))

    k1, b = 1.5, 0.75
    scores_b = []
    for tf, length in zip(doc_tf, doc_len):
        s = 0.0
        for term in query_tf:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf_b = math.log(
                1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * length
                                 / (avg_len or 1.0))
            s += idf_b * freq * (k1 + 1.0) / denom
        scores_b.append(s)

    def shares(scores):
        clipped = [max(0.0, s) for s in scores]
        total = sum(clipped)
        if total == 0:
            return [1.0 / n] * n
        return [s / total for s in clipped]

    return shares(scores_a), shares(scores_b)


def build_hotpotqa():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is needed to read validation.parquet "
            "(pip install pyarrow); it is not used for anything "
            "else") from exc
    path = EXP / "hotpotqa" / "data" / "validation.parquet"
    rows = pq.read_table(path).to_pylist()
    rng = random.Random(SEED)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    half = len(idx) // 2
    splits = {"cal": idx[:half], "test": idx[half:]}
    out = {"cal_a": [], "cal_b": [], "cal_gold": [],
           "test_a": [], "test_b": [], "test_gold": []}
    excluded = {}
    for split, indices in splits.items():
        n_excluded = 0
        for i in indices:
            row = rows[i]
            titles = list(row["context"]["title"])
            texts = [" ".join(s)
                     for s in row["context"]["sentences"]]
            gold_titles = set(row["supporting_facts"]["title"])
            gold = {j for j, t in enumerate(titles)
                    if t in gold_titles}
            if len(titles) < 2 or not gold:
                n_excluded += 1
                continue
            docs = [t + " " + x for t, x in zip(titles, texts)]
            shares_a, shares_b = hotpot_shares(
                row["question"], docs)
            out[split + "_a"].append(shares_a)
            out[split + "_b"].append(shares_b)
            out[split + "_gold"].append(sorted(gold))
        excluded[split] = n_excluded
    log("HotpotQA: calibration %d (excluded %d) test %d "
        "(excluded %d) of %d questions"
        % (len(out["cal_gold"]), excluded["cal"],
           len(out["test_gold"]), excluded["test"], len(rows)))
    return {
        "key": "hotpotqa",
        "title": "HotpotQA (single-step paragraph retrieval)",
        "source_a": "TF-IDF cosine retriever",
        "source_b": "BM25 retriever",
        "n_classifier_train": None,
        "cal_a": out["cal_a"], "test_a": out["test_a"],
        "cal_b": out["cal_b"], "test_b": out["test_b"],
        "score_types": ["probabilities", "probabilities"],
        "cal_gold": out["cal_gold"],
        "test_gold": out["test_gold"],
        "gold_is_set": True,
        "excluded": excluded,
        "n_questions_total": len(rows),
        "setup": ("Dev distractor questions shuffled (seed "
                  "20261222), half calibration / half test; "
                  "questions with fewer than 2 candidates or no "
                  "gold paragraph among the candidates excluded "
                  "and counted. Single-step retrieval: commit "
                  "one paragraph, correct iff it is a gold "
                  "supporting paragraph. Source A: TF-IDF cosine "
                  "(sublinear TF, candidate-set IDF). Source B: "
                  "BM25 (k1=1.5, b=0.75, candidate-set IDF, "
                  "unique query terms). Both scores clipped at "
                  "0 and renormalised to shares over candidates; "
                  "uniform if all zero. Retrievers are "
                  "unsupervised and per-question; only gate "
                  "thresholds are fitted, on calibration."),
    }


# -------------------------------------------------------- generic run
def correctness(choices, gold, gold_is_set):
    if gold_is_set:
        return [c in set(g) for c, g in zip(choices, gold)]
    return [c == g for c, g in zip(choices, gold)]


def gold_argument(cases, gold, gold_is_set):
    """Gold list for Gate.fit/evaluate.

    Plain indices normally. For set-valued gold (HotpotQA), the
    arm's own choice when correct and the documented KNOWN_WRONG
    marker "wrong" when not, so the gate sees exactly the
    (margin, correct) rows the loss model prices.
    """
    if not gold_is_set:
        return list(gold)
    out = []
    for case, g in zip(cases, gold):
        c = choice(case)
        out.append(c if c in set(g) else "wrong")
    return out


def descriptives(test_fused, test_gold, gold_is_set):
    n = len(test_gold)
    a_choices = [ch[0] for ch in test_fused.source_choices]
    b_choices = [ch[1] for ch in test_fused.source_choices]
    fused_choices = list(test_fused.fused_choices)
    a_ok = correctness(a_choices, test_gold, gold_is_set)
    b_ok = correctness(b_choices, test_gold, gold_is_set)
    fused_ok = correctness(fused_choices, test_gold, gold_is_set)
    agree_idx = [i for i in range(n)
                 if a_choices[i] == b_choices[i]]
    disagree_idx = [i for i in range(n)
                    if a_choices[i] != b_choices[i]]

    def error_on(idx, ok):
        return (sum(1 for i in idx if not ok[i]) / len(idx)
                if idx else None)

    disagreement = test_fused.disagreement
    margins = [margin(c) for c in test_fused.cases]
    bins = []
    for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
        hi = lo + 0.2
        idx = [i for i in range(n)
               if lo <= disagreement[i] < hi
               or (hi == 1.0 and disagreement[i] == 1.0)]
        bins.append({
            "lo": lo, "hi": hi, "n": len(idx),
            "mean_disagreement": (
                float(np.mean([disagreement[i] for i in idx]))
                if idx else None),
            "mean_margin": (
                float(np.mean([margins[i] for i in idx]))
                if idx else None),
            "error_rate": error_on(idx, fused_ok),
        })
    return {
        "source_top_agreement_rate": len(agree_idx) / n,
        "mean_disagreement": float(np.mean(disagreement)),
        # Disagreement as an error detector: higher disagreement
        # should rank wrong cases first, i.e. margin = -disagreement
        # in the auroc_from_margins convention.
        "auroc_disagreement": auroc_from_margins(
            [-d for d in disagreement], fused_ok),
        "source_a_error_rate": error_on(range(n), a_ok),
        "source_b_error_rate": error_on(range(n), b_ok),
        "fused_error_rate": error_on(range(n), fused_ok),
        "agree": {"n": len(agree_idx),
                  "fused_error_rate": error_on(agree_idx, fused_ok),
                  "source_a_error_rate": error_on(agree_idx, a_ok),
                  "source_b_error_rate": error_on(agree_idx, b_ok)},
        "disagree": {
            "n": len(disagree_idx),
            "fused_error_rate": error_on(disagree_idx, fused_ok),
            "source_a_error_rate": error_on(disagree_idx, a_ok),
            "source_b_error_rate": error_on(disagree_idx, b_ok),
            "exactly_one_source_right_rate": (
                sum(1 for i in disagree_idx if a_ok[i] != b_ok[i])
                / len(disagree_idx)) if disagree_idx else None,
            "both_wrong_rate": (
                sum(1 for i in disagree_idx
                    if not a_ok[i] and not b_ok[i])
                / len(disagree_idx)) if disagree_idx else None,
        },
        "bins": bins,
    }


def run_dataset(ds):
    log("== %s ==" % ds["title"])
    gold_is_set = ds["gold_is_set"]
    a_probs_cal = ([to_probabilities(s) for s in ds["cal_a"]]
                   if ds["score_types"][0] == "logits"
                   else ds["cal_a"])
    a_probs_test = ([to_probabilities(s) for s in ds["test_a"]]
                    if ds["score_types"][0] == "logits"
                    else ds["test_a"])

    fused = {}
    for fusion in ("mean_prob", "geometric", "rank", "primary"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cal_fused = fuse_sources(
                [ds["cal_a"], ds["cal_b"]], fusion=fusion,
                score_types=ds["score_types"])
            test_fused = fuse_sources(
                [ds["test_a"], ds["test_b"]], fusion=fusion,
                score_types=ds["score_types"])
        fused[fusion] = (cal_fused, test_fused,
                         [str(w.message) for w in caught]
                         + [str(w) for w in
                            cal_fused.warnings + test_fused.warnings])

    # Penalising must not change the commit candidate.
    pen_test = fused["mean_prob"][1].penalised(1.0)
    assert [choice(c) for c in pen_test] == list(
        fused["mean_prob"][1].fused_choices), \
        "penalised argmax differs from fused argmax"

    arm_defs = [
        ("source_a_only", a_probs_cal, a_probs_test),
        ("source_b_only", ds["cal_b"], ds["test_b"]),
        ("mean_prob_margin_only",
         fused["mean_prob"][0].cases, fused["mean_prob"][1].cases),
        ("mean_prob_penalised_s1",
         fused["mean_prob"][0].penalised(1.0), pen_test),
        ("geometric_penalised_s1",
         fused["geometric"][0].penalised(1.0),
         fused["geometric"][1].penalised(1.0)),
        ("rank_penalised_s1",
         fused["rank"][0].penalised(1.0),
         fused["rank"][1].penalised(1.0)),
        ("primary_a_penalised_s1",
         fused["primary"][0].penalised(1.0),
         fused["primary"][1].penalised(1.0)),
        ("mean_prob_penalised_s0.5",
         fused["mean_prob"][0].penalised(0.5),
         fused["mean_prob"][1].penalised(0.5)),
        ("mean_prob_penalised_s2",
         fused["mean_prob"][0].penalised(2.0),
         fused["mean_prob"][1].penalised(2.0)),
    ]
    arms, gates = {}, {}
    for name, cal_cases, test_cases in arm_defs:
        arms[name], gates[name] = run_arm(
            name, cal_cases,
            gold_argument(cal_cases, ds["cal_gold"], gold_is_set),
            test_cases,
            gold_argument(test_cases, ds["test_gold"], gold_is_set))

    fused_correct = correctness(
        list(fused["mean_prob"][1].fused_choices),
        ds["test_gold"], gold_is_set)
    headline = paired_bootstrap(
        fused["mean_prob"][1].cases, pen_test, fused_correct,
        gates["mean_prob_margin_only"],
        gates["mean_prob_penalised_s1"])
    # Internal check: bootstrap point diffs must equal the arm
    # delta_L differences from evaluate().
    for door in ("budget", "price"):
        arm_diff = (arms["mean_prob_penalised_s1"][door + "_door"]
                    ["delta_L"]
                    - arms["mean_prob_margin_only"][door + "_door"]
                    ["delta_L"])
        assert abs(arm_diff - headline[door]["diff"]) < 1e-9, \
            (door, arm_diff, headline[door]["diff"])
    log("headline budget diff %+.4f CI [%+.4f, %+.4f]; "
        "price diff %+.4f CI [%+.4f, %+.4f]; "
        "auroc diff %+.4f CI [%+.4f, %+.4f]"
        % (headline["budget"]["diff"], *headline["budget"]["ci95"],
           headline["price"]["diff"], *headline["price"]["ci95"],
           headline["auroc"]["diff"], *headline["auroc"]["ci95"]))

    desc = descriptives(fused["mean_prob"][1], ds["test_gold"],
                        gold_is_set)
    desc["fusion_warnings"] = fused["mean_prob"][2]
    budget = headline["budget"]
    helps = budget["diff"] < 0 and budget["ci95"][1] < 0
    result = {
        "key": ds["key"],
        "title": ds["title"],
        "source_a": ds["source_a"],
        "source_b": ds["source_b"],
        "setup": ds["setup"],
        "n_classifier_train": ds["n_classifier_train"],
        "n_calibration": len(ds["cal_gold"]),
        "n_test": len(ds["test_gold"]),
        "arms": arms,
        "headline_penalised_minus_margin_only": headline,
        "descriptives": desc,
        "verdict_helps": helps,
    }
    if "excluded" in ds:
        result["excluded"] = ds["excluded"]
        result["n_questions_total"] = ds["n_questions_total"]
    return result, fused


def verify_gold_encoding(ds, fused):
    """KNOWN_WRONG encoding must reproduce plain-gold fitting.

    Run on AG News (single-index gold) before any HotpotQA number
    is produced, per PROTOCOL.md.
    """
    cal_cases = fused["mean_prob"][0].cases
    test_cases = fused["mean_prob"][1].cases
    encoded_cal = [choice(c) if choice(c) == g else "wrong"
                   for c, g in zip(cal_cases, ds["cal_gold"])]
    encoded_test = [choice(c) if choice(c) == g else "wrong"
                    for c, g in zip(test_cases, ds["test_gold"])]
    outcomes = []
    for cal_gold, test_gold in ((ds["cal_gold"], ds["test_gold"]),
                                (encoded_cal, encoded_test)):
        gate = Gate(score_type="probabilities", signal="margin",
                    cost_ratio=20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate.fit(cal_cases, cal_gold, ask_budget=0.10)
            res = evaluate(gate, test_cases, test_gold,
                           threshold_names=["ask_budget=0.1"],
                           n_boot=0, seed=SEED)
        outcomes.append({
            "price_threshold": gate.thresholds[20.0],
            "budget_threshold":
                gate.named_thresholds["ask_budget=0.1"],
            "budget_delta_L":
                res["by_threshold"]["ask_budget=0.1"]["delta_L"],
            "price_delta_L": res["by_cost_ratio"][20.0]["delta_L"],
            "error_rate": res["error_rate_always_commit"],
            "auroc": res["auroc"],
        })
    for key in outcomes[0]:
        assert abs(outcomes[0][key] - outcomes[1][key]) < 1e-12, \
            (key, outcomes)
    log("gold-encoding verification passed: plain vs KNOWN_WRONG "
        "thresholds/delta_L identical on AG News")
    return {"plain": outcomes[0], "encoded": outcomes[1],
            "identical": True}


# ------------------------------------------------------------- report
def fmt(x, digits=4):
    return "n/a" if x is None else "%.*f" % (digits, x)


def dataset_report(r):
    arms = r["arms"]
    head = r["headline_penalised_minus_margin_only"]
    desc = r["descriptives"]
    budget = head["budget"]
    lines = [
        "## %s" % r["title"],
        "",
        r["setup"],
        "",
        "Calibration n=%d, test n=%d. Gate(score_type="
        "\"probabilities\", signal=\"margin\"), cost_ratio=20, "
        "ask_budget=0.10; thresholds fitted on calibration only."
        % (r["n_calibration"], r["n_test"]),
        "",
        "### Conflict descriptives (test)",
        "",
        "- Source top-choice agreement: %s; mean disagreement "
        "%s; disagreement alone as an error detector: AUROC %s."
        % (fmt(desc["source_top_agreement_rate"]),
           fmt(desc["mean_disagreement"]),
           fmt(desc["auroc_disagreement"])),
        "- Error rates: A (%s) %s, B (%s) %s, fused mean_prob %s."
        % (r["source_a"], fmt(desc["source_a_error_rate"]),
           r["source_b"], fmt(desc["source_b_error_rate"]),
           fmt(desc["fused_error_rate"])),
        "- Sources agree (%d cases): fused error %s. Sources "
        "disagree on the top choice (%d cases): fused error %s, "
        "A error %s, B error %s; exactly one source right on %s "
        "of disagreeing cases, both wrong on %s."
        % (desc["agree"]["n"],
           fmt(desc["agree"]["fused_error_rate"]),
           desc["disagree"]["n"],
           fmt(desc["disagree"]["fused_error_rate"]),
           fmt(desc["disagree"]["source_a_error_rate"]),
           fmt(desc["disagree"]["source_b_error_rate"]),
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
        "### Arms (test; delta_L negative is good, priced at "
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
    lines += ["", "### Headline: penalised minus margin-only "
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
    lines += ["", "### Verdict (protocol decision rule)", ""]
    if r["verdict_helps"]:
        lines.append(
            "Disagreement penalisation helps here: the budget-"
            "door difference is negative with its interval "
            "excluding 0. That licenses trying it on other "
            "source pairs, not a general claim.")
    else:
        lines.append(
            "Not demonstrated here: by the frozen rule (budget-"
            "door difference negative with paired interval "
            "excluding 0), explicit disagreement penalisation "
            "did not beat the fused margin alone on this "
            "testbed. The fused margin already prices part of "
            "the conflict, and these sources share training "
            "data or lexical signal, so their errors are "
            "correlated exactly where a conflict signal would "
            "need independence. This does not rule out "
            "less-correlated sources (different data, retriever "
            "+ classifier, model + rules).")
    if desc["auroc_disagreement"] is not None \
            and desc["auroc_disagreement"] < 0.5:
        lines += ["",
                  "Reading: disagreement alone anti-predicts "
                  "fused error here (AUROC %s < 0.5), and fused "
                  "error is higher where the sources agree (%s) "
                  "than where they disagree (%s). Source B is "
                  "much weaker than source A (error %s vs %s); "
                  "on disagreeing cases B is wrong %s of the "
                  "time while A is wrong %s, so B's dissent "
                  "mostly marks cases A already handles, and "
                  "penalising that dissent shrinks the margin "
                  "on cases the fused choice gets right. A "
                  "conflict penalty is only as good as the "
                  "weaker source's dissent is informative."
                  % (fmt(desc["auroc_disagreement"]),
                     fmt(desc["agree"]["fused_error_rate"]),
                     fmt(desc["disagree"]["fused_error_rate"]),
                     fmt(desc["source_b_error_rate"]),
                     fmt(desc["source_a_error_rate"]),
                     fmt(desc["disagree"]
                         ["source_b_error_rate"]),
                     fmt(desc["disagree"]
                         ["source_a_error_rate"]))]
    if degeneracies:
        lines += ["", "Degenerate doors (reported, not hidden):"]
        lines += ["- " + d for d in degeneracies]
    lines.append("")
    return lines


def make_report(results):
    lines = [
        "# Multisource (conflicting evidence) validation "
        "extension: AG News, FEVER, HotpotQA",
        "",
        "Protocol frozen before the run: `PROTOCOL.md`. Mirrors "
        "the BANKING77 multisource run (budget-door difference "
        "-0.2016, paired 95% interval [-0.3312, -0.0766]): two "
        "diverse sources per dataset, fused mean_prob margin-only "
        "vs the same fusion plus disagreement penalty strength "
        "1.0 (predeclared), Gate(score_type=\"probabilities\", "
        "signal=\"margin\"), cost_ratio=20, ask_budget=0.10, "
        "thresholds fitted on calibration only, paired bootstrap "
        "2,000 resamples seed 20261222. Decision rule per "
        "dataset: penalisation \"helps here\" only if the "
        "budget-door delta_L difference is negative with its "
        "paired 95% interval excluding 0.",
        "",
        "## Summary",
        "",
        "| dataset | agreement | disagreement AUROC | budget "
        "diff [95% CI] | verdict |",
        "|---|---|---|---|---|",
    ]
    for r in results["datasets"]:
        head = r["headline_penalised_minus_margin_only"]["budget"]
        desc = r["descriptives"]
        lines.append(
            "| %s | %s | %s | %+.4f [%+.4f, %+.4f] | %s |"
            % (r["title"], fmt(desc["source_top_agreement_rate"]),
               fmt(desc["auroc_disagreement"]), head["diff"],
               head["ci95"][0], head["ci95"][1],
               "helps here" if r["verdict_helps"]
               else "not demonstrated"))
    lines.append("")
    for r in results["datasets"]:
        lines += dataset_report(r)
    lines += [
        "## Limits",
        "",
        "Two sources per dataset; AG News and FEVER sources are "
        "trained on the same split and HotpotQA sources are both "
        "lexical, so errors are correlated exactly where a "
        "conflict signal would need independence. Fusion rule, "
        "equal weights and strength 1.0 chosen in advance, not "
        "learned; kNN vote shares are coarse (k=15); AG News "
        "classifier-train is a 20,000-row subsample; FEVER "
        "sources see gold evidence; HotpotQA is single-step "
        "paragraph choice with share-renormalised retriever "
        "scores, one arbitrary common scale. Bootstrap intervals "
        "hold thresholds fixed (test sampling noise, not "
        "calibration noise). Strength 0.5/2.0 arms are "
        "sensitivity only -- picking the best-looking strength "
        "from these tables would be test-set tuning. Three "
        "datasets are three separate verdicts with no "
        "multiplicity adjustment; read a single positive among "
        "three accordingly.",
        "",
        "Reproduce: `python run.py` (reads data from "
        "`../../real-data-2026-12-22/` and `../../hotpotqa/`; "
        "pyarrow needed only for the HotpotQA parquet).",
        "",
    ]
    return "\n".join(lines)


def verify_report(results, report_text):
    """Every headline/arm number in results must appear, formatted
    as in the report, in REPORT.md."""
    missing = []
    for r in results["datasets"]:
        head = r["headline_penalised_minus_margin_only"]
        for door in ("budget", "price", "auroc"):
            for value in (head[door]["diff"], *head[door]["ci95"]):
                if "%+.4f" % value not in report_text:
                    missing.append((r["key"], door, value))
        for name, arm in r["arms"].items():
            for door in ("budget_door", "price_door"):
                if "%+.4f" % arm[door]["delta_L"] not in report_text:
                    missing.append((r["key"], name, door))
        desc = r["descriptives"]
        for value in (desc["source_top_agreement_rate"],
                      desc["auroc_disagreement"],
                      desc["source_a_error_rate"],
                      desc["source_b_error_rate"],
                      desc["fused_error_rate"]):
            if fmt(value) not in report_text:
                missing.append((r["key"], "descriptives", value))
    assert not missing, missing
    log("report verification passed: all headline, arm and "
        "descriptive numbers in results.json appear in REPORT.md")


def main():
    datasets = []
    verification = None
    for builder in (build_agnews, build_fever, build_hotpotqa):
        ds = builder()
        result, fused = run_dataset(ds)
        datasets.append(result)
        if ds["key"] == "agnews":
            # Before any HotpotQA number is produced (protocol).
            verification = verify_gold_encoding(ds, fused)
    results = {
        "protocol": "PROTOCOL.md frozen 2026-12-22 before run",
        "seed": SEED,
        "datasets": datasets,
        "gold_encoding_verification": verification,
    }
    report = make_report(results)
    (HERE / "results.json").write_text(
        json.dumps(results, indent=2) + "\n")
    (HERE / "REPORT.md").write_text(report)
    # Re-read from disk and check the report against the numbers.
    verify_report(json.loads((HERE / "results.json").read_text()),
                  (HERE / "REPORT.md").read_text())
    log("wrote results.json and REPORT.md")


if __name__ == "__main__":
    main()
