"""Independent recomputation of primary estimand (separate code path).
numpy TF-IDF, explicit loops; compares to results.json."""
import json, math, os, random, re
import numpy as np
import pyarrow.parquet as pq

here = os.path.dirname(os.path.abspath(__file__))
rows = pq.read_table(os.path.join(here, "data", "validation.parquet")).to_pylist()
rng = random.Random(20261221)
idx = list(range(len(rows))); rng.shuffle(idx)
cal = [rows[i] for i in idx[:len(idx)//2]]
test = [rows[i] for i in idx[len(idx)//2:]]

def scores_for(row, committed):
    titles = row["context"]["title"]
    texts = [" ".join(s) for s in row["context"]["sentences"]]
    cand = [i for i in range(len(titles)) if i != committed]
    query = row["question"] if committed is None else (
        row["question"] + " " + titles[committed] + " " + texts[committed])
    docs = [titles[i] + " " + texts[i] for i in cand]
    vocab = {}
    doc_tokens = []
    for d in docs:
        toks = re.findall(r"[a-z0-9]+", d.lower())
        doc_tokens.append(toks)
        for t in set(toks):
            vocab[t] = vocab.get(t, 0) + 1
    terms = list(vocab)
    pos = {t: j for j, t in enumerate(terms)}
    idf = np.array([math.log((1 + len(docs)) / (1 + vocab[t])) + 1
                    for t in terms])
    def vec(toks):
        from collections import Counter
        v = np.zeros(len(terms)); extra = 0.0
        for t, c in Counter(toks).items():
            w = (1 + math.log(c)) * (idf[pos[t]] if t in pos
                                     else math.log(1 + len(docs)) + 1)
            if t in pos:
                v[pos[t]] = w
            else:
                extra += w * w
        n = math.sqrt(float(v @ v) + extra)
        return v / n if n else v
    qv = vec(re.findall(r"[a-z0-9]+", query.lower()))
    return cand, [float(qv @ vec(toks)) for toks in doc_tokens]

def gold(row, i):
    return row["context"]["title"][i] in set(row["supporting_facts"]["title"])

def margin(s):
    ss = sorted(s, reverse=True)
    return ss[0] - (ss[1] if len(ss)>1 else 0.0)

# calibration margins (always-commit logs)
cal_rows = []
for row in cal:
    cand, s = scores_for(row, None)
    p1 = cand[int(np.argmax(s))]
    cal_rows.append((margin(s), 1))
    cand2, s2 = scores_for(row, p1)
    cal_rows.append((margin(s2), 0))

def qthr(vals, budget=0.15):
    a = sorted(vals); k = int(round(budget * len(a)))
    return (a[k-1] + a[k]) / 2

ind = qthr([m for m, _ in cal_rows])
base = qthr([m / (1 + 0.5 * rem) for m, rem in cal_rows])
alloc = {0: base, 1: base * 1.5}

def run(row, policy):
    loss = asks = 0.0; committed = None
    for hop in (0, 1):
        cand, s = scores_for(row, committed)
        pick = cand[int(np.argmax(s))]
        thr = ind if policy == "independent" else alloc[1 - hop]
        if margin(s) < thr:
            asks += 1; loss += 1
            golds = [(s[k], cand[k]) for k in range(len(cand)) if gold(row, cand[k])]
            if golds:
                pick = max(golds)[1]
        if not gold(row, pick):
            loss += 20
        committed = pick
    return loss, asks

diffs = []; ask_i = ask_a = 0
for row in test:
    li, ai = run(row, "independent")
    la, aa = run(row, "allocated")
    diffs.append(la - li); ask_i += ai; ask_a += aa
print("n_test", len(test))
print("thresholds ind", ind, "alloc", alloc)
print("delta alloc-ind", sum(diffs) / len(diffs))
print("ask rates", ask_i / (2 * len(test)), ask_a / (2 * len(test)))
r = json.load(open(os.path.join(here, "results.json")))
print("results.json delta",
      r["arms"]["budget_0.15"]["allocated_vs_independent"]["delta"])
