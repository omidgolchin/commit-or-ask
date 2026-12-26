"""Ranked scenarios validation. Protocol frozen in PROTOCOL.md."""
import csv, json, math, os, random, re, sys, zipfile
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from commit_or_ask import (CascadeGate, CascadeCase, evaluate_cascade,
    RegressionGate, RegressionCase, evaluate_regression,
    PacingCase, evaluate_pacing)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())

class NB:
    def __init__(self, bigrams=False, min_df=2):
        self.bigrams, self.min_df = bigrams, min_df
    def feats(self, t):
        w = tok(t)
        return w + ([" ".join(p) for p in zip(w, w[1:])] if self.bigrams else [])
    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        df = Counter()
        docs = [self.feats(t) for t in texts]
        for d in docs:
            df.update(set(d))
        self.vocab = {w for w, c in df.items() if c >= self.min_df}
        self.counts = {c: Counter() for c in self.classes}
        self.tot = Counter(); self.prior = Counter(labels)
        for d, y in zip(docs, labels):
            f = [w for w in d if w in self.vocab]
            self.counts[y].update(f); self.tot[y] += len(f)
        return self
    def predict_proba(self, texts):
        V = len(self.vocab); out = []
        for t in texts:
            f = [w for w in self.feats(t) if w in self.vocab]
            scores = []
            for c in self.classes:
                s = math.log(self.prior[c] / sum(self.prior.values()))
                den = self.tot[c] + V
                s += sum(math.log((self.counts[c][w] + 1) / den) for w in f)
                scores.append(s)
            m = max(scores); e = [math.exp(s - m) for s in scores]
            out.append([x / sum(e) for x in e])
        return out

def load_csv(path, text_col, label_col, limit=None):
    rows = list(csv.DictReader(open(path, encoding="utf-8", errors="ignore")))
    if limit: rows = rows[:limit]
    return [r[text_col] for r in rows], [r[label_col] for r in rows]

class Centroid:
    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        df = Counter()
        docs = [tok(t) for t in texts]
        for d in docs: df.update(set(d))
        self.idf = {w: math.log(len(docs)/(1+c)) for w, c in df.items() if c >= 2}
        self.cent = {c: Counter() for c in self.classes}
        cnt = Counter(labels)
        for d, y in zip(docs, labels):
            for w in d:
                if w in self.idf: self.cent[y][w] += self.idf[w]/cnt[y]
        self.norm = {c: math.sqrt(sum(v*v for v in self.cent[c].values())) or 1
                     for c in self.classes}
        return self
    def predict_proba(self, texts):
        out = []
        for t in texts:
            vec = Counter(w for w in tok(t) if w in self.idf)
            nv = math.sqrt(sum((self.idf[w]*c)**2 for w, c in vec.items())) or 1
            sims = []
            for c in self.classes:
                s = sum(self.idf[w]*cnt*self.cent[c].get(w, 0)
                        for w, cnt in vec.items()) / (nv * self.norm[c])
                sims.append(s * 20)
            m = max(sims); e = [math.exp(x-m) for x in sims]
            out.append([x/sum(e) for x in e])
        return out

class Ensemble:
    def __init__(self, models): self.models = models
    @property
    def classes(self): return self.models[0].classes
    def predict_proba(self, texts):
        ps = [m.predict_proba(texts) for m in self.models]
        return [[sum(p[i][j] for p in ps)/len(ps)
                 for j in range(len(ps[0][i]))] for i in range(len(texts))]

def cascade_arm(name, train_texts, train_y, test_texts, test_y):
    cheap = NB(bigrams=False, min_df=30).fit(train_texts, train_y)
    exp = Ensemble([NB(bigrams=True).fit(train_texts, train_y),
                    Centroid().fit(train_texts, train_y)])
    classes = cheap.classes
    # align expensive classes (same training labels -> same order)
    def cases(texts, ys):
        cp, ep = cheap.predict_proba(texts), exp.predict_proba(texts)
        return [CascadeCase(cp[i], ep[i], classes.index(ys[i]))
                for i in range(len(ys))]
    all_cases = cases(test_texts, test_y)
    half = len(all_cases) // 2
    gate = CascadeGate(cost_ratio=20, defer_cost=1.0).fit(all_cases[:half])
    res = evaluate_cascade(gate, all_cases[half:], n_boot=1000, seed=0)
    acc = lambda key: None
    cheap_acc = sum(max(range(len(c.cheap_scores)),
                    key=lambda i: c.cheap_scores[i]) == c.gold
                    for c in all_cases[half:]) / (len(all_cases) - half)
    exp_acc = sum(max(range(len(c.expensive_scores)),
                  key=lambda i: c.expensive_scores[i]) == c.gold
                  for c in all_cases[half:]) / (len(all_cases) - half)
    res.update(dataset=name, cheap_acc=cheap_acc, expensive_acc=exp_acc)
    # pacing on same scored cases: 10 periods, surge overlay
    rng = random.Random(0)
    order = list(range(len(all_cases))); rng.shuffle(order)
    weights = [1,1,2,4,4,2,1,1,3,1]
    periods, idx = [], 0
    total_w = sum(weights)
    for p, w in enumerate(weights):
        k = int(len(order) * w / total_w)
        periods += [p] * k
    periods += [9] * (len(order) - len(periods))
    pcases = []
    for j, i in enumerate(order):
        c = all_cases[i]
        conf = sorted(c.cheap_scores, reverse=True)
        margin = conf[0] - (conf[1] if len(conf) > 1 else 0)
        wrong = max(range(len(c.cheap_scores)),
                    key=lambda t: c.cheap_scores[t]) != c.gold
        pcases.append(PacingCase(periods[j], margin, wrong))
    pacing = evaluate_pacing(pcases, budget=int(0.10 * len(pcases)))
    return res, pacing

results = {"cascade": [], "pacing": {}, "regression": []}

bt, by = load_csv(f"{ROOT}/experiments/real-data-2026-12-22/banking77/data/train.csv", "text", "category")
bte, bye = load_csv(f"{ROOT}/experiments/real-data-2026-12-22/banking77/data/test.csv", "text", "category")
r, p = cascade_arm("BANKING77", bt, by, bte, bye)
results["cascade"].append(r); results["pacing"]["BANKING77"] = p

# AG News: headerless, label,title,desc
def load_ag(path, limit):
    rows = list(csv.reader(open(path, encoding="utf-8", errors="ignore")))[:limit]
    return [r[1] + " " + r[2] for r in rows], [r[0] for r in rows]
at, ay = load_ag(f"{ROOT}/experiments/real-data-2026-12-22/agnews/data/train.csv", 20000)
ate, aye = load_ag(f"{ROOT}/experiments/real-data-2026-12-22/agnews/data/test.csv", 7600)
r, p = cascade_arm("AG News", at, ay, ate, aye)
results["cascade"].append(r); results["pacing"]["AG News"] = p

# FEVER sample
fever = json.load(open(f"{ROOT}/experiments/real-data-2026-12-22/fever/data/fever_sample.json"))
print("fever keys", {k: len(v) for k, v in fever.items()}, fever["train"][0])
def fever_xy(rows, with_evidence):
    texts, ys = [], []
    for row in rows:
        t = row.get("claim", "")
        if with_evidence:
            ev = row.get("evidence") or []
            texts_ev = []
            def collect(x):
                if isinstance(x, str) and len(x) > 30: texts_ev.append(x)
                elif isinstance(x, list):
                    for i in x: collect(i)
            collect(ev)
            t += " " + " ".join(texts_ev)
        texts.append(t); ys.append(row.get("label", ""))
    return texts, ys
# cheap claim-only vs expensive claim+evidence needs custom arm
train_rows, test_rows = fever["train"][:4000], fever["test"][:2000]
ct, cy = fever_xy(train_rows, False); et, _ = fever_xy(train_rows, True)
cheap = NB(min_df=30).fit(ct, cy); exp = Ensemble([NB(bigrams=True).fit(et, cy), Centroid().fit(et, cy)])
cte, cye = fever_xy(test_rows, False); ete, _ = fever_xy(test_rows, True)
cp, ep = cheap.predict_proba(cte), exp.predict_proba(ete)
classes = cheap.classes
cases = [CascadeCase(cp[i], ep[i], classes.index(cye[i]))
         for i in range(len(cye)) if cye[i] in classes]
half = len(cases) // 2
gate = CascadeGate(cost_ratio=20, defer_cost=1.0).fit(cases[:half])
res = evaluate_cascade(gate, cases[half:], n_boot=1000, seed=0)
res.update(dataset="FEVER")
results["cascade"].append(res)

# --- selective regression: ridge hand-rolled ---
def ridge_fit(X, y, lam=1.0):
    d = len(X[0])
    A = [[sum(X[k][i] * X[k][j] for k in range(len(X))) + (lam if i == j else 0)
          for j in range(d)] for i in range(d)]
    b = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(d)]
    # gaussian elimination
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col] or 1e-12
        M[col] = [v / pv for v in M[col]]
        for r in range(d):
            if r != col and M[r][col]:
                f = M[r][col]
                M[r] = [v - f * w for v, w in zip(M[r], M[col])]
    return [M[i][d] for i in range(d)]

def regression_arm(name, X, y):
    n = len(y); rng = random.Random(0)
    idx = list(range(n)); rng.shuffle(idx)
    tr, cal, te = idx[:n//2], idx[n//2:3*n//4], idx[3*n//4:]
    # standardise on train
    d = len(X[0])
    mu = [sum(X[i][j] for i in tr) / len(tr) for j in range(d)]
    sd = [(sum((X[i][j]-mu[j])**2 for i in tr)/len(tr))**0.5 or 1 for j in range(d)]
    Z = [[1.0] + [(X[i][j]-mu[j])/sd[j] for j in range(d)] for i in range(n)]
    w = ridge_fit([Z[i] for i in tr], [y[i] for i in tr], lam=10.0)
    pred = [sum(a*b for a, b in zip(w, Z[i])) for i in range(n)]
    # interval width varies: local residual scale by |pred| tercile on cal
    cal_res = sorted(abs(y[i]-pred[i]) for i in cal)
    base = cal_res[int(0.8*len(cal_res))]
    mae_cal = sum(abs(y[i]-pred[i]) for i in cal)/len(cal)
    # width signal: distance from train feature centroid (leverage proxy)
    cent = [sum(Z[i][j] for i in tr)/len(tr) for j in range(d+1)]
    dist = [(sum((Z[i][j]-cent[j])**2 for j in range(1, d+1)))**0.5
            for i in range(n)]
    dcal = sorted(dist[i] for i in cal)
    dmed = dcal[len(dcal)//2] or 1
    def cases(idxs):
        return [RegressionCase(pred[i], pred[i]-base*dist[i]/dmed,
                               pred[i]+base*dist[i]/dmed, y[i]) for i in idxs]
    # asym loss scaled by cal MAE; ask_cost=1 in scaled units:
    gate = RegressionGate(ask_cost=1.0, over_cost=2.0/mae_cal,
                          under_cost=1.0/mae_cal, signal="width")
    gate.fit(cases(cal))
    res = evaluate_regression(gate, cases(te), n_boot=1000, seed=0)
    bgate = RegressionGate(ask_cost=1.0, over_cost=2.0/mae_cal,
                           under_cost=1.0/mae_cal, signal="width")
    bgate.fit(cases(cal), ask_budget=0.10)
    res["budget10"] = evaluate_regression(bgate, cases(te), n_boot=1000, seed=0)
    res.update(dataset=name, mae_cal=mae_cal)
    return res

# superconductivity
z = zipfile.ZipFile(f"{ROOT}/experiments/discipline-expansion-2026-12-23/data/supercon.zip")
rows = list(csv.DictReader(z.read("train.csv").decode().splitlines()))
ycol = [c for c in rows[0] if "critical" in c.lower()][0]
xcols = [c for c in rows[0] if c != ycol][:30]
X = [[float(r[c] or 0) for c in xcols] for r in rows[::4]]
y = [float(r[ycol]) for r in rows[::4]]
results["regression"].append(regression_arm("Superconductivity", X, y))

# concrete
rows = list(csv.DictReader(open(f"{ROOT}/experiments/model-domains-2026-12-23/screening/data/concrete.csv")))
print("concrete cols", list(rows[0]))
ycol = list(rows[0])[-1]; xcols = list(rows[0])[:-1]
X = [[float(r[c] or 0) for c in xcols] for r in rows]
y = [float(r[ycol]) for r in rows]
results["regression"].append(regression_arm("Concrete strength", X, y))

# AI4I process temperature from other sensors
z = zipfile.ZipFile(f"{ROOT}/experiments/discipline-expansion-2026-12-23/data/ai4i.zip")
rows = list(csv.DictReader(z.read("ai4i2020.csv").decode().splitlines()))
print("ai4i cols", list(rows[0]))
num = [c for c in rows[0] if any(k in c for k in
       ["Air temperature", "Rotational", "Torque", "Tool wear"])]
ycol = [c for c in rows[0] if "Process temperature" in c][0]
X = [[float(r[c]) for c in num] for r in rows[::2]]
y = [float(r[ycol]) for r in rows[::2]]
results["regression"].append(regression_arm("AI4I process temp", X, y))

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, float): return round(o, 4)
    return o
out = clean(results)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "results.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:6000])
