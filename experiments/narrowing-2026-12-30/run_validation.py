"""Narrowing validation 2026-12-30. Real sources already in repo.
Checks: (a) score discrimination verdicts Banking77/AG News/FEVER;
(b) regression signal-validity verdicts concrete/superconductivity/AI4I
and budget-10% delta gated vs ungated; (c) referral insurance price
on superconductivity binary scores (mechanism check, real scores).
Sequential prerequisite vs stored HotpotQA damage 0.084 is in REPORT.
"""
import csv, json, math, os, random, re, sys, zipfile
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from commit_or_ask import (RegressionGate, RegressionCase,
    evaluate_regression, score_discrimination_check, ScreeningGate)
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())

class NB:
    def fit(self, texts, labels):
        self.classes = sorted(set(labels)); df = Counter()
        docs = [tok(t) for t in texts]
        for d in docs: df.update(set(d))
        self.vocab = {w for w, c in df.items() if c >= 2}
        self.counts = {c: Counter() for c in self.classes}
        self.tot = Counter(); self.prior = Counter(labels)
        for d, y in zip(docs, labels):
            f = [w for w in d if w in self.vocab]
            self.counts[y].update(f); self.tot[y] += len(f)
        return self
    def predict_proba(self, texts):
        V = len(self.vocab); out = []
        for t in texts:
            f = [w for w in tok(t) if w in self.vocab]; scores = []
            for c in self.classes:
                s = math.log(self.prior[c] / sum(self.prior.values()))
                den = self.tot[c] + V
                s += sum(math.log((self.counts[c][w] + 1) / den) for w in f)
                scores.append(s)
            m = max(scores); e = [math.exp(s - m) for s in scores]
            out.append([x / sum(e) for x in e])
        return out

def disc(name, train, test):
    (tx, ty), (ex, ey) = train, test
    m = NB().fit(tx, ty); probs = m.predict_proba(ex)
    gold = [m.classes.index(y) for y in ey]
    r = score_discrimination_check(probs, gold, score_type="probabilities")
    r["dataset"] = name; return r

def load_csv(path, tc, lc):
    rows = list(csv.DictReader(open(path, encoding="utf-8", errors="ignore")))
    return [r[tc] for r in rows], [r[lc] for r in rows]

out = {"discrimination": [], "regression": []}
b = f"{ROOT}/experiments/real-data-2026-12-22/banking77/data"
out["discrimination"].append(disc("BANKING77",
    load_csv(f"{b}/train.csv", "text", "category"),
    load_csv(f"{b}/test.csv", "text", "category")))
def load_ag(path, limit):
    rows = list(csv.reader(open(path, encoding="utf-8", errors="ignore")))[:limit]
    return [r[1] + " " + r[2] for r in rows], [r[0] for r in rows]
a = f"{ROOT}/experiments/real-data-2026-12-22/agnews/data"
out["discrimination"].append(disc("AG News",
    load_ag(f"{a}/train.csv", 20000), load_ag(f"{a}/test.csv", 7600)))
fever = json.load(open(f"{ROOT}/experiments/real-data-2026-12-22/fever/data/fever_sample.json"))
fx = lambda rows: ([r.get("claim", "") for r in rows],
                   [r.get("label", "") for r in rows])
out["discrimination"].append(disc("FEVER claim-only",
    fx(fever["train"][:4000]), fx(fever["test"][:2000])))

# regression arms: same construction as ranked-scenarios validation
def ridge_fit(X, y, lam=10.0):
    d = len(X[0])
    A = [[sum(X[k][i] * X[k][j] for k in range(len(X))) + (lam if i == j else 0)
          for j in range(d)] for i in range(d)]
    b = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(d)]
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
    n = len(y); rng = random.Random(0); idx = list(range(n)); rng.shuffle(idx)
    tr, cal, te = idx[:n//2], idx[n//2:3*n//4], idx[3*n//4:]
    d = len(X[0])
    mu = [sum(X[i][j] for i in tr) / len(tr) for j in range(d)]
    sd = [(sum((X[i][j]-mu[j])**2 for i in tr)/len(tr))**0.5 or 1 for j in range(d)]
    Z = [[1.0] + [(X[i][j]-mu[j])/sd[j] for j in range(d)] for i in range(n)]
    w = ridge_fit([Z[i] for i in tr], [y[i] for i in tr])
    pred = [sum(a*b for a, b in zip(w, Z[i])) for i in range(n)]
    cal_res = sorted(abs(y[i]-pred[i]) for i in cal)
    base = cal_res[int(0.8*len(cal_res))]
    mae = sum(abs(y[i]-pred[i]) for i in cal)/len(cal)
    cent = [sum(Z[i][j] for i in tr)/len(tr) for j in range(d+1)]
    dist = [(sum((Z[i][j]-cent[j])**2 for j in range(1, d+1)))**0.5 for i in range(n)]
    dcal = sorted(dist[i] for i in cal); dmed = dcal[len(dcal)//2] or 1
    cases = lambda idxs: [RegressionCase(pred[i], pred[i]-base*dist[i]/dmed,
                              pred[i]+base*dist[i]/dmed, y[i]) for i in idxs]
    res = {"dataset": name}
    for label, req in (("gated", True), ("ungated", False)):
        g = RegressionGate(ask_cost=1.0, over_cost=2.0/mae,
                           under_cost=1.0/mae, signal="width",
                           require_valid_signal=req)
        g.fit(cases(cal), ask_budget=0.10)
        r = evaluate_regression(g, cases(te), n_boot=1000, seed=0)
        res[label] = {"validity": g.signal_validity,
                      "ask_rate": r["ask_rate"],
                      "delta_vs_commit": r["delta_vs_commit"],
                      "delta_ci": r["delta_vs_commit_ci"]}
    return res

z = zipfile.ZipFile(f"{ROOT}/experiments/discipline-expansion-2026-12-23/data/supercon.zip")
rows = list(csv.DictReader(z.read("train.csv").decode().splitlines()))
ycol = [c for c in rows[0] if "critical" in c.lower()][0]
xcols = [c for c in rows[0] if c != ycol][:30]
out["regression"].append(regression_arm("Superconductivity",
    [[float(r[c] or 0) for c in xcols] for r in rows[::4]],
    [float(r[ycol]) for r in rows[::4]]))
rows = list(csv.DictReader(open(f"{ROOT}/experiments/model-domains-2026-12-23/screening/data/concrete.csv")))
ycol = list(rows[0])[-1]; xcols = list(rows[0])[:-1]
out["regression"].append(regression_arm("Concrete strength",
    [[float(r[c] or 0) for c in xcols] for r in rows],
    [float(r[ycol]) for r in rows]))
z = zipfile.ZipFile(f"{ROOT}/experiments/discipline-expansion-2026-12-23/data/ai4i.zip")
rows = list(csv.DictReader(z.read("ai4i2020.csv").decode().splitlines()))
num = [c for c in rows[0] if any(k in c for k in
       ["Air temperature", "Rotational", "Torque", "Tool wear"])]
ycol = [c for c in rows[0] if "Process temperature" in c][0]
out["regression"].append(regression_arm("AI4I process temp",
    [[float(r[c]) for c in num] for r in rows[::2]],
    [float(r[ycol]) for r in rows[::2]]))

# referral insurance mechanism check: AI4I machine-failure binary,
# score = normalised torque+tool-wear (real columns, declared crude)
rows = list(csv.DictReader(z.read("ai4i2020.csv").decode().splitlines()))
fcol = [c for c in rows[0] if c.strip() == "Machine failure"][0]
tcol = [c for c in rows[0] if "Torque" in c][0]
wcol = [c for c in rows[0] if "Tool wear" in c][0]
raw = [(float(r[tcol]) / 80.0 + float(r[wcol]) / 300.0) / 2 for r in rows]
probs = [min(0.99, max(0.01, p)) for p in raw]
gold = [int(float(r[fcol])) for r in rows]
half = len(rows) // 2
g = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1, sensitivity_floor=0.90)
g.fit(probs[:half], gold[:half])
out["referral_insurance"] = {
    "dataset": "AI4I machine failure, crude torque+wear score (mechanism check)",
    "calibration_positives": sum(gold[:half]),
    "fit_report": {k: g.fit_report.get(k) for k in
                   ("feasible", "ask_rate", "loss", "sensitivity",
                    "insurance_price")},
    "heldout": {k: g.evaluate(probs[half:], gold[half:]).get(k)
                for k in ("ask_rate", "sensitivity",
                          "meets_sensitivity_floor")}}

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, float): return round(o, 4)
    return o
out = clean(out)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
