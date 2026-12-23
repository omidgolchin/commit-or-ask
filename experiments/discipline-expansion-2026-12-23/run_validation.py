"""Discipline-expansion validation. Protocol: PROTOCOL.md (frozen).

Data downloaded separately into data/ (not redistributed).
Hand-rolled NB / ridge, zero dependencies beyond the library.
"""
import csv
import io
import json
import math
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from commit_or_ask.action import ActionCase, ActionGate, evaluate_action
from commit_or_ask.screening import ScreenCandidate, evaluate_screening, select_batch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def read_zip_csv(zname, inner):
    with zipfile.ZipFile(DATA / zname) as z:
        text = z.read(inner).decode("utf-8", "replace")
    return list(csv.DictReader(io.StringIO(text)))


# ---------- Gaussian NB ----------
def fit_nb(X, y):
    classes = sorted(set(y))
    stats = {}
    for c in classes:
        rows = [x for x, t in zip(X, y) if t == c]
        mus, vars_ = [], []
        for j in range(len(X[0])):
            col = [r[j] for r in rows if r[j] is not None]
            mu = sum(col) / len(col) if col else 0.0
            var = sum((v - mu) ** 2 for v in col) / len(col) if col else 1.0
            mus.append(mu)
            vars_.append(max(var, 1e-6))
        stats[c] = (len(rows) / len(y), mus, vars_)
    return classes, stats


def nb_probs(model, x):
    classes, stats = model
    logps = []
    for c in classes:
        prior, mus, vars_ = stats[c]
        lp = math.log(prior)
        for j, v in enumerate(x):
            if v is None:
                continue
            lp += -0.5 * (math.log(2 * math.pi * vars_[j])
                          + (v - mus[j]) ** 2 / vars_[j])
        logps.append(lp)
    top = max(logps)
    w = [math.exp(v - top) for v in logps]
    s = sum(w)
    return [v / s for v in w]


def split(X, y, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(y)))
    rng.shuffle(idx)
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]
    return ([X[i] for i in tr], [y[i] for i in tr],
            [X[i] for i in te], [y[i] for i in te])


def action_arm(name, X, y, labels, escape, false_alarm):
    Xtr, ytr, Xte, yte = split(X, y)
    model = fit_nb(Xtr, ytr)
    # candidates [negative, positive]; committing negative when
    # true positive = escape; committing positive when true
    # negative = false alarm. wrong_costs is per-true for the top
    # pick, so build per case after seeing the top pick.
    cases = []
    for x, gold in zip(Xte, yte):
        p = nb_probs(model, x)
        top = max(range(2), key=lambda i: p[i])
        if top == 0:
            costs = [0, escape]
        else:
            costs = [false_alarm, 0]
        cases.append(ActionCase(scores=p, labels=labels, gold=gold,
                                tier="costly", wrong_costs=costs,
                                ask_cost=1.0, stop_cost=3.0))
    gate = ActionGate()
    out = evaluate_action(cases, gate, n_boot=1000, seed=0)
    # Latency + safety arm: same cases, safety_critical, ask too slow
    slow = [ActionCase(scores=c.scores, labels=labels, gold=c.gold,
                       tier="safety_critical",
                       wrong_costs=c.wrong_costs, ask_cost=1.0,
                       stop_cost=3.0, ask_latency_s=30, deadline_s=10)
            for c in cases]
    slow_out = evaluate_action(slow, gate, n_boot=200, seed=0)
    # Capacity arm
    cap = int(0.05 * len(cases))
    ds = gate.decide_many(cases, ask_capacity=cap)
    uncapped_asks = sum(1 for c in cases
                        if gate.decide(c).action == "ask")
    return {
        "dataset": name, "n_test": len(cases),
        "positive_rate_test": sum(yte) / len(yte),
        "gate_loss": out["gate_loss"],
        "always_commit_loss": out["always_commit_loss"],
        "always_ask_loss": out["always_ask_loss"],
        "random_matched_loss": out["random_matched_loss"],
        "delta_vs_always_commit": out["delta_vs_always_commit"],
        "delta_ci95": out["delta_ci95"],
        "action_rates": out["action_rates"],
        "wrong_commits_per_100": out["wrong_commits_per_100"],
        "always_commit_wrong_per_100":
            out["always_commit_wrong_per_100"],
        "latency_safety_arm": {
            "action_rates": slow_out["action_rates"],
            "safety_blocked": slow_out["safety_blocked"],
            "ask_infeasible": slow_out["ask_infeasible"],
            "wrong_commits_per_100":
                slow_out["wrong_commits_per_100"]},
        "capacity_arm": {"capacity": cap,
                         "uncapped_asks": uncapped_asks,
                         "capped_asks": sum(1 for d in ds
                                            if d.action == "ask")},
    }


def secom():
    with zipfile.ZipFile(DATA / "secom.zip") as z:
        data = z.read("secom.data").decode().strip().splitlines()
        labels = z.read("secom_labels.data").decode().strip().splitlines()
    X, y = [], []
    for line, lab in zip(data, labels):
        X.append([None if v == "NaN" else float(v)
                  for v in line.split()])
        y.append(1 if lab.split()[0] == "1" else 0)
    return action_arm("SECOM (real, UCI 179)", X, y,
                      ["pass", "fail"], escape=100, false_alarm=10)


def ai4i():
    rows = read_zip_csv("ai4i.zip", "ai4i2020.csv")
    feats = ["Air temperature [K]", "Process temperature [K]",
             "Rotational speed [rpm]", "Torque [Nm]",
             "Tool wear [min]"]
    X = [[float(r[f]) for f in feats] for r in rows]
    y = [int(r["Machine failure"]) for r in rows]
    return action_arm("AI4I 2020 (synthetic, UCI 601)", X, y,
                      ["run", "failure"], escape=50, false_alarm=5)


# ---------- Ridge for superconductivity ----------
def ridge_fit(X, y, lam=10.0):
    n, d = len(X), len(X[0])
    mus = [sum(r[j] for r in X) / n for j in range(d)]
    sds = []
    for j in range(d):
        var = sum((r[j] - mus[j]) ** 2 for r in X) / n
        sds.append(math.sqrt(var) or 1.0)
    Z = [[(r[j] - mus[j]) / sds[j] for j in range(d)] for r in X]
    ymu = sum(y) / n
    # Solve (Z'Z + lam I) w = Z'(y-ymu) by Gauss-Jordan; d ~ 81.
    A = [[sum(Z[k][i] * Z[k][j] for k in range(n))
          + (lam if i == j else 0.0) for j in range(d)]
         for i in range(d)]
    b = [sum(Z[k][i] * (y[k] - ymu) for k in range(n)) for i in range(d)]
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [v / pv for v in M[col]]
        for r in range(d):
            if r != col and M[r][col]:
                f = M[r][col]
                M[r] = [a - f * c for a, c in zip(M[r], M[col])]
    w = [M[i][d] for i in range(d)]
    return mus, sds, ymu, w


def ridge_predict(model, X):
    mus, sds, ymu, w = model
    return [ymu + sum(w[j] * (r[j] - mus[j]) / sds[j]
                      for j in range(len(w))) for r in X]


def screening_arm():
    rows = read_zip_csv("supercon.zip", "train.csv")
    feats = [k for k in rows[0] if k != "critical_temp"]
    X = [[float(r[f]) for f in feats] for r in rows]
    y = [float(r["critical_temp"]) for r in rows]
    rng = random.Random(0)
    idx = list(range(len(y)))
    rng.shuffle(idx)
    tr, te = idx[:8000], idx[8000:11000]
    model = ridge_fit([X[i] for i in tr], [y[i] for i in tr])
    pred_tr = ridge_predict(model, [X[i] for i in tr])
    resid_sd = math.sqrt(sum((a - b) ** 2 for a, b in
                             zip(pred_tr, [y[i] for i in tr]))
                         / len(tr))
    pred_te = ridge_predict(model, [X[i] for i in te])
    pool_all = [ScreenCandidate(mean=p, sd=resid_sd, cost=1.0,
                                true_value=y[i], label=str(i))
                for p, i in zip(pred_te, te)]
    tau = 77.0
    strategies = ("voi", "mean", "ucb", "uncertainty")
    totals = {s: [] for s in strategies + ("no_test", "random_median")}
    for rep in range(20):
        pool = [pool_all[rng.randrange(len(pool_all))]
                for _ in range(500)]
        out = evaluate_screening(pool, tau=tau, budget=50,
                                 test_sd=2.0, cost_in_payoff=0.05,
                                 strategies=strategies,
                                 n_random=100, seed=rep)
        for s in totals:
            totals[s].append(out[s]["payoff"])
    summary = {}
    for s, vals in totals.items():
        vals_sorted = sorted(vals)
        summary[s] = {"mean_payoff": sum(vals) / len(vals),
                      "ci95": [vals_sorted[0], vals_sorted[-1]]}
    return {"dataset": "Superconductivity (UCI 464), tau=77K",
            "resid_sd_K": resid_sd,
            "frac_above_tau_test":
                sum(1 for i in te if y[i] >= tau) / len(te),
            "strategies": summary}


def correlated_sim():
    rng = random.Random(1)
    results = {"independent_greedy": [], "correlated_greedy": [],
               "random": []}
    for rep in range(30):
        cands, truths = [], []
        for g in range(20):
            offset = rng.gauss(0, 1.5)
            for k in range(10):
                true = 10 + offset + rng.gauss(0, 1.0)
                truths.append(true)
                cands.append(ScreenCandidate(
                    mean=10.0, sd=math.sqrt(1.5 ** 2 + 1.0),
                    shared_sd=1.5, group=g, true_value=true,
                    label="%d-%d" % (g, k)))
        # Independent: hide shared structure
        indep = [ScreenCandidate(mean=c.mean, sd=c.sd,
                                 true_value=c.true_value,
                                 label=c.label) for c in cands]
        for name, pool in (("independent_greedy", indep),
                           ("correlated_greedy", cands)):
            sel = select_batch(pool, tau=10.0, budget=20,
                               test_sd=0.5, cost_in_payoff=0.0)
            payoff = 0.0
            chosen = set(sel["selected"])
            for i, c in enumerate(cands):
                if i in chosen:
                    accept = c.true_value + rng.gauss(0, 0.5) >= 10
                else:
                    accept = c.mean > 10
                if accept:
                    payoff += c.true_value - 10
            results[name].append(payoff)
        sel = rng.sample(range(len(cands)), 20)
        payoff = sum(cands[i].true_value - 10 for i in sel
                     if cands[i].true_value >= 10)
        results["random"].append(payoff)
    return {k: {"mean_payoff": sum(v) / len(v)}
            for k, v in results.items()}


if __name__ == "__main__":
    out = {"secom": secom(), "ai4i": ai4i(),
           "screening": screening_arm(),
           "correlated_simulation": correlated_sim()}
    print(json.dumps(out, indent=1))
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
