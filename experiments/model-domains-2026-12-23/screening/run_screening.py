"""Screening improvement validation. Protocol: PROTOCOL.md (frozen).

Data downloaded separately into data/ (not redistributed);
superconductivity zip reused from the discipline-expansion
experiment if present. Zero dependencies beyond the library.
"""
import csv
import io
import json
import math
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from commit_or_ask.screening import (ScreenCandidate, ScreeningSession,
                                     select_batch, sequential_screen,
                                     value_of_test)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def mean_ci(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return {"mean": m, "ci95": [m, m], "n": n}
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    half = 1.96 * math.sqrt(var / n)
    return {"mean": m, "ci95": [m - half, m + half], "n": n}


def paired(a, b):
    """Paired difference a - b with CI."""
    return mean_ci([x - y for x, y in zip(a, b)])


def payoff_of(cands, selected, truths, noise, tau, test_sd,
              cost_in_payoff, decision_cands=None):
    """Book payoff: measure selected, posterior decisions for all."""
    dc = decision_cands if decision_cands is not None else cands
    s = ScreeningSession(dc, tau=tau, test_sd=test_sd)
    for i in selected:
        s.record(i, truths[i] + noise[i])
    total = -cost_in_payoff * len(selected)
    for i, accept in enumerate(s.decisions()):
        if accept:
            total += truths[i] - tau
    return total


def legacy_correlated_select(cands, tau, budget, test_sd):
    """Pre-2026-12-23 sd-shrink greedy, reimplemented verbatim in
    spirit for the labelled legacy arm: shrink mates' sd after a
    pick, price against the prior baseline, no spillover credit."""
    import copy
    pool = [copy.copy(c) for c in cands]
    selected, spent = [], 0.0
    while True:
        best = None
        for i, c in enumerate(pool):
            if c is None or spent + c.cost > budget:
                continue
            v = value_of_test(c, tau, test_sd=test_sd)
            if v["net"] <= 0:
                continue
            score = v["net"] / c.cost
            if best is None or score > best[0]:
                best = (score, i)
        if best is None:
            break
        i = best[1]
        c = pool[i]
        selected.append(i)
        spent += c.cost
        if c.group is not None and c.shared_sd > 0:
            idio2 = max(c.sd ** 2 - c.shared_sd ** 2, 0.0)
            post_g_var = 1.0 / (1.0 / c.shared_sd ** 2
                                + 1.0 / (idio2 + test_sd ** 2))
            for j, other in enumerate(pool):
                if other is None or j == i or other.group != c.group:
                    continue
                other_idio2 = max(other.sd ** 2
                                  - other.shared_sd ** 2, 0.0)
                other.shared_sd = math.sqrt(post_g_var)
                other.sd = math.sqrt(other_idio2 + post_g_var)
        pool[i] = None
    return selected


def sim_shape(heterogeneous, reps=200, seed=7):
    rng = random.Random(seed)
    arms = ("legacy_old_decision", "legacy_posterior_decision",
            "independent_greedy", "conditional_greedy",
            "conditional_cap2", "sequential", "random", "no_test")
    pay = {a: [] for a in arms}
    spent = {a: [] for a in arms}
    misspec = {"shared_0": [], "shared_0.75": [], "shared_sd": [],
               "sd_x0.5": [], "sd_x2": []}
    curve_violations = None
    sd = math.sqrt(3.25)
    for rep in range(reps):
        cands, truths, noise = [], [], []
        for g in range(20):
            offset = rng.gauss(0, 1.5)
            for k in range(10):
                mu = 10.0 + (rng.gauss(0, 1.0)
                             if heterogeneous else 0.0)
                truths.append(mu + offset + rng.gauss(0, 1.0))
                noise.append(rng.gauss(0, 0.5))
                cands.append(ScreenCandidate(
                    mean=mu, sd=sd, shared_sd=1.5, group=g,
                    label="%d-%d" % (g, k)))
        tau, budget, test_sd = 10.0, 20, 0.5
        legacy = legacy_correlated_select(cands, tau, budget,
                                          test_sd)
        # old decision rule: untested accept iff prior mean > tau
        chosen = set(legacy)
        old_pay = 0.0
        for i, c in enumerate(cands):
            accept = (truths[i] + noise[i] >= tau) if i in chosen \
                else (c.mean > tau)
            if accept:
                old_pay += truths[i] - tau
        pay["legacy_old_decision"].append(old_pay)
        spent["legacy_old_decision"].append(len(legacy))
        pay["legacy_posterior_decision"].append(payoff_of(
            cands, legacy, truths, noise, tau, test_sd, 0.0))
        spent["legacy_posterior_decision"].append(len(legacy))

        indep = [ScreenCandidate(mean=c.mean, sd=c.sd,
                                 label=c.label) for c in cands]
        sel = select_batch(indep, tau=tau, budget=budget,
                           test_sd=test_sd)["selected"]
        pay["independent_greedy"].append(payoff_of(
            cands, sel, truths, noise, tau, test_sd, 0.0))
        spent["independent_greedy"].append(len(sel))

        out = select_batch(cands, tau=tau, budget=budget,
                           test_sd=test_sd)
        if rep == 0:
            curve = out["marginal_curve"]
            curve_violations = sum(
                1 for a, b in zip(curve, curve[1:]) if b > a + 1e-9)
        pay["conditional_greedy"].append(payoff_of(
            cands, out["selected"], truths, noise, tau, test_sd,
            0.0))
        spent["conditional_greedy"].append(len(out["selected"]))

        sel = select_batch(cands, tau=tau, budget=budget,
                           test_sd=test_sd,
                           max_per_group=2)["selected"]
        pay["conditional_cap2"].append(payoff_of(
            cands, sel, truths, noise, tau, test_sd, 0.0))
        spent["conditional_cap2"].append(len(sel))

        seq = sequential_screen(
            cands, tau=tau,
            observe=lambda i, c: truths[i] + noise[i],
            budget=budget, test_sd=test_sd, cost_in_payoff=0.0)
        pay["sequential"].append(payoff_of(
            cands, seq["tested"], truths, noise, tau, test_sd,
            0.0))
        spent["sequential"].append(seq["n_tested"])

        sel = rng.sample(range(len(cands)), budget)
        pay["random"].append(payoff_of(
            cands, sel, truths, noise, tau, test_sd, 0.0))
        spent["random"].append(len(sel))
        pay["no_test"].append(payoff_of(
            cands, [], truths, noise, tau, test_sd, 0.0))
        spent["no_test"].append(0)

        if heterogeneous and rep < 100:
            variants = {
                "shared_0": [(c.sd, 0.0) for c in cands],
                "shared_0.75": [(c.sd, 0.75) for c in cands],
                "shared_sd": [(c.sd, c.sd) for c in cands],
                "sd_x0.5": [(c.sd * 0.5, 0.75) for c in cands],
                "sd_x2": [(c.sd * 2, 3.0) for c in cands],
            }
            for name, spec in variants.items():
                vc = [ScreenCandidate(mean=c.mean, sd=s,
                                      shared_sd=sh, group=c.group,
                                      label=c.label)
                      for c, (s, sh) in zip(cands, spec)]
                sel = select_batch(vc, tau=tau, budget=budget,
                                   test_sd=test_sd)["selected"]
                misspec[name].append(payoff_of(
                    vc, sel, truths, noise, tau, test_sd, 0.0,
                    decision_cands=vc))
    out = {"arms": {a: {"payoff": mean_ci(pay[a]),
                        "mean_n_tested": sum(spent[a]) / reps}
                    for a in arms},
           "paired": {
               "conditional_minus_independent": paired(
                   pay["conditional_greedy"],
                   pay["independent_greedy"]),
               "conditional_minus_legacy_posterior": paired(
                   pay["conditional_greedy"],
                   pay["legacy_posterior_decision"]),
               "conditional_minus_legacy_old": paired(
                   pay["conditional_greedy"],
                   pay["legacy_old_decision"]),
               "sequential_minus_conditional": paired(
                   pay["sequential"], pay["conditional_greedy"]),
               "cap2_minus_conditional": paired(
                   pay["conditional_cap2"],
                   pay["conditional_greedy"]),
           },
           "marginal_curve_violations_first_rep": curve_violations}
    if heterogeneous:
        out["misspecification_first100"] = {
            k: {"payoff": mean_ci(v),
                "paired_vs_correct": paired(
                    v, pay["conditional_greedy"][:100])}
            for k, v in misspec.items()}
    return out


def prefix_len(evsis, cost):
    """Stopping prefix of a forced run (equal candidate costs:
    ranking by net/cost = ranking by evsi, stop at first
    marginal evsi <= cost)."""
    for k, e in enumerate(evsis):
        if e <= cost:
            return k
    return len(evsis)


def sim_cost_arm(reps=200, seed=11):
    """Shape 2 with test cost: stopping saves spend. Derived
    from forced runs via prefix_len (asserted on rep 0)."""
    sd = math.sqrt(3.25)
    costs = (0.05, 0.2)
    pay = {c: {"conditional": [], "sequential": [],
               "conditional_forced": [], "sequential_forced": []}
           for c in costs}
    ntest = {c: {k: [] for k in pay[c]} for c in costs}
    rng = random.Random(seed)
    for rep in range(reps):
        cands, truths, noise = [], [], []
        for g in range(20):
            offset = rng.gauss(0, 1.5)
            for k in range(10):
                mu = 10.0 + rng.gauss(0, 1.0)
                truths.append(mu + offset + rng.gauss(0, 1.0))
                noise.append(rng.gauss(0, 0.5))
                cands.append(ScreenCandidate(
                    mean=mu, sd=sd, shared_sd=1.5, group=g))
        tau, budget, test_sd = 10.0, 20, 0.5
        batch = select_batch(cands, tau=tau, budget=budget,
                             test_sd=test_sd, cost_in_payoff=0.0)
        seq = sequential_screen(
            cands, tau=tau,
            observe=lambda i, c: truths[i] + noise[i],
            budget=budget, test_sd=test_sd, cost_in_payoff=0.0,
            min_net=-1e18)
        for cost in costs:
            nb = prefix_len(batch["marginal_curve"], cost)
            ns = prefix_len([h["evsi"] for h in seq["history"]],
                            cost)
            if rep == 0:
                direct = select_batch(
                    cands, tau=tau, budget=budget, test_sd=test_sd,
                    cost_in_payoff=cost)["selected"]
                assert direct == batch["selected"][:nb]
            pay[cost]["conditional"].append(payoff_of(
                cands, batch["selected"][:nb], truths, noise, tau,
                test_sd, cost))
            ntest[cost]["conditional"].append(nb)
            pay[cost]["sequential"].append(payoff_of(
                cands, seq["tested"][:ns], truths, noise, tau,
                test_sd, cost))
            ntest[cost]["sequential"].append(ns)
            pay[cost]["conditional_forced"].append(payoff_of(
                cands, batch["selected"], truths, noise, tau,
                test_sd, cost))
            ntest[cost]["conditional_forced"].append(
                len(batch["selected"]))
            pay[cost]["sequential_forced"].append(payoff_of(
                cands, seq["tested"], truths, noise, tau, test_sd,
                cost))
            ntest[cost]["sequential_forced"].append(
                seq["n_tested"])
    results = {}
    for cost in costs:
        results[str(cost)] = {
            k: {"net_payoff": mean_ci(pay[cost][k]),
                "mean_n_tested": sum(ntest[cost][k]) / reps}
            for k in pay[cost]}
        results[str(cost)]["paired_stopping_minus_forced_seq"] = \
            paired(pay[cost]["sequential"],
                   pay[cost]["sequential_forced"])
        results[str(cost)]["paired_stopping_minus_forced_batch"] = \
            paired(pay[cost]["conditional"],
                   pay[cost]["conditional_forced"])
        results[str(cost)]["paired_seq_minus_batch"] = paired(
            pay[cost]["sequential"], pay[cost]["conditional"])
    return results


def ridge_fit(X, y, lam=10.0):
    n, d = len(X), len(X[0])
    mus = [sum(r[j] for r in X) / n for j in range(d)]
    sds = []
    for j in range(d):
        var = sum((r[j] - mus[j]) ** 2 for r in X) / n
        sds.append(math.sqrt(var) or 1.0)
    Z = [[(r[j] - mus[j]) / sds[j] for j in range(d)] for r in X]
    ymu = sum(y) / n
    A = [[sum(Z[k][i] * Z[k][j] for k in range(n))
          + (lam if i == j else 0.0) for j in range(d)]
         for i in range(d)]
    b = [sum(Z[k][i] * (y[k] - ymu) for k in range(n))
         for i in range(d)]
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


def real_pool_arm(pool_all, tau, budget, test_sd, base_cost,
                  cost_grid, pool_size, reps=20, seed=3,
                  hetero_pool=None):
    """Bootstrap pools; arms share pool + per-position noise."""
    rng = random.Random(seed)
    arms = ("voi", "sequential", "mean", "ucb", "uncertainty",
            "random_median", "no_test")
    pay = {a: [] for a in arms}
    hetero = {"voi": [], "mean": []} if hetero_pool else None
    grid = {str(c): {"batch": [], "sequential": [],
                     "batch_n": [], "sequential_n": [],
                     "batch_forced": [], "sequential_forced": []}
            for c in cost_grid}
    violations = None
    for rep in range(reps):
        idx = [rng.randrange(len(pool_all))
               for _ in range(pool_size)]
        pool = [pool_all[i] for i in idx]
        truths = [c.true_value for c in pool]
        noise = [rng.gauss(0, test_sd) for _ in pool]
        for strat in ("voi", "mean", "ucb", "uncertainty"):
            out = select_batch(pool, tau=tau, budget=budget,
                               test_sd=test_sd,
                               cost_in_payoff=base_cost,
                               strategy=strat)
            if strat == "voi" and rep == 0:
                curve = out["marginal_curve"]
                violations = sum(1 for a, b in zip(curve, curve[1:])
                                 if b > a + 1e-9)
            pay[strat].append(payoff_of(
                pool, out["selected"], truths, noise, tau,
                test_sd, base_cost))
        seq = sequential_screen(
            pool, tau=tau, observe=lambda i, c: truths[i] + noise[i],
            budget=budget, test_sd=test_sd,
            cost_in_payoff=base_cost)
        pay["sequential"].append(payoff_of(
            pool, seq["tested"], truths, noise, tau, test_sd,
            base_cost))
        rand_pays = []
        for _ in range(100):
            sel = rng.sample(range(len(pool)), int(budget))
            rand_pays.append(payoff_of(pool, sel, truths, noise,
                                       tau, test_sd, base_cost))
        rand_pays.sort()
        pay["random_median"].append(rand_pays[len(rand_pays) // 2])
        pay["no_test"].append(payoff_of(pool, [], truths, noise,
                                        tau, test_sd, base_cost))
        if hetero_pool:
            hpool = [hetero_pool[i] for i in idx]
            for strat in ("voi", "mean"):
                out = select_batch(hpool, tau=tau, budget=budget,
                                   test_sd=test_sd,
                                   cost_in_payoff=base_cost,
                                   strategy=strat)
                hetero[strat].append(payoff_of(
                    hpool, out["selected"], truths, noise, tau,
                    test_sd, base_cost))
        # Stopping grid derived from forced runs (prefix_len;
        # equal candidate costs). Asserted on first pool.
        batch_forced = select_batch(pool, tau=tau, budget=budget,
                                    test_sd=test_sd,
                                    cost_in_payoff=0.0)
        seq_forced = sequential_screen(
            pool, tau=tau, observe=lambda i, c: truths[i] + noise[i],
            budget=budget, test_sd=test_sd, cost_in_payoff=0.0,
            min_net=-1e18)
        for cost in cost_grid:
            g = grid[str(cost)]
            nb = prefix_len(batch_forced["marginal_curve"], cost)
            ns = prefix_len(
                [h["evsi"] for h in seq_forced["history"]], cost)
            if rep == 0:
                direct = select_batch(
                    pool, tau=tau, budget=budget, test_sd=test_sd,
                    cost_in_payoff=cost)["selected"]
                assert direct == batch_forced["selected"][:nb]
            g["batch"].append(payoff_of(
                pool, batch_forced["selected"][:nb], truths, noise,
                tau, test_sd, cost))
            g["batch_n"].append(nb)
            g["sequential"].append(payoff_of(
                pool, seq_forced["tested"][:ns], truths, noise, tau,
                test_sd, cost))
            g["sequential_n"].append(ns)
            g["batch_forced"].append(payoff_of(
                pool, batch_forced["selected"], truths, noise, tau,
                test_sd, cost))
            g["sequential_forced"].append(payoff_of(
                pool, seq_forced["tested"], truths, noise, tau,
                test_sd, cost))
    out = {"arms": {a: mean_ci(pay[a]) for a in arms},
           "paired_sequential_minus_voi": paired(
               pay["sequential"], pay["voi"]),
           "paired_voi_minus_mean": paired(pay["voi"], pay["mean"]),
           "marginal_curve_violations_first_pool": violations,
           "stopping_grid": {}}
    if hetero:
        out["heteroscedastic"] = {
            k: mean_ci(v) for k, v in hetero.items()}
        out["heteroscedastic"]["paired_voi_minus_mean"] = paired(
            hetero["voi"], hetero["mean"])
    for cost in cost_grid:
        g = grid[str(cost)]
        out["stopping_grid"][str(cost)] = {
            "batch_net": mean_ci(g["batch"]),
            "sequential_net": mean_ci(g["sequential"]),
            "batch_mean_n": sum(g["batch_n"]) / reps,
            "sequential_mean_n": sum(g["sequential_n"]) / reps,
            "paired_batch_stopping_minus_forced": paired(
                g["batch"], g["batch_forced"]),
            "paired_seq_stopping_minus_forced": paired(
                g["sequential"], g["sequential_forced"]),
            "paired_seq_minus_batch": paired(g["sequential"],
                                             g["batch"]),
        }
    return out


def superconductivity():
    zpath = DATA / "supercon.zip"
    if not zpath.exists():
        zpath = (HERE.parents[1] / "discipline-expansion-2026-12-23"
                 / "data" / "supercon.zip")
    with zipfile.ZipFile(zpath) as z:
        rows = list(csv.DictReader(
            io.StringIO(z.read("train.csv").decode())))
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
    pool_all = [ScreenCandidate(mean=p, sd=resid_sd,
                                true_value=y[i], label=str(i))
                for p, i in zip(pred_te, te)]
    # Heteroscedastic variant: sd by distance-to-train-centroid
    # quantile in standardised feature space.
    mus, sds, _, _ = model
    dists = []
    for i in te:
        dists.append(math.sqrt(sum(
            ((X[i][j] - mus[j]) / sds[j]) ** 2
            for j in range(len(feats)))))
    order = sorted(range(len(dists)), key=lambda k: dists[k])
    quant = [0.0] * len(dists)
    for rank, k in enumerate(order):
        quant[k] = rank / max(len(dists) - 1, 1)
    raw = [0.7 + 0.6 * q for q in quant]
    scale = resid_sd / (sum(raw) / len(raw))
    hetero = [ScreenCandidate(mean=p, sd=r * scale,
                              true_value=y[i], label=str(i))
              for p, r, i in zip(pred_te, raw, te)]
    out = real_pool_arm(pool_all, tau=77.0, budget=50, test_sd=2.0,
                        base_cost=0.05,
                        cost_grid=(0.05, 0.5, 2.0, 5.0),
                        pool_size=500, hetero_pool=hetero)
    out.update({"dataset": "Superconductivity (UCI 464), tau=77K",
                "resid_sd_K": resid_sd,
                "frac_above_tau_test":
                    sum(1 for i in te if y[i] >= 77.0) / len(te)})
    return out


def concrete():
    with open(DATA / "concrete.csv") as f:
        rows = list(csv.DictReader(f))
    target = "Concrete compressive strength"
    feats = [k for k in rows[0] if k != target]
    X = [[float(r[f]) for f in feats] for r in rows]
    y = [float(r[target]) for r in rows]
    age_j = feats.index("Age")
    rng = random.Random(0)
    idx = list(range(len(y)))
    rng.shuffle(idx)
    tr, te = idx[:630], idx[630:]
    model = ridge_fit([X[i] for i in tr], [y[i] for i in tr])
    pred_tr = ridge_predict(model, [X[i] for i in tr])
    resid = [y[i] - p for i, p in zip(tr, pred_tr)]
    resid_sd = math.sqrt(sum(r * r for r in resid) / len(resid))
    # ICC of train residuals by age group (one-way random effects).
    groups = {}
    for i, r in zip(tr, resid):
        groups.setdefault(X[i][age_j], []).append(r)
    groups = {g: v for g, v in groups.items() if len(v) >= 2}
    grand = sum(resid) / len(resid)
    ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2
              for v in groups.values())
    ssw = sum(sum((r - sum(v) / len(v)) ** 2 for r in v)
              for v in groups.values())
    k = len(groups)
    n_tot = sum(len(v) for v in groups.values())
    msb = ssb / max(k - 1, 1)
    msw = ssw / max(n_tot - k, 1)
    n0 = (n_tot - sum(len(v) ** 2 for v in groups.values())
          / n_tot) / max(k - 1, 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw) if msb + msw > 0 \
        else 0.0
    shared = resid_sd * math.sqrt(max(icc, 0.0))
    pred_te = ridge_predict(model, [X[i] for i in te])
    pool_all = [ScreenCandidate(
        mean=p, sd=resid_sd,
        shared_sd=shared if icc > 0.01 else 0.0,
        group=X[i][age_j] if icc > 0.01 else None,
        true_value=y[i], label=str(i))
        for p, i in zip(pred_te, te)]
    out = real_pool_arm(pool_all, tau=40.0, budget=30, test_sd=2.0,
                        base_cost=0.05,
                        cost_grid=(0.05, 0.2, 0.5, 1.0),
                        pool_size=300)
    out.update({"dataset": "Concrete compressive strength "
                           "(UCI 165), tau=40MPa",
                "resid_sd_MPa": resid_sd,
                "frac_above_tau_test":
                    sum(1 for i in te if y[i] >= 40.0) / len(te),
                "age_group_residual_icc_train": icc,
                "shared_sd_MPa": shared,
                "correlated_arm_applicable": icc > 0.01})
    return out


if __name__ == "__main__":
    out = {
        "sim_shape1_identical_means": sim_shape(False),
        "sim_shape2_heterogeneous_means": sim_shape(True),
        "sim_cost_arm": sim_cost_arm(),
        "superconductivity": superconductivity(),
        "concrete": concrete(),
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
