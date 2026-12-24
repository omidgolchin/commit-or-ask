"""Arm C simulator validation. Protocol: PROTOCOL_C.md (frozen pre-run).

Unified latent simulator identical to the library's at sigma=0
(same draw order as make_latent_episodes: gold, advantage, noise;
flat contamination c per wrong commit), extended with a shared
per-episode difficulty shift sd=sigma for the confounded/mixed
cells. Arms differ only in the damage estimator (estimators.py);
thresholds via the library budget-quantile construction.
Writes results_sim.json.
"""
import json
import math
import os
import random
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from commit_or_ask import SequentialGate, confidence  # noqa: E402
from commit_or_ask.sequential import Episode, Step  # noqa: E402
from estimators import ARMS, estimate_damage  # noqa: E402

BUDGET = 0.15
COST = 20.0


def make_latent(n, n_steps, seed, sigma=0.0):
    rng = random.Random(seed)
    eps = []
    for _ in range(n):
        shift = rng.gauss(0, sigma) if sigma else 0.0
        steps = []
        for _ in range(n_steps):
            gold = rng.randrange(4)
            adv = rng.gauss(1.6, 1.1) + shift
            noise = [rng.gauss(0, 1) for _ in range(4)]
            steps.append((gold, adv, noise))
        eps.append(steps)
    return eps


def scores(step, level):
    gold, adv, noise = step
    s = list(noise)
    s[gold] += adv - level
    return s


def fast_margin(s):
    """Library margin (logits): softmax p(top1)-p(top2), same formula
    as commit_or_ask.gate.signals, without validation overhead."""
    top = max(s)
    second = sorted(s)[-2]
    total = sum(math.exp(v - top) for v in s)
    return (1.0 - math.exp(second - top)) / total


def pick(s):
    return max(range(len(s)), key=lambda j: s[j])


def cal_episodes(latent, c):
    """Always-commit log: Episode objects + (conf, correct) rows."""
    eps, rows = [], []
    for steps in latent:
        level, out, row = 0.0, [], []
        for step in steps:
            s = scores(step, level)
            ok = pick(s) == step[0]
            if not ok:
                level += c
            out.append(Step(s, step[0]))
            row.append((fast_margin(s), ok))
        eps.append(Episode(out))
        rows.append(row)
    return eps, rows


def run_test(latent, c, thresholds):
    """thresholds: dict remaining->thr, or scalar for independent."""
    losses, asks = [], []
    for steps in latent:
        level, loss, n_ask = 0.0, 0.0, 0
        n = len(steps)
        for t, step in enumerate(steps):
            s = scores(step, level)
            rem = n - 1 - t
            thr = thresholds[rem] if isinstance(thresholds, dict) \
                else thresholds
            if fast_margin(s) < thr:
                n_ask += 1
                loss += 1.0
            elif pick(s) != step[0]:
                loss += COST
                level += c
        losses.append(loss)
        asks.append(n_ask)
    return np.array(losses), np.array(asks)


def boot_ci(diffs, seed=0, n_boot=2000):
    """Cluster bootstrap over episodes; computed via the distinct
    diff values (multinomial counts), same distribution as resampling
    episodes directly."""
    d = np.asarray(diffs, dtype=float)
    vals, counts = np.unique(d, return_counts=True)
    rng = np.random.default_rng(seed)
    boot = rng.multinomial(len(d), counts / len(d), size=n_boot)
    m = boot @ vals / len(d)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def run_cell(c, sigma=0.0, n_steps=5, n_cal=3000, n_test=6000, reps=5,
             seed_offset=0, arms=ARMS):
    per_arm = {a: {"loss": [], "asks": []} for a in arms + ("independent",)}
    dmg_by_arm = {a: [] for a in arms}
    err_by_rep = []
    for rep in range(reps):
        cal_lat = make_latent(n_cal, n_steps, 1000 + seed_offset + rep, sigma)
        cal_eps, cal_rows = cal_episodes(cal_lat, c)
        test_lat = make_latent(n_test, n_steps, 2000 + seed_offset + rep, sigma)
        gate = SequentialGate(cost_ratio=COST).fit(cal_eps,
                                                   ask_budget=BUDGET)
        rows = gate._step_rows(cal_eps)
        dmg = estimate_damage(cal_rows)
        for a in arms:
            dmg_by_arm[a].append(dmg[a])
            weights = {}
            for rem, err in gate.estimated_error_rates.items():
                w = err * (1.0 + dmg[a].get(rem, 0.0))
                weights[rem] = w if w > 0 else \
                    0.5 / gate.estimated_step_counts[rem]
            thr, _ = gate._fit_at_budget(
                rows, BUDGET, weight_of=lambda rem, w=weights: w[rem])
            loss, asks = run_test(test_lat, c, thr)
            per_arm[a]["loss"].append(loss)
            per_arm[a]["asks"].append(asks)
        err_by_rep.append(dict(gate.estimated_error_rates))
        loss, asks = run_test(test_lat, c, gate.independent_threshold)
        per_arm["independent"]["loss"].append(loss)
        per_arm["independent"]["asks"].append(asks)
    out = {"c": c, "sigma": sigma, "n_steps": n_steps, "n_cal": n_cal,
           "n_test_per_rep": n_test, "reps": reps, "arms": {},
           "contrasts": {}}
    pooled = {}
    for a in per_arm:
        loss = np.concatenate(per_arm[a]["loss"])
        asks = np.concatenate(per_arm[a]["asks"])
        pooled[a] = loss
        out["arms"][a] = {"loss_per_episode": float(loss.mean()),
                          "ask_rate": float(asks.mean() / n_steps)}
    for a in arms:
        for ref in ("err_only", "current", "independent"):
            if a == ref:
                continue
            d = pooled[a] - pooled[ref]
            out["contrasts"]["%s_minus_%s" % (a, ref)] = {
                "delta": float(d.mean()), "ci": boot_ci(d),
                "ask_rate_diff": out["arms"][a]["ask_rate"]
                - out["arms"][ref]["ask_rate"],
                "per_rep_delta": [
                    float((per_arm[a]["loss"][r]
                           - per_arm[ref]["loss"][r]).mean())
                    for r in range(reps)]}
    rems = sorted(err_by_rep[0], reverse=True)
    out["err_by_remaining_desc"] = [
        float(np.mean([e[r] for e in err_by_rep])) for r in rems]
    out["damage_mean_by_remaining_desc"] = {
        a: [float(np.mean([d[r] for d in dmg_by_arm[a]])) for r in rems]
        for a in arms}
    return out


def true_causal_damage(c, sigma=0.0, n_steps=5, n=20000, seed=777):
    """Counterfactual branching: at step t, downstream wrong counts
    with contamination level +c (one extra wrong commit at t) vs
    baseline; pre-t always-commit history fixed, downstream
    always-commit dynamics (own wrongs add c) in both branches.
    Returns {remaining: {next, cum}} mean excess wrongs."""
    latent = make_latent(n, n_steps, seed, sigma)
    sums = {rem: [0.0, 0.0, 0] for rem in range(1, n_steps)}
    for steps in latent:
        # baseline always-commit levels before each step
        levels, level = [], 0.0
        for step in steps:
            levels.append(level)
            if pick(scores(step, level)) != step[0]:
                level += c
        for t in range(n_steps - 1):
            rem = n_steps - 1 - t
            branch = []
            for extra in (0.0, c):
                lvl = levels[t] + extra
                wrongs = []
                for s in range(t + 1, n_steps):
                    ok = pick(scores(steps[s], lvl)) == steps[s][0]
                    wrongs.append(0 if ok else 1)
                    if not ok:
                        lvl += c
                branch.append(wrongs)
            sums[rem][0] += branch[1][0] - branch[0][0]
            sums[rem][1] += sum(branch[1]) - sum(branch[0])
            sums[rem][2] += 1
    return {str(rem): {"next": v[0] / v[2], "cum": v[1] / v[2]}
            for rem, v in sorted(sums.items(), reverse=True)}


CELLS = {
    "A_c0": dict(c=0.0),
    "A_c0.6": dict(c=0.6),
    "A_c1": dict(c=1.0),
    "A_c2": dict(c=2.0),
    "B_sigma0.5": dict(c=0.0, sigma=0.5),
    "B_sigma1": dict(c=0.0, sigma=1.0),
    "B_sigma1.5": dict(c=0.0, sigma=1.5),
    "C_mixed_c1_sigma1": dict(c=1.0, sigma=1.0),
    "D_small_c0": dict(c=0.0, n_cal=250, reps=10),
    "D_small_c1": dict(c=1.0, n_cal=250, reps=10),
    "D_small_sigma1.5": dict(c=0.0, sigma=1.5, n_cal=250, reps=10),
    "E_steps10_c1": dict(c=1.0, n_steps=10, reps=3),
}


def main():
    results = {"protocol": "PROTOCOL_C.md frozen 2026-12-23",
               "cells": {}, "true_causal_damage": {}}
    for name, kw in CELLS.items():
        cell = run_cell(**kw)
        results["cells"][name] = cell
        print(name, " ".join(
            "%s-err=%+.3f" % (a, cell["contrasts"]
                              ["%s_minus_err_only" % a]["delta"])
            for a in ARMS if a != "err_only"), flush=True)
    for name, kw in (("c1", dict(c=1.0)), ("c2", dict(c=2.0)),
                     ("mixed_c1_sigma1", dict(c=1.0, sigma=1.0))):
        results["true_causal_damage"][name] = true_causal_damage(**kw)
        print("true", name, results["true_causal_damage"][name],
              flush=True)
    with open(os.path.join(HERE, "results_sim.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote results_sim.json")


if __name__ == "__main__":
    main()
