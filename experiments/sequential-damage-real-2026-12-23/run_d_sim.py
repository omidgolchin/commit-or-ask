"""Arm D simulator confirmation, fresh seeds. Protocol: PROTOCOL_D.md.

Same latent simulator / threshold construction as run_sim.py (PROTOCOL_C),
seed_offset=20000 (unused by offset 0 and replication offset 5000).
Arms: err_only / current / adj_cum / adj_cum_se / independent (context).
Cells: strong contamination c=1/2, confounded sigma=1.5, mixed, c=0,
small calibration cal=250 c=0/c=1. Writes results_d_sim.json, including
pre-stated pooled-batches points (offsets 0/5000/20000, equal weight)
for B_sigma1.5 and D_small_c0 read from the saved prior results.
"""
import json
import math
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from commit_or_ask import SequentialGate  # noqa: E402
from estimators import estimate_damage  # noqa: E402
from run_sim import boot_ci, cal_episodes, make_latent, run_test  # noqa: E402

BUDGET = 0.15
COST = 20.0
SEED_OFFSET = 20000
ARMS = ("err_only", "current", "adj_cum", "adj_cum_se")
CONTRASTS = tuple((a, ref) for a in ARMS[1:]
                  for ref in ("err_only", "current", "independent")
                  if a != ref) + (("adj_cum_se", "adj_cum"),
                                  ("err_only", "independent"))


def run_cell(c, sigma=0.0, n_steps=5, n_cal=3000, n_test=6000, reps=5):
    per_arm = {a: {"loss": [], "asks": []}
               for a in ARMS + ("independent",)}
    dmg_by_arm = {a: [] for a in ARMS}
    err_by_rep = []
    for rep in range(reps):
        cal_lat = make_latent(n_cal, n_steps,
                              1000 + SEED_OFFSET + rep, sigma)
        cal_eps, cal_rows = cal_episodes(cal_lat, c)
        test_lat = make_latent(n_test, n_steps,
                               2000 + SEED_OFFSET + rep, sigma)
        gate = SequentialGate(cost_ratio=COST).fit(cal_eps,
                                                   ask_budget=BUDGET)
        rows = gate._step_rows(cal_eps)
        dmg = estimate_damage(cal_rows)
        for a in ARMS:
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
           "n_test_per_rep": n_test, "reps": reps,
           "seed_offset": SEED_OFFSET, "arms": {}, "contrasts": {}}
    pooled = {}
    for a in per_arm:
        loss = np.concatenate(per_arm[a]["loss"])
        asks = np.concatenate(per_arm[a]["asks"])
        pooled[a] = loss
        out["arms"][a] = {"loss_per_episode": float(loss.mean()),
                          "ask_rate": float(asks.mean() / n_steps)}
    n = len(pooled["err_only"])
    for j, (a, ref) in enumerate(CONTRASTS):
        d = pooled[a] - pooled[ref]
        sd = float(np.std(d))
        ask_diff = out["arms"][a]["ask_rate"] - out["arms"][ref]["ask_rate"]
        out["contrasts"]["%s_minus_%s" % (a, ref)] = {
            "delta": float(d.mean()),
            "ci": boot_ci(d, seed=20261223 + j),
            "sd_paired": sd,
            "mde80": 2.8 * sd / math.sqrt(n),
            "ask_rate_diff": ask_diff,
            "matched_ask_failure_gt_0.2pp": abs(ask_diff) > 0.002,
            "per_rep_delta": [
                float((per_arm[a]["loss"][r]
                       - per_arm[ref]["loss"][r]).mean())
                for r in range(reps)],
        }
    rems = sorted(err_by_rep[0], reverse=True)
    out["err_by_remaining_desc"] = [
        float(np.mean([e[r] for e in err_by_rep])) for r in rems]
    out["damage_mean_by_remaining_desc"] = {
        a: [float(np.mean([d[r] for d in dmg_by_arm[a]])) for r in rems]
        for a in ARMS}
    return out


CELLS = {
    "A_c0": dict(c=0.0),
    "A_c1": dict(c=1.0),
    "A_c2": dict(c=2.0),
    "B_sigma1.5": dict(c=0.0, sigma=1.5),
    "C_mixed_c1_sigma1": dict(c=1.0, sigma=1.0),
    "D_small_c0": dict(c=0.0, n_cal=250, reps=10),
    "D_small_c1": dict(c=1.0, n_cal=250, reps=10),
}


def pooled_batches(fresh):
    """Pre-stated equal-weight mean of per-batch points across seed
    offsets 0 (results_sim.json), 5000 (results_replication.json),
    20000 (this run), for the two noisy cells. adj_cum_se did not
    exist at offset 0, so its pool has two batches."""
    prior = {}
    for label, fname in (("offset0", "results_sim.json"),
                         ("offset5000", "results_replication.json")):
        with open(os.path.join(HERE, fname)) as fh:
            prior[label] = json.load(fh)["cells"]
    out = {}
    for cell in ("B_sigma1.5", "D_small_c0"):
        out[cell] = {}
        for arm in ("current", "adj_cum", "adj_cum_se"):
            key = arm + "_minus_err_only"
            batches = {}
            for label in ("offset0", "offset5000"):
                if key in prior[label][cell]["contrasts"]:
                    batches[label] = prior[label][cell]["contrasts"][key][
                        "delta"]
            batches["offset20000"] = fresh[cell]["contrasts"][key]["delta"]
            out[cell][arm] = {
                "batches": batches,
                "pooled_equal_weight": float(
                    np.mean(list(batches.values())))}
    return out


def main():
    results = {"protocol": "PROTOCOL_D.md frozen 2026-12-23",
               "seed_offset": SEED_OFFSET, "cells": {}}
    for name, kw in CELLS.items():
        cell = run_cell(**kw)
        results["cells"][name] = cell
        print(name, " ".join(
            "%s-err=%+.3f" % (a, cell["contrasts"]
                              ["%s_minus_err_only" % a]["delta"])
            for a in ARMS[1:]),
            "se-adj=%+.3f" % cell["contrasts"]
            ["adj_cum_se_minus_adj_cum"]["delta"], flush=True)
    results["pooled_batches"] = pooled_batches(results["cells"])
    print("pooled", json.dumps(results["pooled_batches"], indent=1))
    with open(os.path.join(HERE, "results_d_sim.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote results_d_sim.json")


if __name__ == "__main__":
    main()
