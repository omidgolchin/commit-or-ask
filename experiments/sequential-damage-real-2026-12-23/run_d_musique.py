"""Arm D MuSiQue confirmation. Protocol: PROTOCOL_D.md (frozen pre-run).

Reuses Arm A construction verbatim (run_arm_a.py): MuSiQue-Ans 3-4 hop,
split seed 20261223, interactive TF-IDF, margin gate, oracle ask, cost 20,
budget-quantile thresholds. Arms differ only in damage estimator
(estimators.py): err_only / current / adj_cum / adj_cum_se, plus
independent / never_ask context. Primary V1 budget 0.15; sensitivities
V1 0.10/0.25, V2 chain-only 0.15, 4-hop subset at primary thresholds.
Writes results_d_musique.json + per_episode_primary_d.json.
"""
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_arm_a import (Question, boot_ci, logged, quantile_threshold,  # noqa: E402
                       run_episode, stratified_split, weights_from_cal)
from estimators import estimate_damage  # noqa: E402

ARMS = ("never_ask", "independent", "err_only", "current",
        "adj_cum", "adj_cum_se")
CONTRASTS = (("adj_cum", "err_only"), ("adj_cum_se", "err_only"),
             ("adj_cum", "current"), ("adj_cum_se", "current"),
             ("adj_cum_se", "adj_cum"), ("current", "err_only"),
             ("err_only", "independent"), ("adj_cum", "independent"),
             ("adj_cum_se", "independent"))


def evaluate(test, variant, thresholds, seed0):
    per = {name: [run_episode(q, variant, thr) for q in test]
           for name, thr in thresholds.items()}
    return summarise(test, per, seed0), per


def summarise(test, per, seed0, idx=None):
    """idx: optional subset indices into test/per (4-hop subset)."""
    if idx is None:
        idx = list(range(len(test)))
    n = len(idx)
    steps = sum(test[i].hops for i in idx)
    mean_steps = steps / n
    sesoi_ep = 0.01 * mean_steps
    summary = {}
    for name, rows in per.items():
        by_r = defaultdict(int)
        for i in idx:
            for r, c in rows[i]["asks_by_r"].items():
                by_r[r] += c
        summary[name] = {
            "loss_per_episode": sum(rows[i]["loss"] for i in idx) / n,
            "ask_rate": sum(rows[i]["asks"] for i in idx) / steps,
            "asks_by_r_rate": {str(r): by_r[r] / n for r in sorted(by_r)},
            "wrong_per_episode": sum(rows[i]["wrong"] for i in idx) / n,
            "all_gold_rate": sum(rows[i]["all_gold"] for i in idx) / n,
        }
    contrasts = {}
    for j, (a, b) in enumerate(CONTRASTS):
        d = [per[a][i]["loss"] - per[b][i]["loss"] for i in idx]
        sd = float(np.std(d))
        ask_diff = summary[a]["ask_rate"] - summary[b]["ask_rate"]
        contrasts["%s_minus_%s" % (a, b)] = {
            "delta": float(np.mean(d)),
            "delta_per_step": float(np.mean(d)) / mean_steps,
            "ci": boot_ci(d, seed=seed0 + j),
            "sd_paired": sd,
            "mde80": 2.8 * sd / math.sqrt(n),
            "mde80_per_step": 2.8 * sd / math.sqrt(n) / mean_steps,
            "required_n_for_sesoi": (2.8 * sd / sesoi_ep) ** 2
            if sd > 0 else None,
            "ask_rate_diff": ask_diff,
            "matched_ask_failure_gt_0.5pp": abs(ask_diff) > 0.005,
        }
    return {"n_test": n, "mean_steps": mean_steps,
            "sesoi_episode": sesoi_ep, "arms": summary,
            "contrasts": contrasts}


def fit(cal, variant, budget):
    cal_rows, info = weights_from_cal(cal, variant)
    episodes = [[(m, c) for m, c, _ in row] for row in cal_rows]
    dmg = estimate_damage(episodes)
    # Identity check: estimator `current` == Arm A damage, bucket by bucket.
    for r, d in info["damage"].items():
        assert abs(dmg["current"][r] - d) < 1e-12, (variant, r, dmg, d)
    flat = [(m, r) for row in cal_rows for m, _, r in row]
    thresholds = {"never_ask": None,
                  "independent": quantile_threshold(
                      [m for m, _ in flat], budget)}
    weights = {}
    for arm in ("err_only", "current", "adj_cum", "adj_cum_se"):
        w = {r: info["err"][r] * (1.0 + dmg[arm].get(r, 0.0))
             for r in info["err"]}
        weights[arm] = w
        base = quantile_threshold([m / w[r] for m, r in flat], budget)
        thresholds[arm] = {r: base * w[r] for r in w}
    calib = {
        "err_by_r": {str(r): v for r, v in sorted(info["err"].items())},
        "bucket_counts": {str(r): v for r, v in
                          sorted(info["bucket_counts"].items())},
        "damage_by_r": {arm: {str(r): dmg[arm].get(r, 0.0)
                              for r in sorted(info["err"])}
                        for arm in ("err_only", "current", "adj_cum",
                                    "adj_cum_se")},
    }
    return thresholds, weights, calib


def main(data_dir="/tmp/musique"):
    with open(os.path.join(HERE, "results_a.json")) as fh:
        arm_a = json.load(fh)
    files = ["musique_ans_v1.0_train.jsonl", "musique_ans_v1.0_dev.jsonl"]
    hashes, rows, seen, n_dup = {}, [], set(), 0
    for f in files:
        path = os.path.join(data_dir, f)
        hashes[f] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        assert hashes[f] == arm_a["data"]["sha256"][f], \
            "hash mismatch %s: halt per PROTOCOL_D" % f
        with open(path) as fh:
            for line in fh:
                row = json.loads(line)
                if row["id"] in seen:
                    n_dup += 1
                    continue
                seen.add(row["id"])
                rows.append(row)
    primary_rows = [r for r in rows if r.get("answerable", True)
                    and sum(p["is_supporting"] for p in r["paragraphs"])
                    in (3, 4) and len(r["paragraphs"]) >= 10]
    primary = [Question(r) for r in primary_rows]
    cal, test = stratified_split(primary)
    assert (len(primary), len(cal), len(test)) == (6727, 3363, 3364)
    out = {
        "experiment": "arm_d_confirmation_musique_3_4hop",
        "protocol": "PROTOCOL_D.md frozen 2026-12-23",
        "data": {"files": files, "sha256": hashes,
                 "hashes_match_results_a": True,
                 "n_rows_pooled": len(rows), "n_duplicate_ids": n_dup},
        "population": {
            "primary_3_4hop": len(primary),
            "by_hops": {str(h): sum(q.hops == h for q in primary)
                        for h in (3, 4)},
            "n_cal": len(cal), "n_test": len(test),
            "test_by_hops": {str(h): sum(q.hops == h for q in test)
                             for h in (3, 4)}},
        "cells": {},
    }
    print(json.dumps(out["population"]), flush=True)
    plan = [("V1_standard", 0.15, True), ("V1_standard", 0.10, False),
            ("V1_standard", 0.25, False), ("V2_chain_only", 0.15, False)]
    for ci, (variant, budget, is_primary) in enumerate(plan):
        thresholds, weights, calib = fit(cal, variant, budget)
        ev, per = evaluate(test, variant, thresholds,
                           seed0=20261223 + 1000 * ci)
        ev["variant"] = variant
        ev["budget"] = budget
        ev["calibration"] = calib
        ev["thresholds"] = {k: ({str(r): v for r, v in t.items()}
                                if isinstance(t, dict) else t)
                            for k, t in thresholds.items()}
        ev["weights"] = {k: {str(r): v for r, v in w.items()}
                         for k, w in weights.items()}
        if is_primary:
            idx4 = [i for i, q in enumerate(test) if q.hops == 4]
            ev["subset_4hop_only"] = summarise(
                test, per, seed0=20261223 + 500, idx=idx4)
            with open(os.path.join(HERE, "per_episode_primary_d.json"),
                      "w") as fh:
                json.dump({"hops": [q.hops for q in test],
                           "loss": {k: [x["loss"] for x in v]
                                    for k, v in per.items()},
                           "asks": {k: [x["asks"] for x in v]
                                    for k, v in per.items()}}, fh)
            # Replication check vs Arm A primary contrast.
            ref = arm_a["variants"]["V1_standard"]["budgets"]["0.15"][
                "contrasts"]["err_damage_minus_err_only"]["delta"]
            got = ev["contrasts"]["current_minus_err_only"]["delta"]
            ev["replication_check_current_minus_err_only"] = {
                "arm_a_delta": ref, "arm_d_delta": got,
                "abs_diff": abs(ref - got)}
            assert abs(ref - got) < 1e-9, (ref, got)
        out["cells"]["%s_budget_%s" % (variant, budget)] = ev
        print(variant, budget,
              "dmg", {a: {r: round(v, 3) for r, v in
                          calib["damage_by_r"][a].items()}
                      for a in ("current", "adj_cum", "adj_cum_se")},
              flush=True)
        for name in ("adj_cum_minus_err_only",
                     "adj_cum_se_minus_err_only",
                     "adj_cum_minus_current",
                     "adj_cum_se_minus_current",
                     "adj_cum_se_minus_adj_cum",
                     "current_minus_err_only"):
            c = ev["contrasts"][name]
            print("  %-28s delta=%+.4f ci=[%+.4f,%+.4f] askdiff=%+.4f "
                  "sd=%.3f mde80=%.4f" % (
                      name, c["delta"], c["ci"][0], c["ci"][1],
                      c["ask_rate_diff"], c["sd_paired"], c["mde80"]),
                  flush=True)
    with open(os.path.join(HERE, "results_d_musique.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote results_d_musique.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
