"""Sequential damage ablation. Protocol: PROTOCOL.md (frozen pre-run).

Arms: err-only vs err*(1+damage) (library `estimated`), identical
budget-quantile construction via SequentialGate internals, paired
latent episodes. S1 library simulator; S2 designed heterogeneous
damage; S3 confounded difficulty, no causal damage; S4 sensitivities.
Writes sequential_results.json. $0/CPU, synthetic only (HotpotQA is
run_hotpot_ablation.py).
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
warnings.filterwarnings("ignore")

from commit_or_ask import SequentialGate, confidence  # noqa: E402
from commit_or_ask.sequential import (  # noqa: E402
    Episode, Step, latent_to_episodes, make_latent_episodes,
    simulate_policy)


def boot_ci(diffs, seed=0, n_boot=2000):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(0, n_boot, 200):
        idx = rng.integers(0, len(d), size=(200, len(d)))
        means.append(d[idx].mean(axis=1))
    m = np.concatenate(means)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def err_only_gate(cal, budget):
    """Same fit as library estimated, weights = err only (floored)."""
    gate = SequentialGate(cost_ratio=20.0).fit(cal, ask_budget=budget)
    rows = gate._step_rows(cal)
    weights = {}
    for rem, err in gate.estimated_error_rates.items():
        w = err
        if w <= 0:
            w = 0.5 / gate.estimated_step_counts[rem]
        weights[rem] = w
    thr, rate = gate._fit_at_budget(
        rows, budget, weight_of=lambda rem: weights[rem])
    gate.estimated_weights = weights
    gate.estimated_thresholds = thr
    return gate, rate


def summarise(per_rep, n_steps):
    """per_rep: list of dicts with per-episode loss/ask arrays."""
    out = {}
    for arm in ("err_only", "err_damage", "independent"):
        losses = np.concatenate([r[arm]["loss"] for r in per_rep])
        asks = np.concatenate([r[arm]["asks"] for r in per_rep])
        out[arm] = {"loss_per_episode": float(losses.mean()),
                    "ask_rate": float(asks.mean() / n_steps)}
    diffs = np.concatenate(
        [r["err_damage"]["loss"] - r["err_only"]["loss"]
         for r in per_rep])
    out["damage_minus_err"] = {
        "delta": float(diffs.mean()),
        "ci": boot_ci(diffs),
        "per_replicate_delta": [
            float((r["err_damage"]["loss"]
                   - r["err_only"]["loss"]).mean())
            for r in per_rep],
        "ask_rate_diff": out["err_damage"]["ask_rate"]
        - out["err_only"]["ask_rate"],
        "n_episodes": int(len(diffs)),
        "sd_paired": float(diffs.std()),
    }
    for arm in ("err_only", "err_damage"):
        d = np.concatenate(
            [r[arm]["loss"] - r["independent"]["loss"]
             for r in per_rep])
        out[arm + "_minus_independent"] = {
            "delta": float(d.mean()), "ci": boot_ci(d, seed=1)}
    return out


def measured(cal_gate):
    rems = sorted(cal_gate.estimated_error_rates, reverse=True)
    return {
        "err_by_remaining_desc": [
            round(cal_gate.estimated_error_rates[r], 4) for r in rems],
        "damage_by_remaining_desc": [
            round(cal_gate.estimated_damage[r], 4) for r in rems],
        "damage_known": [bool(cal_gate.estimated_damage_known[r])
                         for r in rems],
    }


# ---- S1/S4: library simulator -------------------------------------------

def run_library(c, n_steps=5, difficulty=1.0, budget=0.15, reps=5):
    per_rep, meas = [], []
    for rep in range(reps):
        cal_lat = make_latent_episodes(
            3000, n_steps=n_steps, seed=1000 + rep,
            difficulty=difficulty)
        cal = latent_to_episodes(cal_lat, contamination=c)
        test_lat = make_latent_episodes(
            6000, n_steps=n_steps, seed=2000 + rep,
            difficulty=difficulty)
        g_dmg = SequentialGate(cost_ratio=20.0).fit(
            cal, ask_budget=budget)
        g_err, _ = err_only_gate(cal, budget)
        meas.append(measured(g_dmg))
        rep_out = {}
        for arm, gate, policy in (
                ("err_damage", g_dmg, "estimated"),
                ("err_only", g_err, "estimated"),
                ("independent", g_dmg, "independent")):
            rows = simulate_policy(gate, test_lat, policy,
                                   contamination=c, seed=0)
            rep_out[arm] = {
                "loss": np.array([r["loss"] for r in rows]),
                "asks": np.array([r["asks"] for r in rows])}
        per_rep.append(rep_out)
    out = summarise(per_rep, n_steps)
    out["measured_cal_mean"] = {
        k: [float(np.mean([m[k][i] for m in meas]))
            for i in range(len(meas[0][k]))]
        if k != "damage_known" else meas[0][k]
        for k in meas[0]}
    return out


# ---- S2/S3: custom latent simulator --------------------------------------
# Latent step: gold, advantage, noise[4]. Wrong commit adds a
# contamination increment to a level subtracted from later gold
# advantages. S2: increment = c * remaining/(n_steps-1).
# S3: increment 0, advantage += shared episode shift sd=sigma.

def make_custom(n, n_steps, seed, sigma=0.0):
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


def increment(c, remaining, n_steps, mode):
    if mode == "hetero":
        return c * remaining / max(1, n_steps - 1)
    return 0.0


def custom_cal_episodes(latent, c, mode):
    eps = []
    for steps in latent:
        level, out = 0.0, []
        n = len(steps)
        for t, step in enumerate(steps):
            s = scores(step, level)
            if max(range(4), key=lambda j: s[j]) != step[0]:
                level += increment(c, n - 1 - t, n, mode)
            out.append(Step(s, step[0]))
        eps.append(Episode(out))
    return eps


def custom_run(gate, latent, c, mode, policy="estimated"):
    losses, asks = [], []
    for steps in latent:
        level, loss, n_ask = 0.0, 0.0, 0
        n = len(steps)
        for t, step in enumerate(steps):
            s = scores(step, level)
            remaining = n - 1 - t
            asked = confidence(s, "margin", "logits") < \
                gate.threshold(policy, remaining)
            if asked:
                n_ask += 1
                loss += 1.0
            elif max(range(4), key=lambda j: s[j]) != step[0]:
                loss += 20.0
                level += increment(c, remaining, n, mode)
        losses.append(loss)
        asks.append(n_ask)
    return {"loss": np.array(losses), "asks": np.array(asks)}


def run_custom(c, mode, sigma=0.0, reps=5, n_steps=5, budget=0.15):
    per_rep, meas = [], []
    for rep in range(reps):
        cal_lat = make_custom(3000, n_steps, 1000 + rep, sigma)
        cal = custom_cal_episodes(cal_lat, c, mode)
        test_lat = make_custom(6000, n_steps, 2000 + rep, sigma)
        g_dmg = SequentialGate(cost_ratio=20.0).fit(
            cal, ask_budget=budget)
        g_err, _ = err_only_gate(cal, budget)
        meas.append(measured(g_dmg))
        per_rep.append({
            "err_damage": custom_run(g_dmg, test_lat, c, mode),
            "err_only": custom_run(g_err, test_lat, c, mode),
            "independent": custom_run(g_dmg, test_lat, c, mode,
                                      policy="independent"),
        })
    out = summarise(per_rep, n_steps)
    out["measured_cal_mean"] = {
        k: [float(np.mean([m[k][i] for m in meas]))
            for i in range(len(meas[0][k]))]
        if k != "damage_known" else meas[0][k]
        for k in meas[0]}
    return out


def main():
    results = {"protocol": "PROTOCOL.md frozen 2026-12-22",
               "S1_library_dose": {}, "S2_hetero_dose": {},
               "S3_confounded": {}, "S4_sensitivities": {}}
    for c in (0.0, 0.3, 0.6, 1.0, 1.5, 2.0):
        results["S1_library_dose"][str(c)] = run_library(c)
        d = results["S1_library_dose"][str(c)]["damage_minus_err"]
        print("S1 c=%s delta=%.4f ci=%s askdiff=%.4f"
              % (c, d["delta"], [round(x, 4) for x in d["ci"]],
                 d["ask_rate_diff"]), flush=True)
    for c in (0.0, 0.5, 1.0, 2.0, 3.0):
        results["S2_hetero_dose"][str(c)] = run_custom(c, "hetero")
        d = results["S2_hetero_dose"][str(c)]["damage_minus_err"]
        print("S2 c=%s delta=%.4f ci=%s" % (c, d["delta"],
              [round(x, 4) for x in d["ci"]]), flush=True)
    for sigma in (0.0, 0.5, 1.0, 1.5):
        results["S3_confounded"][str(sigma)] = run_custom(
            0.0, "none", sigma=sigma)
        d = results["S3_confounded"][str(sigma)]["damage_minus_err"]
        print("S3 sigma=%s delta=%.4f ci=%s dmg=%s"
              % (sigma, d["delta"], [round(x, 4) for x in d["ci"]],
                 results["S3_confounded"][str(sigma)]
                 ["measured_cal_mean"]["damage_by_remaining_desc"]),
              flush=True)
    for name, kw in (("n_steps_2", {"n_steps": 2}),
                     ("n_steps_10", {"n_steps": 10}),
                     ("difficulty_0.7", {"difficulty": 0.7}),
                     ("difficulty_1.4", {"difficulty": 1.4}),
                     ("budget_0.05", {"budget": 0.05}),
                     ("budget_0.25", {"budget": 0.25})):
        results["S4_sensitivities"][name] = run_library(
            1.0, reps=3, **kw)
        d = results["S4_sensitivities"][name]["damage_minus_err"]
        print("S4 %s delta=%.4f ci=%s askdiff=%.4f"
              % (name, d["delta"], [round(x, 4) for x in d["ci"]],
                 d["ask_rate_diff"]), flush=True)
    with open(os.path.join(HERE, "sequential_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote sequential_results.json")


if __name__ == "__main__":
    main()
