"""HotpotQA err-only vs err*(1+damage) ablation + temperature cases.

Protocol: PROTOCOL.md. Needs pyarrow (sequential-three/.venv).
Reuses experiments/sequential-three/common.py machinery and the
original split. Interactive 2-hop TF-IDF, oracle ask, flat cost 20.
Also exports hop-2-after-oracle-gold-hop1 score cases (single
remaining gold) to hotpotqa/data/hop2_cases.json (gitignored) for the temperature arm.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sequential-three"))
sys.path.insert(0, os.path.join(HERE, "..", "hotpotqa"))
import common as C  # noqa: E402
import run_hotpotqa as H  # noqa: E402


def boot_ci(diffs, seed=0, n_boot=5000):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(0, n_boot, 250):
        idx = rng.integers(0, len(d), size=(250, len(d)))
        means.append(d[idx].mean(axis=1))
    m = np.concatenate(means)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def thresholds(cal, budget):
    rows = [C.logged(q) for q in cal]
    flat = [(m, h) for r in rows for h, (m, c) in enumerate(r)]
    ew = C.estimated_weights(cal)
    err, dmg = ew["err"], ew["damage_hop1"]
    arms = {
        "independent": C.quantile_threshold(
            [m for m, h in flat], budget),
        "position": None,
        "err_only": None,
        "err_damage": None,
    }
    for name, w in (("position", [1.5, 1.0]),
                    ("err_only", [err[0], err[1]]),
                    ("err_damage", [err[0] * (1 + dmg), err[1]])):
        base = C.quantile_threshold(
            [m / w[h] for m, h in flat], budget)
        arms[name] = [base * w[0], base * w[1]]
    return arms, ew


def main():
    cal, test = C.load_split()
    out = {"n_cal": len(cal), "n_test": len(test), "budgets": {}}
    for budget in (0.15, 0.10, 0.25):
        arms, ew = thresholds(cal, budget)
        per = {name: [C.run_episode(q, thr) for q in test]
               for name, thr in arms.items()}
        n = len(test)
        entry = {"estimated_info": ew, "thresholds": arms,
                 "arms": {}, "contrasts": {}}
        for name, rows in per.items():
            entry["arms"][name] = {
                "loss_per_episode": sum(r["loss"] for r in rows) / n,
                "ask_rate": sum(r["asks"] for r in rows) / (2 * n),
                "asks_by_hop_rate": [
                    sum(r["asks_by_hop"][h] for r in rows) / n
                    for h in (0, 1)],
                "both_gold_rate": sum(r["both_gold"] for r in rows) / n,
            }
        for a, b in (("err_damage", "err_only"),
                     ("err_only", "independent"),
                     ("err_damage", "independent"),
                     ("position", "independent")):
            d = [x["loss"] - y["loss"]
                 for x, y in zip(per[a], per[b])]
            entry["contrasts"]["%s_minus_%s" % (a, b)] = {
                "delta": float(np.mean(d)), "ci": boot_ci(d),
                "sd_paired": float(np.std(d)),
                "ask_rate_diff": entry["arms"][a]["ask_rate"]
                - entry["arms"][b]["ask_rate"]}
        out["budgets"][str(budget)] = entry
        c = entry["contrasts"]["err_damage_minus_err_only"]
        print("budget %s damage-err delta=%.4f ci=%s askdiff=%.4f "
              "err=%s dmg=%.4f" % (budget, c["delta"],
              [round(x, 4) for x in c["ci"]], c["ask_rate_diff"],
              [round(x, 3) for x in ew["err"]], ew["damage_hop1"]),
              flush=True)
    with open(os.path.join(HERE, "hotpot_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    # Temperature cases: hop2 after committing a gold hop1 paragraph.
    # Single remaining gold; scores are TF-IDF cosines over 9 cand.
    cases = []
    for q in cal + test:
        gold_idx = [i for i in range(len(q.titles)) if q.is_gold(i)]
        if len(gold_idx) != 2:
            continue
        committed = gold_idx[0]
        cand, scores = q.hop_scores(committed)
        gold_pos = [k for k, i in enumerate(cand) if q.is_gold(i)]
        if len(gold_pos) != 1:
            continue
        cases.append({"scores": scores, "gold": gold_pos[0]})
    with open(os.path.join(HERE, "..", "hotpotqa", "data", "hop2_cases.json"), "w") as fh:
        json.dump(cases, fh)
    print("hop2 cases", len(cases))


if __name__ == "__main__":
    main()
