"""Arm C HotpotQA validation. Protocol: PROTOCOL_C.md (frozen pre-run).

Cached validation parquet via sequential-three/common.py machinery,
original split, interactive 2-hop TF-IDF, oracle ask, flat cost 20.
Needs pyarrow: run with experiments/sequential-three/.venv/bin/python.
Writes results_hotpot.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sequential-three"))
import common as C  # noqa: E402
from estimators import ARMS, estimate_damage  # noqa: E402
from run_sim import boot_ci  # noqa: E402


def main():
    cal, test = C.load_split()
    cal_rows = [C.logged(q) for q in cal]  # [(margin, correct) x2]
    dmg = estimate_damage(cal_rows)
    ew = C.estimated_weights(cal)
    err = ew["err"]
    flat = [(m, h) for r in cal_rows for h, (m, _) in enumerate(r)]
    out = {"n_cal": len(cal), "n_test": len(test), "err": err,
           "damage_hop1_by_arm": {a: dmg[a][1] for a in ARMS},
           "library_damage_hop1": ew["damage_hop1"], "budgets": {}}
    assert abs(dmg["current"][1] - ew["damage_hop1"]) < 1e-12
    assert abs(dmg["cum"][1] - dmg["current"][1]) < 1e-12
    assert abs(dmg["adj_cum"][1] - dmg["adj_strat"][1]) < 1e-12
    for budget in (0.15, 0.10, 0.25):
        thr = {"independent": C.quantile_threshold(
            [m for m, _ in flat], budget)}
        for a in ARMS:
            w = [err[0] * (1.0 + dmg[a][1]), err[1]]
            base = C.quantile_threshold(
                [m / w[h] for m, h in flat], budget)
            thr[a] = [base * w[0], base * w[1]]
        per = {name: [C.run_episode(q, t) for q in test]
               for name, t in thr.items()}
        n = len(test)
        entry = {"arms": {}, "contrasts": {}}
        for name, rows in per.items():
            entry["arms"][name] = {
                "loss_per_episode": sum(r["loss"] for r in rows) / n,
                "ask_rate": sum(r["asks"] for r in rows) / (2 * n),
                "asks_by_hop_rate": [
                    sum(r["asks_by_hop"][h] for r in rows) / n
                    for h in (0, 1)]}
        for a in ARMS:
            for ref in ("err_only", "current", "independent"):
                if a == ref:
                    continue
                d = [x["loss"] - y["loss"]
                     for x, y in zip(per[a], per[ref])]
                entry["contrasts"]["%s_minus_%s" % (a, ref)] = {
                    "delta": float(np.mean(d)), "ci": boot_ci(d, n_boot=5000),
                    "ask_rate_diff": entry["arms"][a]["ask_rate"]
                    - entry["arms"][ref]["ask_rate"]}
        out["budgets"][str(budget)] = entry
        print("budget", budget, " ".join(
            "%s-err=%+.3f" % (a, entry["contrasts"]
                              ["%s_minus_err_only" % a]["delta"])
            for a in ARMS if a != "err_only"), flush=True)
    print("damage hop1", out["damage_hop1_by_arm"], "err", err)
    with open(os.path.join(HERE, "results_hotpot.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote results_hotpot.json")


if __name__ == "__main__":
    main()
