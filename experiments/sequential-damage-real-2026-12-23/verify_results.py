"""Independent recomputation of headline contrasts from saved
per-episode losses (PROTOCOL_B.md verification step).

Reads results.json + per_episode_losses.json in this directory,
re-derives every primary/secondary contrast (mean, clustered
bootstrap CI with the same seeds as the run scripts, ask rates)
from the per-episode losses alone, and asserts agreement with
the stored results. Also merges the tau-bench result files
(written sandboxed to the cache dir) into results.json /
per_episode_losses.json under key "taubench" when given their
paths:  python3 verify_results.py [results_taubench.json
per_episode_taubench.json]
"""
import json
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def boot_ci(by_cluster, n_boot=2000, seed=20261223):
    clusters = list(by_cluster.values())
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        picked = [clusters[rng.randrange(len(clusters))]
                  for _ in clusters]
        means.append(sum(sum(c) for c in picked) /
                     sum(len(c) for c in picked))
    means.sort()
    return [means[int(0.025 * n_boot)],
            means[min(n_boot - 1, int(0.975 * n_boot))]]


def check(label, recomputed, stored, tol=1e-9):
    ok = abs(recomputed - stored) <= tol
    print(("OK  " if ok else "FAIL"), label, recomputed, stored)
    assert ok, label


def main():
    if len(sys.argv) == 3:
        for name, src in (("results.json", sys.argv[1]),
                          ("per_episode_losses.json", sys.argv[2])):
            path = os.path.join(HERE, name)
            merged = json.load(open(path)) if os.path.exists(path) \
                else {}
            merged["taubench"] = json.load(open(src))
            with open(path, "w") as fh:
                json.dump(merged, fh, indent=1)
        print("merged taubench results")

    results = json.load(open(os.path.join(HERE, "results.json")))
    per_ep = json.load(open(os.path.join(
        HERE, "per_episode_losses.json")))

    # --- Mind2Web: cluster by website, seed 20261223 (run script)
    m = results["mind2web"]
    for budget in ("0.15", "0.1", "0.25"):
        losses = per_ep["mind2web"][budget]
        stored = m["budgets"][budget]
        for a, b, key in (
                ("estimated", "estimated_error",
                 "primary_estimated_minus_estimated_error"),
                ("estimated", "independent",
                 "estimated_minus_independent"),
                ("estimated_error", "independent",
                 "estimated_error_minus_independent")):
            diffs = [x["loss"] - y["loss"]
                     for x, y in zip(losses[a], losses[b])]
            by = defaultdict(list)
            for row, d in zip(losses[a], diffs):
                by[row["website"]].append(d)
            check(f"mind2web {budget} {key} delta",
                  sum(diffs) / len(diffs),
                  stored[key]["delta_per_episode"])
            ci = boot_ci(by)
            check(f"mind2web {budget} {key} ci_lo", ci[0],
                  stored[key]["ci95_cluster_website"][0])
            check(f"mind2web {budget} {key} ci_hi", ci[1],
                  stored[key]["ci95_cluster_website"][1])
        for pol, rows in losses.items():
            steps = sum(r["n_steps"] for r in rows)
            check(f"mind2web {budget} {pol} ask_rate",
                  sum(r["asks"] for r in rows) / steps,
                  stored["test_policies"][pol]["ask_rate"])
            check(f"mind2web {budget} {pol} loss",
                  sum(r["loss"] for r in rows) / len(rows),
                  stored["test_policies"][pol]["loss_per_episode"])
    lib = m["library_crosscheck_budget_0.15"]
    check("mind2web library evaluate_sequential primary delta",
          lib["estimated_vs_estimated_error"],
          m["budgets"]["0.15"][
              "primary_estimated_minus_estimated_error"]
          ["delta_per_episode"])

    # --- tau-bench: cluster by task; seeds as in run script
    t = results["taubench"]
    seed_of = {"primary_estimated_minus_estimated_error": 11,
               "estimated_vs_independent": 1,
               "estimated_error_vs_independent": 12}
    pair_of = {"primary_estimated_minus_estimated_error":
               ("estimated", "estimated_error"),
               "estimated_vs_independent":
               ("estimated", "independent"),
               "estimated_error_vs_independent":
               ("estimated_error", "independent")}
    for budget in ("0.15", "0.1", "0.25"):
        losses = per_ep["taubench"][budget]
        stored = t["arms"][f"budget_{float(budget)}"]
        for key, (a, b) in pair_of.items():
            diffs = [x["loss"] - y["loss"]
                     for x, y in zip(losses[a], losses[b])]
            by = defaultdict(list)
            for row, d in zip(losses[a], diffs):
                by[row["task_id"]].append(d)
            # tau run script: percentile indices 50/1949 of 2000
            clusters = list(by.values())
            rng = random.Random(seed_of[key])
            means = []
            for _ in range(2000):
                samp = [clusters[rng.randrange(len(clusters))]
                        for _ in clusters]
                flat = [x for c in samp for x in c]
                means.append(sum(flat) / len(flat))
            means.sort()
            check(f"taubench {budget} {key} delta",
                  sum(diffs) / len(diffs), stored[key]["delta"])
            check(f"taubench {budget} {key} ci_lo", means[50],
                  stored[key]["ci"][0])
            check(f"taubench {budget} {key} ci_hi", means[1949],
                  stored[key]["ci"][1])
    print("all checks passed")


if __name__ == "__main__":
    main()
