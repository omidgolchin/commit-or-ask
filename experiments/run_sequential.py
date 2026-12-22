"""Sequential gate experiment. Protocol: PROTOCOL_sequential_2026-12-20.md
Frozen parameters; synthetic testbed, labelled as such."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from commit_or_ask import (
    SequentialGate,
    compare_policies_simulated,
    latent_to_episodes,
    make_latent_episodes,
)


def run(ask_budget=0.15, answer_reliability=1.0, contamination=0.6):
    cal_latent = make_latent_episodes(3000, seed=20261220)
    cal = latent_to_episodes(cal_latent, contamination=0.6)
    gate = SequentialGate(cost_ratio=20, propagation=0.5,
                          answer_reliability=answer_reliability)
    gate.fit(cal, ask_budget=ask_budget)
    test_latent = make_latent_episodes(6000, seed=20261221)
    result = compare_policies_simulated(
        gate, test_latent, contamination=contamination,
        n_boot=2000, seed=7)
    result["fit_info"] = gate.fit_info
    result["allocated_thresholds"] = {
        str(k): v for k, v in sorted(gate.allocated_thresholds.items())}
    result["independent_threshold"] = gate.independent_threshold
    result["answer_reliability"] = answer_reliability
    return result


def show(name, r):
    print("\n== %s ==" % name)
    for policy, row in r["policies"].items():
        print("%-12s loss/ep %7.3f  ask_rate %.3f  wrong/ep %.3f"
              % (policy, row["loss_per_episode"], row["ask_rate"],
                 row["wrong_commits_per_episode"]))
    d = r["allocated_vs_independent"]
    print("allocated - independent: %.3f  CI [%.3f, %.3f]"
          % (d["delta"], d["ci"][0], d["ci"][1]))
    for policy, row in r["delta_vs_never_ask"].items():
        print("%s - never_ask: %.3f  CI [%.3f, %.3f]"
              % (policy, row["delta"], row["ci"][0], row["ci"][1]))


if __name__ == "__main__":
    results = {}
    results["primary"] = run()
    show("primary: contamination 0.6, budget 0.15, reliability 1.0",
         results["primary"])
    print("thresholds allocated (by steps remaining):",
          results["primary"]["allocated_thresholds"])
    print("threshold independent:",
          round(results["primary"]["independent_threshold"], 4))
    for contamination in (0.0, 0.3, 1.0):
        key = "contamination_%g" % contamination
        results[key] = run(contamination=contamination)
        show(key, results[key])
    for budget in (0.10, 0.25):
        key = "budget_%g" % budget
        results[key] = run(ask_budget=budget)
        show(key, results[key])
    results["reliability_0.85"] = run(answer_reliability=0.85)
    show("answer_reliability 0.85", results["reliability_0.85"])

    out = os.path.join(os.path.dirname(__file__),
                       "sequential_results_rerun.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nwrote", out)
