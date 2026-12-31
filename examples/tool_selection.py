"""Tool selection example (synthetic data, labelled as such).

A bench assistant ranks tools for each instruction and would hand
over the top one. The gate asks the operator instead when the top
two tools score too closely. Prices from the cost worksheet:
wrong tool ~4 minutes of rework, a question ~20 seconds.

Run:  python examples/tool_selection.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from commit_or_ask import Gate, cost_worksheet, evaluate, from_topk

TOOLS = ["wrench", "hammer", "pliers", "screwdriver", "drill"]


def make_logs(n, seed):
    rng = random.Random(seed)
    logs, gold = [], []
    for _ in range(n):
        correct = rng.randrange(len(TOOLS))
        boost = 2.6 if rng.random() < 0.75 else 0.6
        scores = [rng.gauss(0, 1) for _ in TOOLS]
        scores[correct] += boost
        # Logged the way a real system would: top-3 label/score pairs.
        ranked = sorted(zip(TOOLS, scores), key=lambda p: -p[1])[:3]
        logs.append(ranked)
        gold.append(TOOLS[correct])
    return logs, gold


def main():
    worksheet = cost_worksheet(wrong_commit_minutes=4.0,
                               ask_minutes=1.0 / 3.0)
    print(worksheet["reading"], "-> cost_ratio %.0f"
          % worksheet["cost_ratio"])

    cal_logs, cal_gold = make_logs(1500, seed=1)
    test_logs, test_gold = make_logs(1500, seed=2)
    # Top-3 truncated logs: from_topk warns that renormalisation
    # inflates margin/top1; silenced here because Gate(top_k=3)
    # puts the same warning on record at fit time.
    cal_cases, cal_gold, _, _ = from_topk(cal_logs, cal_gold,
                                          warn_truncation=False)
    test_cases, test_gold, test_labels, _ = from_topk(
        test_logs, test_gold, warn_truncation=False)

    gate = Gate(cost_ratio=worksheet["cost_ratio"], top_k=3, answer_reliability=1.0).fit(
        cal_cases, cal_gold, ask_budget=0.10)
    result = evaluate(gate, test_cases, test_gold,
                      cost_ratios=[worksheet["cost_ratio"]],
                      threshold_names=["ask_budget=0.1"], n_boot=500)
    for name, row in [("priced", result["by_cost_ratio"]
                       [worksheet["cost_ratio"]]),
                      ("budget 10%", result["by_threshold"]
                       ["ask_budget=0.1"])]:
        print("%-10s asks %.1f/100, wrong handovers %.2f/100, "
              "delta_L %.3f" % (name, row["asks_per_100"],
                                row["wrong_commits_per_100"],
                                row["delta_L"]))
    unsure = next(c for c in test_cases
                  if gate.decide(c).action == "ask")
    labels = test_labels[test_cases.index(unsure)]
    print("example clarification:", gate.clarify(unsure, labels)
          ["question"])


if __name__ == "__main__":
    main()
