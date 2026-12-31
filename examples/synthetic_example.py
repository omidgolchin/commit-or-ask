"""Worked example on synthetic cases.

A scorer ranks 6 candidates per case. On clear cases the correct
candidate stands out; on ambiguous cases it barely does. The gate is
calibrated on one split and evaluated on another, so every number
below is out-of-sample.

Run:  python examples/synthetic_example.py
Writes the risk-coverage curve to examples/risk_coverage.csv.
"""

import csv
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from commit_or_ask import Gate, evaluate, risk_coverage


def make_cases(n, seed):
    rng = random.Random(seed)
    cases, gold = [], []
    for _ in range(n):
        correct = rng.randrange(6)
        boost = 3.4 if rng.random() < 0.85 else 1.0
        scores = [rng.gauss(0, 1) for _ in range(6)]
        scores[correct] += boost
        cases.append(scores)
        gold.append(correct)
    return cases, gold


def main():
    cal_cases, cal_gold = make_cases(3000, seed=10)
    test_cases, test_gold = make_cases(2000, seed=11)

    gate = Gate(signal="margin", cost_ratio=20, answer_reliability=1.0)
    gate.fit(cal_cases, cal_gold, cost_ratios=[5, 20, 100])

    result = evaluate(gate, test_cases, test_gold,
                      cost_ratios=[5, 20, 100], n_boot=1000, seed=0)
    print("test cases: %d, scorer error rate if it always commits: %.3f"
          % (result["n"], result["error_rate_always_commit"]))
    print("margin AUROC as an error detector: %.3f" % result["auroc"])
    print()
    print("loss is in units of one ask; delta_L < 0 means the gate saves")
    print("%-8s %-9s %-9s %-9s %-9s %-8s %-8s %s"
          % ("ratio", "gate", "always", "random", "delta_L",
             "ask%", "wrong%", "delta_L 95% CI"))
    for ratio, row in sorted(result["by_cost_ratio"].items()):
        lo, hi = row["delta_L_ci"]
        print("%-8.0f %-9.3f %-9.3f %-9.3f %-9.3f %-8.1f %-8.2f [%.3f, %.3f]"
              % (ratio, row["gate_loss"], row["always_commit_loss"],
                 row["random_gate_loss"], row["delta_L"],
                 100 * row["ask_rate"], 100 * row["wrong_commit_rate"],
                 lo, hi))

    curve = risk_coverage(gate, test_cases, test_gold)
    out_path = os.path.join(os.path.dirname(__file__), "risk_coverage.csv")
    with open(out_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["coverage", "selective_risk"])
        for point in curve[::10]:  # every tenth point is plenty to plot
            writer.writerow(["%.3f" % point["coverage"],
                             "%.4f" % point["selective_risk"]])
    print()
    print("risk-coverage curve written to", out_path)


if __name__ == "__main__":
    main()
