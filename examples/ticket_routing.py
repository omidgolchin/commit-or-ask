"""Ticket routing example (synthetic data, labelled as such).

A classifier ranks support queues for each ticket. Auto-routing a
ticket to the wrong queue costs a day of ping-pong; asking a human
triager is cheap but their time is capped, so this uses the budget
door: ask on at most 15% of tickets. Groups are weeks, split by
group so calibration never sees test weeks.

Run:  python examples/ticket_routing.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from commit_or_ask import Gate, build_report, grouped_split

QUEUES = ["billing", "login", "shipping", "returns", "technical"]


def make_cases(n, seed):
    rng = random.Random(seed)
    cases, gold, groups = [], [], []
    for i in range(n):
        correct = rng.randrange(len(QUEUES))
        boost = 2.2 if rng.random() < 0.7 else 0.5
        scores = [rng.gauss(0, 1) for _ in QUEUES]
        scores[correct] += boost
        cases.append(scores)
        gold.append(correct)
        groups.append("week-%d" % (i % 8))
    return cases, gold, groups


def main():
    cases, gold, groups = make_cases(2400, seed=3)
    split = grouped_split(cases, gold, groups, calibration_share=0.5,
                          seed=0)
    cal, test = split["calibration"], split["test"]
    print("calibration groups:", sorted(set(cal["groups"])))
    print("test groups:       ", sorted(set(test["groups"])))

    gate = Gate(cost_ratio=10, answer_reliability=1.0).fit(cal["cases"], cal["gold"],
                                   ask_budget=0.15)
    report = build_report(gate, test["cases"], test["gold"],
                          cost_ratios=(10.0,), groups=test["groups"],
                          threshold_names=["ask_budget=0.15"],
                          title="Ticket routing (synthetic)",
                          n_boot=500)
    print(report)


if __name__ == "__main__":
    main()
