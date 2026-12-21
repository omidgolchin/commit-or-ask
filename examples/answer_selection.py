"""Answer selection example (synthetic data, labelled as such).

A retriever ranks candidate answers; the product shows the top one
or asks a follow-up question. Answers to follow-ups are not always
usable, so answer_reliability=0.85 prices that in. Logs arrive as
JSONL with flexible keys, adapted by from_jsonl.

Run:  python examples/answer_selection.py
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from commit_or_ask import Gate, evaluate, from_jsonl, rank_label_next


def make_jsonl(n, seed):
    rng = random.Random(seed)
    lines = []
    for _ in range(n):
        correct = rng.randrange(4)
        boost = 2.4 if rng.random() < 0.8 else 0.7
        scores = [rng.gauss(0, 1) for _ in range(4)]
        scores[correct] += boost
        lines.append(json.dumps({
            "candidates": [{"label": "answer-%d" % j, "score": s}
                           for j, s in enumerate(scores)],
            "answer": "answer-%d" % correct,
        }))
    return lines


def main():
    cal_cases, cal_gold, _, _ = from_jsonl(make_jsonl(1500, seed=4))
    test_cases, test_gold, test_labels, _ = from_jsonl(
        make_jsonl(1500, seed=5))

    gate = Gate(cost_ratio=8, answer_reliability=0.85).fit(
        cal_cases, cal_gold, cost_ratios=[4, 8, 16])
    result = evaluate(gate, test_cases, test_gold,
                      cost_ratios=[4, 8, 16], n_boot=500)
    for ratio, row in sorted(result["by_cost_ratio"].items()):
        print("ratio %4.0f: follow-ups %.1f/100, wrong answers "
              "%.2f/100, delta_L %.3f"
              % (ratio, row["asks_per_100"],
                 row["wrong_commits_per_100"], row["delta_L"]))

    # Gold is scarce: which unlabelled cases teach the threshold most?
    unlabelled = test_cases[:200]
    ranked = rank_label_next(gate, unlabelled,
                             labels=test_labels[:200], limit=3)
    for row in ranked:
        print("label next: case %d, value %.2f, would ask %r"
              % (row["index"], row["value"], row["question"]))


if __name__ == "__main__":
    main()
