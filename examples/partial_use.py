"""Partial use, end to end: no gold, no threshold, no pipeline change.

Synthetic scores, labelled as such. Run: python examples/partial_use.py
"""
import random
import tempfile
from pathlib import Path

from commit_or_ask import (
    flag_cases,
    quick_report,
    review_queue,
    triage,
    uncertainty_curve,
    wrap_predict,
)

rng = random.Random(0)
labels = [["wrench", "hammer", "pliers"]] * 200
cases = [[rng.gauss(2, 1), rng.gauss(0, 1), rng.gauss(0, 1)]
         for _ in range(200)]

# 1. No gold: who should a human look at first?
print("most uncertain:", [(r["index"], round(r["confidence"], 3))
                           for r in triage(cases, labels=labels,
                                           limit=3)])

# 2. Flag-only: mark the least confident fifth, change nothing.
flagged = flag_cases(cases, labels=labels, share=0.2)
print("flagged:", sum(r["flag"] for r in flagged),
      "basis:", flagged[0]["flag_basis"])

# 3. Review queue file for annotators.
queue_path = (Path(tempfile.mkdtemp(prefix="commit-or-ask-"))
              / "queue.csv")
review_queue(cases, labels=labels, limit=50, out=str(queue_path), ask_cost=1.0, cost_ratio=20.0)
print("wrote", queue_path)

# 4. Threshold-free: what cut flags 10%?
curve = uncertainty_curve(cases)
print("10% cut:", round(curve["points"][1]["threshold"], 3))

# 5. One-liner report (no gold -> triage report, no invented delta).
print(quick_report(cases, labels=labels, cost_ratio=20.0, answer_reliability=1.0).splitlines()[0])

# 6. Drop-in wrapper: same return, scores logged.
def predict(_instruction):
    return [2.0, 0.1, 0.0]

predict = wrap_predict(predict, labels=labels[0], flag_below=0.5)
print("predict returns:", predict("tighten the bolt"),
      "| logged:", predict.summary())
