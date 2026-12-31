"""Audit an incumbent threshold on a synthetic scalar log.

A moderation-style queue: verbalised confidence 0-100, incumbent
constant 75 (auto-commit at/above, review below), per-row costs.
The audit prices the constant held-out, orders the review queue
by expected loss avoided, and draws an assurance sample of the
committed band. Synthetic data, generated here; run
`commit-or-ask audit your-log.csv --incumbent 75 --cost-ratio 20 --answer-reliability 1` for your own.
"""

import random

from commit_or_ask import (
    audit_scalar_log,
    markdown_audit_report,
    threshold_decision_record,
    track_overturns,
)


def main():
    rng = random.Random(7)
    rows = []
    for i in range(1200):
        score = rng.random()
        correct = int(rng.random() < 0.45 + 0.55 * score)
        rows.append({
            "id": "case-%d" % i,
            "score": round(100 * score),
            "correct": correct,
            "route": "commit" if score >= 0.75 else "review",
            # One case in twenty is expensive to get wrong.
            "error_cost": 100 if i % 20 == 0 else 20,
            "ask_cost": 1,
        })
    result = audit_scalar_log(rows, incumbent_threshold=75,
                              budget=0.30, cost_ratio=20.0, answer_reliability=1.0)
    print(markdown_audit_report(result))
    print(threshold_decision_record(result, version="example"))
    sample = result["assurance_sample"]
    outcomes = {row["id"]: row["correct"] for row in sample}
    print("Assurance overturns (synthetic truth):",
          track_overturns(sample, outcomes, alpha=0.10)["verdict"],
          track_overturns(sample, outcomes)["overturn_rate"])


if __name__ == "__main__":
    main()
