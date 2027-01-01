"""Wrap adjacent libraries' outputs, price the decision.

Fake shapes only -- no MAPIE/crepes/netcal install needed.
Run: python examples/interop.py
"""
from commit_or_ask import Gate
from commit_or_ask_labs import drift_verdict, from_prediction_sets

# MAPIE-style prediction sets: (n, classes, alphas) booleans.
labels = ["cat", "dog", "fox"]
sets = [[[True], [False], [False]],
        [[True], [True], [False]],
        [[False], [False], [False]]]
out = from_prediction_sets(
    sets, labels, gold=["cat", "dog", "fox"],
    scores=[[0.8, 0.1, 0.1], [0.45, 0.4, 0.15],
            [0.34, 0.33, 0.33]], cost_ratio=20)
for row in out.rows:
    print(row["action"], row["set"], row["reason"])
print("ask rate", out.summary["ask_rate"],
      "empirical coverage",
      out.summary["empirical_coverage"])

# A drift verdict names the next step, not a threshold tweak.
print(drift_verdict({"data": {"is_drift": 1,
                              "p_val": [0.001],
                              "threshold": 0.05}})["next_step"])
