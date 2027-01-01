"""Stale-context example (synthetic): cached records, old context.

A ticket router scores intents from a customer record that is
refreshed irregularly. The scores look just as confident when the
record is 90 days old as when it is fresh -- but in this synthetic
world the correct intent drifts away from the record with age, so
old cases err more at the same margin. Age weighting is
deprecated (2026-12-30: it hurt or abstained on real time
splits, where drift was a level shift, not an age gradient);
this example shows the module's actual job -- age_report to
check whether error rises with age, drift_diagnosis /
recalibration_plan for level shift, stale_triage to order
re-verification.

Synthetic by construction: the drift here is assumed, not
measured.
"""
import os
import random
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "src"))
from commit_or_ask import Gate, evaluate  # noqa: E402
from commit_or_ask_labs.staleness import (  # noqa: E402
    age_report,
    drift_diagnosis,
    markdown_age_report,
    stale_triage,
)

rng = random.Random(0)
LABELS = ["billing", "shipping", "account"]


def make_cases(n):
    cases, gold, ages = [], [], []
    for _ in range(n):
        age = rng.uniform(0, 120)          # days since refresh
        margin = rng.uniform(0.05, 0.9)
        top = 0.55 + 0.4 * margin
        rest = (1 - top) / 2
        cases.append([top, rest, rest])
        # The world moves: error rises with age at fixed margin.
        error_p = 0.04 + 0.45 * age / 120
        gold.append(rng.choice([1, 2]) if rng.random() < error_p
                    else 0)
        ages.append(age)
    return cases, gold, ages


cal, cal_gold, cal_ages = make_cases(1500)
test, test_gold, test_ages = make_cases(1500)

for name, cal_cases, test_cases in (("plain gate", cal, test),):
    gate = Gate(signal="margin", score_type="probabilities",
                cost_ratio=20, answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal_cases, cal_gold, ask_budget=0.10)
    result = evaluate(gate, test_cases, test_gold,
                      threshold_names=["ask_budget=0.1"], n_boot=0)
    row = result["by_threshold"]["ask_budget=0.1"]
    print("%s AUROC %.3f  budget-10%% delta_L %+.3f (ask %.3f)"
          % (name, result["auroc"], row["delta_L"],
             row["ask_rate"]))

print("\nRe-verify first (staleness x uncertainty):")
for row in stale_triage(test, test_ages, half_life=30,
                        labels=LABELS, limit=3):
    print("  case %d: age %.0fd, margin %.3f, priority %.3f, %s"
          % (row["index"], row["age"], row["margin"],
             row["stale_priority"], row["question"]))

print()
print(markdown_age_report(age_report(
    test, test_gold, test_ages, bins=[0, 30, 60, 90, 120], cost_ratio=20.0)))

diag = drift_diagnosis(cal, cal_gold, test, test_gold, cost_ratio=20.0)
print("\ndrift diagnosis:", diag["recommendation"])
