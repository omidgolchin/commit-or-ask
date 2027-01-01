"""Multisource example (synthetic): a classifier and a checker.

A ticket router (source A) is confident everywhere. A second
system (source B, say a retriever over resolved tickets) mostly
agrees, but conflicts exactly where A tends to be wrong. The
fused margin alone still looks confident on those cases;
shrinking fused probabilities toward uniform by disagreement
lets an ordinary gate ask there instead. Both arms are fitted
on calibration cases and compared on test cases at the same
ask budget.
"""
import os
import random
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "src"))
from commit_or_ask import Gate, evaluate  # noqa: E402
from commit_or_ask_labs.multisource import (  # noqa: E402
    disagreement_report, fuse_sources)

rng = random.Random(0)
LABELS = ["billing", "login", "shipping"]


def make_sources(n):
    """(source A cases, source B cases, gold indices)."""
    a_cases, b_cases, gold = [], [], []
    for i in range(n):
        truth = i % len(LABELS)
        # A is wrong on 30% of cases but always confident.
        a_pick = (truth + 1) % len(LABELS) \
            if rng.random() < 0.3 else truth
        a = [0.05, 0.05, 0.05]
        a[a_pick] = 0.85 + 0.1 * rng.random()
        # B is right more often and conflicts when A is wrong.
        b_pick = truth if rng.random() < 0.85 else a_pick
        b = [0.1, 0.1, 0.1]
        b[b_pick] = 0.8
        a_cases.append(a)
        b_cases.append(b)
        gold.append(truth)
    return a_cases, b_cases, gold


cal_a, cal_b, cal_gold = make_sources(900)
test_a, test_b, test_gold = make_sources(900)

# "primary": the router's answer is the commit candidate; the
# checker contributes only disagreement.
cal = fuse_sources([cal_a, cal_b], fusion="primary")
test = fuse_sources([test_a, test_b], fusion="primary")

report = disagreement_report(test, gold=test_gold)
print("sources agree on %.1f%% of test cases; fused error "
      "%.3f when they agree, %.3f when they disagree"
      % (100 * report["pairwise_top_agreement"][0][1],
         report["subsets"]["agree"]["error_rate"],
         report["subsets"]["disagree"]["error_rate"]))

for name, cal_cases, test_cases in (
        ("margin only   ", cal.cases, test.cases),
        ("disagreement  ", cal.penalised(), test.penalised())):
    gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal_cases, cal_gold, ask_budget=0.25)
    result = evaluate(gate, test_cases, test_gold,
                      threshold_names=["ask_budget=0.25"],
                      n_boot=500)
    row = result["by_threshold"]["ask_budget=0.25"]
    print("%s AUROC %.3f  budget delta_L %+.3f (ask %.3f, "
          "wrong commits %.1f/100)"
          % (name, result["auroc"], row["delta_L"],
             row["ask_rate"], row["wrong_commits_per_100"]))
