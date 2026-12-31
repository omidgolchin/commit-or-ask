"""Set-valued example (synthetic): commit a top-2 paragraph set.

A retriever scores 8 paragraphs per question; the pipeline
commits the top-2 as the evidence set. The set is wrong under
loss="missing" when a gold paragraph is not in it -- extra
paragraphs are free, a missing one is not. The gate asks on the
sets with the least probability mass inside them (signal=
"coverage", the measured default; the decision still names the
boundary -- weakest member vs strongest excluded paragraph), priced at wrong set = 20 asks, budget
door ask_budget=0.10.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "src"))
from commit_or_ask import (  # noqa: E402
    SetGate, evaluate_setvalued, from_ranked_sets,
    triage_setvalued,
)

rng = random.Random(0)


def make_cases(n):
    scores, gold_sets = [], []
    for i in range(n):
        gold = sorted(rng.sample(range(8), 2))
        # Half the questions are clear, half are muddy: gold
        # paragraphs score only slightly above distractors.
        boost = 2.5 if i % 2 == 0 else 0.4
        scores.append([
            rng.gauss(0, 1) + (boost if j in gold else 0)
            for j in range(8)])
        gold_sets.append(gold)
    return from_ranked_sets(
        scores, gold_sets=gold_sets,
        labels=["p%d" % j for j in range(8)], k=2)


calibration = make_cases(1000)
test = make_cases(1000)

gate = SetGate(signal="coverage", loss="missing",
               cost_ratio=20, answer_reliability=1.0)
gate.fit(calibration, ask_budget=0.10)
result = evaluate_setvalued(
    gate, test, threshold_names=["ask_budget=0.1"], n_boot=500)
row = result["by_threshold"]["ask_budget=0.1"]
print("AUROC %.3f  wrong sets always-commit %.1f/100"
      % (result["auroc"],
         100 * result["wrong_set_rate_always_commit"]))
print("budget delta_L %.3f [%.3f, %.3f]  ask %.3f  "
      "wrong sets committed %.1f/100  vs random %.3f"
      % (row["delta_L"], row["delta_L_ci"][0],
         row["delta_L_ci"][1], row["ask_rate"],
         row["wrong_sets_per_100"], row["delta_L_vs_random"]))

decision = gate.decide(test[0], threshold_name="ask_budget=0.1")
print(decision.action, decision.committed_labels,
      "|", decision.question)
print("most uncertain set:", triage_setvalued(test, limit=1)[0]
      ["question"])
