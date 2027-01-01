"""Score-free example (synthetic): a label-only black box.

The system returns one label per call and no scores. It is
stochastic: clear cases almost always answer the same way,
ambiguous cases flip. Agreement across 5 calls is the signal;
extra calls are priced at 0.05 asks each and delta_L is read
net of resampling cost.
"""
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "src"))
from commit_or_ask import Gate, evaluate
from commit_or_ask_labs import BlackBoxSampler, net_delta_l

rng = random.Random(0)


def predict(case):
    # case: (truth, ambiguity). No scores leave this function.
    truth, ambiguity = case
    if rng.random() < ambiguity:
        return rng.choice(["hammer", "drill", "saw"])
    return truth


def make_cases(n):
    cases, gold = [], []
    for i in range(n):
        ambiguity = 0.45 if i % 2 else 0.05
        cases.append(("wrench", ambiguity))
        gold.append("wrench")
    return cases, gold


sampler = BlackBoxSampler(predict, n_samples=5, seed=1,
                          cache=False, call_cost_in_asks=0.05)
cal_inputs, cal_gold = make_cases(800)
test_inputs, test_gold = make_cases(800)
cal, _ = sampler.sample_many(cal_inputs, gold=cal_gold)
test, _ = sampler.sample_many(test_inputs, gold=test_gold)

gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(cal.cases, cal.gold, ask_budget=0.25)
result = evaluate(gate, test.cases, test.gold,
                  threshold_names=["ask_budget=0.25"], n_boot=500)
row = result["by_threshold"]["ask_budget=0.25"]
print("AUROC %.3f  error %.3f  budget delta_L %.3f "
      "(ask %.3f)  net of resampling %.3f"
      % (result["auroc"], result["error_rate_always_commit"],
         row["delta_L"], row["ask_rate"],
         net_delta_l(row["delta_L"], 5, 0.05)))
print(sampler.cost_summary())
