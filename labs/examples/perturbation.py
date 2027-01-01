"""Perturbation calibration example (synthetic).

A deterministic label-only system: same text, same label, no
scores. Resampling it identically agrees perfectly and says
nothing, so perturb the input -- but how strongly? Too weak is
unanimous, too strong measures the perturbation. Calibrate the
ladder on labelled cases, then gate at the recommended strength.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "src"))
from commit_or_ask import Gate
from commit_or_ask_labs import (
    BlackBoxSampler, calibrate_perturbation, make_perturbation,
    markdown_perturbation_report,
)


def predict(text):
    # Deterministic keyword router; no scores leave it.
    # "loan" wins ties, which is exactly where it goes wrong.
    t = text.lower()
    if "loan" in t:
        return "loan"
    if "card" in t and "balance" in t:
        return "balance"
    if "card" in t:
        return "card"
    return "other"


def make_cases(n):
    inputs, gold = [], []
    # Correct cases state their keywords redundantly (robust);
    # the wrong case hangs on one stray word (fragile).
    templates = [
        ("card balance card balance please check today", "balance"),
        ("card card my card is lost please help", "card"),
        ("loan loan what is the loan rate please", "loan"),
        # Fragile and wrong: one stray "loan" hijacks the
        # router; dropping it flips the answer to gold.
        ("loan card balance", "balance"),
        ("hello there friend how are you today", "other"),
    ]
    for i in range(n):
        text, label = templates[i % len(templates)]
        inputs.append(text)
        gold.append(label)
    return inputs, gold


inputs, gold = make_cases(500)
report = calibrate_perturbation(predict, inputs, gold,
                                kind="mixed", n_samples=5, seed=0, cost_ratio=20.0, call_cost_in_asks=0.0, answer_reliability=1.0)
print(markdown_perturbation_report(report))

rec = report["recommendation"]
if rec["strength"] is not None:
    sampler = BlackBoxSampler(
        predict, n_samples=5,
        perturb=make_perturbation(rec["strength"], kind="mixed"),
        seed=0, cache=False, call_cost_in_asks=0.05)
    cal, _ = sampler.sample_many(inputs, gold=gold,
                                 candidate="first")
    gate = Gate(score_type="scores", signal="margin",
                cost_ratio=20, answer_reliability=1.0)
    gate.fit(cal.cases, cal.gold, ask_budget=0.10)
    decision, sampled = sampler.decide(
        "card balance card balance please check today", gate,
        candidate="first", threshold_name="ask_budget=0.1")
    print("decision:", decision.action, decision.label,
          "| agreement with original:",
          sampled.agreement_with_first,
          "| resampling cost (asks):", sampled.resample_cost_asks)
