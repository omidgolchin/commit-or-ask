"""Assurance bundle on synthetic scores: certified ceiling,
recalibrator race, AURC, break-even. Run: python examples/assurance.py
"""
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "src"))
from commit_or_ask import (  # noqa: E402
    Gate, aurc_report, break_even_prices, certified_threshold,
    crc_threshold, recalibrate, sensitivity_curves,
)

rng = random.Random(0)


def make(n):
    cases, gold = [], []
    for _ in range(n):
        m = rng.random()
        correct = rng.random() < 0.55 + 0.45 * m
        cases.append([(1 + m) / 2, (1 - m) / 2])
        gold.append(0 if correct else 1)
    return cases, gold


cal_cases, cal_gold = make(3000)
test_cases, test_gold = make(2000)

cert = certified_threshold(
    cal_cases, cal_gold, alpha=0.01, delta=0.10,
    metric="wrong_commit_rate", score_type="probabilities")
print("LTT certified threshold:", cert["chosen_threshold"],
      "ask rate %.3f" % cert["chosen"]["ask_rate"],
      "insurance extra asks %.3f"
      % cert["insurance_extra_ask_rate"])
print(" guarantee:", cert["guarantee"]["statement"])

crc = crc_threshold(cal_cases, cal_gold, alpha=0.01,
                    score_type="probabilities")
print("CRC threshold:", crc["chosen_threshold"],
      "ask rate %.3f" % crc["chosen"]["ask_rate"],
      "(expectation ceiling, weaker per-deployment)")

top1 = [max(c) for c in cal_cases]
correct = [int(max(range(2), key=lambda i: c[i]) == g)
           for c, g in zip(cal_cases, cal_gold)]
race = recalibrate(top1, correct)
print("recalibrator race winner:", race["method"],
      "-", race["chosen_because"])

gate = Gate(cost_ratio=20, score_type="probabilities", answer_reliability=1.0)
gate.fit(cal_cases, cal_gold)
print("AURC:", {k: round(v, 4) for k, v in
                aurc_report(gate, test_cases, test_gold).items()
                if isinstance(v, float)})
be = break_even_prices(gate, test_cases, test_gold)
print("frozen gate pays for cost_ratio above %.2f,"
      " reliability above %.3f"
      % (be["break_even_cost_ratio"],
         be["break_even_reliability"]))
sens = sensitivity_curves(cal_cases, cal_gold,
                          test_cases, test_gold,
                          cost_ratios=(1,2,5,10,20,50,100,200),
                          score_type="probabilities")
print("refit break-even cost ratios at reliability 1:",
      [round(x, 2) for x in sens["by_reliability"][1.0]
       ["break_even_cost_ratios"]])
