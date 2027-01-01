"""Outer ring in one run: ask design, expert routing,
congestion, act-and-correct, live monitor. Synthetic, labelled.
Run: python examples/outer_ring.py
"""
import random

from commit_or_ask import Case
from commit_or_ask_labs import (
    Expert, LiveMonitor, assign_experts, congestion_priced_queue,
    correct_later_decision, design_ask,
)

case = Case(id=1, candidates=("wrench", "hammer", "pliers"),
            scores=(0.5, 0.4, 0.1), score_type="probabilities")

ask = design_ask(case, error_cost=20, illustrative_prices=True)
print("cheapest question:", ask["best_shape"],
      ask["decision"].question,
      "(illustrative prices:", ask["prices_assumed"], ")")

experts = [Expert("operator", reliability=0.90, price=1),
           Expert("big-model", reliability=0.99, price=3,
                  kind="model", latency_minutes=2)]
routed = assign_experts([case] * 5, experts, error_cost=20,
                        latency_price_per_minute=0.1)
print("expert assignment saving vs always-commit:",
      round(routed["expected_saving"], 2))

queue = congestion_priced_queue(
    [{"id": i, "expected_loss_avoided": 10 - i,
      "review_minutes": 10} for i in range(10)],
    capacity_minutes=50, base_ask_cost=1, slope=1, power=2)
print("queue admitted:", len(queue["queue"]),
      "shadow price/min:", round(queue["shadow_price_per_minute"], 3))

later = correct_later_decision(
    case, error_cost=20, ask_cost=5, answer_reliability=0.95,
    flag_cost=0.1, correction_cost=1, correction_success=0.95,
    residual_harm=20)
print("act/ask/correct:", later["policy"], later["expected_losses"])


def batch(n, seed, shift=0.0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        p = min(max(rng.betavariate(8, 2) - shift, 0.51), 0.99)
        out.append(Case(id=i, candidates=("a", "b"),
                        scores=(p, 1 - p),
                        gold=0 if rng.random() < p else 1,
                        score_type="probabilities"))
    return out


monitor = LiveMonitor(batch(500, 0), threshold=0.8)
print("monitor, same distribution:",
      monitor.observe(batch(200, 1))["status"])
print("monitor, shifted distribution:",
      monitor.observe(batch(300, 2, shift=0.25))["status"])
