"""Robotics/manufacturing action commits (synthetic, labelled)."""
from commit_or_ask import ActionCase, ActionGate, evaluate_action

gate = ActionGate(safety_min_top1=0.99)
cases = [
    ActionCase(scores=[0.6, 0.4], labels=["grasp A", "grasp B"],
               tier="irreversible", wrong_costs=[0, 50],
               ask_cost=1, stop_cost=3, ask_latency_s=20,
               deadline_s=60),
    ActionCase(scores=[0.995, 0.005], labels=["pass", "scrap"],
               tier="costly", wrong_costs=[0, 100],
               ask_cost=1, stop_cost=3),
    ActionCase(scores=[0.7, 0.3], labels=["cut", "hold"],
               tier="safety_critical", wrong_costs=[0, 500],
               ask_cost=1, stop_cost=3, ask_latency_s=30,
               deadline_s=10),
]
for d in gate.decide_many(cases):
    print(d.action, d.choice_label, "-", d.reason)
