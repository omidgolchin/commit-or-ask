"""The spine end to end: cases in, priced gate, persisted,
served, queued. Run: python examples/spine.py"""

import random

from commit_or_ask import Case, Gate, priced_queue

rng = random.Random(0)
cases = []
for i in range(400):
    correct = rng.random() < 0.85
    conf = rng.uniform(0.55, 0.99) if correct \
        else rng.uniform(0.5, 0.8)
    cases.append(Case(
        id="case-%d" % i, candidates=("top", "rest"),
        scores=(conf, 1 - conf),
        gold=0 if correct else "wrong",
        error_cost=100 if i % 10 == 0 else 5, ask_cost=1))

gate = Gate(score_type="probabilities", cost_ratio=20.0, answer_reliability=1.0).fit_cases(cases)
print("threshold", round(gate.threshold, 3),
      "per-case costs", gate.fit_info["per_case_costs"])

served = Gate.from_json(gate.to_json())
decision = served.decide_case(cases[0])
print(decision.action, decision.reason,
      decision.provenance["door"])

rows = [{"id": c.id, "p_error": 1 - c.scores[0],
         "error_cost": c.error_cost, "review_minutes": 2,
         "ask_cost": c.ask_cost}
        for c in cases]
queue = priced_queue(rows, capacity_minutes=60,
                     audit_share=0.1, seed=0, review_reliability=1.0)
print("queued", queue["cases_selected"],
      "audit", queue["n_audit"],
      "minutes", queue["minutes_used"])
