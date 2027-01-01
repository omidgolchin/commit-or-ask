"""Research-team wedges in one run: inspection, materials,
queue policy, intervention minutes, threshold translation."""
from commit_or_ask_labs import (
    QueuePolicy, inspection_band, inspection_decisions,
    intervention_budget, materials_decisions, translate_threshold,
)

print(inspection_band(scrap_cost=10, escape_cost=100,
                      review_minutes=2, inspector_minute_cost=1, review_reliability=1.0))
parts = [{"id": i, "p_defect": p}
         for i, p in enumerate([0.001, 0.05, 0.3, 0.9])]
print(inspection_decisions(parts, 10, 100, 2, 1, review_reliability=1.0)["counts"])

candidates = [{"pred": 9.0, "sigma": 1.0},
              {"pred": 5.0, "sigma": 2.0},
              {"pred": 1.0, "sigma": 1.0}]
print(materials_decisions(candidates, tau=5.0,
                          false_commit_cost=100, missed_cost=100,
                          test_cost=5, test_reliability=1.0)["counts"])

queue = [{"id": i, "p_error": 0.1 * i, "error_cost": 10 * (i + 1),
          "review_minutes": 2} for i in range(1, 8)]
print(QueuePolicy(budget_minutes=10, review_reliability=1.0).select(queue)["minutes_used"])

episodes = [{"id": i, "p_failure": 0.1 * i,
             "intervention_minutes": 3} for i in range(1, 6)]
print(intervention_budget(episodes, minute_budget=6,
                          minute_cost=1, failure_cost=100, uplift=1.0)
      ["selected_ids"])

print(translate_threshold(75, "verbalised_0_100")
      ["implied_max_cost_ratio"])
