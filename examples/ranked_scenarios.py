"""Cascade, selective regression, pacing on synthetic data."""
from commit_or_ask import (CascadeGate, CascadeCase, evaluate_cascade,
    RegressionGate, RegressionCase, evaluate_regression,
    PacingCase, evaluate_pacing, pacing_plan)

cases = [CascadeCase([.9, .1], [.8, .2], 0),
         CascadeCase([.55, .45], [.2, .8], 1)] * 50
gate = CascadeGate().fit(cases)
print("cascade", evaluate_cascade(gate, cases, n_boot=100)["delta_vs_cheap"])

rc = [RegressionCase(10, 9, 11, 10), RegressionCase(10, 0, 20, 25)] * 50
rg = RegressionGate(ask_cost=5, over_cost=2).fit(rc)
print("regression", evaluate_regression(rg, rc, n_boot=100)["delta_vs_commit"])

print("plan", pacing_plan([100, 300, 100], 50, "proportional"))
pc = [PacingCase(i // 10, (i % 10) / 10, wrong=(i % 10 < 3))
      for i in range(100)]
print("pacing", {k: round(v["loss"], 3)
                 for k, v in evaluate_pacing(pc, 10)["policies"].items()})
