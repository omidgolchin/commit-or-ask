"""Validation for teams.py wedges (2026-12-30).

Known-truth simulations, labelled as such: they verify the priced
arithmetic recovers the right decision when probabilities are
calibrated, and measure the loss when they are not. They are not
deployment evidence. Tau-bench arm is accounting on stored Exp2
results only (trajectories not in repo; live ask counterfactual
infeasible at $0, see ../taubench/FEASIBILITY_2026-12-21.md).
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "..", "src"))
from commit_or_ask import (  # noqa: E402
    QueuePolicy, ask_rate_report, evaluate_inspection,
    intervention_budget, materials_decisions, sigma_validity_check,
)

rng = random.Random(0)
results = {}

# Inspection: calibrated p_defect, asymmetric prices.
rows = []
for _ in range(4000):
    p = rng.betavariate(1.2, 6)
    rows.append({"p_defect": p, "defect": rng.random() < p})
results["inspection_calibrated"] = evaluate_inspection(
    rows, scrap_cost=10, escape_cost=100, review_minutes=2,
    inspector_minute_cost=1, incumbent=(0.5, 0.5))
# Miscalibrated: p_defect halved (overconfident pass).
rows_bad = [{"p_defect": r["p_defect"] / 2, "defect": r["defect"]}
            for r in rows]
results["inspection_miscalibrated"] = evaluate_inspection(
    rows_bad, scrap_cost=10, escape_cost=100, review_minutes=2,
    inspector_minute_cost=1, incumbent=(0.5, 0.5))

# Materials: pred = truth + noise, sigma = true noise sd.
mat = []
for _ in range(2000):
    truth = rng.gauss(5, 2)
    sigma = rng.uniform(0.5, 2.0)
    mat.append({"pred": truth + rng.gauss(0, sigma),
                "sigma": sigma, "outcome": truth})
results["sigma_check_calibrated"] = sigma_validity_check(mat, tau=5.0)
mat_bad = [dict(r, sigma=r["sigma"] / 4) for r in mat]
results["sigma_check_overconfident"] = sigma_validity_check(
    mat_bad, tau=5.0)
dec = materials_decisions(mat, tau=5.0, false_commit_cost=100,
                          missed_cost=100, test_cost=5)
realised = 0.0
for row, d in zip(mat, dec["decisions"]):
    passed = row["outcome"] >= 5.0
    realised += {"commit": 0 if passed else 100,
                 "reject": 100 if passed else 0,
                 "test": 5}[d["action"]]
topk = sorted(mat, key=lambda r: -r["pred"])[:200]
results["materials"] = {
    "counts": dec["counts"],
    "realised_loss_per_candidate": realised / len(mat),
    "topk200_false_commit_rate": sum(
        1 for r in topk if r["outcome"] < 5.0) / len(topk),
}

# Queue policy vs recency/uncertainty under heterogeneous costs.
qrows = [{"id": i, "p_error": rng.random(),
          "error_cost": rng.choice([1, 10, 100]),
          "review_minutes": rng.choice([1, 2, 5])}
         for i in range(500)]
sel = QueuePolicy(budget_minutes=100, audit_share=0.1,
                  seed=0).select(qrows)
by_id = {r["id"]: r for r in qrows}
uncertainty = sorted(qrows, key=lambda r: -r["p_error"])
used, unc_covered = 0.0, 0.0
for r in uncertainty:
    if used + r["review_minutes"] <= 90:
        used += r["review_minutes"]
        unc_covered += r["p_error"] * r["error_cost"]
results["queue"] = {
    "minutes_used": sel["minutes_used"],
    "expected_loss_covered_priced": sel["expected_loss_covered_active"],
    "expected_loss_covered_uncertainty_order": unc_covered,
    "audit_minutes": sel["audit_minutes"],
}

# Intervention budgeting vs first-come.
irows = [{"id": i, "p_failure": rng.betavariate(1, 4),
          "intervention_minutes": rng.choice([1, 3, 5, 10])}
         for i in range(300)]
budget = intervention_budget(irows, minute_budget=60, minute_cost=1,
                             failure_cost=100, uplift=0.9)
results["intervention"] = {
    k: budget[k] for k in ("intervention_rate", "minutes_used",
                           "expected_net_benefit",
                           "expected_failures_avoided")}

# Ask-rate metric on a simulated approval gate.
decisions = []
for _ in range(1000):
    correct = rng.random() < 0.85
    decisions.append({"action": "ask" if rng.random() < 0.2
                      else "commit", "correct": correct})
results["ask_rate_simulated"] = ask_rate_report(decisions)

# Tau-bench write gate: accounting bound from stored Exp2.
exp2_path = os.path.join(os.path.dirname(__file__), "..",
                         "sequential-three", "exp2_results.json")
with open(exp2_path) as fh:
    exp2 = json.load(fh)
results["taubench_write_gate_accounting"] = {
    "source": "stored Exp2 observational results; no live ask "
              "counterfactual (infeasible $0/CPU)",
    "n_episodes": exp2["n_episodes"],
    "step_correct_rate": exp2["step_correct_rate"],
    "signal_auroc": exp2["signal_auroc_conf_predicts_correct"],
    "note": "constructed confidence AUROC 0.707; estimated-vs-"
            "independent allocation +0.205 [-0.051,+0.599] at "
            "budget 0.15 -- no demonstrated advantage; a priced "
            "write gate needs per-step scores the trajectories "
            "do not carry",
}

out = os.path.join(os.path.dirname(__file__), "results.json")
with open(out, "w") as fh:
    json.dump(results, fh, indent=2, default=str)
for key, value in results.items():
    print(key, json.dumps(value, default=str)[:400])
