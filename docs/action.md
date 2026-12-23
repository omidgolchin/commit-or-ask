# Action commits: robotics and manufacturing

Your system ranks candidate actions — grasp this object, pass this
part, shut this line down — and commits. Wrong commits have
physical, asymmetric costs; asking an operator takes time the
process may not have; and some actions must never be priced at
all. `ActionGate` prices the menu explicitly: **commit / ask /
stop / escalate**, under hard safety and latency constraints.

```python
from commit_or_ask import ActionCase, ActionGate

gate = ActionGate(safety_min_top1=0.99)  # from YOUR safety case
case = ActionCase(
    scores=[0.6, 0.4], labels=["grasp A", "grasp B"],
    tier="irreversible",          # reversible|costly|irreversible|safety_critical
    wrong_costs=[0, 50],          # cost if true candidate is B
    ask_cost=1, stop_cost=3,      # operator question / safe halt
    ask_latency_s=20, deadline_s=60, delay_cost_per_s=0.01)
decision = gate.decide(case)      # action, expected_losses, reason
```

## Why this is a real workflow

Uncertainty-triggered human assistance is a named pattern in
robotics: Kaipa et al. (NIST, IEEE CASE 2016) evaluate part
recognition/pose confidence to decide "whether to proceed with
the task execution or to request assistance from a human" in
unstructured bin-picking. RoboSAM ("human-on-call", University of
Maryland) estimates task success probability before beginning and
calls a remote human when unsure, noting intervention before the
problem is far cheaper than recovering from a shutdown, and a
failed grasp can jam material handling and shut down the line.
Collaborative bin-picking cells ask the operator to separate
entangled objects and signal via HMI. Alarm management
(EEMUA 191 / ISA-18.2) targets roughly 6 operator actions per
hour per operator — ask *rate* is a capacity, not only a price,
which is why `decide_many(ask_capacity=...)` rations asks to
where the expected saving is largest.

## The three declared inputs

1. **Asymmetric costs.** `wrong_costs` per true candidate (or a
   choice-by-truth `cost_matrix`): scrapping a good part and
   passing a defective one are different numbers. Cited anchors,
   never defaults: Scania APS owner-set costs 10 (false alarm) vs
   500 (missed failure); cost-of-quality rule of thumb 1:10:100
   for defects caught at station / downstream / in field (rule of
   thumb, labelled); Siemens downtime survey $36k–$2.3M per lost
   hour in large plants (vendor survey, upper anchor).
2. **Tiers are vetoes, not prices.** `safety_critical` is never
   auto-committed unless you declare `safety_min_top1` from your
   own safety case and it is met; with no declared floor it always
   routes to ask/escalate/stop. This mirrors how safety standards
   treat stop categories and reduced-speed teach mode as hard,
   non-priced constraints. This library is not safety-rated and
   certifies nothing.
3. **Latency.** `ask_latency_s` vs `deadline_s`: a door slower
   than the deadline is infeasible; `delay_cost_per_s` prices the
   wait. When asking is infeasible and committing is blocked,
   stop is the remaining door.

Operator reliability below 1 leaves residual expected loss
`(1-r) x expected commit loss`, labelled an approximation.

## Evaluation

`evaluate_action(cases, gate)` on gold-labelled logs: gate vs
always-commit (bootstrap CI), always-ask, random matched
intervention; action rates, wrong commits per 100, per-tier
breakdown, safety blocks, ask-infeasible count.
`from_action_logs(rows)` adapts dict logs.

## Measured (2026-12-23, `experiments/discipline-expansion-2026-12-23/`)

Protocol frozen pre-run. No public dataset joins scores, costs,
latency and outcome, so costs/latency are a declared synthetic
overlay on real labels — mechanics and cost sensitivity, not
field efficacy.

- **AI4I 2020 predictive maintenance (synthetic dataset, labelled):**
  gate loss 0.445 vs always-commit 1.348, delta -0.903
  [-1.112, -0.713]; wrong commits 3.92 -> 1.18 per 100 at 26.9%
  ask rate. Capacity arm rationed 1,344 uncapped asks to 250.
- **SECOM (real semiconductor line): negative.** Naive Bayes
  probabilities saturated and mostly wrong (73.6% wrong commits
  always-commit); gate asked only 1.7%, delta -0.009
  [-0.045, +0.018]. The gate inherits calibration: confident
  wrong scores look safe to commit. Temperature-calibrated
  addendum arm: gate asked 99.5% — it correctly refused to
  commit a signal-free model, which is inspection of everything,
  not a usable gate. Calibrate first (`fit_temperature`,
  `check_scores`); a gate cannot manufacture signal.
- **Latency/safety arm (both datasets):** safety-critical with
  ask latency past deadline routed 100% to stop, 0 wrong commits.
  Behavioural guarantee, unit-tested, not an empirical claim.
