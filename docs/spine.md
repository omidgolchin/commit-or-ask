# The spine: one case, one decision, one queue

The doors (priced gate, audit, cascade, action, inspection,
queue policy, …) keep their APIs. Underneath them now sits one
shared spine (`commit_or_ask.spine`), so a case logged by one
door can be priced by another, and one downstream consumer —
logging, queueing, overturn tracking — reads every door's
decision the same way.

## One case

```python
from commit_or_ask import Case, cases_from_rows, Gate

cases = cases_from_rows([
    {"id": "t1", "candidates": ["spam", "ham"],
     "scores": [0.9, 0.1], "gold": "spam",
     "error_cost": 50, "ask_cost": 1, "group": "monday"},
    {"id": "t2", "score": 75, "correct": False,
     "route": "auto", "error_cost": 50},   # scalar audit log
])
gate = Gate(cost_ratio=20, answer_reliability=1.0).fit_cases(calibration_cases)
decision = gate.decide_case(cases[0])
```

`Case(id, candidates, scores, gold, group, error_cost,
ask_cost, route, score_type, metadata)`. Gold is a candidate
index, a candidate label, `None` (unknown — never counted
wrong), or `"wrong"` (top pick known wrong). A gold label
absent from a truncated candidate list collapses to `"wrong"`
with the label kept in `metadata`. `route` is the incumbent
logged route, not a recommendation. `error_cost`/`ask_cost`
of `None` mean "inherit the door's price", never a silent
universal default. Adapters: `case_from_row` /
`cases_from_rows` (candidate lists, top-k, scalar logs),
`cases_from_adapter_result` (every existing adapter's tuple),
`cases_from_candidate_log` (teams candidate log),
`cases_to_arrays` back to the tuple shape doors accept.
Domain cases with essential extra state (action tiers,
cascade's expensive scores, regression intervals, committed
sets) stay their own types; the spine is the interchange
schema, not a lossy replacement.

## One decision

`Decision(action, choice, confidence, threshold, label,
reason, price, guarantee, provenance, case_id)` with
`action` in commit / ask / stop / escalate. `Gate.decide`
returns it (positional construction unchanged). Action,
cascade, regression and set-valued decisions expose
`.as_decision()` / `.decision`: cascade `defer` maps to
`escalate`, regression `abstain_commit` maps to `stop` with
`auto_commit=False` preserved — native actions stay in
`provenance`. `guarantee` names the guarantee type
(`point_estimate`, `learn_then_test`, …); a point estimate is
labelled as one, never dressed as a certificate.

## One sweep, one race, one bar

- `threshold_sweep` / `best_threshold`: the priced threshold
  sweep with per-case costs. The core Gate's uniform-price
  fit is its special case; `Gate.fit(..., error_costs=...,
  ask_costs=...)` and `evaluate(..., error_costs=...)` price
  in caller units (flagged `per_case_costs` on every row).
- `calibration_race`: identity/Platt/beta/isotonic, challenger
  must beat identity by `min_improvement` or identity wins.
- `EarnedBar(statistic_name, min_statistic, min_each,
  max_ece)` / `earned_verdict`: the earned-or-abstain bar with
  every knob named. Doors keep their measured defaults
  (discrimination AUROC ≥ 0.55 with 30 each, regression
  Spearman ≥ 0.10, sigma AUROC ≥ 0.55 and ECE ≤ 0.10) and now
  report them in this vocabulary (`bar` on each verdict).

## One queue

`priced_queue(rows, capacity_minutes=..., capacity_cases=...,
audit_share=0.1, seed=0)`: expected loss avoided per reviewer
minute, capacity in minutes and/or cases, a random audit
slice reserved and separated (random-prefix, so short reviews
are not favoured). The partial, audit and teams queues
re-point here behind their existing signatures — same
ordering, same output shapes, one implementation. Each door
keeps its own ask-loss model (docs/reliability.md); the spine
queue carries it per row instead of re-deriving it.

## Persistence and shadow-to-live

```python
gate.fit(calibration_cases, gold, error_costs=..., ask_costs=...)
blob = gate.to_json()          # thresholds, calibration
                               # settings, costs, version
served = Gate.from_json(blob)  # the fitted threshold, live
```

Shadow-to-live recipe:

1. Fit offline on calibration data; `evaluate` held-out.
2. Serialise with `to_json`; store beside the model artefact.
3. Serve `Gate.from_json(...)` in shadow: `gate.flag(...)`
   logs would-ask decisions without changing behaviour.
4. Compare shadow ask rate and overturns
   (`assurance_sample` + `track_overturns` on the committed
   band) against the offline numbers.
5. Go live by switching `flag` to `decide`; the threshold
   that was evaluated is the threshold that serves, and
   `fit_info`/`threshold_info` in the blob say what it
   achieved on calibration and under which prices.
6. A library-version mismatch on load is recorded in
   `fit_info["loaded_from_library_version"]`, not silently
   served as identical.
