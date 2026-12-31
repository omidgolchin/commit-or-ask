# Usage guide

## The problem in one paragraph
A system ranks candidates and acts on the winner. Sometimes the top
two are nearly tied, the instruction is ambiguous, or the input has
shifted — and the system commits anyway. This library sits between
the scores and the action and decides **commit** or **ask**, priced
by what a wrong commit costs relative to a question. It works from
logged scores; you do not need to own or retrain the model.

## First run (no code)
Export logged scores (CSV/JSONL, one row per candidate, gold where
known) and run:

```bash
pip install git+https://github.com/omidgolchin/commit-or-ask
commit-or-ask evaluate logged.csv --budget 0.10 --cost-ratio 20 --answer-reliability 1
commit-or-ask report logged.csv --cost-ratio 20 --answer-reliability 1 --out report.md
```

Read the report's delta_L (loss saved vs always committing, with
interval), asks and wrong commits per 100, the random-gate control,
the signal AUROC, the answer-reliability sensitivity rows, and
any degenerate-door callout (a door asking 100/100 prices
always-asking, not signal quality). If a group column is
present, the split holds whole groups out — group is the split
unit, not a reporting stratum — and the header warns and names
the groups on each side; check that is what you meant. If AUROC is near 0.5 or the gate does not beat
the random control, the signal does not support a gate on your data —
that is a finding, not a failure of the tool.

## Start partial (no gold / no behaviour change)
- `triage(cases, labels=..., limit=50)` -- most uncertain first.
- `flag_cases(cases, share=0.2)` or `below=X` -- flag, act on
  nothing; basis stated on every row.
- `review_queue(cases, labels=names, case_ids=ids,
  contexts=texts, out="queue.csv")` -- annotator-ready file;
  labels may be a flat shared list or per-case lists, case_id
  and context payload travel into the export.
- `uncertainty_curve(cases)` -- flag-share cuts, no threshold.
- `quick_report("logged.csv", cost_ratio=20, answer_reliability=1.0)` -- full report with gold, triage
  report without; never an invented delta_L.
- `wrap_predict(predict, sink="scores.jsonl")` -- log scores from
  the existing call site, return value unchanged.
- CLI: `commit-or-ask triage/curve` need no gold; `evaluate` degrades to triage when
  gold is too scarce.
Rankings/flags order suspicion only; whether the signal predicts
errors is unknown until ranked cases are labelled.

## No scores? Score-free mode
`BlackBoxSampler(predict, n_samples=5, perturb=..., call_cost_in_asks=...)`
resamples a label-only system; `from_agreement` turns vote counts
into gate cases (`Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)`, or
`candidate="first"` + `score_type="scores"` to gate the original
answer). Extra calls are priced in ask units; read `net_delta_l`,
not gross. Deterministic + identical inputs = unanimous = no
signal (warned). Guide and measured degradation:
`docs/scorefree.md`. Deterministic system? Perturb the input:
`make_perturbation(strength, kind="mixed")` is a seeded text
ladder for `perturb=`, and `calibrate_perturbation(predict,
inputs, gold)` measures unanimous/flip/AUROC/accuracy-drop/
budget-door delta_L per strength and recommends the weakest
usable strength — or an honest no-signal floor. Guide:
`docs/perturbation.md`.

## Committing a set? Set-valued mode
`from_ranked_sets(scores, gold_sets=..., labels=..., k=2)` (or
`committed_sets=[...]` for emitted plans/tag sets) builds
`SetCase`s; `SetGate(signal="coverage", loss="missing",
cost_ratio=20, answer_reliability=1.0)` fits price/budget doors on calibration sets and
`evaluate_setvalued` reports delta_L vs always-commit and vs a
random gate at the matched ask rate, wrong sets per 100, and
mean missing/false members. Declare the loss mode first:
`missing` (extras free), `any_false` (omissions free), `exact`,
`exact_ordered` (plans). Signal: `coverage` (mass in set) is the
measured default; `set_margin`/`weakest` invert on saturated
probability scales (`fit()` warns when calibration AUROC < 0.5).
No gold: `triage_setvalued` ranks sets most-uncertain first.
Guide and measured numbers: `docs/setvalued.md`.

## Choosing a threshold door
The doors combine in one `fit()` (and in the CLI): `--cost-ratio`
always sets the price, is always shown in the report, and prices
budget/target rows; `--budget` / `--risk-ceiling` /
`--wrong-commit-ceiling` each add a named threshold.
- **Price** (`cost_ratio`): wrong commit costs N asks. Most
  principled; use the cost worksheet to derive it from minutes.
- **Budget** (`ask_budget`): ask on at most X% of calibration
  cases. Ties can undershoot the budget; read the achieved rate
  in `gate.threshold_info`, not the requested budget.
- **Target** (`selective_risk_ceiling` / `wrong_commit_ceiling`):
  ask as little as possible while meeting an error ceiling on
  calibration data. Check `gate.threshold_info` before deploying.

## Score types and saturated scores
`score_type="logits"` (softmax), `"probabilities"`, or
`"scores"` for generic similarities/raw scores (cosines:
raw top1-top2 margin, no probabilities warning, thresholds in
raw units). If `check_scores` warns margins are saturated
(>=10% above 0.99, or huge score ranges), fit a temperature on
calibration data -- `fit_temperature` / `apply_temperature` --
then refit the gate on scaled scores. Verified 2026-12-22 on
four real sources: held-out NLL/ECE and threshold legibility
improve a lot; ΔL does not (budget door neutral, price door can
worsen). It is a calibration/readability fix -- re-check ΔL
after scaling, do not scale by default
(`experiments/verification-2026-12-22/temperature.md`). To write logged scores
for the CLI, `write_logged_scores(cases, gold, labels, path,
top_k=...)` round-trips `read_logged_scores`, including
known-wrong gold outside a logged top-k.

## Calibration discipline
Fit thresholds on calibration data only; evaluate on held-out data.
Split by group (instruction family, shift, site) with `grouped_split`
when cases come in related batches. Group is the split unit,
not a reporting stratum: label-like groups hold whole
subpopulations out, and CLI/quick_report say so loudly with
the group names per side. The API helps -- it refuses to
evaluate a cost ratio the gate was not fitted for, refitting clears
old thresholds, and changing gate settings invalidates them -- but
it cannot enforce the split: nothing stops `fit()` on test data.

## Deployment path
1. Offline on logged scores (CLI/report).
2. Shadow mode (`ShadowGate`): log would-ask decisions, score them
   against outcomes as they arrive.
3. Live gate at the commit point, with `shift_check` on new batches
   and `group_report` for per-operator/shift workload.

## Sequential episodes
For multi-step agents, `SequentialGate` allocates an ask budget
across steps. Default is error-only `policy="estimated_error"`;
the damage term `policy="estimated"` is an opt-in refusing
unless measured calibration damage clears the prerequisite.
(weights from calibration error rates and damage — by default
difficulty-adjusted cumulative excess downstream wrongs, which
can exceed 1; `damage_estimator="next_step"` is the legacy
lag-1 estimator) helped where per-step error rates differed
strongly (HotpotQA experiments, err-only weighting carrying the
win), while position-allocated can win where damage compounds
by position (the library simulator, where estimated with legacy
damage lost to allocated by +0.90 [0.61, 1.20]). The damage
factor alone, ablated against `policy="estimated_error"`
(err-only weights), helped a lot under strong synthetic
contamination but has no demonstrated value on real data
(MuSiQue +0.046/episode vs err-only, HotpotQA +0.001, intervals
including 0); `estimated_vs_estimated_error` runs that contrast
on your data. Compare policies on your calibration episodes
before choosing; full condition map, results and limits in
`docs/sequential.md`, evidence in `experiments/`.

## Limits
Ceilings and budgets are calibration point estimates with no
finite-sample guarantee held-out. For a certified ceiling on
a named error metric use `certified_threshold` /
`crc_threshold` (docs/assurance.md; total priced loss is
non-monotone and refused, assumptions stated on the result).
Contrast Geifman & El-Yaniv's SGR and KnowNo's conditions —
README "Honest limits and the guarantee boundary".
See that section before believing a number:
the gate is only as good as the signal's ranking of errors,
thresholds do not transfer under shift, asking resolves a
case only as often as `answer_reliability` says it does (read
the sensitivity rows), a priced door can degenerate to
always-ask, and uncapped `EscalationGate`'s cheaper tier
dominates the other (two effective actions; `dominated_tier`
names it — cap the cheaper tier with `ask_capacity`/
`escalate_capacity` if its throughput really is limited, which
is what makes all three actions reachable).

## Conflicting sources, stale context, gamed patterns
Two sources over the same candidates: `fuse_sources`, then
`earned_penalty(calibration, gold)` (triage-only by default;
`mode="penalty"` is the opt-in) so the disagreement
penalty applies only when calibration dissent predicts error
(it abstains otherwise; `apply_disagreement` is the always-on
form), or `disagreement_triage` to rank conflict without
deciding; reliability weights are a declared option, not
demonstrated (`docs/multisource.md`). Aging context: run
`age_report` / `drift_diagnosis` / `recalibration_plan` (age
weighting deprecated 2026-12-30, kept only to reproduce old
results), `period_shift_alarm` watches
the unlabelled score distribution (`docs/staleness.md`).
Suspicious score rows: `anomaly_flags` / `triage_anomalies`,
detection-only; near-duplicate/pattern checks are auto-off at
<= 4 candidates by default, `calibrate_anomaly_thresholds`
fits thresholds on a trusted clean sample (`docs/anomaly.md`).

## Physical actions and experiment screening
Robotics/manufacturing commits: `ActionGate` / `ActionCase` --
commit/ask/stop/escalate with asymmetric wrong costs, tier
vetoes (safety_critical needs your declared floor), ask latency
vs deadline, operator-capacity rationing; evaluate on logs with
`evaluate_action` (`docs/action.md`). Calibrate scores first:
on SECOM saturated probabilities made the gate ask 1.7% and buy
nothing. Materials/experiment screening: `value_of_test` (EVSI),
`compare_ask_vs_test`, `select_batch` under a test budget
(`docs/screening.md`); not Bayesian optimisation.
