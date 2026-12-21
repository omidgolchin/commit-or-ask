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
pip install .
commit-or-ask evaluate logged.csv --budget 0.10
commit-or-ask report logged.csv --cost-ratio 20 --out report.md
```

Read the report's delta_L (loss saved vs always committing, with
interval), asks and wrong commits per 100, the random-gate control,
and the signal AUROC. If AUROC is near 0.5 or the gate does not beat
the random control, the signal does not support a gate on your data —
that is a finding, not a failure of the tool.

## Start partial (no gold / no behaviour change)
- `triage(cases, labels=..., limit=50)` -- most uncertain first.
- `flag_cases(cases, share=0.2)` or `below=X` -- flag, act on
  nothing; basis stated on every row.
- `review_queue(cases, out="queue.csv")` -- annotator-ready file.
- `uncertainty_curve(cases)` -- flag-share cuts, no threshold.
- `quick_report("logged.csv")` -- full report with gold, triage
  report without; never an invented delta_L.
- `wrap_predict(predict, sink="scores.jsonl")` -- log scores from
  the existing call site, return value unchanged.
- CLI: `commit-or-ask triage/curve` subcommands
  subcommands need no gold; `evaluate` degrades to triage when
  gold is too scarce.
Rankings/flags order suspicion only; whether the signal predicts
errors is unknown until ranked cases are labelled.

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

## Calibration discipline
Fit thresholds on calibration data only; evaluate on held-out data.
Split by group (instruction family, shift, site) with `grouped_split`
when cases come in related batches. The API helps -- it refuses to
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
across steps. Prefer `policy="estimated"` (weights estimated from
calibration error rates and measured downstream damage) over
position-assumed allocation. Condition map from the bundled
experiments: allocation pays when per-position error rates differ
strongly and weights are estimated; downstream-damage weighting
itself is still unproven on real data. Asking versus never asking
saved loss in those testbeds at cost_ratio=20, a 15% budget and
mostly perfectly reliable oracle answers, under an experiment
loss model that differs from the library's sequential model (flat
wrong-hop cost, live two-hop retrieval, oracle-answer asks); see
the disclosure in README "Sequential gates" and `experiments/`.

## Limits
The curve on your scores is unknown until you run it. Thresholds do
not transfer under shift. Asking resolves the case only as often as
`answer_reliability` says (an unresolved ask is charged the
wrong-commit cost in expectation on every ask). Top-k truncated
candidate lists distort every signal. Bootstrap intervals hold the
threshold fixed. Full list in the README "Honest limits" section.
