# User stories: who commit-or-ask serves, and where it doesn't yet

> Written design personas/scenarios, not user research or interviews.
> Kept current for shipped modes; last reconciled 2026-12-24
> (temperature, set-valued, and score-free modes below shipped
> 2026-12-22, expansion doors 2026-12-23).

## The exact job to be done
"My system ranks candidates and acts on the winner. Help me decide when it
should ask/escalate instead, price that decision in units I recognise, prove
whether asking pays on my own logged data, and tell me if the answer still
holds next month — without owning or retraining the model."

## Helps now (shipped, tested)
1. Retrieval/tool-selection researcher: vague instructions, system always
   commits. Logs candidate scores, runs CLI with an ask budget, gets
   wrong-commits prevented vs questions asked, with intervals and a
   random-asking control.
2. RAG engineer: retriever torn between sources, generator proceeds anyway.
   Margin gate + report for the lab meeting; shadow mode before enabling.
3. Agent builder, multi-step: questions are scarce across a chain.
   Sequential estimated-weight allocation spends them where error rates are
   highest; matched-rate comparison proves allocation value.
4. Deployment owner: threshold set last quarter, new site/shift/phrasing.
   Shift check alarms when the gate stops holding; per-group report shows
   who bears the asking workload.
5. Reviewer-facing author: "what happens when it's unsure?" answered with
   priced curve, calibration/test discipline, sample-size note.
6. Scarce-gold team: partial gold accepted; label-next ranks which cases to
   annotate to sharpen the threshold fastest.
7. Label-only system owner: no candidate scores exposed.
   Score-free resampling gates on agreement across repeated calls
   (extra calls priced; deterministic systems need calibrated
   perturbation), so "no scores" is no longer a dead end.
8. Shortlist/plan committer: top-k retrieval sets, tag sets, plans.
   Set-valued gate prices committing the set under a declared loss
   mode (missing / any_false / exact / exact_ordered).
9. Physical-action / screening / referral / requirements owners:
   ActionGate (commit/ask/stop/escalate, calibration enforced),
   experiment screening (EVSI vs expert ask), binary referral
   (asymmetric costs, sensitivity floor), per-group thresholds,
   and RequirementGate each price their own commit point; guides
   in docs/index.md. Saturated scores: temperature scaling ships
   (`fit_temperature`), labelled a calibration/readability fix
   with no demonstrated delta_L benefit.

## Partial-use ladder (start anywhere, stop anywhere)
1. Wrap/log only (`wrap_predict`): zero behaviour change, scores
   accumulate in adapter-readable files.
2. No-gold triage + review queue (`triage`, `review_queue`,
   CLI `triage`): suspicion ranked, annotators fed.
3. Flag-only (`flag_cases`, `gate.flag`): would-ask visible in
   logs/dashboards, nothing acted on.
4. Threshold-free curve (`uncertainty_curve`, CLI `curve`):
   operating points for the budget/price meeting.
5. One-liner report (`quick_report`): full discipline when gold
   exists, honest triage report when it does not.
6. Full priced gate + shadow + sequential (above).
Each rung states what it cannot claim; see docs/persona-panel.md
and docs/friction-audit.md.

## Can improve / strengthen (known gaps)
- Online threshold adaptation: shift detection yes, adaptation no.
- No finite-sample guarantee on ceilings/budgets: calibration
  point estimates only (SGR / conformal risk control /
  Learn-then-Test own certification; see README guarantee
  boundary).
- Live multi-step with real scores untested (tau-bench infeasible at $0);
  downstream-damage weighting unproven on real data.
- Clarification quality: which question to ask is generated from top-2 only;
  answer reliability is a parameter, not measured.

## Headaches it facilitates (friction removed)
- Messy logs: top-k pairs, JSONL, dataframes, sklearn proba accepted as-is.
- Abstraction barrier: price, ask-budget, or risk-ceiling doors; minutes
  worksheet; per-100 reporting.
- Silent corruption: inverted/truncated scores warn; missing gold excluded
  and counted, never treated as wrong.
- Leakage: grouped split helper; API refuses test-set threshold tuning.
- Rollout fear: shadow mode logs would-ask before anything acts.
- PI/reviewer communication: one-page markdown report with limits footer.

## Not for
- Training selective heads / conformal guarantees (MAPIE, incerto own that).
- Systems with no candidate scores, no way to log them, and no way
  to resample them (score-free mode needs repeated calls).
- Claims about a specific system's improvement before running on its scores.
