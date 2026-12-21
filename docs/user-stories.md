# User stories: who commit-or-ask serves, and where it doesn't yet

> Written design personas/scenarios, not user research or interviews.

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
- Signal choice guidance exists; score calibration (temperature) does not.
- Set-valued commits (top-k retrieval sets) not handled.
- Online threshold adaptation: shift detection yes, adaptation no.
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
- Systems with no candidate scores and no way to log them.
- Claims about a specific system's improvement before running on its scores.
