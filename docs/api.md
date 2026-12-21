# API reference

Signatures and one-line summaries from the source; see the docstrings, the README and `docs/usage.md` for the full contracts (validation, loss model, truncation and selection-bias caveats).

## `adapters`

### `from_topk(topk_cases, gold=None, groups=None, warn_truncation=True)`

Adapt top-k logs: per case, (label, score) pairs.

### `from_jsonl(source, warn_truncation=True)`

Adapt JSON-lines logs, one case per line.

### `from_dataframe(frame, case='case_id', candidate='candidate', score='score', gold='gold', group='group')`

Adapt a long-format table: one row per candidate.

### `from_predict_proba(estimator, X, labels=None, gold=None, groups=None)`

Adapt a scikit-learn-style estimator, duck-typed.

### `grouped_split(cases, gold, groups, calibration_share=0.5, seed=0, labels=None)`

Split calibration/test by whole groups: no group leakage.

### `rank_label_next(gate, cases, labels=None, limit=None)`

Rank unlabelled cases by calibration information value.

### `cost_worksheet(wrong_commit_minutes, ask_minutes, gate=None, cases=None, gold=None, ratios=None, answer_reliability=None)`

Translate minutes into a cost ratio, with sensitivity.

## `cli`

### `main(argv=None)`



## `compare`

### `compare_signals(calibration_cases, calibration_gold, test_cases, test_gold, cost_ratio=20.0, score_type='logits', answer_reliability=1.0, custom_signals=None, n_boot=1000, seed=0)`

Compare margin / top1 / entropy (+ custom) on held-out data.

## `gate`

### `to_probabilities(scores, score_type='logits')`

Turn raw candidate scores into probabilities that sum to 1.

### `signals(scores, score_type='logits')`

Uncertainty signals for one case, plus the top candidate.

### `confidence(scores, signal='margin', score_type='logits')`

One number where larger always means 'safer to commit'.

### `Decision`




### `Gate`

A threshold on one uncertainty signal, priced by decision loss.

- `fit(self, cases, gold, cost_ratios=None, ask_budget=None, selective_risk_ceiling=None, wrong_commit_ceiling=None, top_k=None)` — Pick thresholds on calibration cases. Three doors in:
- `decide(self, scores, labels=None, cost_ratio=None, threshold_name=None)` — Commit or ask for one case.
- `decide_many(self, cases, cost_ratio=None, threshold_name=None)` — 
- `clarify(self, scores, labels=None)` — The question to ask for this case: top two candidates.

### `evaluate(gate, cases, gold, cost_ratios=(5.0, 20.0, 100.0), groups=None, n_boot=1000, seed=0, answer_reliability=None, threshold_names=None)`

Evaluate a fitted gate on held-out test cases.

### `risk_coverage(gate, cases, gold)`

Selective risk at every coverage level, most confident first.

### `auroc(gate, cases, gold)`

Does low confidence predict a wrong top candidate?

### `n_for_selective_risk(risk=0.02, half_width=0.01, coverage=0.85, z=1.96)`

Cases needed to estimate selective risk to +/- half_width.

### `n_for_wrong_commit_reduction(p_before=0.06, p_after=0.03, alpha=0.05, power=0.8)`

Cases per arm to detect a wrong-commit rate drop, unpaired.

### `read_logged_scores(path)`

Read logged candidate scores from a CSV file.

### `clarification_question(scores, labels=None, score_type='logits')`

The question to ask when the gate says ask: top two candidates.

### `check_scores(cases, gold=None, score_type='logits', signal='margin', top_k=None)`

Look for score problems that would silently corrupt the gate.

### `group_report(gate, cases, gold, groups, cost_ratio=None, threshold_name=None, answer_reliability=None)`

Ask rate, wrong commits and delta_L separately per group.

### `shift_check(gate, calibration_cases, calibration_gold, new_cases, new_gold, cost_ratio=None, n_boot=1000, seed=0)`

Has the frozen threshold gone stale on a new batch?

### `EscalationGate`

Three actions instead of two: commit / ask / escalate.

- `fit(self, cases, gold, top_k=None)` — 
- `decide(self, scores, labels=None)` — 
- `evaluate(self, cases, gold)` — Loss and action rates on held-out cases, per 100 too.

## `report`

### `markdown_report(result, curve=None, groups=None, shift=None, title='Commit-or-ask report', sample_size_note=True, context=None)`

Render an evaluate() result as a markdown one-pager.

### `build_report(gate, test_cases, test_gold, cost_ratios=(5.0, 20.0, 100.0), groups=None, threshold_names=None, shift=None, title='Commit-or-ask report', n_boot=1000, seed=0, context=None)`

Evaluate a fitted gate and render the markdown one-pager.

## `sequential`

### `Step`




### `Episode`




### `make_episode(step_scores, golds=None, labels=None, episode_id=None)`

Build an Episode from per-step score lists (+ gold per step).

### `SequentialGate`

Budget-allocated thresholds across episode steps.

- `fit(self, episodes, ask_budget=0.15, top_k=None)` — 
- `threshold(self, policy, remaining)` — 
- `decide_step(self, scores, remaining, policy='estimated')` — 'commit' or 'ask' for one step with `remaining` steps after it.

### `evaluate_sequential(gate, episodes, n_boot=1000, seed=0)`

Episode-level policy comparison on held-out episodes.

### `make_latent_episodes(n_episodes, n_steps=5, n_candidates=4, seed=0, difficulty=1.0)`

Synthetic latent episodes. difficulty scales the gold advantage: higher difficulty = smaller advantage = more errors.

### `latent_to_episodes(latent, contamination=0.6)`

Logged episodes as an always-commit system would record them: scores at each step reflect contamination from earlier wrong top picks. This is calibration material, not policy evaluation.

### `simulate_policy(gate, latent, policy, contamination=0.6, seed=0)`

Run one policy interactively over latent episodes.

### `compare_policies_simulated(gate, latent, contamination=0.6, n_boot=1000, seed=0)`

Paired simulated comparison: same latent episodes, every policy.

## `shadow`

### `ShadowGate`

Log would-be decisions from a fitted gate; never act on them.

- `observe(self, scores, labels=None, case_id=None)` — Record what the gate would do for this case. Returns the
- `record_outcome(self, gold, case_id=None, index=None)` — Attach the eventual outcome to a logged case.
- `log(self)` — 
- `summary(self)` — Would-be performance versus what actually happened.

## `partial` (partial / low-friction use)

### `triage(cases, labels=None, groups=None, case_ids=None, signal='margin', score_type='logits', limit=None, share=None)`
Rank cases most-uncertain first; no gold needed or used.

### `flag_cases(cases, labels=None, groups=None, case_ids=None, signal='margin', score_type='logits', below=None, share=None)`
Flag-only: attach a flag (caller cut or least-confident share; one required, no default), decide nothing; basis on every row.

### `review_queue(cases, labels=None, groups=None, case_ids=None, signal='margin', score_type='logits', limit=None, share=None, out=None)`
Most uncertain cases (default 50), optionally written via export_review_queue.

### `export_review_queue(rows, path, format=None)`
Write queue rows to CSV/JSONL/markdown (format from suffix).

### `uncertainty_curve(cases, signal='margin', score_type='logits', shares=(0.05, 0.10, 0.20, 0.30, 0.50))`
Threshold-free flag-share cuts + confidence quantiles; no gold.

### `quick_report(source, gold=None, labels=None, groups=None, signal='margin', score_type='logits', cost_ratio=20.0, budget=None, split=0.5, seed=0, n_boot=1000, top_k=None, out=None)`
One call raw scores/path to markdown: full split-fit-evaluate with enough gold, triage report without.

### `wrap_predict(predict, sink=None, labels=None, score_type='logits', signal='margin', flag_below=None, gate=None, strict=False, case_id_prefix='case')`
Drop-in wrapper: returns predict's exact return, logs scores/signals/flag to list/callable/CSV/JSONL.

### `Gate.flag(scores, labels=None, cost_ratio=None, threshold_name=None)`
Flag-only against a fitted threshold; no action taken.
