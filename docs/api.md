# API reference

Sections marked **(labs)** are in the separate package `commit_or_ask_labs`; see [labs/README.md](../labs/README.md).

**No silent prices (0.9.0, breaking):** price parameters below default to `None` and must be passed explicitly, or `illustrative_prices=True` fills the old defaults labelled `illustrative_prices`/`prices_assumed` in outputs. Reliability parameters likewise require declaration or illustrative mode where they price an ask.

Generated from the source signatures and docstrings; see the README, `docs/usage.md` and `labs/docs/sequential.md` for full contracts (validation, loss model, truncation and selection-bias caveats). Constructors are listed with their parameters.

## `adapters`

### `cost_worksheet(wrong_commit_minutes, ask_minutes, gate=None, cases=None, gold=None, ratios=None, answer_reliability=None, illustrative_prices=False)`

Translate minutes into a cost ratio, with sensitivity.

### `from_dataframe(frame, case='case_id', candidate='candidate', score='score', gold='gold', group='group')`

Adapt a long-format table: one row per candidate. Result carries `.case_ids`.

### `from_jsonl(source, warn_truncation=True)`

Adapt JSON-lines logs, one case per line. `case_id`/`id` carried on `.case_ids`.

### `from_predict_proba(estimator, X, labels=None, gold=None, groups=None, case_ids=None)`

Adapt a scikit-learn-style estimator, duck-typed.

### `from_topk(topk_cases, gold=None, groups=None, warn_truncation=True, complete=False, case_ids=None)`

Adapt top-k logs: per case, (label, score) pairs. `complete=True` suppresses the truncation warning for complete candidate lists.

### `grouped_split(cases, gold, groups, calibration_share=0.5, seed=0, labels=None, case_ids=None)`

Split calibration/test by whole groups: no group leakage. Result names `calibration_groups`/`test_groups`; group is the split unit, not a reporting stratum.

### `rank_label_next(gate, cases, labels=None, limit=None)`

Rank unlabelled cases by calibration information value.

## `cli`

### `main(argv=None)`

CLI entry point: evaluate/report/triage/curve on logged scores.

## `compare`

### `compare_signals(calibration_cases, calibration_gold, test_cases, test_gold, cost_ratio=None, score_type='logits', answer_reliability=None, custom_signals=None, n_boot=1000, seed=0, illustrative_prices=False)`

Compare margin / top1 / entropy (+ custom) on held-out data. Intervals are bootstrap percentile; at 2,000+ test cases delta_L/advantage use aggregated bootstrap resampling and AUROC uses the DeLong variance (DeLong, DeLong & Clarke-Pearson, 1988) (`auroc_ci_method` per signal says which).

## `gate`

### `KNOWN_WRONG`

Gold sentinel (`"wrong"`): the top pick is known wrong but the correct candidate is unknown (or not among the logged candidates). Counted as a wrong commit if committed. Statistically valid wherever only top-choice correctness matters -- threshold fitting, delta_L, AUROC, risk coverage, group and shift reports; it cannot say which candidate should have won, and it is skipped by the inverted-scores check. `None` gold means unknown and is excluded.

### `Decision(action: str, choice: object = None, confidence: object = None, threshold: object = None, label: object = None, reason: object = None, price: object = None, guarantee: object = None, provenance: dict = <factory>, case_id: object = None, route: object = None, signal: object = None, group: object = None, question: object = None, caveat: object = None, expected_losses: object = None, detail: dict = <factory>) -> None`

Result of Gate.decide: action, top choice, confidence, threshold.


### `EscalationGate(signal='margin', cost_ratio=None, ask_price=None, escalate_price=None, score_type='logits', answer_reliability=None, escalate_reliability=None, top_k=None, ask_capacity=None, escalate_capacity=None, illustrative_prices=False)`

Three actions instead of two: commit / ask / escalate. Uncapped, constant tier losses mean the effectively cheaper tier (price + (1−reliability)×cost_ratio) dominates the other and the gate is two-action; a capacity on the cheaper tier (`ask_capacity`/`escalate_capacity`, max share of calibration cases routed there) makes all three actions real when it binds.

- `decide(self, scores, labels=None)` — Commit, ask, or escalate for one case.
- `evaluate(self, cases, gold)` — Loss and action rates on held-out cases, per 100 too; includes `dominated_tier` (None when a cheaper-tier capacity makes the expensive tier reachable), degeneracy note, capacities and `capacity_exceeded` per tier.
- `fit(self, cases, gold, top_k=None)` — Exact loss-minimising ask/escalate thresholds subject to capacities; warns when a tier is dominated or a capacity does not bind on calibration. `dominated_tier`, `fit_rates`, `capacity_binding`, `effective_ask_price`, `effective_escalate_price` attributes.

### `Gate(signal='margin', cost_ratio=None, score_type='logits', answer_reliability=None, top_k=None, illustrative_prices=False)`

A threshold on one uncertainty signal, priced by decision loss.

- `clarify(self, scores, labels=None)` — The question to ask for this case: top two candidates.
- `decide(self, scores, labels=None, cost_ratio=None, threshold_name=None)` — Commit or ask for one case; returns a Decision.
- `threshold_for(self, cost_ratio)` — The cheapest cutoff at any price, including prices not passed to `fit()`. `decide(..., error_cost=, ask_cost=)` uses it, so the cutoff follows the price of each case.
- `decide_many(self, cases, labels=None, cost_ratio=None, threshold_name=None)` — Commit or ask for each case; labels flat-shared or per-case.
- `fit(self, cases, gold, cost_ratios=None, ask_budget=None, selective_risk_ceiling=None, wrong_commit_ceiling=None, top_k=None)` — Pick thresholds on calibration cases. Three doors in:
- `flag(self, scores, labels=None, cost_ratio=None, threshold_name=None)` — Flag-only mode: would this case ask? Change nothing.

### `AdapterResult(cases, gold, labels, groups, case_ids=None)`

Adapter return value: unpacks as `(cases, gold, labels, groups)` and carries `.case_ids` (plus `.cases`/`.gold`/`.labels`/`.groups`).

### `apply_temperature(cases, temperature)`

Divide every score by temperature; returns new score lists.

### `auroc(gate, cases, gold)`

Does low confidence predict a wrong top candidate? Rank-based, O(n log n).

### `check_scores(cases, gold=None, score_type='logits', signal='margin', top_k=None)`

Look for score problems that would silently corrupt the gate. Saturation triggers on score range or margin share (>=10% of margins > 0.99); `score_type='scores'` skips probabilities/saturation warnings.

### `clarification_question(scores, labels=None, score_type='logits')`

The question to ask when the gate says ask: top two candidates.

### `confidence(scores, signal='margin', score_type='logits')`

One number where larger always means 'safer to commit'.

### `evaluate(gate, cases, gold, cost_ratios=None, groups=None, n_boot=1000, seed=0, answer_reliability=None, threshold_names=None, reliability_sensitivity=(1.0, 0.9, 0.8), error_costs=None, ask_costs=None, illustrative_prices=False)`

Evaluate a fitted gate on held-out test cases. Rows flag always-ask/always-commit degeneracy; `reliability_sensitivity` re-prices the primary door at the given answer reliabilities (None disables).

### `group_report(gate, cases, gold, groups, cost_ratio=None, threshold_name=None, answer_reliability=None)`

Ask rate, wrong commits and delta_L separately per group.

### `n_for_selective_risk(risk=0.02, half_width=0.01, coverage=0.85, z=1.96)`

Cases needed to estimate selective risk to +/- half_width.

### `n_for_wrong_commit_reduction(p_before=0.06, p_after=0.03, alpha=0.05, power=0.8)`

Cases per arm to detect a wrong-commit rate drop, unpaired.

### `fit_temperature(cases, gold, temperatures=None)`

Fit a softmax temperature on calibration cases by NLL (grid, extended past a boundary optimum, + golden-section refinement). Input type: `cases` are score lists treated as **logits** (divided by T, then softmax); if your scores are probabilities, pass log-probabilities, not the probabilities themselves. `gold` is the correct candidate index per case. Returns temperature, NLL, NLL at T=1, counts, `at_grid_boundary`. Calibration/legibility fix: verified held-out NLL/ECE benefit on four real sources, no demonstrated delta_L benefit (price door can worsen) -- re-check after scaling. Method: Guo et al. (2017); see `citation.md`.

### `read_logged_scores(path)`

Read logged candidate scores from a CSV file. Result carries `.case_ids`.

### `model_check(cases, gold, cost_ratio=None, answer_reliability=None, signal='margin', score_type='logits', groups=None, folds=5, seed=0, illustrative_prices=False)`

Is this model good enough to act alone on this task? Compares the best cutoff with always asking on held-out cases. Returns `verdict` (`act_above_cutoff`, `keep_asking`, `not_enough_data`), `weak_spot`, `reason` and costs per case. See [model-check.md](model-check.md).

### `risk_coverage(gate, cases, gold)`

Selective risk at every coverage level, most confident first.

### `shift_check(gate, calibration_cases, calibration_gold, new_cases, new_gold, cost_ratio=None, n_boot=1000, seed=0)`

Has the frozen threshold gone stale on a new batch?

### `signals(scores, score_type='logits')`

Uncertainty signals for one case, plus the top candidate. `score_type='scores'`: raw margin/top1 for similarities/raw scores.

### `write_logged_scores(cases, gold, labels, path, top_k=None, groups=None, case_ids=None)`

Write logged scores (CSV, or JSONL by suffix) round-tripping `read_logged_scores`, including top-k known-wrong encoding.

### `to_probabilities(scores, score_type='logits')`

Turn raw candidate scores into probabilities that sum to 1.

## `report`

### `build_report(gate, test_cases, test_gold, cost_ratios=None, groups=None, threshold_names=None, shift=None, title='Commit-or-ask report', n_boot=1000, seed=0, context=None, reliability_sensitivity=(1.0, 0.9, 0.8), illustrative_prices=False)`

Evaluate a fitted gate and render the markdown one-pager.

### `markdown_report(result, curve=None, groups=None, shift=None, title='Commit-or-ask report', sample_size_note=True, context=None, illustrative_prices=False)`

Render an evaluate() result as a markdown one-pager. `context`: string (one block) or list of strings (lines). States bootstrap unit/n_groups, degenerate doors, reliability sensitivity, per-group price; adaptive threshold precision.

## `sequential` (labs)

### `Episode(steps: list, episode_id: object = None) -> None`

A sequence of Steps forming one multi-step episode.


### `SequentialGate(signal='margin', cost_ratio=None, propagation=0.5, answer_reliability=None, score_type='logits', top_k=None, damage_estimator='adjusted_cumulative', illustrative_prices=False)`

Budget-allocated thresholds across episode steps.

- `decide_step(self, scores, remaining, policy='estimated_error', allow_weak_damage=False)` — error-only default (2026-12-30); `policy='estimated'` (damage term) refuses unless measured calibration damage >= `DAMAGE_PREREQUISITE` (0.25), `fit_info['recommended_policy']` says which calibration earned — 'commit' or 'ask' for one step with `remaining` steps after it.
- `fit(self, episodes, ask_budget=0.15, top_k=None)` — Fit all policies to ask_budget on calibration episodes. Refit clears previous thresholds/weights first; a failed fit leaves the gate unfitted.
- `threshold(self, policy, remaining)` — Confidence threshold for policy at steps-remaining bucket.

### `Step(scores: list, gold: object = None, labels: list = None) -> None`

One episode step: candidate scores, gold (index/"wrong"/None), labels.


### `compare_policies_simulated(gate, latent, contamination=0.6, n_boot=1000, seed=0)`

Paired simulated comparison: same latent episodes, every policy.

### `evaluate_sequential(gate, episodes, n_boot=1000, seed=0)`

Episode-level policy comparison on held-out episodes.

### `latent_to_episodes(latent, contamination=0.6)`

Logged episodes as an always-commit system would record them: scores at each step reflect contamination from earlier wrong top picks. This is calibration material, not policy evaluation.

### `make_episode(step_scores, golds=None, labels=None, episode_id=None)`

Build an Episode from per-step score lists (+ gold per step).

### `make_latent_episodes(n_episodes, n_steps=5, n_candidates=4, seed=0, difficulty=1.0)`

Synthetic latent episodes. difficulty scales the gold advantage: higher difficulty = smaller advantage = more errors. n_episodes, n_steps must be >= 1, n_candidates >= 2, difficulty finite and positive; empty simulations are errors, not empty results.

### `simulate_policy(gate, latent, policy, contamination=0.6, seed=0)`

Run one policy interactively over latent episodes.

## `shadow`

### `ShadowGate(gate, cost_ratio=None, threshold_name=None, illustrative_prices=False)`

Log would-be decisions from a fitted gate; never act on them.

- `observe(self, scores, labels=None, case_id=None)` — Record what the gate would do for this case. Returns the would-be Decision; the caller decides whether to ignore it (shadow mode) — this class never acts.
- `log` (property) — Deep copy of the log; mutating it cannot corrupt state.
- `record_outcome(self, gold, case_id=None, index=None)` — Attach the eventual outcome to a logged case.
- `summary(self)` — Would-be performance versus what actually happened.

## `partial`

Labels in this module (and `decide_many`/`rank_label_next`/`grouped_split`): flat shared list broadcast to every case, or per-case label lists; errors name both shapes.

### `export_review_queue(rows, path, format=None)`

Write triage/review rows to CSV, JSONL, or markdown.

### `flag_cases(cases, labels=None, groups=None, case_ids=None, signal='margin', score_type='logits', below=None, share=None, contexts=None)`

Attach a confidence flag to every case; decide nothing.

### `quick_report(source, gold=None, labels=None, groups=None, signal='margin', score_type='logits', cost_ratio=None, budget=None, split=0.5, seed=0, n_boot=1000, top_k=None, out=None, case_ids=None, contexts=None, illustrative_prices=False, answer_reliability=None)`

One call from raw scores to a markdown report. Flat labels broadcast and validated; grouped split warns and names groups per side.

### `review_queue(cases, labels=None, groups=None, case_ids=None, signal='margin', score_type='logits', limit=None, share=None, out=None, audit=0, seed=0, contexts=None, order='uncertainty', error_costs=None, ask_cost=None, cost_ratio=None, illustrative_prices=False)`

The most uncertain cases, ready for a human to work through.

### `triage(cases, labels=None, groups=None, case_ids=None, signal='margin', score_type='logits', limit=None, share=None, contexts=None)`

Rank cases most-uncertain first. No gold needed, none used.

### `uncertainty_curve(cases, signal='margin', score_type='logits', shares=(0.05, 0.1, 0.2, 0.3, 0.5))`

What flagging each share of cases would mean, threshold-free.

### `wrap_predict(predict, sink=None, labels=None, score_type='logits', signal='margin', flag_below=None, gate=None, strict=False, case_id_prefix='case', keep_records=True)`

Wrap a predict function: log scores, change nothing.

### `Gate.flag(self, scores, labels=None, cost_ratio=None, threshold_name=None)`

Flag-only against a fitted threshold; no action taken.

## `scorefree` (labs)

### `agreement_signal(samples)`

Agreement summary for one case's repeated labels: plurality,
runner-up, agreement_rate, margin, counts. Stability, not a
calibrated probability.

### `from_agreement(samples_per_case, gold=None, labels=None, groups=None, case_ids=None, candidate='plurality')`

Vote counts -> gate-ready cases (AdapterResult). `candidate='first'`
gates the original answer (binary match share; use
`Gate(score_type='scores', signal='margin', cost_ratio=20, answer_reliability=1.0)`). Warns when every
case is unanimous.

### `BlackBoxSampler(predict, n_samples=5, perturb=None, seed=0, cache=True, cache_key=None, call_cost_in_asks=None, illustrative_prices=False)`

Omitting `call_cost_in_asks` raises (no silent prices); pass `0` explicitly to declare gross-only figures, or `illustrative_prices=True` for labelled assumed-free. See `docs/reliability.md`.

Resample a label-only predict function; price the extra calls.

- `sample(self, x)` — SampleResult: plurality label, samples,
  counts, agreement_rate, margin, first_label,
  agreement_with_first, n_calls/extra_calls, cached,
  resample_cost_asks.
- `sample_many(self, inputs, gold=None, labels=None, groups=None, case_ids=None, candidate='plurality')` — (AdapterResult, [SampleResult]).
- `decide(self, x, gate, labels=None, candidate='plurality', **decide_kwargs)` — (Decision, SampleResult).
- `cost_summary(self)` — calls made and resampling cost in ask units.
- `clear_cache(self)` — drop cached samples (system changed).

### `SampleResult(label: object, samples: list, counts: dict, agreement_rate: float, margin: float, runner_up: object = None, first_label: object = None, agreement_with_first: float = 0.0, n_calls: int = 0, extra_calls: int = 0, cached: bool = False, resample_cost_asks: float = 0.0, prices_assumed: dict = <factory>, basis: str = 'agreement across black-box samples; stability, not a calibrated probability') -> None`

One case sampled through a black-box predict function.

### `net_delta_l(delta_l, n_samples, call_cost_in_asks)`

Gross delta_L minus the resampling cost that bought it.

### `text_signals(text)`

Weak output-only signals (length/hedging), labelled weak;
suspicion ranking only, measured near chance.

## `perturb` (labs)

### `make_perturbation(strength, kind='mixed')`

Seeded text perturbation `perturb(x, rng, i)` for
`BlackBoxSampler(perturb=...)`. Strength in [0, 1], 0 = identity.
Kinds: `mixed` (staged ladder), `surface`, `stopword_drop`,
`synonym`, `word_dropout`, `word_swap`, `char_typo`,
`truncation`, `none` (`PERTURBATION_KINDS`, `STRENGTH_LADDER`,
`perturbation_levels()`). Never returns empty text for non-empty
input; non-string input raises TypeError with non-text guidance.

### `calibrate_perturbation(predict, inputs, gold, strengths=(0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8), kind='mixed', n_samples=5, seed=0, ask_budget=0.1, cost_ratio=None, call_cost_in_asks=None, answer_reliability=None, max_unanimous=0.9, min_auroc=0.6, max_flip_rate=0.5, max_accuracy_drop=0.2, perturb_for_strength=None, illustrative_prices=False)`

Run the strength ladder on labelled cases through a deterministic
label-only `predict`. Per strength: agreement distribution,
unanimous rate, flip rate, AUROC of disagreement vs original
error, perturbed accuracy/drop, split-half budget-door gate
delta_L gross and net. Recommendation = weakest strength meeting
all criteria, or `no_signal_floor` classified
all_too_weak / auroc_never_reaches / signal_only_destructive /
insufficient_labels. `perturb_for_strength` (strength -> perturb)
covers non-text modalities. Guide: `labs/docs/perturbation.md`.

### `markdown_perturbation_report(report)`

Markdown table + recommendation from `calibrate_perturbation`.

## `setvalued` (labs)

### `SetGate(signal='coverage', cost_ratio=None, loss='missing', score_type='logits', answer_reliability=None, k=None, illustrative_prices=False)`

Priced threshold on one set signal for set commits (top-k,
multi-label, plan). Loss modes: `missing` / `any_false` /
`exact` / `exact_ordered` (declared, binary per case). Signals:
`coverage` (default, mass in set), `set_margin` (weakest member
minus strongest excluded; inverts on saturated probability
scales), `weakest`, `mean_member` (= coverage/k on probability
scales at fixed k). `k` is the default top-k for plain score
lists.

- `fit(self, cases, gold_sets=None, labels=None, k=None, committed_sets=None, cost_ratios=None, ask_budget=None)` — Price door (cost_ratios grid) + budget door (`ask_budget=0.10` stored as `ask_budget=0.1`); warns on degenerate price doors and on a signal ranking wrong sets backwards on calibration (AUROC < 0.5, in `fit_info["calibration_auroc"]`).
- `decide(self, case, committed=None, labels=None, k=None, cost_ratio=None, threshold_name=None)` — SetDecision: action, committed indices/labels in order, confidence, threshold, weakest member, strongest excluded, boundary question, all signals.
- `decide_many(...)` / `flag(...)` — batch decisions; flag-only dict against the fitted threshold, no action taken.

### `SetCase(scores: list, committed: tuple, gold: object = None, labels: list = None, case_id: object = None, group: object = None) -> None`

One set case. `committed`/`gold` are indices or (with labels)
labels; gold may be a single member, `None` (unknown), or
`KNOWN_WRONG`. Gold outside the candidate labels collapses to
known-wrong.

### `from_ranked_sets(cases, gold_sets=None, labels=None, k=None, committed_sets=None, groups=None, case_ids=None)`

Ranked scores + gold sets -> `list[SetCase]`. Committed set is
`committed_sets[i]` (ordered) or top-k by score (k required,
capped at candidate count). Warns when gold collapses to
known-wrong.

### `set_signals(scores, committed=None, k=None, labels=None, score_type='logits')`

All set signals for one case: set_margin, weakest, coverage,
outside_mass, mean_member, boundary members, has_excluded.

### `set_is_wrong(committed, gold, loss='missing')`

Wrong-set predicate under the declared loss mode; `None` gold
returns `None`, `KNOWN_WRONG` returns True.

### `evaluate_setvalued(gate, cases, gold_sets=None, labels=None, k=None, committed_sets=None, cost_ratios=None, threshold_names=None, groups=None, n_boot=1000, seed=0, answer_reliability=None, reliability_sensitivity=(1.0, 0.9, 0.8))`

Held-out delta_L vs always-commit and vs random gate at the
matched ask rate, both with bootstrap CIs; asks/wrong sets per
100, AUROC, set diagnostics (mean missing gold / false members /
exact-set rate), reliability sensitivity rows.

### `triage_setvalued(cases, labels=None, k=None, committed_sets=None, signal='coverage', score_type='logits', limit=None, share=None, case_ids=None, groups=None, contexts=None)`

Rank committed sets most-uncertain first, no gold; rows name the
set, weakest member, strongest excluded and boundary question.
Ranking only, not a wrong-set probability.

## Conflicting, stale, gamed doors (labs)

### `fuse_sources(sources, weights=None, fusion='mean_prob', score_types=None, calibration_gold=None)`
Fuse >=2 sources over same cases/candidates (mean_prob/geometric/rank/primary) -> FusionResult(cases, disagreement, source_choices, warnings). `apply_disagreement(cases, disagreement, strength=1.0)` shrinks toward uniform for Gate/evaluate/triage. `disagreement_report(fused, gold=None, bins=5)` error by disagreement bin; warns when disagreement anti-predicts error on labelled data. `earned_penalty(calibration, gold=None, strength=1.0, mode='triage_only', min_auroc=0.55, min_subset=30)` -> EarnedPenalty: verdict apply only if calibration dissent predicts error (AUROC >= min_auroc, disagree error above agree, >= min_subset known-gold per subset), else abstain at effective strength 0 (`apply()` returns fused cases unchanged); `mode='triage_only'` forces strength 0. Also `FusionResult.earned_penalty(gold, ...)`. `disagreement_triage(fused, limit=None, share=None, min_disagreement=None, case_ids=None)` ranks conflict for review, changes no scores/decisions. `reliability_weights(calibration, gold=None)` -> ReliabilityWeights (Laplace-smoothed calibration-accuracy weights; or `fuse_sources(weights='reliability', calibration_gold=...)`, reuse `result.weights` on test). Measured: earned retained BANKING77, abstained FEVER, null AG News/HotpotQA; reliability not demonstrated. Guide: `labs/docs/multisource.md`.

### `age_report(cases, gold, ages, bins=5, ...)` / `stale_triage(...)` / `decay_weight(age, half_life)` / `markdown_age_report(report)`
Age-binned error/margin/overconfidence + per-bin recalibration when gold suffices; staleness x uncertainty ranking. Guide: `labs/docs/staleness.md`.

### `drift_diagnosis(reference_cases, reference_gold, recent_cases, recent_gold, ...)` / `recalibration_plan(...)`
Labelled calibration period vs labelled recent audit window: error difference (Newcombe 95% CI), stale-threshold ask rate, cross-fitted recalibration benefit (reported, never a trigger); recommends recalibrate only on a material level shift or broken budget door, monitor otherwise, abstains below 200 recent known-gold. `recalibration_plan` adds a learning-curve + analytic-floor estimate of recent labels needed to refit (`sufficient_n`, schedule, shortfall). Measured: monitored on all three real time splits (conservative as frozen). Guide: `labs/docs/staleness.md`.

### `age_gradient_test(cases, gold, ages, half_life, ...)`
Reports whether error rises with age inside one labelled window (enough known-gold/errors, age spread, gradient >= 0.02, permutation-tested benefit), with every failed condition named. Age weighting itself was removed in 0.11.

### `period_shift_alarm(reference_cases, current_cases, ...)`
Unlabelled period-shift alarm from the score distribution (margin KS, ask-rate difference at the reference threshold; label-mix TV reported, never a trigger): alarm / watch / no_alarm, abstains below 100 cases a side. Measured: alarm arXiv/Reuters, watch-only miss on Amazon where error rose; no alarm never means no drift.

### `anomaly_flags(cases, labels=None, reference_cases=None, ..., small_candidate_policy='auto')` / `triage_anomalies(...)` / `markdown_anomaly_report(result, limit=50)`
Perfect-margin (reference quantile, log space), exact/near-duplicate and repeated-pattern flags with reasons; bounded comparisons. By default near-duplicate/repeated-pattern checks do not run at <= 4 candidates (`SMALL_CANDIDATE_MAX`; per-case eligibility, disabled checks named in `summary["disabled_checks"]` with a warning); exact-duplicate and perfect checks run at every count. `small_candidate_policy='always'` forces them on, `'never'` turns them off everywhere. Detection-only suspicion, never a security claim. Guide: `labs/docs/anomaly.md`.

### `calibrate_anomaly_thresholds(clean_cases, labels=None, score_type='logits', target_rate=0.01, ...)`
Choose near-duplicate cosine / pattern settings on a trusted clean sample so each kind fits half the target near+pattern union rate; returns `parameters` for `anomaly_flags`, measured rates with Wilson interval, and the exact-duplicate floor calibration cannot remove. Recommends re-enabling at <= 4 candidates only when the target is met overall and on >= 100 low-candidate cases; `meets_target=False` (strictest grid point) when no setting fits. In-sample for selection: check the held-out clean flag rate. Measured: held-out 1% target met 3/4 sources, refused on FEVER; controls workload, costs jitter recall where it tightens.

## Action commits and screening (labs)

### `ActionGate(score_type='probabilities', safety_min_top1=None, tier_min_top1=None, cost_matrix=None, default_wrong_cost=None, illustrative_prices=False)` / `ActionCase(...)` / `evaluate_action(cases, gate, n_boot=1000, seed=0)` / `from_action_logs(rows)`
Commit/ask/stop/escalate by expected loss with asymmetric
per-candidate wrong costs, irreversibility tiers
(reversible/costly/irreversible/safety_critical; safety-critical
never auto-commits without a caller-declared `safety_min_top1`
floor met), ask/escalate latency vs deadline, delay pricing,
operator reliability residual, `decide_many(ask_capacity=...)`
rationing. `evaluate_action`: gate vs always-commit (bootstrap
CI), always-ask, random matched intervention, per-tier
breakdown. Not safety-rated; certifies nothing. Guide:
`labs/docs/action.md`.

### `value_of_test(candidate, tau, test_sd=None, test_cost_payoff=None)` / `compare_ask_vs_test(...)` / `select_batch(candidates, tau, budget, ...)` / `evaluate_screening(...)`

Omitting `test_sd`/cost/`expert_reliability` across screening entry points raises (no silent prices); pass `0`/`1.0` explicitly to declare the assumption, or `illustrative_prices=True` for labelled perfect/free. See `docs/reliability.md`.
EVSI of an information-creating test under the declared linear
payoff (accept pays `v-tau`, reject pays 0; `max(v-tau,0)` is
only the oracle-choice payoff whose expectation EVSI prices);
expert label-revealing ask priced beside it;
greedy batch selection by net VoI/cost with group caps and
correlated `shared_sd` adjustment; realised-payoff evaluation
on true-valued pools vs mean/ucb/uncertainty/random/no-test.
Not Bayesian optimisation. Guide: `labs/docs/screening.md`.

### `fit_group_thresholds(cases, gold, groups, ceiling=0.02, signal='margin', score_type='logits', min_group=50)` / `evaluate_group_gate(fit, cases, gold, groups, cost_ratio=None, illustrative_prices=False)`
Per-group least-asking threshold meeting a declared wrong-commit
ceiling on calibration; small groups get overall threshold and
are named. Evaluation: group vs single threshold overall/
worst-group wrong and ask rates, loss, ceiling compliance
held-out. Not a fairness certification. Guide: `labs/docs/groups.md`.

### `ScreeningGate(fn_cost=None, fp_cost=None, ask_cost=None, sensitivity_floor=None, ask_capacity=None, quality_threshold=None, illustrative_prices=False)`
Binary screening: fit two thresholds on calibration
probabilities minimising declared loss subject to floor/capacity;
commit_negative / commit_positive / ask, ungradable mandatory
ask. Infeasibility reported, fitted ask-all. Not a medical
device. Guide: `labs/docs/referral.md`.

## `interop` (labs)

Thin duck-typed adapters for adjacent libraries' outputs; imports none of them. Guide: `labs/docs/interop.md`.

### `from_prediction_sets(sets, labels, scores=None, gold=None, alpha_index=0, cost_ratio=None, case_ids=None, groups=None, illustrative_prices=False)`
Price acting on conformal prediction sets (MAPIE 3-D boolean or crepes binary/label lists): singleton commits, empty/multi asks.

### `from_prediction_intervals(intervals, threshold, estimates=None, gold=None, cost_ratio=None, case_ids=None, illustrative_prices=False)`
Interval wholly one side of the action threshold commits; straddling asks.

### `from_conformal_pvalues(pvalues, labels, gold=None, groups=None, case_ids=None)`
crepes `predict_p` matrix to gate cases (`score_type="scores"`; p-values are not probabilities).

### `apply_calibrator(cases, calibrator, labels=None, gold=None, groups=None, case_ids=None)`
External `transform(confidences)` calibrator (netcal shape) to calibrated probability cases.

### `from_rejection_mask(confidences, rejected, labels=None, choices=None, gold=None, cost_ratio=None, case_ids=None, illustrative_prices=False)`
Price a selective model's existing reject rule against always-commit.

### `drift_verdict(result)`
Normalise alibi-detect/Evidently drift dicts; names recalibration as next step when drifted.

### `active_learning_indices(gate, cases, budget, labels=None)`
Label-next indices (modAL query shape) and a modAL-shaped strategy callable.

### `attach_explanations(rows, explanations, feature_names=None, top=3)`
Attach top SHAP/LIME-style (feature, value) pairs to review rows; never changes decisions.

### `from_evaluation_scores(records, score, gold=None, case_id=None, provenance=None)`
LLM-judge score rows (Ragas/TruLens) to accept/reject cases; judge score is not P(correct) until calibrated.

## `cascade` / `regression` / `pacing` (labs)

Guide: `labs/docs/cascade-regression-pacing.md`.

### `CascadeGate(signal="margin", cost_ratio=None, defer_cost=None, cheap_cost=None, score_type="probabilities", cheap_latency=None, expensive_latency=None, latency_price=None, latency_budget=None, illustrative_prices=False)`
`fit(cases)` / `decide(case)` / `decide_many(cases)`; cases are `CascadeCase(cheap_scores, expensive_scores, gold, ...)`.
### `evaluate_cascade(gate, cases, gold=None, n_boot=1000, seed=0)`
Loss vs always-cheap / always-expensive / random-matched, bootstrap CIs.
### `from_deferral_scores(defer_scores, cheap_scores=None, expensive_scores=None, gold=None, case_ids=None)`
Learning-to-defer score adapter; scores outside [0,1] error.
### `RegressionGate(ask_cost=None, over_cost=None, under_cost=None, signal="width", illustrative_prices=False)`
`fit(cases, ask_budget=None)` price or budget door; `decide`/`decide_many`; `RegressionCase(prediction, lower, upper, actual)`.
### `evaluate_regression(gate, cases, actual=None, n_boot=1000, seed=0)`
Asymmetric loss vs always-commit/ask/random-matched, selective MAE.
### `pacing_plan(arrivals, budget, strategy="proportional")` (equal|proportional; reserve removed 2026-12-30, worse than proportional on both real sources) / `evaluate_pacing(cases, budget, cost_ratio=None, ...)`
Offline budget allocation; comparison vs front-loaded and oracle-global.

## `assurance`

Guide: `docs/assurance.md`.

### `certified_threshold(cases, gold, alpha=0.02, delta=0.1, metric='selective_risk', signal='margin', score_type='logits', thresholds=None, correction='auto')`
Learn-then-Test style certified ceiling: pre-specified grid, exact binomial p-values, fixed-sequence (wrong-commit) / Holm (selective risk), cheapest-ask certified threshold, named high-probability guarantee, insurance extra ask rate; nothing-certified fallback. Total priced loss refused (non-monotone).
### `crc_threshold(cases, gold, alpha=0.01, metric='wrong_commit_rate', signal='margin', score_type='logits', thresholds=None)`
Conformal-risk-control expectation ceiling for the monotone wrong-commit loss only; selective risk refused (ratio).
### `recalibrate(probs, gold, methods=('identity', 'platt', 'beta', 'isotonic'), n_folds=5, seed=0, min_improvement=0.0001)`
Do-no-harm recalibrator race against identity by cross-validated log-loss; winner refit on all cases.
### `aurc_report(gate, cases, gold)`
AURC, oracle AURC, excess AURC, random reference, AUROC; tie-averaged.
### `sensitivity_curves(calibration_cases, calibration_gold, test_cases, test_gold, signal='margin', score_type='logits', cost_ratios=None, reliabilities=(1.0, 0.95, 0.9, 0.8, 0.6, 0.4), illustrative_prices=False)`
Refit delta_L grid over cost ratio x answer reliability with interpolated break-even crossings.
### `break_even_prices(gate, cases, gold, cost_ratio=None, threshold_name=None, illustrative_prices=False)`
Exact analytic break-even cost ratio / reliability for a frozen threshold.

## `audit`

Guide: `docs/audit.md`; recipes: `docs/recipes.md`.

### `from_scalar_log(source, score_scale=None)`
Parse one-row-per-case log (`id,score,correct[,route,group,error_cost,ask_cost]`, CSV/JSONL/JSON path, table, or row dicts; aliases accepted). Scores >1 up to 100 read as verbalised percent and normalised, scale reported. Unknown correctness excluded, never counted wrong.
### `audit_scalar_log(source, incumbent_threshold=None, cost_ratio=None, error_cost=None, ask_cost=None, answer_reliability=None, budget=None, split=0.5, seed=0, n_boot=1000, queue_limit=50, assurance_n=50, score_scale=None, min_auroc=None, min_each=30, illustrative_prices=False)`
Offline incumbent-constant audit: calibration/test split (grouped when groups present; in-sample labelled under 40 known rows), discrimination earned/abstain verdict, priced threshold vs incumbent/always-commit/always-ask/random-matched held-out with paired bootstrap CI, expected-loss queue, assurance sample, recommendation (refusal when discrimination abstains). CLI: `commit-or-ask audit log.csv --incumbent 0.75 --cost-ratio 20 --answer-reliability 1 [--queue-out q.csv] [--decision-record record.md]`.
### `expected_loss_queue(rows, calibration_rows=None, limit=50, cost_ratio=None, error_cost=None, ask_cost=None, answer_reliability=None, threshold=None, illustrative_prices=False)`
Order review candidates by expected loss avoided `p_error_est * error_cost - ask_loss`; p_error binned empirically from calibration rows, else uncalibrated `1 - score` proxy labelled per row. `review_queue(..., order="expected_loss", error_costs=...)` is the candidate-score version.
### `assurance_sample(rows, threshold, n=50, seed=0)`
Seeded random sample of the committed band; overturn rate with Wilson interval, within/exceeds/inconclusive verdict vs alpha, score-quartile breakdown. Unknown outcomes excluded and counted.
### `markdown_audit_report(result, title='Threshold audit')`
Audit one-pager; governance decision record from an audit result or a fitted Gate.
### `from_label_scores(output, gold=None, groups=None, case_ids=None, classes=None, warn_truncation=True, complete=False)` / `from_proba(proba, classes=None, gold=None, groups=None, case_ids=None)` (adapters)
Hugging Face label/score shapes duck-typed: label/score dicts, dataclass-like objects, `{labels, scores}`, `{label: score}`, pair lists; single-case pipeline output detected. Bare vectors require `classes=`; collapsed `(label, confidence)` warns only top1 is honest; top-1-only refused.

## `teams` (labs)

Guide: `labs/docs/teams.md`; validation `experiments/teams-2026-12-30/`.

### `ask_rate_report(decisions, ask_actions=('ask', 'review', 'escalate', 'intervene', 'test'), gold_key='correct')`
Ask rate, asks/100, errors avoided per 100 asks and wrong-commit rate when gold present (None without).

### `inspection_band(scrap_cost, escape_cost, review_minutes, inspector_minute_cost, review_reliability=None, illustrative_prices=False)`
p_defect pass/review and review/reject crossings; `band_exists` False when review cannot pay.

### `inspection_decisions(rows, scrap_cost, escape_cost, review_minutes, inspector_minute_cost, category_costs=None, review_reliability=None, capacity_minutes=None, illustrative_prices=False)`
PASS/REVIEW/REJECT per row (`p_defect`, optional `category`, per-row minutes); capacity cap downgrades lowest saving/minute reviews, flagged.

### `evaluate_inspection(rows, scrap_cost, escape_cost, review_minutes, inspector_minute_cost, category_costs=None, review_reliability=None, capacity_minutes=None, incumbent=(0.5, 0.5), n_boot=1000, seed=0, illustrative_prices=False)`
Realised loss/part priced vs incumbent/always arms, paired bootstrap CI.

### `from_pred_sigma(rows, tau, direction='above')`
pred+sigma -> p_pass (normal predictive, stated); validity earned/abstain (AUROC >= 0.55 and ECE <= 0.10).

### `materials_decisions(rows, tau, false_commit_cost, missed_cost, test_cost, direction='above', test_budget=None, test_reliability=None, illustrative_prices=False)`
Commit/test/reject priced; `test_reliability` required (1.0 declares exact test, illustrative fills 1.0 labelled).

### `QueuePolicy(budget_minutes, audit_share=0.1, seed=0, review_reliability=None, illustrative_prices=False)`
Expected loss per reviewer minute under a hard minute cap; audit slice reserved and separated.

### `intervention_budget(rows, minute_budget, minute_cost, failure_cost, uplift=None, illustrative_prices=False)`
Greedy net-benefit-per-minute selection under cap; unpaid interventions refused; safety stops unpriced.

### `candidate_log_rows(cases, labels=None, case_ids=None, gold=None, groups=None)`
Per-candidate log schema, CSV/JSONL roundtrip (rank order), detection grouping with non-exclusivity caveat.

### `translate_threshold(value, semantics)`
Guarantee boundary per semantics; confidence cut returns implied max error:ask price ratio.

## `spine`

One case, one decision, one queue underneath the doors; see [spine.md](spine.md).

### `Case(id: object = None, candidates: tuple = (), scores: tuple = (), gold: object = None, group: object = None, error_cost: object = None, ask_cost: object = None, route: object = None, score_type: object = None, metadata: dict = <factory>) -> None`

One case in the one schema every door can read.

### `Decision(action: str, choice: object = None, confidence: object = None, threshold: object = None, label: object = None, reason: object = None, price: object = None, guarantee: object = None, provenance: dict = <factory>, case_id: object = None, route: object = None, signal: object = None, group: object = None, question: object = None, caveat: object = None, expected_losses: object = None, detail: dict = <factory>) -> None`

The one decision record every door returns or wraps.

### `EarnedBar(statistic_name: str = 'auroc', min_statistic: float = 0.55, min_each: int = 30, max_ece: object = None) -> None`

One earned-or-abstain bar, every knob named.

### `as_decision(action, *, choice=None, confidence=None, threshold=None, label=None, reason=None, price=None, guarantee=None, door=None, case_id=None, signal=None, group=None, question=None, caveat=None, expected_losses=None, detail=None, **provenance)`

Wrap a door's native result fields in the one Decision.

### `best_threshold(confidences, correct, error_costs=None, ask_costs=None, answer_reliability=None, illustrative_prices=False)`

Loss-minimising threshold from threshold_sweep.

### `calibration_race(probs, gold, methods=None, n_folds=5, seed=0, min_improvement=0.0001)`

The one recalibrator race: identity/Platt/beta/isotonic

### `case_from_row(row, route=None)`

One log row (dict) -> Case, across the existing shapes.

### `cases_from_adapter_result(result, route=None)`

AdapterResult (cases, gold, labels, groups, .case_ids)

### `cases_from_candidate_log(source, route=None)`

Candidate-log rows/path (teams schema) -> list[Case],

### `cases_from_rows(rows, route=None)`

Existing log rows -> list[Case] (see case_from_row).

### `cases_to_arrays(cases)`

list[Case] -> (score lists, gold, labels, groups, ids),

### `earned_verdict(statistic, bar=None, n_correct=None, n_wrong=None, ece=None)`

Earned or abstain, with the reason named.

### `gate_from_dict(data)`

gate_to_dict output (or its JSON) -> fitted Gate.

### `gate_from_json(text)`



### `gate_to_dict(gate)`

Fitted Gate -> plain JSON-able dict.

### `gate_to_json(gate, **kwargs)`



### `priced_queue(rows, capacity_minutes=None, capacity_cases=None, audit_share=0.1, seed=0, review_reliability=None, default_minutes=None, return_unused_audit=True, illustrative_prices=False)`

The one queue: expected loss avoided per reviewer minute.

### `threshold_sweep(confidences, correct, error_costs=None, ask_costs=None, answer_reliability=None, illustrative_prices=False, _door='threshold_sweep')`

The one priced threshold sweep, per-case costs included.

## `outer` (labs)

Before/after the decision moment; see [outer-ring.md](../labs/docs/outer-ring.md).

### `LiveMonitor(calibration_cases, threshold, alpha=0.01, min_batch=50, window=500, cusum_delta=0.05, cusum_threshold=5.0)`
Watch ask rate, committed error, confidence KS and CUSUM vs calibration; `observe(batch)`, `recalibrate(recent, ...)`, `to_dict`/`from_dict`.

### `design_ask(case, question_costs=None, reliabilities=None, error_cost=None, shapes=..., k=3, illustrative_prices=False)`
Cheapest resolving question shape, exact expected loss; commit competes.

### `Expert(name, reliability=None, price=None, latency_minutes=0.0, capacity=None, kind='human', default_reliability=None)`
Who can resolve a case: human, model, test. Reliability float or per-group dict.

### `route_to_expert(case, experts, error_cost=None, latency_price_per_minute=None, illustrative_prices=False)`
Lowest expected-loss expert; commit can win.

### `assign_experts(cases, experts, error_cost=None, latency_price_per_minute=None, illustrative_prices=False)`
Capacity-aware greedy batch assignment, gains reported.

### `estimate_expert_reliability(history, z=1.96)`
Measured reliability with Wilson intervals, overall and per group.

### `congestion_price(base_ask_cost, utilisation, slope=None, power=None, illustrative_prices=False)`
Ask price rising with queue utilisation.

### `congestion_priced_queue(rows, capacity_minutes, base_ask_cost=None, slope=None, power=None, illustrative_prices=False)`
Admit by gain/minute under congestion price; shadow price reported.

### `correct_later_decision(case, error_cost=None, ask_cost=None, answer_reliability=None, flag_cost=None, correction_cost=None, correction_success=None, residual_harm=None, illustrative_prices=False)`
Commit vs ask vs act-and-correct, priced per case.

### `evaluate_correct_later(cases, n_boot=1000, seed=0, **prices)`
Realised losses on labelled cases, bootstrap differences vs commit/ask.
