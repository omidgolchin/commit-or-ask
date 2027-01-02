# Changelog

## 0.11.0 — 2027-01-01
- **Fixed: a live decision now follows the price you pass (behaviour
  change).** `Gate.decide(..., error_cost=, ask_cost=)` recorded the
  prices of a case but kept the same cutoff, so a mistake costing 2 and
  one costing 100 got the same answer. The cutoff now moves with the
  price, and `evaluate(error_costs=, ask_costs=)` charges the same
  decisions. New `Gate.threshold_for(cost_ratio)`. Gates saved before
  0.11 keep their old cutoff and warn; refit them. Calls without
  per-case prices are unchanged.
- **New: `model_check` and `commit-or-ask check`** say whether a model is
  good enough to act at all, against always asking. Guide with test
  results: `docs/model-check.md`.
- `--json` on `check` and `audit`, for scripts and coding agents.
- For coding agents: `skills/commit-or-ask/SKILL.md`, `llms.txt`,
  `context7.json` and `docs/for-agents.md`.
- Type hints on the public functions, and a `py.typed` marker.
- Labs: `MissingInfoGate` and `missing_fields`, with public robot
  instructions as the example. Helps when mistakes are dear, not when
  they are cheap (`labs/docs/missing.md`).
- Labs: `commit-or-ask-labs compare` compares act-or-ask rules on one log
  (fitted, checked, always ask, always act, fixed, textbook, limited-risk,
  KnowNo-style, and your own method from a column) and writes a table, a
  chart and a methods paragraph. Costs can be in minutes or money, and
  `--max-asks-per-100` limits how many questions people can answer.
  `recheck-cutoff` says whether a cutoff still holds on a new robot, site
  or model version. `score_log_from_repeats` turns repeated answers into
  a score. Guide with results: `labs/docs/compare.md`.
- Tested on public data: a cutoff moved to another task, and what repairs
  it (`experiments/moving-and-learning-2027-01-01/`).
- The release workflow publishes `commit-or-ask-labs` first, then
  `commit-or-ask`.
- Packaging: the licence is declared in the current format; the old one
  stops building on 2027-02-18. Building from source needs setuptools 77.
- **Side modules moved to `commit-or-ask-labs` (breaking).** The main
  package keeps the gate, evaluation, audit, report, shadow mode,
  adapters, signal comparison and certified limits: 77 public names
  instead of 238. The other 18 modules live in `labs/`. With that
  package installed, old imports from `commit_or_ask` still work with
  a DeprecationWarning until 1.0; submodule imports such as
  `commit_or_ask.sequential` become `commit_or_ask_labs.sequential`.
- **Removed (breaking):** `age_weighted_cases` and
  `gated_age_weighted_cases`, whose removal was announced for 0.8.
  Use `drift_diagnosis` and `recalibration_plan` in labs.
- Release, scope and evidence rules in `AGENTS.md`.
- `evaluate(incumbent_threshold=0.80)`, `build_report(...)` and CLI
  `evaluate`/`report --incumbent 0.80` compare the fitted gate with
  the cutoff you run today: paired difference with an interval.
- `Gate.fit()` warns (`small_calibration_sample`) below 200 labelled
  cases or 20 wrong top picks; `fit_info` gains `n_wrong_top` and
  `small_sample`. No threshold changes.
- New guide `docs/decision-models.md` and `examples/decision_model.py`.
- README cut to one job; the previous README is `docs/full-guide.md`.

## 0.10.0 — 2026-12-31
- **Outer ring** (`outer.py`, guide `docs/outer-ring.md`): the
  five moments before/after the decision, on the spine
  (`Case`/`Decision`, no silent prices). `LiveMonitor` watches
  ask rate, committed-band error, confidence KS and a CUSUM
  against the calibration baseline (ok/watch/alarm/
  recalibrate/insufficient_data) and refits or abstains in
  `recalibrate()`. `design_ask` prices question shapes
  (confirm/choose-top2/topk/all) exactly over the posterior.
  `Expert`/`route_to_expert`/`assign_experts` route to humans,
  models or tests by declared reliability (per group allowed),
  price, priced latency and capacity;
  `estimate_expert_reliability` measures reliability from
  history with Wilson intervals. `congestion_price`/
  `congestion_priced_queue` raise the ask price with queue
  utilisation and report the shadow price of capacity.
  `correct_later_decision`/`evaluate_correct_later` price
  act-now-flag-fix-later beside commit and ask. Synthetic
  validation labelled in
  `experiments/outer-ring-2026-12-31/REPORT.md`; no field
  evidence yet.

## 0.9.0 — 2026-12-31
- **No silent prices (breaking).** Every priced door now requires
  its costs explicitly, or `illustrative_prices=True` (CLI
  `--illustrative-prices`) to use the old defaults labelled as
  assumed (`illustrative_prices`/`prices_assumed`) in every
  verdict, decision and report. Removed invented defaults:
  `cost_ratio=20` (Gate/SetGate/SequentialGate/EscalationGate/
  CascadeGate/compare/groups/pacing/audit/interop/partial/
  perturb/staleness), referral `fn_cost=100, fp_cost=5,
  ask_cost=1`, requirements `wrong_cost=10, ask_cost=1,
  safety_multiplier=2`, regression symmetric `1/1/1`, cascade
  `defer_cost=1`, `ScreenCandidate cost=1`, `ActionCase
  ask_cost=1`, screening perfect/free test and score-free free
  resampling (0.7.0 warn-and-keep is gone; omitting now raises).
  CLI `evaluate`/`report`/`audit` require `--cost-ratio` +
  `--answer-reliability` or `--illustrative-prices`; synthetic
  `demo` defaults to illustrative and labels it. Migration:
  pass your prices, or add `illustrative_prices=True` to keep
  the old numbers with the assumption travelling in the output.
  Reliability that prices an ask (answer/escalate/operator/
  review reliability, uplift) likewise requires declaration or
  illustrative mode; partial per-case prices no longer mix
  numeraires silently.

## 0.8.0 — 2026-12-31
- Coherent spine (`spine.py`, guide `docs/spine.md`): one
  `Case` schema (id/candidates/scores/gold/group/per-case
  costs/route/score_type/metadata) with adapters from scalar
  logs, top-k, AdapterResult and candidate logs; one
  `Decision` type (commit/ask/stop/escalate, reason, price,
  guarantee, provenance) returned by `Gate.decide` and wrapped
  by action/cascade/regression/set-valued decisions
  (`.as_decision()`); one priced `threshold_sweep`/
  `best_threshold` with per-case costs (core Gate fit/evaluate
  accept `error_costs`/`ask_costs`, caller units flagged);
  one `calibration_race`; one `EarnedBar` vocabulary for
  earned-or-abstain verdicts (door defaults unchanged); one
  `priced_queue` (expected loss per reviewer minute, minute/
  case capacity, random-prefix audit slice) underneath the
  partial/audit/teams queues behind existing signatures;
  fitted-gate persistence (`Gate.to_json`/`from_json`,
  thresholds/calibration/costs/version) with shadow-to-live
  recipe. Existing door APIs unchanged; contract tests in
  `tests/test_spine.py`.

## 0.7.0 — 2026-12-30
- Fresh-context checker fixes (2026-12-30): shared bootstrap
  core (`_core.py`: validation + percentile bootstrap helpers;
  `gate` re-exports the names). The per-draw `randrange`
  bootstrap islands in audit/cascade/regression/teams/compare
  now use the shared aggregated/fast bootstrap (multinomial
  type counts at large n, blocked `choices()` below; compare
  AUROC aggregates tie groups at large n). Same bootstrap
  distribution and identical point estimates; seeded CI
  endpoints may move within Monte Carlo error. Duplicate
  Platt apply internals unified in `_core` (the two fits stay
  separate on purpose: smoothed targets vs ridge + monotone
  clamp -- unifying them would change fitted numbers).
- Reliability semantics unified (`docs/reliability.md`): one
  table naming every door's ask loss model (unresolved-wrong,
  residual expected commit loss, flip, perfect-resolution flat
  ask cost, measured-error deferral, information-creating
  test, priced resampling, covered/uplift fractions); module
  docstrings name their model. Screening perfect/free test
  and score-free free resampling are now sentinel defaults:
  omitting `test_sd`/test cost/`expert_reliability`/
  `call_cost_in_asks` warns loudly and keeps the old value
  (non-breaking; requiring them was rejected as breaking for
  a documentation-grade hazard), passing `0`/`1.0` explicitly
  declares the assumption.
- Selective regression abstain hazard: when the signal does
  not earn the gate, `decide()` returns
  `action="abstain_commit"` with `abstained=True`,
  `auto_commit=False`, `signal_verdict` and `reason`
  (semantics unchanged: nothing asked, prediction stands) so
  no caller silently auto-commits on an unearned signal.
  Breaking for code asserting `action == "commit"` on an
  abstained gate -- that assertion was the hazard.
  `evaluate_regression` reports `abstained`.
- README router completeness: cascade / selective regression
  / pacing, assurance, teams and interop rows; `commit-or-ask
  demo` documented; API tiers (core / doors / experimental)
  stated, anomaly demoted to experimental (kept, not deleted;
  age weighting stays deprecated until 0.8).
- Research-team wedges (2026-12-30, field study 2,
  `experiments/teams-2026-12-30/`, guide `docs/teams.md`):
  `teams.py` -- ask-rate metric; inspection PASS/REVIEW/REJECT
  priced band (scrap vs escape vs inspector minute,
  per-category costs, capacity cap, incumbent evaluation);
  materials pred+sigma commit/test/reject with sigma validity
  earned/abstain (AUROC + ECE); embeddable QueuePolicy
  (expected loss per reviewer minute, audit slice separated,
  hard minute cap); intervention-minute budgeting (greedy
  labelled, safety stops unpriced); per-candidate logging
  schema + detection-log adapter; threshold-semantics
  translation (confidence cut -> implied max error:ask price).
  Inspect approver recipe in docs/recipes.md (not live-tested).
  Live crepes adapter test (`tests/test_live_interop.py`,
  optional extra `commit-or-ask[interop]`; verified locally
  crepes 0.9.1, skips unverified when absent; MAPIE/netcal
  live checks still unproven). Validation known-truth
  simulation; tau-bench write-gate accounting only.
- Repo-field-study improvements (2026-12-30,
  `experiments/repo-field-study-2026-12-30/` field study,
  `experiments/repo-field-2026-12-30/` validation, guides
  `docs/audit.md` + `docs/recipes.md`): scalar-log audit
  (`audit.py`: `from_scalar_log`, `audit_scalar_log`,
  `markdown_audit_report`; CLI `commit-or-ask audit
  log.csv --incumbent 0.75`) pricing the incumbent constant
  held-out vs priced/always/random with bootstrap CI,
  discrimination refusal, per-row costs, 0-100 verbalised
  scale; expected-loss queue ordering
  (`expected_loss_queue`, `review_queue(order=
  "expected_loss")`); committed-band assurance sample +
  overturn tracking (`assurance_sample`, `track_overturns`,
  Wilson interval, alpha verdict); HF label/score shim
  (`from_label_scores`, `from_proba` requiring class order,
  collapsed-tuple warning, top-1-only refusal); threshold
  decision-record export; integration recipes (LangGraph/
  FastAPI/Label Studio/Argilla/MAPIE/LLMRouter, docs only).
  Validation: incumbent 0.75/0.80 beaten held-out on
  BANKING77/AG News/FEVER at cost ratio 20 (CIs exclude zero;
  priced gate asks far more); queue ties uncertainty under
  uniform costs, beats it 12.88 vs 3.71 saving/review under
  heterogeneous costs; no-discrimination log abstains;
  Wilson coverage 0.966. No live framework installs tested.
- Assurance bundle (2026-12-30, lit-review first bundle,
  `experiments/assurance-2026-12-30/`, guide
  `docs/assurance.md`): `certified_threshold`
  (Learn-then-Test style: pre-specified grid, exact binomial
  p-values, fixed-sequence/Holm, cheapest-ask certified
  threshold, named high-probability guarantee, insurance
  extra ask rate vs point-estimate ceiling, nothing-certified
  fallback); `crc_threshold` (conformal-risk-control
  expectation ceiling, wrong-commit loss only; selective
  risk and total priced loss refused as ratio/non-monotone);
  `recalibrate`/`apply_recalibrator` (Platt/beta/isotonic
  raced against identity, do-no-harm cross-validated
  log-loss); `aurc_report` (AURC/excess-AURC, tie-averaged);
  `sensitivity_curves` (refit delta_L over cost ratio x
  answer reliability, interpolated break-evens) and
  `break_even_prices` (exact frozen-threshold crossings).
  Validation: guarantee coverage simulation (LTT violation
  3.2% at delta=10%, point ceiling 60.2%; CRC mean true
  rate 0.0096 <= alpha 0.01; selective n=500 certified
  nothing, n=5000 amendment 0 violations) and BANKING77/
  AG News/FEVER (selective alpha=0.02 certified nothing on
  all three -- negative kept; wrong-commit alpha=0.01
  certified all three, held-out inside alpha; recalibrator
  held-out wins AG News/FEVER, BANKING77 CV winner slightly
  worse than identity held-out).

## 0.6.0 — 2026-12-30
- Weak-section narrowings (2026-12-30,
  `experiments/narrowing-2026-12-30/`): sequential damage term
  is an opt-in refusing below measured-damage prerequisite
  (`DAMAGE_PREREQUISITE=0.25`), `decide_step` defaults to
  error-only `estimated_error`, `fit_info` reports
  measured_damage/damage_earned/recommended_policy;
  disagreement penalty defaults to triage-only (`mode="penalty"`
  opt-in, still earned-or-abstain); age weighting deprecated
  (`age_weighted_cases`/`gated_age_weighted_cases`
  DeprecationWarning, drift diagnosis/recalibration is the
  staleness job); selective regression signal-validity
  prerequisite (calibration Spearman(signal, loss) >= 0.10 or
  abstain asking nothing; superconductivity harm removed,
  concrete unchanged); reserve pacing removed (worse than
  proportional on both real sources; weight later arrivals in
  the forecast instead); referral floor insurance price
  reported in `fit_report["insurance_price"]`. New
  `score_discrimination_check` (earned/abstain AUROC verdict +
  most-confident-quartile error; `check_scores` warns
  weak_discrimination, `Gate.fit_info["discrimination"]`) --
  scores can lose discrimination on hard negatives
  (arXiv:2612.42876, abstract-only). Breaking: pacing reserve,
  earned_penalty/decide_step defaults.
- Ranked scenarios (2026-12-26): defer-to-model cascade
  (`cascade.py`, compute-priced deferral, learning-to-defer score
  adapter), selective regression (`regression.py`, asymmetric
  numeric loss, price/budget doors), budget pacing (`pacing.py`,
  offline allocation vs front-loaded/oracle). Validated multi-source
  with negatives documented
  (`experiments/ranked-scenarios-2026-12-26/`).
- Interop adapters (`interop.py`, 2026-12-26): duck-typed,
  zero-import wrappers for adjacent libraries' outputs --
  conformal prediction sets/intervals/p-values (MAPIE/crepes
  shapes), external calibrators (netcal transform), selective
  rejection masks, drift verdicts (Evidently/alibi-detect
  dicts, BSL warning), active-learning label-next indices +
  modAL-shaped strategy, SHAP/LIME explanation pairs on review
  rows, LLM-judge score rows (Ragas/TruLens) with provenance.
  Guarantees stay with the producing library; guide
  docs/interop.md carries the inventory and skip list.
- Docs/literature audit fixes (2026-12-24, PM audit; documentation
  only at the time): README restructured (persona router + table
  of contents, core doors/ΔL/worked example and sequential before
  expansion modes, expansion sections trimmed to short paragraph
  + guide link with runnable snippets for action/requirements/
  groups/referral, every Python snippet verified by execution;
  install section now states git installs carry unreleased code
  and shows pinning a commit). Literature corrections:
  screening payoff stated as linear `v-tau` vs 0 (`max(v-tau,0)`
  is the oracle-choice payoff, not the accept payoff);
  guarantee boundary stated plainly (ceilings/budgets are
  calibration point estimates, no finite-sample guarantee;
  contrasted with Geifman & El-Yaniv SGR, conformal risk control,
  Learn-then-Test, and KnowNo's conditions; set-valued
  `coverage` signal glossed as not conformal coverage); referral
  sensitivity defined as pathway sensitivity, Clopper-Pearson
  bound flagged post-selection (fitting constraint, not
  certification); Ask-to-Act disambiguated (Ramrakhya et al.
  2025 paper title corrected — Ask-to-Act is their task/
  benchmark name); calibration ECE anchor corrected (Guo et al.
  15 bins, ECE 0.046 example), top-label vs full-vector ECE,
  in-sample `fit_calibration` caveat, `fit_temperature` logit
  input type, Platt as logistic regression on `logit(p)`;
  EEMUA 191/ISA-18.2 qualifiers (~6 annunciated alarms/hour/
  operator very likely acceptable in steady operation, ~12
  maximum manageable, alarms are not asks, batch capacity has
  no time window); INCOSE GtWR v4 (2023) + ISO/IEC/IEEE
  29148:2018 cited, "will" = fact not binding, `has_measurable`
  = any-digit limitation stated. Missing citations added
  (Howard 1966, Raiffa & Schlaifer 1961, Vovk et al., Angelopoulos
  et al., Madras et al. 2018, Mozannar & Sontag 2020, Balandat
  et al. BoTorch, Olson et al. Ax, DeLong et al. 1988, Clopper &
  Pearson 1934, Wang et al. self-consistency). New
  `docs/citation.md` (paste-ready BibTeX + per-method citation
  table) and `docs/index.md`; `docs/user-stories.md` reconciled
  with shipped temperature/set-valued/score-free modes;
  friction-audit/persona-panel stamped as 2026-12-21 snapshots.
- Sequential damage estimator (2026-12-23,
  `experiments/sequential-damage-real-2026-12-23/REPORT_C.md` +
  `REPORT_D.md`, adoption criteria frozen pre-run):
  `SequentialGate(damage_estimator="adjusted_cumulative")` is
  the new default — damage is cumulative excess downstream
  wrongs (per-lag excess wrong probability after a wrong commit
  vs a correct one, difficulty-adjusted by rank-quintile strata
  of mean earlier-step confidence, conf_t at t=0; a lag under
  100 usable pairs or under half usable-stratum coverage falls
  back to its unadjusted difference; summed over lags, floored
  at 0, capped at steps remaining, so `estimated_damage` can
  exceed 1 and is associational, not causal).
  `damage_estimator="next_step"` keeps the legacy lag-1
  estimator; changing the attribute after fit invalidates the
  fit, and `fit_info` records it. Evidence: fresh-seed
  simulator vs err-only -0.573/episode at contamination 1.0
  (legacy -0.112), pooled confounded harm no worse than legacy;
  on real data the damage term still has no demonstrated value
  (MuSiQue +0.046 vs err-only, HotpotQA +0.001, intervals
  including 0; err-only remains the better real-data point
  estimate, ablation kept). The SE-guarded variant failed the
  frozen gate and is not shipped. Condition map in
  `docs/sequential.md` updated both ways.
- MODEL-domain expansion (2026-12-23,
  `experiments/model-domains-2026-12-23/`, protocols frozen
  pre-run, negatives kept). ActionGate calibration enforcement
  (`calibration="warn"|"require"|"off"`, `calibration_report`,
  temperature fit): SECOM/Steel miscalibration flagged, require
  mode zero commits; temperature still miscalibrated there and
  hurt AI4I loss -- documented. Referral sensitivity floor now
  fitted on exact Clopper-Pearson lower bound (held-out floor
  met 45% -> 95% over 20 AI4I repeats at higher ask rate;
  SECOM infeasible declared). Screening: exact conditional
  marginal EVSI with spillover (correlated-greedy negative
  diagnosed/fixed), sequential test-then-commit + VoI stopping
  (stopping negative on superconductivity, kept), BO bridge
  adapters wrapping BoTorch/Ax/scikit-optimize posteriors
  duck-typed, zero-dep core -- wrap, don't rebuild. New
  requirements door (`requirements.py`, agricultural machinery
  requirements gathering): safety-asymmetric RequirementGate,
  vagueness text-defect override, stakeholder clarification,
  standards mapping with no-map outcome, tradespace selection
  by expected regret. PROMISE gate beats always-commit/random
  but not always-ask at tested prices; no public labelled
  ag-machinery corpus -- transfer gap stated. Admission P.
- Screening referral (2026-12-23, `referral.py`: ScreeningGate):
  two thresholds, asymmetric FN/FP costs, sensitivity floor /
  ask capacity constraints with infeasibility reported,
  ungradable mandatory-ask channel. AI4I held-out sensitivity
  94.2% vs 95% floor (missed, documented). Guide docs/referral.md;
  admission entry O.
- Group-constrained thresholds (2026-12-23, `groups.py`:
  fit_group_thresholds/evaluate_group_gate): per-group least-asking
  threshold under a declared wrong-commit ceiling, small/unseen
  groups named; AI4I product types worst-group held-out wrong
  rate 1.15% -> 1.00%, all meet ceiling, ask ~unchanged.
  Guide docs/groups.md; admission entry N.
- Discipline expansion (2026-12-23,
  `experiments/discipline-expansion-2026-12-23/`, protocol frozen
  pre-run, negatives kept). Robotics/manufacturing action commits
  (`action.py`: ActionCase/ActionGate/evaluate_action/
  from_action_logs): commit/ask/stop/escalate by expected loss,
  asymmetric per-candidate wrong costs or cost matrix,
  irreversibility tiers with safety_critical as a hard veto
  (caller-declared confidence floor, fail-safe default never
  auto-commit), ask latency vs deadline + delay pricing,
  operator reliability residual, ask-capacity rationing in
  decide_many. AI4I (synthetic PdM) delta -0.903 [-1.112,-0.713];
  SECOM real line negative (saturated wrong probabilities, ask
  1.7%, delta CI includes 0), calibrated arm degenerate
  always-ask -- calibration prerequisite documented, no
  field-efficacy or safety claim. Materials/experiment screening
  (`screening.py`: ScreenCandidate/value_of_test EVSI/
  compare_ask_vs_test/select_batch/evaluate_screening):
  information-creating test priced vs label-revealing expert ask,
  batch selection under budget with group caps and correlated
  shared_sd adjustment; boundary vs Bayesian optimisation stated.
  Superconductivity tau=77K replicated pools: VoI 783.8 vs mean
  764.3/random 511.9/no-test 433.3 (wide intervals); correlated
  greedy negative in simulation. Guides docs/action.md,
  docs/screening.md; admission entries L/M.
- Revival of the three doors (2026-12-22,
  `experiments/revival-2026-12-22/`, protocols frozen pre-run;
  negatives kept, no claim upgraded). Multisource:
  `earned_penalty`/`EarnedPenalty` (penalty only when
  calibration dissent predicts error, else explicit abstention
  at strength 0), `disagreement_triage` (rank conflict, decide
  nothing), `reliability_weights`/`ReliabilityWeights`
  (calibration-accuracy weights, declared option;
  `fuse_sources(weights="reliability", calibration_gold=...)`).
  Same test sets as prior runs (guard-behaviour check, not
  independent confirmation): earned retained BANKING77
  -0.202 [-0.326, -0.078], abstained on FEVER (calibration
  AUROC 0.418), null on AG News/HotpotQA; reliability weights
  not demonstrated on any dataset; disagreement triage beat
  lowest-margin top-decile enrichment only on BANKING77 and
  ranked worse than base rate on FEVER (0.68x). Anomaly:
  candidate-count-aware defaults (`small_candidate_policy=
  "auto"` disables near-duplicate/repeated-pattern at <= 4
  candidates, stated in output; exact/perfect checks kept),
  `calibrate_anomaly_thresholds` (clean-sample thresholds to a
  caller-set near+pattern union target, refuses with
  `meets_target=False`), sorted-neighbourhood + partition-tree
  near-duplicate search. Clean FP under auto: AG News
  28.7% -> 0.7%, FEVER 81.3% -> 10.5% (10.3% exact-duplicate
  floor), HotpotQA 1.3%, BANKING77 0.8%; exact-duplicate
  detection 100% on all four; jittered copies at 3-4
  candidates no longer near-flagged under auto; dense-bucket
  recall HotpotQA sigma=0.001 11.5% -> 97.0%; calibration met
  held-out 1% union target on 3/4 sources, refused on FEVER,
  and cost jitter recall where it tightened; boosted-margin
  recall did not revive; 100k scale CPU up ~1.6-2.4x.
  Staleness: `drift_diagnosis`/`recalibration_plan`,
  `age_gradient_test`/`gated_age_weighted_cases`,
  `period_shift_alarm`. On the same three real time splits
  the diagnosis monitored on all three (missed Amazon's
  helpful recalibration, avoided arXiv's harmful one;
  conservative as frozen), the age gate abstained on all
  three avoiding always-weighted harm (apply path
  synthetic-tested only), alarm fired arXiv/Reuters and only
  watched Amazon where error rose. New names exported from
  `commit_or_ask`; guides docs/{multisource,anomaly,
  staleness}.md updated with the measured sections.
- Validation extension to multi-source bar (2026-12-22,
  `experiments/validation-extension-2026-12-22/`), mostly
  negative and reported as such: multisource disagreement
  penalty not demonstrated on AG News/FEVER/HotpotQA (BANKING77
  remains the one positive; FEVER dissent anti-predicted error);
  anomaly defaults do not transfer to 3-4 candidates (clean FP
  28.7%/81.3%, exact-duplicate hash 100% everywhere); staleness
  on real time splits (Amazon/arXiv/Reuters): drift real but
  age weighting hurt ranking. Guardrails added: anomaly_flags
  warns at <=4 median candidates, disagreement_report warns
  when disagreement anti-predicts error, age_report suggestion
  requires matched-ask + permutation verification.
- Three explicit doors (2026-12-22): conflicting evidence
  (`multisource.py`: fuse_sources mean_prob/geometric/rank/primary,
  disagreement signal, apply_disagreement, disagreement_report;
  BANKING77 NB+kNN budget delta_L -0.20 [-0.33,-0.08] from
  penalising conflict), stale context (`staleness.py`: age_report
  with per-bin recalibration, age_weighted_cases, stale_triage;
  labelled drift simulation: AUROC +0.025 under drift, no budget
  delta_L gain at pre-chosen half-life, -0.185 AUROC if no drift --
  age_report first), gamed patterns (`anomaly.py`: anomaly_flags,
  triage_anomalies, detection-only labelling; injected duplicates
  100%/89%/72.5%, clean FP 0.8%, perfect-margin check weak on
  saturated scores). Guides docs/multisource.md, docs/staleness.md,
  docs/anomaly.md; evidence experiments/{multisource,staleness,
  anomaly}-2026-12-22/, protocols frozen pre-run.
- Set-valued commits (2026-12-22, `docs/setvalued.md`,
  `experiments/setvalued-2026-12-22/`): for systems committing a
  top-k shortlist, retrieved set, multi-label tag set or plan
  instead of one candidate. `SetGate` prices commit-the-set vs
  ask under a declared loss mode (`missing` / `any_false` /
  `exact` / `exact_ordered`, binary per case) with price and
  budget doors; `from_ranked_sets` adapts ranked scores + gold
  sets (top-k or emitted `committed_sets`, known-wrong partial
  gold); `evaluate_setvalued` reports delta_L vs always-commit
  and vs a random gate at the matched ask rate, both with
  bootstrap CIs, wrong sets per 100 and missing/false-member
  diagnostics; `triage_setvalued` ranks sets with no gold.
  Validation (protocol frozen pre-run): coverage (mass in set)
  won the budget door on HotpotQA top-2 (-1.704), BANKING77
  top-3 (-0.953) and FEVER top-2 (-0.318), beating random each
  time; the predeclared primary set_margin inverted on saturated
  NB probabilities (AUROC 0.152/0.451), so coverage is the
  default and `fit()` warns on a calibration-inverted signal
  (post-run change, disclosed in the protocol addendum).
- Perturbation calibration (2026-12-22, `docs/perturbation.md`,
  `experiments/perturbation-2026-12-22/`): for deterministic
  label-only systems, where resampling identical input is
  unanimous and says nothing. `make_perturbation(strength,
  kind=...)` is a seeded zero-dependency text ladder (mixed
  surface/stopword/synonym/dropout/typo/swap, plus
  single-mechanism kinds) for `BlackBoxSampler(perturb=...)`;
  `calibrate_perturbation()` measures agreement distribution,
  unanimous/flip rates, AUROC of disagreement vs error,
  accuracy drop and split-half budget-door delta_L per strength
  and recommends the weakest strength meeting pre-stated
  criteria, or an honest no-signal floor (all-too-weak /
  AUROC-never-reaches / signal-only-destructive).
  `perturb_for_strength=` covers non-text modalities.
  Validation on deterministic NB argmax: usable at 0.10
  BANKING77 (AUROC 0.705, dL -0.740), 0.45 AG News (0.673,
  -0.416), no-signal floor FEVER claim-only (AUROC 0.53-0.56);
  budget-door tie collapse at strong rungs reported.
- Score-free mode (2026-12-22, `docs/scorefree.md`,
  `experiments/scorefree-2026-12-22/`): for systems exposing no
  candidate scores. `BlackBoxSampler` resamples a label-only
  predict function (stochastic calls or paraphrase/perturbation
  via `perturb=`), with caching, deterministic-seed note and
  extra calls priced in ask units (`call_cost_in_asks`,
  `net_delta_l`, `cost_summary`). `from_agreement` turns vote
  counts into gate cases; `candidate="first"` gates the original
  answer instead of the plurality. Unanimous-everywhere
  (deterministic black box) warns. Weak output-only
  `text_signals`/`rank_by_text_uncertainty` labelled weak
  (measured AUROC 0.50-0.53, near chance). Validation with
  scores hidden on BANKING77/AG News/FEVER/HotpotQA: agreement
  AUROC mostly survives at n=10, budget-door delta_L degrades
  more (vote-share ties undershoot), plurality inflates error
  vs argmax; paraphrase agreement on a live system unproven.

## 0.5.0
- Sequential-damage + temperature verification (2026-12-22,
  `experiments/verification-2026-12-22/`, protocols frozen
  pre-run): the `(1 + damage)` factor beat err-only weights by a
  monotone dose-response under strong synthetic contamination
  (-0.12/episode at contamination 1.0) and added nothing on
  HotpotQA (+0.012, CI includes 0; err-only carried the win), so
  `policy="estimated_error"` now exposes that ablation
  (`estimated_vs_estimated_error` contrast) and the condition
  map states both ways, including associational-damage harm
  under episode-difficulty confounding. Temperature scaling
  verified as a calibration/legibility fix only (held-out NLL
  -0.17..-0.90, ECE collapsed, four real sources; no delta_L
  benefit, price door can worsen) and relabelled as such;
  `fit_temperature` no longer silently returns a grid-boundary
  optimum (grid extends; `at_grid_boundary` flag + warning).
- Cross-platform / cold-user fixes (2026-12-22, verification in
  `experiments/verification-2026-12-22/`): file extensions are
  case-insensitive everywhere (.CSV/.JSONL route correctly);
  UTF-16/32 logs decode from BOM and non-UTF-8 logs fall back
  to Windows-1252 with a warning instead of a raw
  UnicodeDecodeError; CLI report/stdout are UTF-8 with
  deterministic LF endings; missing --out directory no longer
  misreported as missing input; `python -m commit_or_ask`
  entry point added; SequentialGate.fit/evaluate_sequential
  reject non-Episode input with a make_episode example instead
  of AttributeError; README quickstart states the CSV header
  up front and the sequential section has a runnable example.
- Real-data fixes (2026-12-22, from BANKING77 / AG News / FEVER
  runs in `experiments/real-data-2026-12-22/`, folded into
  0.5.0 before its PyPI release):
  - Performance: rank-based AUROC O(n log n) everywhere (gate,
    compare_signals bootstrap via counted resamples); threshold
    search (price/budget/ceiling, compare, escalation grid) is
    a sorted-prefix sweep instead of rescanning per candidate;
    bootstrap delta_L/ask-rate use per-unit aggregates;
    `grouped_split` swap search bisects by group size instead
    of O(G^2) pair enumeration with list scans.
  - Labels: flat shared label list accepted (broadcast) in
    triage/flag_cases/review_queue/quick_report (and
    decide_many/rank_label_next/grouped_split), per-case lists
    kept; errors name both shapes; quick_report validates flat
    labels instead of silently ignoring them.
  - case_id preservation: adapters and `read_logged_scores`
    return an `AdapterResult` (still unpacks as the 4-tuple)
    carrying `.case_ids`; CLI triage/review queues carry the
    input case_id into exports. `review_queue`/`triage`/
    `flag_cases`/`quick_report` accept per-case `contexts`
    reviewer payload, included in CSV/JSONL/markdown exports.
  - Degeneracy warnings: priced thresholds that always-ask or
    always-commit on calibration are flagged in
    `threshold_info` (`cost_ratio=N` entries) and warned at
    fit; evaluate rows and markdown call out degenerate doors.
    `EscalationGate` warns at fit that one tier is dominated
    (constant tier losses: the cheaper effective price always
    wins), exposes `dominated_tier`/`fit_rates`/effective
    prices, and documents the price-ordering consequence.
  - `markdown_report(context=...)`: a string is one block, a
    list is lines; other types raise instead of rendering a
    string character-per-line.
  - Report honesty: bootstrap unit and n_groups stated in
    markdown (with a few-clusters caveat); thresholds printed
    with adaptive precision so distinct cuts never render
    identically; per-group table states its price.
  - CLI/quick_report grouped split warns loudly that group is
    the split unit (not a reporting stratum) and names the
    groups on each side, in stderr (CLI) and the report header.
  - `check_scores` saturation also triggers on margin share
    (>=10% of margins > 0.99), not only score range > 50;
    `from_topk(complete=True)` suppresses the truncation
    warning for complete candidate lists.
  - New, admission-gated in `docs/admission-gate.md`:
    `fit_temperature`/`apply_temperature` (NLL temperature for
    saturated scores), `write_logged_scores` (writer
    round-tripping `read_logged_scores`, incl. top-k
    known-wrong encoding), `score_type="scores"` (generic
    similarities/raw scores: raw margin, no probabilities
    warning), and answer-reliability sensitivity rows in
    `evaluate`/`build_report`/markdown (default 1.0/0.9/0.8).

- Verification fixes (2026-12-22, areas: EscalationGate
  dominated tier, 100k-case scale; evidence in
  `experiments/verification-2026-12-22/`):
  - `EscalationGate` gains `ask_capacity`/`escalate_capacity`
    (max share of calibration cases per tier). Uncapped, the
    cheaper tier still dominates and fit warns as before; a
    binding capacity on the cheaper tier makes all three
    actions reachable, `dominated_tier` is then None, and
    `capacity_binding`/`capacity_exceeded` report whether the
    cap bound / was exceeded on held-out data. Threshold
    search is now exact (O(n log n) separable sweep) instead
    of a 41-point quantile grid, which could miss a capacity
    by a grid step; empty bands canonicalise to +-inf so a
    dominated tier never fires out of calibration range.
  - Scale (100k cases, defaults, loaded shared machine):
    evaluate 48.7s -> 2.4-3.5s, compare_signals 366s ->
    ~12.5s, triage(limit=50) 4.9s -> ~1.0s, CLI evaluate
    ~12s end to end (see scale.md for the table). Bootstrap
    delta_L/advantage intervals at >=2,000 units resample
    aggregated type counts (same bootstrap distribution,
    different random stream -- seeded endpoints move within
    Monte Carlo error); compare_signals AUROC intervals at
    >=2,000 test cases use the DeLong variance, labelled
    `auroc_ci_method`. triage(limit/share) and review_queue
    audit build rows only for kept cases; check_scores is
    single-pass (and no longer quadratic in non-finite rows);
    logged-scores CSV reading avoids a dict per row.
- External-review fixes (2026-12-21): `evaluate`/`build_report`
  default to the cost ratios the gate was fitted for; CLI
  `--version`; packaging metadata (SPDX licence, project URLs,
  Python classifiers); `CITATION.cff`; sequential results moved to
  `docs/sequential.md` with the condition map stated both ways
  (estimated loses to allocated on the bundled simulator);
  experiment scripts/protocols/reports/results committed under
  `experiments/`; persona panel labelled as written design
  personas, not user research; API reference regenerated complete.
  Re-review fixes folded in before release: hidden docstrings
  restored, sequential interval corrected, experiments rerun
  steps documented.

- Partial/low-friction use (`partial` module): no-gold `triage`,
  flag-only `flag_cases`/`Gate.flag`, `review_queue` +
  `export_review_queue` (CSV/JSONL/markdown), threshold-free
  `uncertainty_curve`, one-liner `quick_report` (full report
  with gold, triage report without -- no invented delta_L), and
  drop-in `wrap_predict` score logging. CLI gains `triage` and
  `curve` subcommands; `evaluate`/`report` on too-little-gold
  logs degrade to the triage report. Persona panel + friction
  audit in docs; 14 new tests (94 total).
- Correctness/claims pass: CLI always reports the chosen cost
  ratio and states budget/target pricing; doors combine
  consistently. Top-k truncation warning corrected -- no signal
  survives truncation unchanged (renormalisation inflates
  margin/top1); `top_k` reachable from `Gate`/`fit`/`check_scores`
  and adapters warn. Adapter gold handling: NaN/None is unknown,
  integral-float and numpy-integer gold accepted, duplicate labels
  and out-of-range gold are errors, `from_predict_proba` gold
  outside the classes is an error. Refit clears stale thresholds;
  changing gate settings after fit invalidates them. Validation
  throughout (finite positive prices/ratios, enums, gold ranges,
  length alignment, n_boot). Achieved ask rates surfaced with the
  ties caveat; oracle described as a global cap, not matched-rate;
  answer-reliability model documented and shadow prevented-count
  reported as a reliability expectation. `decide_step` defaults
  to policy="estimated". README sequential real-data disclosure:
  experiment loss model vs library model, oracle-answer asks.

## 0.4.0
- Signal comparison (`compare_signals`), shadow mode (`ShadowGate`).
- Sequential gates (`SequentialGate`): position-allocated and
  calibration-estimated (`policy="estimated"`) ask-budget allocation
  across episode steps, matched-rate evaluation, synthetic simulator.

## 0.3.0
- Adapters (top-k, JSONL, dataframe, predict_proba), CLI, markdown
  report, grouped split, partial gold, label-next ranking, cost
  worksheet, domain examples.

## 0.2.0
- Budget/target threshold modes, noisy answers, shift check,
  per-group report, clarification question, escalation gate,
  score sanity checks.

## 0.1.0
- Priced commit-or-ask gate, evaluation with random-gate control,
  risk-coverage curve, sample-size helpers.
