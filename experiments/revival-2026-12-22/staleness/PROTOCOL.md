# Staleness revival — protocol (frozen 2026-12-22, before implementation/validation)

A staleness revival was approved (2026-12-22) after the real
time-split validation
(`experiments/validation-extension-2026-12-22/staleness/REPORT.md`)
found: drift on Amazon Digital Music / arXiv categories / Reuters
is a **level shift between periods, not an age gradient within the
deployment window**; age weighting hurt AUROC (-0.071 Amazon,
-0.008 arXiv); plain recalibration on recent data helped Amazon,
not arXiv (budget door). This protocol is frozen before the new
code is validated. Rules/thresholds below are chosen from that
prior report and first principles only; no new outcome is looked
at before freezing, and nothing is retuned after the run.
Negatives are reported as-is.

## What is implemented (all in `src/commit_or_ask/staleness.py`)

### (a) Drift diagnosis + recalibration scheduling

`drift_diagnosis(reference_cases, reference_gold, recent_cases,
recent_gold, score_type="probabilities", cost_ratio=20,
ask_budget=0.10, min_recent_gold=200)` compares a labelled
reference (calibration) period with a labelled recent audit
window: error rate (Wilson CIs, Newcombe CI for the difference),
mean margin/top1/entropy, AUROC, overconfidence gap, ask rate of
the reference budget threshold on recent data, and delta_L on
recent data under (i) the stale reference threshold, (ii) a
threshold fitted on all recent data (in-sample, labelled as
such), (iii) a 5-fold cross-fitted recent threshold (fit on 4/5,
score 1/5, deterministic fold assignment by index modulo 5).

Frozen decision rule. `recommendation` is:

- `"abstain_insufficient_gold"` if recent known-gold
  < `min_recent_gold` (default 200) or either period has only one
  outcome class. No recalibration advice is given on noise.
- `"recalibrate"` if either trigger fires:
  1. material level shift: |error_recent - error_reference|
     >= 0.01 (1 percentage point) **and** the Newcombe 95% CI for
     the difference excludes 0; or
  2. budget door broken: ask rate of the stale threshold on
     recent data differs from `ask_budget` by >= 0.03 absolute
     **and** its Wilson 95% CI excludes `ask_budget`.
- `"monitor"` otherwise.

Cross-fitted delta_L benefit is reported, never a trigger:
at high error rates asking more than budget can price better at
cost 20 while still breaking the ask budget the caller set, so
delta_L alone must not veto recalibration (the arXiv lesson).
Diagnosis label names direction (`level_shift_error_up`,
`level_shift_error_down`, `no_level_shift_detected`,
`insufficient_gold`).

`recalibration_plan(reference..., recent..., candidate_sizes=None,
tolerance_ask=0.02, tolerance_delta=0.02, n_repeats=20, seed=0,
...)` adds a learning-curve estimate of how much recent labelled
data suffices to refit the budget threshold:

- Candidate sizes: geometric grid 50, 100, 200, 400, 800, 1600,
  3200, 6400 (caller may override), restricted to sizes
  <= recent known-gold / 2 so a held-out complement exists.
- For each size m: `n_repeats` deterministic (seeded) subsamples
  without replacement from recent known-gold; fit the budget
  threshold on the subsample (Gate's budget rule: highest cut
  whose calibration ask rate fits the budget, ties commit
  together); evaluate on the complement: ask rate, delta_L
  (cost_ratio pricing), threshold value. Report mean/sd and the
  80th percentile of |ask_rate - ask_budget| per size.
- Sufficiency criterion (frozen): smallest m with
  mean |ask - budget| <= `tolerance_ask` (0.02) **and**
  80th-percentile |ask - budget| <= 1.5 * tolerance_ask **and**
  mean complement delta_L <= cross-fitted full-recent delta_L
  + `tolerance_delta` (0.02).
- Analytic floors, reported alongside and binding on the final
  `sufficient_n`: n >= ceil(1.96^2 * b(1-b) / tolerance_ask^2)
  to estimate the ask rate b to tolerance (865 at b=0.10,
  tol=0.02), and n >= ceil(30 / recent_error_rate) so ~30 errors
  are expected (a threshold fitted on a handful of errors is
  noise). `sufficient_n` = max(empirical/extrapolated size,
  analytic floor).
- If no grid size meets the criterion, extrapolate the ask
  deviation with the theoretical m^-1/2 law:
  a = median over grid points of (mean|ask-budget| * sqrt(m)),
  m_needed = ceil((a / tolerance_ask)^2), labelled
  `extrapolated_power_law`. If the grid is empty (recent gold
  too small for any size), `sufficient_n` is the analytic floor
  only, labelled as such.
- Schedule decision: `recalibrate_now` if diagnosis says
  recalibrate and recent known-gold >= sufficient_n;
  `collect_more_labels` if diagnosis says recalibrate but recent
  gold < sufficient_n (with the shortfall named);
  `monitor` if diagnosis says monitor; abstention propagates.

### (b) Age weighting gated on a within-window gradient test

`age_gradient_test(cases, gold, ages, half_life, ...)` measures,
inside one labelled window only (never across periods):
error in oldest vs youngest age quartile (difference + Newcombe
CI), age spread (decay-weight ratio between 25th- and
75th-percentile ages), and a permutation test of whether
weighting at the caller-chosen half-life improves on plain
margins beyond permuted ages: observed matched-ask delta_L diff
(weighted - plain, exactly the lowest-margin `ask_budget`
fraction asked, cost_ratio pricing) and AUROC diff, against
`n_permutations=200` seeded age permutations;
p = (1 + #{permuted at least as favourable}) / (1 + n_perm).
The half-life is never searched — searching it on the same gold
would overfit the gate that is supposed to protect the caller.

`gated_age_weighted_cases(cases, gold, ages, half_life, ...)`
returns `decision="apply"` with age-weighted probability cases
only if **all** frozen conditions hold, else
`decision="abstain"` with the unweighted probabilities and every
failed condition named:

1. >= 200 known-gold cases, >= 20 errors and >= 20 correct
   (else `insufficient_gold`);
2. age spread: w(age_q25) / w(age_q75) >= 1.05 (else
   `insufficient_age_spread` — weighting is near-uniform
   shrinkage and cannot rank by age);
3. within-window gradient: oldest-quartile error minus
   youngest-quartile error >= 0.02 (else
   `no_within_window_gradient`);
4. measured benefit: matched-ask delta_L diff < 0 **and**
   permutation p <= 0.05 for that diff (else
   `no_measured_benefit`).

AUROC diff and its permutation p are reported but do not open
the gate: the simulation showed AUROC gains that never landed
in the asked decile, so the decision-relevant metric gates.

### (c) Period-shift alarm from score distribution (unlabelled)

`period_shift_alarm(reference_cases, current_cases,
score_type="probabilities", ask_budget=0.10, threshold=None)`
uses no gold: two-sample KS distance between margin
distributions (asymptotic p), KS for top1 and entropy, mean
margin/top1/entropy differences, ask rate at the reference
budget threshold (or caller threshold) in both periods, and
top-choice label-mix total variation when every case has the
same candidate count (reported, never a trigger).

Frozen rule: `alarm=True` if (KS_margin >= 0.10 and KS p < 0.01)
or (|ask-rate difference| >= 0.05 and two-proportion z p < 0.01).
`level="watch"` if not alarm but KS_margin >= 0.05 or
|ask-rate difference| >= 0.03. Else `level="no_alarm"`.
If min(n_reference, n_current) < 100: `alarm=None`,
`level="abstain_insufficient_data"` — no false reassurance from
a tiny batch. Effect-size gates come first because with
thousands of cases any p-value alone fires on trivia. The alarm
detects score-distribution shift, not error shift; a
confident-but-stale level shift with flat margins (Amazon) is
expected to be missed, and the caveat says so.

## Validation (same datasets, existing code/data reused)

`run.py` imports the loaders/classifier/metrics from
`experiments/validation-extension-2026-12-22/staleness/run.py`
(cached data only; no downloads) and rebuilds the identical
scored periods: train / cal_fresh / cal_age / test for Amazon
Digital Music, arXiv abstracts, Reuters-21578, frozen TF-IDF
logistic classifier, probabilities, primary half-life
0.5 * median test age, ask_budget=0.10, cost_ratio=20.
Scored probabilities are cached under `data/` (gitignored) so
reruns do not retrain.

Frozen arms per dataset:

1. **Diagnosis/scheduling (a).** Reference = cal_fresh,
   recent = cal_age. Record diagnosis, triggers, learning curve,
   sufficient_n, schedule decision. Then evaluate on test
   (future, never used by the diagnosis): stale threshold
   (cal_fresh budget door) vs recalibrated threshold (cal_age
   budget door): ask rate, delta_L, paired bootstrap 95% CI for
   delta_L diff (2,000 test resamples, seed 20261222, thresholds
   fixed — same convention as the prior run).
2. **Learning-curve check (a).** At m = min(sufficient_n,
   cal_age n): 20 seeded subsamples of cal_age of size m, fit
   budget threshold, evaluate ask rate/delta_L on test; compare
   with the full-cal_age threshold on test. If sufficient_n
   exceeds cal_age n, that is reported as not reachable with the
   available recent data (subsample check then uses full
   cal_age and is labelled as such).
3. **Gated weighting (b).** Gate fitted on cal_age window only
   (labelled data available before test), half-life primary.
   Record decision and every condition. Evaluate on test:
   plain vs always-weighted vs gated (gated = weighted if apply
   else plain): AUROC, matched-ask10 delta_L, budget-door
   ask/delta_L with threshold fitted on cal_age in the matching
   transform. Secondary, labelled oracle-diagnostic only: gate
   run inside the test window itself (uses test gold; not a
   deployable procedure) to show what the within-test gradient
   test sees.
4. **Alarm (c).** Reference = cal_fresh vs current = cal_age and
   vs current = test (no gold used by the alarm). Negative
   controls: split-half within cal_fresh and within test
   (even/odd in date order) — alarm should not fire. Gold error
   differences are reported next to each alarm outcome for
   evaluation only (did the alarm track error shift?).

## Expectations stated in advance

- (a) Diagnosis fires `recalibrate` on both primaries (error
  level shift cal_fresh -> cal_age: Amazon 0.046 -> 0.051,
  arXiv 0.175 -> 0.201; the Amazon shift is small and may fail
  the CI/materiality trigger — either outcome reported).
  On test, recalibration helps Amazon's budget delta_L and
  hurts arXiv's (prior numbers), while restoring ask rate
  toward budget where the stale threshold drifted. Reuters:
  error flat, expect `monitor` or abstention.
- (a) sufficient_n is dominated by the analytic floor (865 at
  budget 0.10 / tol 0.02, more if error rate is low) unless the
  empirical curve demands more; cal_age sizes (Amazon 8000,
  arXiv 3212, Reuters 665) mean Reuters likely cannot reach it.
- (b) Gate abstains on both primaries from the cal_age window
  (within-window gradient weak and/or no permutation-significant
  matched-ask benefit), thereby avoiding the always-weighted
  AUROC harm (-0.071 / -0.008) on test. Reuters abstains
  (age spread / gradient). If the gate applies anywhere and
  test performance worsens, that is a headline negative.
  The apply path is exercised only by synthetic unit tests;
  no real dataset here is expected to open the gate, and that
  limitation is stated in the report.
- (c) Alarm fires for arXiv (margin falls 0.481 -> 0.394),
  misses Amazon (margin flat 0.891 -> 0.888 while error rises:
  confident-but-stale is invisible to an unlabelled alarm), and
  may fire for Reuters (margin rises 0.739 -> 0.821 while error
  is flat: distribution shift without error shift). Split-half
  controls do not alarm.

Whatever comes out is reported, including gate false-apply,
alarm misses/false alarms, and learning-curve estimates that
miss on test.
