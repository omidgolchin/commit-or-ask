# Protocol — ActionGate calibration + referral floor (frozen 2026-12-23, before run)

Piece: robotics/manufacturing `ActionGate` calibration prerequisite and
binary referral (`ScreeningGate`) sensitivity-floor miss (held-out 94.2%
vs 95% floor, discipline-expansion addendum 3). Written before the
validation run; implementation unit tests may precede it, no validation
numbers were seen before freezing.

## Questions

1. Does a calibration diagnostic (top-label ECE, mean top1 vs accuracy,
   saturation share) flag the known SECOM failure (saturated, mostly
   wrong Naive Bayes probabilities) *before* the gate commits on them,
   and does `calibration="require"` then refuse commits?
2. Does temperature fitted on a calibration split (never test) reduce
   held-out ECE, and what does the gate then cost vs always-commit?
   Ask rate > 90% counts as "inspection of everything", a negative
   usability result even if loss improves.
3. Does fitting the referral sensitivity floor on an exact one-sided
   Clopper-Pearson lower bound (95%) instead of the point estimate meet
   the 95% floor held-out more often than point fitting, at what ask
   cost — and where is it mathematically infeasible at the available
   number of calibration positives?

## Data (downloaded, not redistributed; `data/` excluded from push)

- SECOM (UCI 179, real semiconductor line, 1,567 rows, 104 fails) —
  reuse zip from `experiments/discipline-expansion-2026-12-23/data/`.
- AI4I 2020 (UCI 601, **synthetic** predictive maintenance, labelled) —
  same reuse.
- Steel Plates Faults (UCI 198, real, 1,941 faults, 7 fault types,
  CC BY 4.0, DOI 10.24432/C5J88N) — multiclass fault routing.
- Robot Execution Failures LP1 (UCI 138, real force/torque after
  failure detection, CC BY 4.0, DOI 10.24432/C5M89N) — multiclass
  recovery routing; measurements are post-detection, so this prices
  routing a detected failure, not pre-failure prevention. Labelled.

No public dataset joins scores, costs, latency and outcome, so
costs are a declared synthetic overlay (mechanics + cost sensitivity,
not field efficacy), same overlay family as the earlier validation:
binary escape/false-alarm SECOM 100/10, AI4I 50/5; multiclass wrong
commit 20 (Steel: 50 when true fault is Other_Faults); ask 1, stop 3
everywhere. Referral: fn=100, fp=5, ask=1, floor 0.95 (as addendum 3).

## Method

Gaussian Naive Bayes (median-free: per-class mean/variance, variance
floor 1e-6, missing features skipped), hand-rolled, zero deps — NB is
the known probability-saturating model family (Niculescu-Mizil &
Caruana 2005), which is the point: the diagnostic must catch it.
Stratified split seed 0: train 50% / calibration 25% / test 25%.
Temperature and Platt fitted on calibration only; thresholds fitted on
calibration only; all reported losses/ECE/sensitivity on test only.

Action arms per dataset:
- A raw probabilities, default gate (warn).
- B raw + `calibration="require"` after `check_calibration` on the
  calibration split.
- C temperature via `fit_calibration` on calibration split, warn mode;
  ECE before/after measured on test.

Referral arms (AI4I, SECOM): point-floor vs lower-bound floor
(95% one-sided exact), single split seed 0 plus 20 repeated stratified
splits (seeds 0-19, calibration/test halves of the non-train half is
*not* used; each repeat re-splits train/cal/test 50/25/25) reporting
held-out floor-met rate, ask rate, loss. Platt arm: NLL and binary ECE
on test, raw vs Platt fitted on calibration.

## Pre-stated success / negative criteria

- Diagnostic: SECOM raw flagged miscalibrated (ECE > 0.05 declared
  threshold) — if not flagged, that is the headline negative.
- Require arm: 0 commits on any dataset whose calibration check
  failed (behavioural guarantee; also unit-tested).
- Temperature: test ECE lower than raw on >= 3 of 4 datasets.
  Gate-vs-always-commit delta reported with CI either way; no
  efficacy claim where CI includes 0 or ask rate > 90%.
- Referral: lower-bound arm held-out floor-met rate >= point arm over
  20 repeats on AI4I, with ask-rate cost stated. SECOM expected
  infeasible: 95% floor at 95% confidence needs >= 59 calibration
  positives even with zero misses; SECOM calibration split has far
  fewer, so infeasibility must be declared, not relaxed — that is a
  correct-but-unusable negative, reported as such.
- All negatives documented in REPORT.md; no post-hoc arm is presented
  as frozen. Any addendum labelled with date and reason.
