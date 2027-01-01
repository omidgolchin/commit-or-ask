# Binary screening referral

Screening/triage classifiers commit in two directions with
different error prices: missed positive (disease, failure) vs
false referral. Autonomous diabetic-retinopathy systems commit
refer vs retest at a locked operating point (IDx-DR pivotal
trial: pre-specified sensitivity >85%, specificity >82.5%);
human pathways are tiered grading with arbitration and a
separate ungradable route (NHS diabetic eye screening).
One symmetric cost ratio cannot price this.

```python
from commit_or_ask_labs import ScreeningGate

gate = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                     sensitivity_floor=0.95,
                     quality_threshold=0.5).fit(cal_probs, cal_gold,
                                                quality=cal_quality)
gate.decide(prob, quality=q)   # commit_negative/commit_positive/ask
gate.evaluate(test_probs, test_gold)
```

Two thresholds fitted on calibration minimising declared loss
subject to sensitivity floor / ask capacity; infeasibility
reported and fitted ask-all, never silently relaxed. Ungradable
quality routes to ask regardless of score.

**What "sensitivity" means here: pathway sensitivity.**
`sensitivity = 1 - fn/positives`, where `fn` counts only true
positives *committed negative*. A true positive routed to ask
(including ungradable) counts as **not missed** — the definition
assumes the ask pathway (grader/clinician review) then catches
it. It is therefore the sensitivity of the whole pathway
(auto-commit + human review of asks), **not** the autonomous
sensitivity of the classifier alone, and it is only as good as
the review step it assumes. If reviewers miss asked positives,
pathway sensitivity overstates what patients experience; measure
the review step separately. Specificity-side rates have the same
structure: asked negatives are not false referrals.

## The floor is fitted on a lower bound, not the point estimate

A floor fitted on the calibration point estimate is a coin flip
held-out: sensitivity is a binomial proportion in the number of
calibration positives, and its sampling error does not care
about your floor. By default (`floor_mode="lower_bound"`)
thresholds must satisfy the exact one-sided Clopper-Pearson
lower bound on sensitivity at `sensitivity_confidence=0.95`
being at least the floor (Clopper & Pearson, 1934). Meeting a
95% floor this way at 95% confidence needs at least 59
calibration positives even with zero misses
(`min_positives_to_certify(0.95) == 59` — the name is the
library's; read it as "minimum positives for the lower bound to
reach the floor", not as certification); with fewer, no
thresholds can meet the lower-bound constraint and `fit()`
declares infeasibility with the arithmetic, fits ask-all, and
does not quietly fall back to the point estimate.

**Post-selection caveat — this bound is a fitting constraint,
not a guarantee.** The Clopper–Pearson bound's coverage statement
is for a *fixed* procedure evaluated on fresh data. Here the
thresholds are *selected on the same calibration positives* to
satisfy the bound, so the bound does not retain its nominal
coverage for the selected thresholds' population pathway
sensitivity: selection spends the confidence. What the
lower-bound mode honestly buys is conservatism — it refuses
floors the calibration sample is too small to support and asks
more (measured below: floor met held-out in 95% of repeats vs
45% point-fitted, at much higher ask rate). It does **not**
certify the floor. A certified statement needs thresholds locked
on one sample and the bound computed on an independent
validation sample (or a multiplicity-corrected procedure such as
Learn-then-Test); do that before making any floor claim to a
regulator, clinician, or customer. `floor_mode="point"`
restores point fitting as a declared choice. Diagnostic-study
sample-size practice makes the same point from the design side:
size on the acceptable lower confidence limit, not the expected
point estimate (https://www.sciencedirect.com/science/article/abs/pii/S0895435605000892).

Probabilities first: `fit_platt(probs, gold)` /
`apply_platt(probs, fit)` recalibrate a binary score on
held-out cases (Platt 1999). What it fits is logistic regression
on the logit of your probability: `p_cal = sigmoid(a*logit(p) +
b)`, with Platt's smoothed targets; `a` rescales confidence, `b`
shifts the base rate — the intercept temperature scaling cannot
express. Fit it on calibration cases the base model did not
train on, apply unchanged to live/test scores, and judge it on
held-out cases: the `nll`/`nll_raw` in the fit result are
in-sample for the calibrator. Saturated scores priced in costs
are beliefs, not probabilities.

`fit_report` / `evaluate` carry `sensitivity_lower_bound`,
`meets_floor_lower_bound`, `max_fn_allowed` and
`min_positives_to_certify` alongside the point sensitivity.

Not a medical device; clears nothing; not for clinical
deployment without your own validation and governance.

Measured 2026-12-23 (`experiments/discipline-expansion-2026-12-23/`,
addendum 3): AI4I failure probabilities (synthetic dataset),
fn=100/fp=5/ask=1, floor 0.95. Calibration sensitivity 95.6% at
37.1% ask; held-out sensitivity **94.2% — floor missed held-out**,
ask 36.6%, loss 0.546. Floors fitted on calibration are not
guarantees; size calibration for the floor's sampling error.


## Measured: conservative floor (2026-12-23, `experiments/model-domains-2026-12-23/action/`)

Protocol frozen pre-run; NB probabilities, fn=100/fp=5/ask=1,
floor 0.95, 20 repeated stratified splits.

- **AI4I (synthetic):** point-fitted floor met held-out in
  45% of repeats (mean sensitivity 94.7%, ask 40.4%, loss
  0.587); lower-bound floor met in 95% (mean sensitivity
  98.5%) at ask 70.3% and loss 0.756. The floor guarantee is
  bought with operator asks — at these declared costs the
  conservative gate is *more expensive*; it is insurance bought
  with asks, not a free improvement and not a certificate (see
  the post-selection caveat above). Single split: point 94.2% held-out
  (missed), lower-bound 98.8% at ask 54.4%.
- **SECOM (real):** 26 calibration positives cannot support a
  95% floor under the lower-bound constraint at 95% confidence
  (best possible lower bound 0.891), so
  lower-bound fit declared infeasible in 20/20 repeats and
  fitted ask-all. Point fitting also asked everything (the
  model has no usable signal), so outcomes matched — but only
  the lower-bound arm said *why* no floor claim was possible.
- **Platt:** held-out NLL/ECE improved on both (AI4I NLL
  0.146→0.127, ECE 0.020→0.007; SECOM NLL 21.4→0.244, ECE
  0.678→0.002). SECOM's Platt slope is ≈0: calibrated to the
  base rate, no signal — good ECE, useless score, stated
  plainly.


## Insurance price (2026-12-30)

Exact bounds fixed the held-out sensitivity miss; the remaining
cost is asks, and it is reported: `fit_report["insurance_price"]`
gives extra ask rate and extra declared loss per case versus the
point-estimate floor fitted on the same calibration data (None
when no floor is declared or `floor_mode="point"` was chosen).
Negative values are reported as-is when the bound binds nothing.
