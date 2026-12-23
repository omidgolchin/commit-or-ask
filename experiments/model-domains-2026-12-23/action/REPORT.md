# Report — ActionGate calibration + referral floor (2026-12-23)

Protocol frozen pre-run (`PROTOCOL.md`). Gaussian NB,
stratified train/calibration/test 50/25/25 seed 0 (referral
repeats seeds 0–19), declared synthetic cost overlay; mechanics
and cost sensitivity, not field efficacy. Raw numbers:
`results.json`. Rerun: `python3 run.py` (~2 min; SECOM NB over
590 features dominates). Data downloaded, not redistributed.

## Action arms

| Dataset | Cal check (ECE / acc vs top1 / saturated) | A raw warn | B raw require | C temperature (cal-fitted) |
|---|---|---|---|---|
| SECOM real, n=1,567 | miscalibrated 0.734 / 0.263 vs 0.996 / 96.7% | loss 8.527, ask 2.8%, wrong 66.7/100, delta −0.099 [−0.211, −0.010] | 0 commits, ask 100%, loss 1.000 | T=3884; test ECE 0.674→0.189 still miscalibrated; ask 100%, loss 1.000 |
| AI4I synthetic, n=10,000 | ok 0.024 / 0.953 vs 0.977 / 55.7% | loss 0.482, ask 22.1%, wrong 1.28/100 | identical to A (check passed) | T=1.32; test ECE 0.018→0.009; ask 62.7%, loss 0.685 |
| Steel Plates real 7-class, n=1,941 | miscalibrated 0.327 / 0.622 vs 0.949 / 68.0% | loss 11.678, ask 22.9%, wrong 26.9/100 | 0 commits, ask 100%, loss 1.000 | T=18.6; test ECE 0.358→0.107 still miscalibrated; ask 93.1%, loss 1.012 |
| Robot LP1 real, n=88 | insufficient_data (cal n=21), ECE 0.095, acc 0.905 vs top1 1.000 | loss 0.000, commit 100%, test acc 100% | 0 commits, ask 100%, loss 1.000 | T=47.7; ask 58.3%, loss 0.583; test ECE 0→0.099 |

Pre-stated criteria: SECOM flagged ✓; require arm 0 commits on
failed/absent check ✓ (SECOM/Steel/Robot, also unit-tested);
temperature test ECE lower on ≥3/4 ✓ exactly 3/4 (Robot worse).

Negatives, plainly:
- Refusal = ask everything. On SECOM/Steel that is safe and
  loss-cheap at ask=1, but it is inspection of everything, not
  a deployable gate. The diagnostic's value is stopping silent
  confident commits and naming the cause, not producing a
  usable policy from a broken model.
- Temperature never rescued a broken model into usability
  (SECOM/Steel still miscalibrated held-out, ask ≥93%), and on
  AI4I better ECE came with worse gate loss (0.482→0.685) at
  the declared ask price. Do not auto-apply temperature and
  assume improvement; re-price after calibrating.
- Robot LP1: model was right (test 24/24), calibration
  unverifiable at cal n=21, require mode paid loss 1.000 vs 0.
  Enforcement has a real cost when data are scarce; that is
  the declared trade, and `warn` exists for it.

## Referral arms (fn=100, fp=5, ask=1, floor 0.95)

AI4I (synthetic), 20 repeats: point floor met held-out 45%
(mean sensitivity 0.947, ask 0.404, loss 0.587); lower-bound
(95% exact) met 95% (mean sensitivity 0.985, ask 0.703, loss
0.756). Criterion met (≥ point) with the cost stated: the
guarantee is bought with asks and is more expensive at these
declared costs. Single split reproduced the original miss
shape: point 94.2% held-out, lower-bound 98.8% (ask 54.4%).

SECOM (real): lower-bound infeasible 20/20 repeats — 26
calibration positives, best possible lower bound 0.891 < 0.95,
need ≥59 positives with zero misses — declared, ask-all
fitted. Point arm also asked 100% every repeat (no signal), so
outcomes matched; only the lower-bound arm states that no
floor claim was certifiable. Correct-but-unusable, as
pre-stated.

Platt (seed-0 split, test): AI4I NLL 0.146→0.127, ECE
0.020→0.007. SECOM NLL 21.448→0.244, ECE 0.678→0.002 with
slope a≈−0.014: calibrated to base rate, no signal. Good ECE
≠ useful score.

## What changed in the library

- `action.py`: `ActionGate(calibration="warn"|"require"|"off",
  max_ece, min_calibration_n)`, `check_calibration()`,
  `fit_calibration()` (temperature), `calibration_report()`,
  decision fields `calibration_blocked`/`calibration_warning`,
  `evaluate_action` reports calibration + blocked count.
- `referral.py`: floor fitted on exact one-sided
  Clopper-Pearson lower bound by default
  (`sensitivity_confidence`, `floor_mode`), infeasibility with
  `min_positives_to_certify` arithmetic, `binomial_lower_bound`,
  `fit_platt`/`apply_platt`, probability validation, cumulative-
  count threshold search (fit on 5,000 cases: ~0.07 s).
- Exports in `__init__.py` deliberately not touched in this
  piece; new names live in `commit_or_ask.action` /
  `commit_or_ask.referral` pending the parent integration pass.
