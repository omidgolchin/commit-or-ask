# Assurance bundle validation (2026-12-30)

Lit-review first bundle: certified threshold (Learn-then-Test
style) + CRC expectation ceiling, native recalibrators with
do-no-harm identity race + AURC/excess-AURC, break-even /
sensitivity curves. Protocol in `run_validation.py` docstring
(fixed before running; one labelled amendment below),
`results.json` alongside.

## Guarantee coverage simulation (known truth)

Margin m ~ U(0,1), P(correct|m) = 0.55 + 0.45m; true
selective risk at t is 0.225(1−t), true wrong-commit rate
0.225(1−t)². n_cal = 500, delta = 0.10.

- **LTT wrong-commit, alpha = 0.01, 2000 reps:** chosen
  threshold's true rate exceeded alpha in 64/2000 reps
  (3.2% ± 0.39% MC SE), inside the delta = 10% budget.
  Mean ask rate 88.1%, mean insurance extra ask rate over
  the point-estimate ceiling +10.5 points. The
  point-estimate ceiling itself violated alpha in 60.2% of
  reps — that gap is what the insurance buys.
- **LTT selective risk, alpha = 0.05, n = 500:** nothing
  certified in 2000/2000 reps. Coverage vacuous; the
  point-estimate ceiling violated in 57.6% of reps.
  Negative result, kept.
- **Amendment (labelled, after first run):** same selective
  arm at n = 5000, 500 reps: 0 violations, nothing
  certified in 101/500 reps, mean ask rate 89.0% when
  certified. Certification is conservative (Holm over a
  101-point grid) and data-hungry; a coarser pre-specified
  grid is the documented lever.
- **CRC wrong-commit, alpha = 0.01, 2000 reps:** mean true
  rate 0.00958 ± 0.00010, at or below alpha as the
  expectation guarantee requires; mean ask rate 80.2%
  (cheaper than LTT's 88.1%, weaker statement).

## Real sources (weak NB, half calibration / half held-out)

Same alphas every source: selective 0.02, wrong-commit
0.01, delta 0.10.

- **Selective risk ≤ 2% certified nothing** on BANKING77
  (n_cal 1,540), AG News (3,800) or FEVER claim-only (500).
  The point-estimate door would have shipped a threshold on
  BANKING77/FEVER and always-ask on AG News. Honest
  negative: tight selective ceilings need far more
  calibration data or a stronger signal than these.
- **Wrong-commit ≤ 1% certified on all three**, held-out
  rates inside alpha each time: BANKING77 threshold 0.95,
  ask 59.0%, held-out wrong-commit 0.39% (insurance +6.5
  points of asks); AG News threshold 1.00 (saturated NB
  margins), ask 87.6%, held-out 0.21% (insurance +21.6);
  FEVER threshold 0.97, ask 98.8%, held-out 0.40%
  (insurance +4.2) — certified but near-useless as a
  deployment: selective risk among the few commits was
  16.7% calibration / 25% held-out. The certificate covers
  the named metric only, which is exactly why the result
  names it.
- **CRC** chose lower thresholds (BANKING77 0.92 vs LTT
  0.95; FEVER 0.93 vs 0.97; AG News same 1.00), held-out
  wrong-commit BANKING77 0.45%, AG News 0.21%, FEVER 0.80%,
  all inside alpha on
  these draws (expectation statement, not per-draw).
- **Recalibrators:** beta won AG News (held-out log-loss
  identity 0.909 → 0.285) and Platt FEVER (0.916 → 0.679);
  isotonic never won (CV log-loss worst among the
  recalibrators on all three; identity was far worse on
  AG News/FEVER).
  BANKING77: beta won the CV race by 0.0013 but held-out
  log-loss was slightly worse than identity (0.3270 vs
  0.3263). Do-no-harm is a CV estimate, not a guarantee;
  documented, default `min_improvement` not tuned to this
  held-out result.
- **AURC / excess AURC (held-out):** BANKING77 0.048 /
  0.027 (random 0.199), AG News 0.035 / 0.028 (random
  0.115), FEVER 0.526 / 0.302 (random 0.588) — excess
  AURC separates ranking quality from base error rate as
  intended; FEVER's signal ranks barely better than its
  error rate suggests.
- **Sensitivity:** refit break-even cost ratio at
  reliability 1: BANKING77 ≈ 1.02, AG News ≈ 2.03, FEVER
  ≈ 1.01 (weak signal, huge error cost at ratio 20, so
  asking pays almost everywhere). Break-even reliability
  at cost ratio 20: AG News ≈ 0.61, FEVER ≈ 0.41,
  BANKING77 none on grid (pays at every reliability
  tested, down to 0.4).

## Refusals, by design

Total priced loss / ΔL certification refused (non-monotone
in threshold); CRC selective-risk refused (ratio, not a
bounded per-case loss); raw-score signals require a
pre-specified grid; empty commit set never certified for
selective risk. Unit-tested in `tests/test_assurance.py`.
