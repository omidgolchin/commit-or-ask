# Assurance: certified ceilings, recalibration, AURC, break-even

The budget/target doors in `Gate.fit` are calibration point
estimates: they meet the ceiling on the calibration sample,
with no finite-sample statement held-out. This module is the
guarantee-bearing version of that door, plus the three cheap
companions the 2026-12-30 literature review ranked with it
(`experiments/lit-review-2026-12-30/`). Validation, including
the negatives: `experiments/assurance-2026-12-30/REPORT.md`.

## Certified threshold (Learn-then-Test style)

```python
from commit_or_ask import certified_threshold

r = certified_threshold(cal_cases, cal_gold, alpha=0.01,
                        delta=0.10, metric="wrong_commit_rate",
                        score_type="probabilities")
r["chosen_threshold"]          # cheapest-ask certified threshold
r["guarantee"]["statement"]    # named guarantee type + assumptions
r["insurance_extra_ask_rate"]  # extra asks vs point-estimate ceiling
```

A grid of thresholds fixed **before** seeing calibration data
(default 0.00–1.00 by 0.01 for signals on [0, 1]; pass
`thresholds=` for raw-score signals or a coarser grid — fewer
grid points means less multiplicity correction under
Holm/Bonferroni, traded against coarser threshold resolution,
so insurance may get cheaper or dearer) is tested against
`H: true metric > alpha` with exact binomial p-values.
Multiple-testing correction (fixed-sequence for
`wrong_commit_rate`, whose p-value is monotone in the
threshold; Holm for `selective_risk`, whose is not) controls
the family-wise error rate at `delta`: with probability at
least `1 - delta` over the calibration draw, every certified
threshold truly meets the ceiling, so the chosen
cheapest-ask one does. Selective risk conditions on the
committed count (committed cases are i.i.d. from the
conditional distribution); an empty commit set is never
certified as meeting a selective-risk ceiling — its selective
risk is undefined, not zero.

Nothing certifying is a real outcome, returned as
`chosen=None, only_always_ask=True` with a fallback note —
not silently replaced by the point-estimate threshold. In
validation, selective risk ≤ 2% certified nothing on
BANKING77, AG News or FEVER at the calibration sizes
available (1,540 / 3,800 / 500): certification at tight
alpha is data-hungry, and the honest answer is more
calibration cases or a relaxed alpha, not a weaker method
wearing a guarantee's clothes.

## CRC expectation ceiling (wrong-commit only)

`crc_threshold` is conformal risk control style: smallest
grid threshold whose corrected empirical wrong-commit rate
`n/(n+1)·empirical + 1/(n+1)` is at most alpha. The
guarantee is an **expectation** over calibration and
deployment draws together under exchangeability — weaker
per-deployment than Learn-then-Test, labelled as such on the
result, and usually cheaper in asks.

Both functions refuse what they do not certify, with reasons:
total priced loss / ΔL is **non-monotone** in the threshold
(asking more first helps, then hurts), so CRC does not apply
to it and this implementation's binomial p-values do not
cover it (Learn-then-Test in general can certify a
total-loss ceiling over a finite grid with valid p-values
for the bounded per-case loss; ΔL additionally needs the
always-commit baseline). Selective risk is a ratio, not the
expectation of a bounded per-case loss, so CRC refuses it.
Certify an error component, price the ask side separately.

Assumptions on every result: calibration and deployment from
the same distribution, grid fixed in advance, gold correct.
Under shift the certificate is void; re-certify on fresh
calibration data (`shift_check` is the staleness alarm).

## Recalibrators with a do-no-harm race

```python
from commit_or_ask import recalibrate, apply_recalibrator

race = recalibrate(top1_probs, correct)   # calibration split
race["method"]                            # may be "identity"
calibrated = apply_recalibrator(live_probs, race)
```

Identity, Platt, beta (Kull et al.) and isotonic (PAVA) are
raced by stratified cross-validated log-loss; the winner
must beat identity out-of-fold by more than
`min_improvement` or identity is chosen and reported as the
choice. On already-calibrated probabilities identity wins
(unit test); on NB probabilities identity lost badly on AG
News/FEVER (held-out log-loss 0.91→0.29, 0.92→0.68) and won
on BANKING77 in held-out terms despite beta winning the CV
race by 0.0013 — do-no-harm here is a cross-validated
estimate, not a guarantee, and identity's scores stay in the
result so the comparison is auditable.

## AURC: threshold-free ranking quality

`aurc_report(gate, cases, gold)` returns area under the
risk–coverage curve (mean selective risk over coverage,
ties averaged over random tie-breaking), the oracle-ordering
AURC, **excess AURC** (ranking quality with base error rate
removed), the random reference (= error rate) and AUROC.
It complements ΔL at a chosen price; it does not replace
pricing.

## Sensitivity and break-even

`sensitivity_curves(cal, cal_gold, test, test_gold, cost_ratios=[5, 20, 100])` refits
the threshold at each (cost_ratio, answer_reliability) cell
and measures ΔL on test, with break-even crossings
interpolated between grid points (log scale for cost ratio),
never extrapolated; `pays_everywhere_on_grid` /
`pays_nowhere_on_grid` say when the grid does not bracket a
crossing. `break_even_prices(gate, cases, gold)` is the
exact analytic crossing for one frozen deployed threshold:
ΔL is linear in both price and reliability, so the
break-even cost ratio and reliability are closed-form.
Pass held-out cases for an honest number.
