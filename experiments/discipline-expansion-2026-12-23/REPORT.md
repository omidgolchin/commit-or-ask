# Discipline expansion validation — 2026-12-23

Protocol frozen pre-run (`PROTOCOL.md`), one labelled addendum
(calibration arm after SECOM negative). Data downloaded, not
redistributed (`data/` excluded from push). Costs/latency are a
declared synthetic overlay: no public dataset joins scores, costs,
latency and outcome. This validates mechanics and cost
sensitivity, not field efficacy.

## Action commits

| Arm | Gate loss | Always-commit | Delta [95% CI] | Ask rate | Wrong/100 |
|---|---|---|---|---|---|
| AI4I 2020 (synthetic PdM, n=5,000) | 0.445 | 1.348 | -0.903 [-1.112, -0.713] | 26.9% | 3.92 -> 1.18 |
| SECOM (real line, n=784) | 8.384 | 8.393 | -0.009 [-0.045, +0.018] | 1.7% | 73.6 -> 73.3 |
| SECOM calibrated (addendum) | 0.995 | 6.429 | -5.434 [-6.848, -4.096] | 99.5% | 27.6 -> 0.0 |
| AI4I calibrated (addendum) | 0.544 | 1.364 | -0.820 [-1.034, -0.607] | 45.0% | 3.88 -> 0.80 |

SECOM is the honest headline: saturated, mostly-wrong NB
probabilities look safe to commit, so the gate barely asks and
buys nothing. Calibration flips it to asking ~everything — the
model has no usable signal and the gate correctly refuses, which
is not a deployable inspection policy either. Lesson documented
in docs/action.md: calibration is a prerequisite; a gate cannot
manufacture signal. Always-ask loss 1.0 on both raw arms also
shows the declared ask cost was cheap relative to escape costs.

Latency/safety arm: safety-critical + ask latency 30s vs deadline
10s routed 100% stop, 0 wrong commits, both datasets
(behavioural, unit-tested). Capacity arm: AI4I 1,344 uncapped
asks rationed to 250; SECOM capacity non-binding (13 asks).

## Screening

Superconductivity (UCI 464), ridge, tau=77K, budget 50/500 pool,
20 replicated pools, test_sd=2K, resid sd 17.4K, 18.3% above tau:

| Strategy | Mean payoff (summed K above tau) |
|---|---|
| voi | 783.8 |
| ucb | 764.5 |
| mean | 764.3 |
| random median | 511.9 |
| uncertainty | 504.2 |
| no_test | 433.3 |

Pool-to-pool intervals wide/overlapping; VoI edge over mean/UCB
is modest and conditional (constant predictive sd limits
discrimination). Correlated simulation: correlated greedy 12.98
< independent 14.41, random 13.30 — negative, documented; group
caps remain the operational diversity tool.

Raw numbers: `results.json`. Rerun: download SECOM/AI4I/
superconductivity zips from UCI into `data/`, run
`run_validation.py`.

## Group-constrained thresholds (addendum 2)
AI4I product types L/M/H, ceiling 1%: held-out worst-group wrong
rate 1.15% single -> 1.00% group; groups meeting ceiling 2/3 ->
3/3; ask 20.6% -> 21.0%; loss@20 0.394 -> 0.382.

## Screening referral (addendum 3)
AI4I, fn=100/fp=5/ask=1, floor 0.95: calibration sensitivity
95.6% ask 37.1%; held-out sensitivity 94.2% (floor missed),
ask 36.6%, loss 0.546.
