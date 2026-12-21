# Protocol — sequential commit-or-ask experiment (frozen 2026-12-20)

Written before the run. Any change after seeing results goes in a
dated addendum, not into this file.

## Question

At a matched total ask rate, does a budget-allocated sequential gate
(thresholds per steps-remaining, fitted jointly under a common shadow
price for asks, wrong-commit cost weighted by downstream propagation)
beat an independent per-step gate (one pooled threshold) on multi-step
episodes where early wrong commits contaminate later steps?

## Estimand (primary)

Paired per-episode loss difference, allocated minus independent,
averaged over test episodes. Loss in units of one ask: ask = 1,
wrong commit = cost_ratio, compounding enters through contamination
of later steps (not double-charged as a weight in simulation).
Negative favours allocated. 95% cluster bootstrap over episodes
(paired differences), 2,000 resamples.

Secondary: each policy versus never-ask; oracle bound; achieved ask
rates (the match check); wrong commits per episode.

## Testbed (synthetic, labelled as such)

Latent episodes, 5 steps, 4 candidates per step. Gold candidate
advantage ~ N(1.6, 1.1) in logit units, candidate noise N(0, 1).
Contamination: each wrong commit subtracts 0.6 from the gold
advantage at every later step. Policies run interactively on
identical latent episodes (common random numbers); only their
decisions differ. Calibration episodes are logged as an
always-commit system would record them (scores already contaminated
by earlier wrong top picks), 3,000 episodes, seed 20261220.
Test: 6,000 latent episodes, seed 20261221. Disjoint seeds.

## Policies and parameters (frozen)

- cost_ratio = 20, propagation (fitting weight) = 0.5,
  ask_budget = 0.15 asks per step, signal = margin,
  answer_reliability = 1.0 primary.
- Independent and allocated thresholds fitted on calibration only,
  both to the same ask budget.
- Sensitivity (secondary, same protocol): contamination in
  {0, 0.3, 1.0}; ask_budget in {0.10, 0.25};
  answer_reliability = 0.85. Contamination 0 is the negative
  control: with no compounding, allocation should buy ~nothing
  beyond position noise.

## Power

Paired design. Assumed SD of paired per-episode loss differences:
5 ask-units (conservative; pairing on identical latent episodes
removes most episode-level variance). Minimum detectable effect at
80% power, two-sided 5%: 2.8 * 5 / sqrt(6000) = 0.18 ask-units per
episode. If the true advantage is below that, the honest report is
"smaller than 0.18 or absent", not a tuned re-run.

## Interpretation rules (frozen)

- Allocated beats independent only if the primary interval excludes
  zero on the negative side AND achieved ask rates differ by < 0.01.
- If the interval includes zero, report no demonstrated advantage at
  this scale, with the interval as the bound.
- The contamination-0 control is reported whatever it shows; a large
  allocated advantage there would indict the fitting procedure, not
  support the claim.
- Synthetic results demonstrate the mechanism under stated
  assumptions. They estimate nothing about any real system.
