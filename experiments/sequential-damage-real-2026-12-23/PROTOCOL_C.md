# Arm C — improved sequential damage estimators (protocol, frozen before candidate runs)

Date frozen: 2026-12-23, before any candidate estimator was run.
Prior evidence (verification-2026-12-22/sequential-damage.md) is known
and motivated the candidates; candidate definitions, regimes, contrasts
and adoption criteria below are fixed before seeing candidate results.
Prototype only: no `src/` edits, no push. $0/CPU.

## Problem with the current estimator

Library `estimated` weight per steps-remaining bucket:
`err * (1 + damage)`, `damage = max(0, P(next wrong | this wrong) -
P(next wrong | this correct))` from calibration logs. Known defects:
(1) associational — episode-difficulty confounding inflates it
(measured 0.29 at shift sd 1.5 with zero causal damage; policy harm
+0.036/episode vs err-only); (2) next-step-only and capped
(`1+damage <= 2`) however many steps remain — under-corrects early
buckets when contamination compounds over many steps; (3) floored at
0, so estimation noise gives positive bias in small buckets
(~0.01 at calibration n=3,000, larger when small). On HotpotQA the
term was point-harmful (+0.012/episode at budget 0.15, CI includes 0).

## Candidates (only the damage number changes; construction fixed)

Calibration input per episode: per-step (confidence = margin signal,
correct/None) on the always-commit log. Bucket = steps remaining.
Weight = `err_bucket * (1 + damage_arm)`, err floored to half an
error if 0 (as library), damage 0 at remaining=0, thresholds by the
library budget-quantile construction (confidence/weight). Arms:

- `err_only` — damage 0 (ablation control).
- `current` — library damage (control; must reproduce prior numbers
  in overlapping cells up to seed/rep identity).
- `adj_strat` — difficulty-adjusted, next-step. Difficulty proxy for
  step t: mean confidence of steps before t, or conf_t itself at
  t=0 (pre-treatment w.r.t. step t; downstream confidences are
  mediators and are not conditioned on). Within bucket, pairs split
  into rank quintiles of the proxy; stratum damage (unfloored)
  standardised by stratum pair share over usable strata (both
  conditional groups non-empty); floored at 0 at the end. Fallback to
  `current` if usable strata cover <50% of pairs or <100 pairs.
- `adj_reg` — same proxy, linear-probability OLS per bucket:
  next_wrong ~ wrong_t + z + z^2, z = standardised proxy; damage =
  coefficient on wrong_t, floored at 0. Fallback as above (<30 pairs
  or singular).
- `se_shrink` — SE-aware soft flooring: `max(0, d - SE(d))`, d the
  unfloored next-step difference, SE from the two binomial groups.
- `gate` — significance gate: damage = max(0, d) if d/SE > 1.96,
  else 0.
- `cum` — multi-step cumulative: sum over lags 1..remaining of the
  unfloored excess P(step t+lag wrong | t wrong) - P(... | t
  correct), floored at 0, capped at `remaining`.
- `adj_cum` — `cum` with each lag's excess difficulty-adjusted by
  the `adj_strat` standardisation (same proxy/strata), summed
  unfloored, floored at 0, capped at `remaining`.

`independent` (one threshold) carried as context arm only.

## Regimes (all budget 0.15, cost_ratio 20, difficulty 1.0 unless stated)

Simulator = library latent simulator (5 steps, 4 candidates,
advantage gauss(1.6,1.1), flat contamination per wrong commit) and
the verification custom variant (shared per-episode difficulty shift
sd sigma, flat contamination increment). Calibration always-commit
logs matched to test regime. Seeds as verification: cal 1000+rep,
test 2000+rep, paired latent episodes across arms.

- A dose-response: contamination c in {0, 0.6, 1.0, 2.0}, sigma 0,
  cal 3,000 / test 6,000, 5 reps. (c=1, 2 = strong contamination.)
- B confounded boundary: c=0, sigma in {0.5, 1.0, 1.5}, same sizes,
  5 reps. (sigma=1.5 primary harm cell.)
- C mixed: c=1.0, sigma=1.0, same sizes, 5 reps. (Realistic case:
  causal damage plus confounding; adjustment must keep the causal
  part.)
- D small calibration: cal 250 / test 6,000, 10 reps, cells
  (c=0, sigma 0), (c=1.0, sigma 0), (c=0, sigma 1.5). Estimator-level
  endpoint: mean estimated damage by bucket (floored-at-0 bias at
  c=0); policy contrasts as elsewhere.
- E long episodes: 10 steps, c=1.0, cal 3,000 / test 6,000, 3 reps
  (next-step cap binds hardest).
- F HotpotQA: cached validation parquet + sequential-three common
  machinery, original split (cal 3,702 / test 3,703), interactive
  2-hop TF-IDF, oracle ask, flat cost 20, budgets {0.15 primary,
  0.10, 0.25}. Proxy at hop 1 is conf_1 (no earlier steps);
  `cum` == `current` and `adj_cum` == `adj_strat` by construction
  at 2 hops (identity check, not a result).

Diagnostic (not a gate): true causal next-step and cumulative damage
by bucket via counterfactual branching on 20,000 latent episodes
(seed 777) at c in {1.0, 2.0} and mixed (c=1, sigma=1): downstream
wrong counts with contamination level raised by one wrong commit at
step t vs baseline, pre-t history and downstream always-commit
dynamics held fixed. Compare each arm's mean estimated damage to it.

## Contrasts and inference

Per cell, per arm: loss/episode (ask-units), achieved ask rate;
paired per-episode differences arm - err_only (damage value),
arm - current (improvement), arm - independent (context), pooled
across reps, cluster bootstrap over episodes (2,000 resamples, fixed
seed), 95% percentile CI. Ask-rate difference vs err_only reported;
>0.2pp flags a matched-rate failure for that cell.

## Adoption criterion (per estimator, pre-stated)

Implement (recommend) only if ALL hold:

1. Retains strong-contamination gain: at c=1.0 and c=2.0,
   arm - err_only point <= 0.8 * (current - err_only point)
   (keeps >=80% of the gain, both negative) and arm - current CI
   upper bound <= +0.03/episode (non-inferiority margin).
2. Reduces confounded harm: at sigma=1.5, arm - err_only point
   <= max(+0.01, 0.5 * (current - err_only point)).
3. Does not hurt HotpotQA: at budget 0.15, arm - current point
   <= +0.02/episode and arm - err_only point <= +0.03.
4. Invents nothing at c=0: |arm - err_only| point <= 0.02/episode.
5. No matched-rate failure (>0.2pp ask diff) in primary cells
   (A c=1/2, B sigma=1.5, F budget 0.15).

Interpretation rules, also pre-stated: an arm indistinguishable from
`current` in all large-calibration cells and differing only in D is
at most a small-bucket guard, not a confounding fix (shrinkage/gate
cannot remove associational damage that is real in the logs and
precisely estimated). Failing (2) while passing (1) with a larger
gain (expected risk for `cum`) is a reject as a default; it may be
reported as an opt-in only if the confounded harm is bounded and
labelled. Mixed cell C and long-episode cell E are supporting
evidence: a recommended arm should not be point-worse than `current`
by >0.03 in C, and E is where cumulative arms must show their value
if anywhere.
