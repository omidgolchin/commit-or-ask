# Protocol 1 — estimated-weight allocation on HotpotQA (frozen 2026-12-21, before run)

## Question
Does allocating a fixed ask budget by weights estimated from calibration
data beat (a) independent pooled-threshold gate and (b) position-assumed
allocation, at matched total ask rate?

## Data / episode / loss
Identical to experiments/hotpotqa/PROTOCOL_2026-12-21.md: HotpotQA dev
distractor 7,405, seed 20261221 split cal 3,702 / test 3,703, TF-IDF
2-hop, hop-2 query conditioned on hop-1 commit, margin signal,
oracle-ask labelled, cost_ratio 20, budget 0.15/step primary,
0.10/0.25 sensitivity, noisy-ask p=0.85 sensitivity.

## Estimated weights (calibration only, always-commit logs)
For hop h in {1,2}: err_h = calibration wrong-commit rate at hop h.
Downstream damage d_1 = P(hop2 wrong | hop1 wrong) - P(hop2 wrong |
hop1 correct) on calibration, clipped at >=0; d_2 = 0.
Weight w_h = err_h * (1 + d_h).
Thresholds: base = budget quantile of margin_h / w_h over pooled
calibration steps; threshold_h = base * w_h. Ask at hop h iff
margin < threshold_h. (Higher weight => higher threshold => more asks.)
Position-allocated comparator: original rule, threshold scaled by
1+0.5*steps_remaining. Independent: pooled margin quantile.

## Estimand / inference
Primary: paired per-episode loss difference estimated-weight minus
independent, test half, 95% bootstrap by question (2,000, paired).
Secondary: estimated minus position-allocated; each vs never-ask;
ask rates (match required |diff|<0.01 for a claim); asks by hop;
wrong/episode; both-gold. Claim "beats" only if CI excludes 0
(negative) and rates match. CI including 0 = no demonstrated advantage.

## Power
n=3,703 paired. Prior paired SD 3.66 => MDE(80%, two-sided 5%)
=2.8*3.66/sqrt(3703)≈0.17 ask-units/episode. Report interval as bound
if smaller. No retune after seeing test results; changes = addendum.

## Verification
Independent recomputation script (separate implementation of policy
loss from saved per-episode picks/losses + threshold/weight check
from calibration logs) must match primary delta exactly.
