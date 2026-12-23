# Staleness validation report (2026-12-22)

**Labelled simulation on real scores, not a real time-split.** BANKING77 logged top-10 scores (cal 1,998 / test 3,080); ages Uniform(0, 120) days and gold drift q(age) = 0.6 * (1 - exp(-age/45d)) simulated per PROTOCOL.md (frozen pre-run). Half-life 30 days primary (caller-chosen, not fitted to the drift); 15/60 sensitivity. Means (sd) over 20 replicates; sd is age/drift simulation noise on fixed scores.

## A. Age-labelled calibration, drift

| arm | AUROC | error | dL cost-20 | ask cost-20 | dL budget-10% | ask budget |
|---|---|---|---|---|---|---|
| plain | 0.656 (0.009) | 0.484 (0.006) | -8.676 (0.125) | 1.000 (0.000) | -1.662 (0.039) | 0.118 (0.000) |
| age_weighted_hl15 | 0.660 (0.013) | 0.484 (0.006) | -8.672 (0.132) | 0.990 (0.008) | -1.434 (0.086) | 0.111 (0.008) |
| age_weighted_hl30 | 0.680 (0.013) | 0.484 (0.006) | -8.675 (0.126) | 0.990 (0.007) | -1.642 (0.080) | 0.116 (0.005) |
| age_weighted_hl60 | 0.696 (0.012) | 0.484 (0.006) | -8.675 (0.127) | 0.988 (0.008) | -1.710 (0.075) | 0.119 (0.005) |

Paired age-weighted (hl=30) minus plain: AUROC +0.025 (sd 0.014), budget-10% dL +0.020 (sd 0.071), cost-20 dL +0.001 (sd 0.006). Negative dL diff = weighting saves loss.
Cost-20 always-ask replicates: plain 20/20, age-weighted hl=30 1/20.

## B. Fresh calibration, stale deployment (drift)

| arm | AUROC | error | dL cost-20 | ask cost-20 | dL budget-10% | ask budget |
|---|---|---|---|---|---|---|
| plain | 0.656 (0.009) | 0.484 (0.006) | -6.320 (0.090) | 0.617 (0.000) | -1.662 (0.039) | 0.118 (0.000) |
| age_weighted_hl15 | 0.660 (0.013) | 0.484 (0.006) | -8.676 (0.125) | 1.000 (0.000) | -8.202 (0.121) | 0.851 (0.005) |
| age_weighted_hl30 | 0.680 (0.013) | 0.484 (0.006) | -8.676 (0.125) | 1.000 (0.000) | -7.273 (0.139) | 0.700 (0.007) |
| age_weighted_hl60 | 0.696 (0.012) | 0.484 (0.006) | -8.676 (0.125) | 1.000 (0.000) | -4.701 (0.119) | 0.398 (0.009) |

Paired age-weighted (hl=30) minus plain: AUROC +0.025 (sd 0.014), budget-10% dL -5.611 (sd 0.131), cost-20 dL -2.356 (sd 0.106). Negative dL diff = weighting saves loss.
Cost-20 always-ask replicates: plain 0/20, age-weighted hl=30 17/20.

**Ask-rate artefact warning:** the weighted arm transforms only the test side, so its margins shrink against a fresh-fitted threshold and the achieved ask rate (budget door 0.700, cost-20 door 1.000) is far above the plain arm's (0.118 / 0.617) and far above the 10% budget. Its delta_L advantage is mostly asking more at cost-20 pricing, not a like-for-like budget improvement; the matched-ask comparison is scenario A, and AUROC is the threshold-free ranking comparison.

## A control. Age-labelled calibration, no drift

| arm | AUROC | error | dL cost-20 | ask cost-20 | dL budget-10% | ask budget |
|---|---|---|---|---|---|---|
| plain | 0.879 (0.000) | 0.212 (0.000) | -3.558 (0.000) | 0.617 (0.000) | -1.441 (0.000) | 0.118 (0.000) |
| age_weighted_hl15 | 0.625 (0.008) | 0.212 (0.000) | -3.229 (0.019) | 0.983 (0.016) | -0.874 (0.044) | 0.111 (0.008) |
| age_weighted_hl30 | 0.694 (0.008) | 0.212 (0.000) | -3.228 (0.018) | 0.974 (0.026) | -1.315 (0.054) | 0.116 (0.005) |
| age_weighted_hl60 | 0.755 (0.007) | 0.212 (0.000) | -3.230 (0.020) | 0.965 (0.031) | -1.451 (0.054) | 0.119 (0.005) |

Paired age-weighted (hl=30) minus plain: AUROC -0.185 (sd 0.008), budget-10% dL +0.126 (sd 0.054), cost-20 dL +0.331 (sd 0.018). Negative dL diff = weighting saves loss.
Cost-20 always-ask replicates: plain 0/20, age-weighted hl=30 1/20.

## B control. Fresh calibration, no drift

| arm | AUROC | error | dL cost-20 | ask cost-20 | dL budget-10% | ask budget |
|---|---|---|---|---|---|---|
| plain | 0.879 (0.000) | 0.212 (0.000) | -3.558 (0.000) | 0.617 (0.000) | -1.441 (0.000) | 0.118 (0.000) |
| age_weighted_hl15 | 0.625 (0.008) | 0.212 (0.000) | -3.234 (0.000) | 1.000 (0.000) | -3.050 (0.037) | 0.851 (0.005) |
| age_weighted_hl30 | 0.694 (0.008) | 0.212 (0.000) | -3.234 (0.000) | 1.000 (0.000) | -2.870 (0.042) | 0.700 (0.007) |
| age_weighted_hl60 | 0.755 (0.007) | 0.212 (0.000) | -3.234 (0.000) | 1.000 (0.000) | -2.496 (0.064) | 0.398 (0.009) |

Paired age-weighted (hl=30) minus plain: AUROC -0.185 (sd 0.008), budget-10% dL -1.429 (sd 0.042), cost-20 dL +0.324 (sd 0.000). Negative dL diff = weighting saves loss.
Cost-20 always-ask replicates: plain 0/20, age-weighted hl=30 17/20.

**Ask-rate artefact warning:** the weighted arm transforms only the test side, so its margins shrink against a fresh-fitted threshold and the achieved ask rate (budget door 0.700, cost-20 door 1.000) is far above the plain arm's (0.118 / 0.617) and far above the 10% budget. Its delta_L advantage is mostly asking more at cost-20 pricing, not a like-for-like budget improvement; the matched-ask comparison is scenario A, and AUROC is the threshold-free ranking comparison.

## Triage top-10% error (test, drifted gold)

stale_triage (hl=30) 0.780 (0.023) vs plain triage 0.766 (0.020); test error rate under drift 0.484 (0.006). Top decile = 308 cases.

## age_report (test, replicate 0, drifted gold)

# Age report: error and margin by context age

n=3080 cases (3080 known gold), overall error rate 0.489, AUROC 0.645. Ages 0.028365 to 119.994 (mean 60.0111), caller's units. Score type: probabilities.

| age bin | n | known gold | error rate | mean margin | mean top1 | AUROC | overconfidence gap |
|---|---|---|---|---|---|---|---|
| 0-30 | 775 | 775 | 0.317 | 0.828 | 0.896 | 0.759 | 0.213 |
| 30-60 | 769 | 769 | 0.482 | 0.839 | 0.899 | 0.659 | 0.382 |
| 60-90 | 744 | 744 | 0.574 | 0.823 | 0.890 | 0.631 | 0.464 |
| 90-120 | 792 | 792 | 0.585 | 0.831 | 0.897 | 0.574 | 0.481 |

## Trend (youngest vs oldest labelled bin)

Error rate 0.317 (bin 0) to 0.585 (bin 3), diff +0.267; mean margin diff +0.003. descriptive youngest-vs-oldest bin comparison; no significance claim -- read the bin counts.

## Recalibration by age bin

- Bin 0 (age 0-30): enough gold to recalibrate this bin: margin threshold inf (always ask) at cost_ratio=20 (ask rate 1.000 on this bin), or 0.263854 at ask_budget=0.1 (achieved ask rate 0.099); fitted and measured on the same bin, so treat as a starting point and validate held-out before deploying per-age thresholds; note: cost ratio 20 asks on every calibration case (ask rate 1.0): at this price asking everything is cheapest, so delta_L prices always-asking, not evidence the signal works. A budget door (ask_budget=...) or a lower cost ratio is usually the deployable version. Temperature 3.86 on log-probabilities (T > 1 softens overconfident margins at this age)
- Bin 1 (age 30-60): enough gold to recalibrate this bin: margin threshold inf (always ask) at cost_ratio=20 (ask rate 1.000 on this bin), or 0.305546 at ask_budget=0.1 (achieved ask rate 0.099); fitted and measured on the same bin, so treat as a starting point and validate held-out before deploying per-age thresholds; note: cost ratio 20 asks on every calibration case (ask rate 1.0): at this price asking everything is cheapest, so delta_L prices always-asking, not evidence the signal works. A budget door (ask_budget=...) or a lower cost ratio is usually the deployable version. Temperature 6.57 on log-probabilities (T > 1 softens overconfident margins at this age)
- Bin 2 (age 60-90): enough gold to recalibrate this bin: margin threshold inf (always ask) at cost_ratio=20 (ask rate 1.000 on this bin), or 0.238132 at ask_budget=0.1 (achieved ask rate 0.099); fitted and measured on the same bin, so treat as a starting point and validate held-out before deploying per-age thresholds; note: cost ratio 20 asks on every calibration case (ask rate 1.0): at this price asking everything is cheapest, so delta_L prices always-asking, not evidence the signal works. A budget door (ask_budget=...) or a lower cost ratio is usually the deployable version. Temperature 8.48 on log-probabilities (T > 1 softens overconfident margins at this age)
- Bin 3 (age 90-120): enough gold to recalibrate this bin: margin threshold inf (always ask) at cost_ratio=20 (ask rate 1.000 on this bin), or 0.317189 at ask_budget=0.1 (achieved ask rate 0.100); fitted and measured on the same bin, so treat as a starting point and validate held-out before deploying per-age thresholds; note: cost ratio 20 asks on every calibration case (ask rate 1.0): at this price asking everything is cheapest, so delta_L prices always-asking, not evidence the signal works. A budget door (ask_budget=...) or a lower cost ratio is usually the deployable version. Temperature 9.28 on log-probabilities (T > 1 softens overconfident margins at this age)

## Suggestions

- confident-but-stale signature: error rises with age (0.317 youngest bin to 0.585 oldest) while mean margin barely moves (+0.003) -- the gate cannot see these errors coming from the scores alone. Candidate defences: age_weighted_cases before the gate, per-age thresholds where bins have enough gold, or refreshing context past an age limit

## Caveats

- age is a proxy for staleness, not a measurement; half_life is caller-chosen, not learned; a confident-but-stale case cannot be identified per case without gold
- age bins describe this labelled sample; case mix can confound age (old cases may be harder for reasons unrelated to staleness)
- per-bin thresholds/temperatures are fitted and measured on the same bin; validate held-out before deploying per-age recalibration
- unknown-gold cases are excluded from error rates; if unknownness correlates with age or difficulty, the age gradient is biased

## Expectations vs outcome (protocol, stated pre-run)

- AUROC under drift: improved as expected, +0.025 paired (hl=30), in both scenarios (same test ranking).
- Budget-door delta_L under drift: **not** improved in the matched-ask scenario A (+0.020 paired, sd 0.071) despite the AUROC gain; hl=60 did improve it slightly, hl=15 worsened it -- the pre-chosen 30d half-life is too aggressive for ages up to 120d under this drift, and AUROC gains need not land in the asked decile. Scenario B's budget delta_L is an ask-rate artefact (see warning above), not evidence.
- Cost-20 door under drift degenerated: error rate 0.484 makes always-asking cheapest at that price, so cost-20 delta_L prices always-asking in nearly every arm and says little about the signal.
- No-drift cost: as expected and large. In scenario A control, weighting at hl=30 dropped AUROC by 0.185 and worsened budget delta_L by +0.126 -- when age carries no error information, shrinking margins by age destroys ranking the gate already had.
- age_report signature: as expected -- error rises by age bin while mean margin is flat (table above), and per-bin temperature rises with age.

## Reading this honestly

- The drift is assumed, not observed. Any drift whose error rate rises with age favours an age-aware ranking; these numbers price the mechanism under the stated drift (deliberately not the weighting formula: cap 0.6, timescale 45d vs half-life 30d), they do not show that a real deployment drifts, or at what rate.
- The no-drift controls price the false assumption: weighting spends asks on old-but-fine cases and, at matched ask rate, badly damages the error ranking.
- Calibration in scenario A uses drifted labels across ages -- a deployment that can do that can also recalibrate per age bin (see age_report above). Scenario B shows weighting alone, against a fresh-fitted threshold, is a blunt ask-more dial: it does not respect a fitted ask budget, so deploy it only with the ask volume priced, or recalibrate the threshold on age-weighted calibration cases.
- Confident-but-stale cases are undetectable per case here by construction (drifted gold is uniform over candidates); age weighting only asks more on old cases as a class.
