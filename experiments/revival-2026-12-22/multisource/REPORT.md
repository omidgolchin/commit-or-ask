# Multisource (conflicting evidence) revival: earned penalty, triage-only, reliability weights

Protocol frozen before the run: `PROTOCOL.md`. Same four datasets, splits, sources and gate as the prior runs (always-on penalty budget diff: BANKING77 -0.2016 helped; AG News +0.0037, FEVER -0.0433 with dissent anti-predicting at AUROC 0.4026, HotpotQA +0.0143 -- not demonstrated). Earned penalty applies strength 1.0 only if calibration dissent predicts error (disagreement AUROC >= 0.55, disagree error above agree error, >= 30 known-gold cases per subset), else abstains at strength 0. Reliability weights are proportional to Laplace-smoothed calibration accuracy. Same test sets with prior results known: guard-behaviour check, not independent confirmation.

## Summary

| dataset | earned verdict (cal AUROC) | earned vs margin budget diff [95% CI] | reliability vs margin budget diff [95% CI] | triage top-decile enrichment (disagreement vs margin) |
|---|---|---|---|---|
| BANKING77 (77 intents) | apply (0.875) | -0.2016 [-0.3260, -0.0782] | -0.0133 [-0.0386, +0.0117] | 3.77x vs 3.33x |
| AG News (4 classes) | apply (0.840) | +0.0037 [-0.0155, +0.0213] | +0.0000 [+0.0000, +0.0000] | 4.46x vs 4.70x |
| FEVER (3 classes, gold evidence given) | abstain (0.418) | +0.0000 [+0.0000, +0.0000] | +0.0087 [-0.2365, +0.2438] | 0.68x vs 1.31x |
| HotpotQA (single-step paragraph retrieval) | apply (0.592) | +0.0143 [-0.0427, +0.0699] | -0.0043 [-0.0159, +0.0019] | 1.86x vs 2.93x |

## BANKING77 (77 intents)

Same as experiments/multisource-2026-12-22: NB + TF-IDF cosine kNN trained on 8,005 rows, thresholds fitted on 1,998 calibration rows, official test split (3,080).

Calibration n=1998, test n=3080. Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10; thresholds, earned verdict and reliability weights from calibration only.

### Calibration evidence (what the guard saw)

- Earned penalty (equal weights): **apply**, effective strength 1.000. Calibration disagreement AUROC 0.8749; fused error agree 0.0654 (n=1576) vs disagree 0.6137 (n=422).
  - pass: known-gold subsets agree n=1576, disagree n=422, need at least 30 each
  - pass: calibration disagreement AUROC 0.875 vs min_auroc 0.550 (0.5 is chance; below 0.5 dissent anti-predicts error)
  - pass: calibration fused error disagree 0.614 vs agree 0.065
- Reliability weights ['0.4969', '0.5031'] from calibration accuracies A 0.8068 (1612/1998), B 0.8168 (1632/1998).
- Earned penalty on reliability fusion: **apply**, effective strength 1.000, calibration disagreement AUROC 0.8736.

### Test descriptives

- Source top-choice agreement 0.7692; mean disagreement 0.2501; disagreement AUROC 0.8754; fused error equal weights 0.1802, reliability weights 0.1802.
- Replication of prior always-on headline: prior budget diff -0.2016, this run -0.2016 (within 0.001: True).

### Arms (test; delta_L negative is good, cost 20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| margin_only | 0.1802 | 0.8937 | -1.3334 (0.121) | -2.9740 (0.455) |
| always_penalised_s1 | 0.1802 | 0.9042 | -1.5351 (0.121) | -2.9971 (0.470) |
| earned_penalty | 0.1802 | 0.9042 | -1.5351 (0.121) | -2.9971 (0.470) |
| reliability_margin_only | 0.1802 | 0.8942 | -1.3468 (0.121) | -2.9740 (0.455) |
| reliability_earned | 0.1802 | 0.9044 | -1.5409 (0.121) | -3.0016 (0.472) |

Triage-only gate cases are identical to margin_only (verified in the run); its ranking is measured below, not as a gate arm.

### Comparisons (paired bootstrap, 2,000 resamples)

| comparison | budget diff [95% CI] | verdict | price diff [95% CI] | AUROC diff [95% CI] |
|---|---|---|---|---|
| always_penalised_s1_minus_margin_only | -0.2016 [-0.3260, -0.0782] | helps | -0.0231 [-0.0597, +0.0081] | +0.0105 [+0.0061, +0.0148] |
| earned_penalty_minus_margin_only | -0.2016 [-0.3260, -0.0782] | helps | -0.0231 [-0.0597, +0.0081] | +0.0105 [+0.0061, +0.0148] |
| reliability_margin_only_minus_margin_only | -0.0133 [-0.0386, +0.0117] | not demonstrated | +0.0000 [-0.0188, +0.0192] | +0.0005 [-0.0011, +0.0021] |
| reliability_earned_minus_margin_only | -0.2075 [-0.3344, -0.0789] | helps | -0.0276 [-0.0718, +0.0107] | +0.0107 [+0.0062, +0.0153] |
| earned_penalty_minus_always_penalised_s1 | +0.0000 [+0.0000, +0.0000] | not demonstrated | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

### Triage-only ranking (top 10% of test cases)

Base fused error rate 0.1802. Top decile by disagreement (n=308): error rate 0.6786, captures 0.3766 of all errors (enrichment 3.77x). Top decile by lowest fused margin: error rate 0.6006, captures 0.3333 (enrichment 3.33x). Triage changes no scores and makes no gate decision; this prices it as a review queue only.

## AG News (4 classes)

Seeded stratified subsample of train.csv: 20,000 classifier-train (5,000/class) / 4,000 calibration (1,000/class), disjoint; evaluated on the full official test split (7,600). Source A: multinomial Naive Bayes, alpha=1, unigrams+bigrams, min_df=2. Source B: TF-IDF cosine kNN, unigrams, min_df=2, max_df=0.5, k=15, cosine-weighted vote shares.

Calibration n=4000, test n=7600. Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10; thresholds, earned verdict and reliability weights from calibration only.

### Calibration evidence (what the guard saw)

- Earned penalty (equal weights): **apply**, effective strength 1.000. Calibration disagreement AUROC 0.8397; fused error agree 0.0615 (n=3726) vs disagree 0.5219 (n=274).
  - pass: known-gold subsets agree n=3726, disagree n=274, need at least 30 each
  - pass: calibration disagreement AUROC 0.840 vs min_auroc 0.550 (0.5 is chance; below 0.5 dissent anti-predicts error)
  - pass: calibration fused error disagree 0.522 vs agree 0.061
- Reliability weights ['0.4997', '0.5003'] from calibration accuracies A 0.9042 (3617/4000), B 0.9052 (3621/4000).
- Earned penalty on reliability fusion: **apply**, effective strength 1.000, calibration disagreement AUROC 0.8397.

### Test descriptives

- Source top-choice agreement 0.9264; mean disagreement 0.0887; disagreement AUROC 0.8222; fused error equal weights 0.1041, reliability weights 0.1041.
- Replication of prior always-on headline: prior budget diff +0.0037, this run +0.0037 (within 0.001: True).

### Arms (test; delta_L negative is good, cost 20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| margin_only | 0.1041 | 0.8437 | -0.9268 (0.107) | -1.3417 (0.335) |
| always_penalised_s1 | 0.1041 | 0.8431 | -0.9232 (0.106) | -1.3453 (0.334) |
| earned_penalty | 0.1041 | 0.8431 | -0.9232 (0.106) | -1.3453 (0.334) |
| reliability_margin_only | 0.1041 | 0.8437 | -0.9268 (0.107) | -1.3417 (0.335) |
| reliability_earned | 0.1041 | 0.8431 | -0.9232 (0.106) | -1.3453 (0.334) |

Triage-only gate cases are identical to margin_only (verified in the run); its ranking is measured below, not as a gate arm.

### Comparisons (paired bootstrap, 2,000 resamples)

| comparison | budget diff [95% CI] | verdict | price diff [95% CI] | AUROC diff [95% CI] |
|---|---|---|---|---|
| always_penalised_s1_minus_margin_only | +0.0037 [-0.0155, +0.0213] | not demonstrated | -0.0036 [-0.0153, +0.0072] | -0.0006 [-0.0014, +0.0002] |
| earned_penalty_minus_margin_only | +0.0037 [-0.0155, +0.0213] | not demonstrated | -0.0036 [-0.0153, +0.0072] | -0.0006 [-0.0014, +0.0002] |
| reliability_margin_only_minus_margin_only | +0.0000 [+0.0000, +0.0000] | not demonstrated | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |
| reliability_earned_minus_margin_only | +0.0037 [-0.0155, +0.0213] | not demonstrated | -0.0036 [-0.0153, +0.0072] | -0.0006 [-0.0014, +0.0002] |
| earned_penalty_minus_always_penalised_s1 | +0.0000 [+0.0000, +0.0000] | not demonstrated | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

### Triage-only ranking (top 10% of test cases)

Base fused error rate 0.1041. Top decile by disagreement (n=760): error rate 0.4645, captures 0.4463 of all errors (enrichment 4.46x). Top decile by lowest fused margin: error rate 0.4895, captures 0.4703 (enrichment 4.70x). Triage changes no scores and makes no gate decision; this prices it as a review queue only.

## FEVER (3 classes, gold evidence given)

Sources trained on the 6,000-row train sample; validation sample split calibration/test grouped by original_id and stratified by label (seed 20261222). Source A: interaction-feature Naive Bayes as in fever/run.py (claim tokens, shared claim/evidence tokens x2, claim-only tokens, overlap bucket, negation/number flags; alpha=1, min_df=3, uniform prior). Source B: TF-IDF cosine kNN (k=15) over pooled claim+evidence text, unigrams, min_df=2, max_df=0.5. Both see the gold evidence.

Calibration n=1499, test n=1501. Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10; thresholds, earned verdict and reliability weights from calibration only.

### Calibration evidence (what the guard saw)

- Earned penalty (equal weights): **abstain**, effective strength 0.000. Calibration disagreement AUROC 0.4178; fused error agree 0.4621 (n=634) vs disagree 0.4347 (n=865).
  - pass: known-gold subsets agree n=634, disagree n=865, need at least 30 each
  - fail: calibration disagreement AUROC 0.418 vs min_auroc 0.550 (0.5 is chance; below 0.5 dissent anti-predicts error)
  - fail: calibration fused error disagree 0.435 vs agree 0.462
  - abstaining: fused cases go to the gate unchanged (margin-only); penalising dissent that does not predict error on calibration spends asks on the wrong cases
- Reliability weights ['0.6263', '0.3737'] from calibration accuracies A 0.5650 (847/1499), B 0.3369 (505/1499).
- Earned penalty on reliability fusion: **abstain**, effective strength 0.000, calibration disagreement AUROC 0.4128.

### Test descriptives

- Source top-choice agreement 0.4117; mean disagreement 0.4396; disagreement AUROC 0.4026; fused error equal weights 0.4290, reliability weights 0.4297.
- Replication of prior always-on headline: prior budget diff -0.0433, this run -0.0433 (within 0.001: True).

### Arms (test; delta_L negative is good, cost 20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| margin_only | 0.4290 | 0.5601 | -1.0100 (0.096) | -7.5696 (0.998) |
| always_penalised_s1 | 0.4290 | 0.5106 | -1.0533 (0.106) | -7.5696 (0.998) |
| earned_penalty | 0.4290 | 0.5601 | -1.0100 (0.096) | -7.5696 (0.998) |
| reliability_margin_only | 0.4297 | 0.5930 | -1.0013 (0.091) | -7.5829 (0.998) |
| reliability_earned | 0.4297 | 0.5930 | -1.0013 (0.091) | -7.5829 (0.998) |

Triage-only gate cases are identical to margin_only (verified in the run); its ranking is measured below, not as a gate arm.

### Comparisons (paired bootstrap, 2,000 resamples)

| comparison | budget diff [95% CI] | verdict | price diff [95% CI] | AUROC diff [95% CI] |
|---|---|---|---|---|
| always_penalised_s1_minus_margin_only | -0.0433 [-0.1579, +0.0673] | not demonstrated | +0.0000 [+0.0000, +0.0000] | -0.0495 [-0.0619, -0.0384] |
| earned_penalty_minus_margin_only | +0.0000 [+0.0000, +0.0000] | abstained -- margin-only preserved | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| reliability_margin_only_minus_margin_only | +0.0087 [-0.2365, +0.2438] | not demonstrated | -0.0133 [-0.1599, +0.1332] | +0.0329 [+0.0171, +0.0486] |
| reliability_earned_minus_margin_only | +0.0087 [-0.2365, +0.2438] | not demonstrated | -0.0133 [-0.1599, +0.1332] | +0.0329 [+0.0171, +0.0486] |
| earned_penalty_minus_always_penalised_s1 | +0.0433 [-0.0673, +0.1579] | not demonstrated | +0.0000 [+0.0000, +0.0000] | +0.0495 [+0.0384, +0.0619] |

### Triage-only ranking (top 10% of test cases)

Base fused error rate 0.4290. Top decile by disagreement (n=151): error rate 0.2914, captures 0.0683 of all errors (enrichment 0.68x). Top decile by lowest fused margin: error rate 0.5629, captures 0.1320 (enrichment 1.31x). Triage changes no scores and makes no gate decision; this prices it as a review queue only.

## HotpotQA (single-step paragraph retrieval)

Dev distractor questions shuffled (seed 20261222), half calibration / half test; questions with fewer than 2 candidates or no gold paragraph among the candidates excluded and counted. Single-step retrieval: commit one paragraph, correct iff it is a gold supporting paragraph. Source A: TF-IDF cosine (sublinear TF, candidate-set IDF). Source B: BM25 (k1=1.5, b=0.75, candidate-set IDF, unique query terms). Both scores clipped at 0 and renormalised to shares over candidates; uniform if all zero. Retrievers are unsupervised and per-question; only gate thresholds are fitted, on calibration.

Calibration n=3702, test n=3703. Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10; thresholds, earned verdict and reliability weights from calibration only.

### Calibration evidence (what the guard saw)

- Earned penalty (equal weights): **apply**, effective strength 1.000. Calibration disagreement AUROC 0.5917; fused error agree 0.1163 (n=2974) vs disagree 0.3407 (n=728).
  - pass: known-gold subsets agree n=2974, disagree n=728, need at least 30 each
  - pass: calibration disagreement AUROC 0.592 vs min_auroc 0.550 (0.5 is chance; below 0.5 dissent anti-predicts error)
  - pass: calibration fused error disagree 0.341 vs agree 0.116
- Reliability weights ['0.5047', '0.4953'] from calibration accuracies A 0.8368 (3098/3702), B 0.8212 (3040/3702).
- Earned penalty on reliability fusion: **apply**, effective strength 1.000, calibration disagreement AUROC 0.5928.

### Test descriptives

- Source top-choice agreement 0.8104; mean disagreement 0.1015; disagreement AUROC 0.5929; fused error equal weights 0.1553, reliability weights 0.1555.
- Replication of prior always-on headline: prior budget diff +0.0143, this run +0.0143 (within 0.001: True).

### Arms (test; delta_L negative is good, cost 20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| margin_only | 0.1553 | 0.8096 | -0.7918 (0.094) | -2.3176 (0.675) |
| always_penalised_s1 | 0.1553 | 0.8049 | -0.7775 (0.097) | -2.3246 (0.673) |
| earned_penalty | 0.1553 | 0.8049 | -0.7775 (0.097) | -2.3246 (0.673) |
| reliability_margin_only | 0.1555 | 0.8106 | -0.7961 (0.095) | -2.3243 (0.673) |
| reliability_earned | 0.1555 | 0.8059 | -0.7780 (0.097) | -2.3303 (0.673) |

Triage-only gate cases are identical to margin_only (verified in the run); its ranking is measured below, not as a gate arm.

### Comparisons (paired bootstrap, 2,000 resamples)

| comparison | budget diff [95% CI] | verdict | price diff [95% CI] | AUROC diff [95% CI] |
|---|---|---|---|---|
| always_penalised_s1_minus_margin_only | +0.0143 [-0.0427, +0.0699] | not demonstrated | -0.0070 [-0.0192, -0.0003] | -0.0047 [-0.0074, -0.0018] |
| earned_penalty_minus_margin_only | +0.0143 [-0.0427, +0.0699] | not demonstrated | -0.0070 [-0.0192, -0.0003] | -0.0047 [-0.0074, -0.0018] |
| reliability_margin_only_minus_margin_only | -0.0043 [-0.0159, +0.0019] | not demonstrated | -0.0068 [-0.0186, -0.0005] | +0.0010 [+0.0003, +0.0023] |
| reliability_earned_minus_margin_only | +0.0138 [-0.0435, +0.0697] | not demonstrated | -0.0127 [-0.0297, -0.0011] | -0.0037 [-0.0068, -0.0006] |
| earned_penalty_minus_always_penalised_s1 | +0.0000 [+0.0000, +0.0000] | not demonstrated | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

### Triage-only ranking (top 10% of test cases)

Base fused error rate 0.1553. Top decile by disagreement (n=371): error rate 0.2884, captures 0.1861 of all errors (enrichment 1.86x). Top decile by lowest fused margin: error rate 0.4555, captures 0.2939 (enrichment 2.93x). Triage changes no scores and makes no gate decision; this prices it as a review queue only.

## Reading (protocol decision rules)

Per dataset, "helps"/"harms" need the budget-door difference negative/positive with its paired 95% interval excluding 0; an abstaining earned arm is exactly margin-only and is reported as abstention, never as helping. The earned penalty is a guard, not a new signal: where it applies it reproduces the always-on arm, where it abstains it reproduces margin-only. Its value, if any, is refusing to buy the penalty where calibration dissent does not predict error -- and its stated limit is that dissent predicting error does not imply the penalty beats the fused margin. Reliability weighting and triage are read under their own rules in PROTOCOL.md; negatives above stand as found.

## Limits

Same test sets as the prior runs, prior results known when the criterion (AUROC >= 0.55, subset >= 30) and the accuracy-proportional formula were chosen. Two correlated sources per dataset. Earned verdict, reliability weights and gate thresholds all come from the same calibration split; bootstrap holds all three fixed, so intervals exclude verdict-flip and calibration noise. Four datasets, four verdicts, no pooled headline.

Reproduce: `python run.py` (builders imported from `../../multisource-2026-12-22/` and `../../validation-extension-2026-12-22/multisource/`; pyarrow needed only for the HotpotQA parquet).
