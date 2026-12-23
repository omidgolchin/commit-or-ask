# Multisource (conflicting evidence) validation extension: AG News, FEVER, HotpotQA

Protocol frozen before the run: `PROTOCOL.md`. Mirrors the BANKING77 multisource run (budget-door difference -0.2016, paired 95% interval [-0.3312, -0.0766]): two diverse sources per dataset, fused mean_prob margin-only vs the same fusion plus disagreement penalty strength 1.0 (predeclared), Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10, thresholds fitted on calibration only, paired bootstrap 2,000 resamples seed 20261222. Decision rule per dataset: penalisation "helps here" only if the budget-door delta_L difference is negative with its paired 95% interval excluding 0.

## Summary

| dataset | agreement | disagreement AUROC | budget diff [95% CI] | verdict |
|---|---|---|---|---|
| AG News (4 classes) | 0.9264 | 0.8222 | +0.0037 [-0.0155, +0.0213] | not demonstrated |
| FEVER (3 classes, gold evidence given) | 0.4117 | 0.4026 | -0.0433 [-0.1579, +0.0673] | not demonstrated |
| HotpotQA (single-step paragraph retrieval) | 0.8104 | 0.5929 | +0.0143 [-0.0427, +0.0699] | not demonstrated |

## AG News (4 classes)

Seeded stratified subsample of train.csv: 20,000 classifier-train (5,000/class) / 4,000 calibration (1,000/class), disjoint; evaluated on the full official test split (7,600). Source A: multinomial Naive Bayes, alpha=1, unigrams+bigrams, min_df=2. Source B: TF-IDF cosine kNN, unigrams, min_df=2, max_df=0.5, k=15, cosine-weighted vote shares.

Calibration n=4000, test n=7600. Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10; thresholds fitted on calibration only.

### Conflict descriptives (test)

- Source top-choice agreement: 0.9264; mean disagreement 0.0887; disagreement alone as an error detector: AUROC 0.8222.
- Error rates: A (Naive Bayes (unigrams+bigrams)) 0.1084, B (TF-IDF cosine kNN (k=15)) 0.1037, fused mean_prob 0.1041.
- Sources agree (7041 cases): fused error 0.0704. Sources disagree on the top choice (559 cases): fused error 0.5277, A error 0.5868, B error 0.5224; exactly one source right on 0.8909 of disagreeing cases, both wrong on 0.1091.

| disagreement bin | n | mean disagreement | mean margin | error rate |
|---|---|---|---|---|
| [0.0, 0.2) | 7014 | 0.0378 | 0.8729 | 0.0690 |
| [0.2, 0.4) | 27 | 0.2156 | 0.5278 | 0.4444 |
| [0.4, 0.6) | 46 | 0.5655 | 0.1428 | 0.4783 |
| [0.6, 0.8) | 418 | 0.7081 | 0.3529 | 0.5000 |
| [0.8, 1.0] | 95 | 0.8555 | 0.2073 | 0.6737 |

### Arms (test; delta_L negative is good, priced at cost_ratio=20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| source_a_only | 0.1084 | 0.8198 | -0.8324 (0.102) | -1.3953 (0.389) |
| source_b_only | 0.1037 | 0.8304 | -0.8288 (0.103) | -1.3436 (0.462) |
| mean_prob_margin_only | 0.1041 | 0.8437 | -0.9268 (0.107) | -1.3417 (0.335) |
| mean_prob_penalised_s1 | 0.1041 | 0.8431 | -0.9232 (0.106) | -1.3453 (0.334) |
| geometric_penalised_s1 | 0.1029 | 0.8401 | -0.8847 (0.105) | -1.3345 (0.408) |
| rank_penalised_s1 | 0.1068 | 0.8163 | -0.9172 (0.106) | -1.3707 (0.590) |
| primary_a_penalised_s1 | 0.1084 | 0.8504 | -0.9907 (0.104) | -1.4425 (0.407) |
| mean_prob_penalised_s0.5 | 0.1041 | 0.8433 | -0.9374 (0.107) | -1.3405 (0.331) |
| mean_prob_penalised_s2 | 0.1041 | 0.8410 | -0.9020 (0.106) | -1.3576 (0.463) |

### Headline: penalised minus margin-only (mean_prob, strength 1.0)

- Budget door delta_L difference: +0.0037, paired 95% interval [-0.0155, +0.0213] (2,000 resamples, thresholds frozen). Negative means penalising conflict saves loss at the same ask budget.
- Price door delta_L difference: -0.0036, paired 95% interval [-0.0153, +0.0072].
- AUROC difference: -0.0006, paired 95% interval [-0.0014, +0.0002].

### Verdict (protocol decision rule)

Not demonstrated here: by the frozen rule (budget-door difference negative with paired interval excluding 0), explicit disagreement penalisation did not beat the fused margin alone on this testbed. The fused margin already prices part of the conflict, and these sources share training data or lexical signal, so their errors are correlated exactly where a conflict signal would need independence. This does not rule out less-correlated sources (different data, retriever + classifier, model + rules).

## FEVER (3 classes, gold evidence given)

Sources trained on the 6,000-row train sample; validation sample split calibration/test grouped by original_id and stratified by label (seed 20261222). Source A: interaction-feature Naive Bayes as in fever/run.py (claim tokens, shared claim/evidence tokens x2, claim-only tokens, overlap bucket, negation/number flags; alpha=1, min_df=3, uniform prior). Source B: TF-IDF cosine kNN (k=15) over pooled claim+evidence text, unigrams, min_df=2, max_df=0.5. Both see the gold evidence.

Calibration n=1499, test n=1501. Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10; thresholds fitted on calibration only.

### Conflict descriptives (test)

- Source top-choice agreement: 0.4117; mean disagreement 0.4396; disagreement alone as an error detector: AUROC 0.4026.
- Error rates: A (interaction-feature Naive Bayes) 0.4244, B (TF-IDF cosine kNN (k=15)) 0.6622, fused mean_prob 0.4290.
- Sources agree (618 cases): fused error 0.4693. Sources disagree on the top choice (883 cases): fused error 0.4009, A error 0.3930, B error 0.7973; exactly one source right on 0.8097 of disagreeing cases, both wrong on 0.1903.

| disagreement bin | n | mean disagreement | mean margin | error rate |
|---|---|---|---|---|
| [0.0, 0.2) | 614 | 0.0824 | 0.5279 | 0.4691 |
| [0.2, 0.4) | 4 | 0.2035 | 0.5172 | 0.5000 |
| [0.4, 0.6) | 178 | 0.5616 | 0.1233 | 0.5730 |
| [0.6, 0.8) | 604 | 0.6996 | 0.2789 | 0.3642 |
| [0.8, 1.0] | 101 | 0.8505 | 0.2192 | 0.3168 |

### Arms (test; delta_L negative is good, priced at cost_ratio=20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| source_a_only | 0.4244 | 0.6371 | -0.7102 (0.076) | -7.4877 (1.000) |
| source_b_only | 0.6622 | 0.5200 | -1.1692 (0.097) | -12.2412 (0.990) |
| mean_prob_margin_only | 0.4290 | 0.5601 | -1.0100 (0.096) | -7.5696 (0.998) |
| mean_prob_penalised_s1 | 0.4290 | 0.5106 | -1.0533 (0.106) | -7.5696 (0.998) |
| geometric_penalised_s1 | 0.4290 | 0.5417 | -1.0660 (0.107) | -7.5730 (0.995) |
| rank_penalised_s1 | 0.5849 | 0.6289 | -0.0000 (0.000) | -10.6989 (1.000) |
| primary_a_penalised_s1 | 0.4244 | 0.5286 | -0.7695 (0.083) | -7.4877 (1.000) |
| mean_prob_penalised_s0.5 | 0.4290 | 0.5357 | -1.0093 (0.097) | -7.5696 (0.998) |
| mean_prob_penalised_s2 | 0.4290 | 0.5219 | -1.0346 (0.098) | -7.5696 (0.998) |

### Headline: penalised minus margin-only (mean_prob, strength 1.0)

- Budget door delta_L difference: -0.0433, paired 95% interval [-0.1579, +0.0673] (2,000 resamples, thresholds frozen). Negative means penalising conflict saves loss at the same ask budget.
- Price door delta_L difference: +0.0000, paired 95% interval [+0.0000, +0.0000].
- AUROC difference: -0.0495, paired 95% interval [-0.0619, -0.0384].

### Verdict (protocol decision rule)

Not demonstrated here: by the frozen rule (budget-door difference negative with paired interval excluding 0), explicit disagreement penalisation did not beat the fused margin alone on this testbed. The fused margin already prices part of the conflict, and these sources share training data or lexical signal, so their errors are correlated exactly where a conflict signal would need independence. This does not rule out less-correlated sources (different data, retriever + classifier, model + rules).

Reading: disagreement alone anti-predicts fused error here (AUROC 0.4026 < 0.5), and fused error is higher where the sources agree (0.4693) than where they disagree (0.4009). Source B is much weaker than source A (error 0.6622 vs 0.4244); on disagreeing cases B is wrong 0.7973 of the time while A is wrong 0.3930, so B's dissent mostly marks cases A already handles, and penalising that dissent shrinks the margin on cases the fused choice gets right. A conflict penalty is only as good as the weaker source's dissent is informative.

Degenerate doors (reported, not hidden):
- source_a_only price door: cost ratio 20 asks on every test case (ask rate 1.0): at this price asking everything is cheapest, so delta_L prices always-asking, not evidence the signal works. A budget door (ask_budget=...) or a lower cost ratio is usually the deployable version.
- rank_penalised_s1 budget door: ask_budget=0.1 asks on no test case (ask rate 0.0): the gate never acts, so delta_L is 0 by construction. A higher cost ratio or a budget door would make it ask somewhere.
- rank_penalised_s1 price door: cost ratio 20 asks on every test case (ask rate 1.0): at this price asking everything is cheapest, so delta_L prices always-asking, not evidence the signal works. A budget door (ask_budget=...) or a lower cost ratio is usually the deployable version.
- primary_a_penalised_s1 price door: cost ratio 20 asks on every test case (ask rate 1.0): at this price asking everything is cheapest, so delta_L prices always-asking, not evidence the signal works. A budget door (ask_budget=...) or a lower cost ratio is usually the deployable version.

## HotpotQA (single-step paragraph retrieval)

Dev distractor questions shuffled (seed 20261222), half calibration / half test; questions with fewer than 2 candidates or no gold paragraph among the candidates excluded and counted. Single-step retrieval: commit one paragraph, correct iff it is a gold supporting paragraph. Source A: TF-IDF cosine (sublinear TF, candidate-set IDF). Source B: BM25 (k1=1.5, b=0.75, candidate-set IDF, unique query terms). Both scores clipped at 0 and renormalised to shares over candidates; uniform if all zero. Retrievers are unsupervised and per-question; only gate thresholds are fitted, on calibration.

Calibration n=3702, test n=3703. Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10; thresholds fitted on calibration only.

### Conflict descriptives (test)

- Source top-choice agreement: 0.8104; mean disagreement 0.1015; disagreement alone as an error detector: AUROC 0.5929.
- Error rates: A (TF-IDF cosine retriever) 0.1618, B (BM25 retriever) 0.1696, fused mean_prob 0.1553.
- Sources agree (3001 cases): fused error 0.1110. Sources disagree on the top choice (702 cases): fused error 0.3447, A error 0.3789, B error 0.4202; exactly one source right on 0.5456 of disagreeing cases, both wrong on 0.1268.

| disagreement bin | n | mean disagreement | mean margin | error rate |
|---|---|---|---|---|
| [0.0, 0.2) | 3001 | 0.0068 | 0.0941 | 0.1110 |
| [0.2, 0.4) | 0 | n/a | n/a | n/a |
| [0.4, 0.6) | 702 | 0.5063 | 0.0144 | 0.3447 |
| [0.6, 0.8) | 0 | n/a | n/a | n/a |
| [0.8, 1.0] | 0 | n/a | n/a | n/a |

### Arms (test; delta_L negative is good, priced at cost_ratio=20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| source_a_only | 0.1618 | 0.8132 | -0.7483 (0.089) | -2.4459 (0.671) |
| source_b_only | 0.1696 | 0.7869 | -0.6611 (0.095) | -2.5633 (0.656) |
| mean_prob_margin_only | 0.1553 | 0.8096 | -0.7918 (0.094) | -2.3176 (0.675) |
| mean_prob_penalised_s1 | 0.1553 | 0.8049 | -0.7775 (0.097) | -2.3246 (0.673) |
| geometric_penalised_s1 | 0.1534 | 0.8008 | -0.7556 (0.098) | -2.2792 (0.681) |
| rank_penalised_s1 | 0.1664 | 0.6235 | -0.0000 (0.000) | -2.3300 (0.997) |
| primary_a_penalised_s1 | 0.1618 | 0.8175 | -0.7732 (0.086) | -2.4421 (0.674) |
| mean_prob_penalised_s0.5 | 0.1553 | 0.8079 | -0.7678 (0.096) | -2.3246 (0.673) |
| mean_prob_penalised_s2 | 0.1553 | 0.7995 | -0.7842 (0.096) | -2.3241 (0.674) |

### Headline: penalised minus margin-only (mean_prob, strength 1.0)

- Budget door delta_L difference: +0.0143, paired 95% interval [-0.0427, +0.0699] (2,000 resamples, thresholds frozen). Negative means penalising conflict saves loss at the same ask budget.
- Price door delta_L difference: -0.0070, paired 95% interval [-0.0192, -0.0003].
- AUROC difference: -0.0047, paired 95% interval [-0.0074, -0.0018].

### Verdict (protocol decision rule)

Not demonstrated here: by the frozen rule (budget-door difference negative with paired interval excluding 0), explicit disagreement penalisation did not beat the fused margin alone on this testbed. The fused margin already prices part of the conflict, and these sources share training data or lexical signal, so their errors are correlated exactly where a conflict signal would need independence. This does not rule out less-correlated sources (different data, retriever + classifier, model + rules).

Degenerate doors (reported, not hidden):
- rank_penalised_s1 budget door: ask_budget=0.1 asks on no test case (ask rate 0.0): the gate never acts, so delta_L is 0 by construction. A higher cost ratio or a budget door would make it ask somewhere.

## Limits

Two sources per dataset; AG News and FEVER sources are trained on the same split and HotpotQA sources are both lexical, so errors are correlated exactly where a conflict signal would need independence. Fusion rule, equal weights and strength 1.0 chosen in advance, not learned; kNN vote shares are coarse (k=15); AG News classifier-train is a 20,000-row subsample; FEVER sources see gold evidence; HotpotQA is single-step paragraph choice with share-renormalised retriever scores, one arbitrary common scale. Bootstrap intervals hold thresholds fixed (test sampling noise, not calibration noise). Strength 0.5/2.0 arms are sensitivity only -- picking the best-looking strength from these tables would be test-set tuning. Three datasets are three separate verdicts with no multiplicity adjustment; read a single positive among three accordingly.

Reproduce: `python run.py` (reads data from `../../real-data-2026-12-22/` and `../../hotpotqa/`; pyarrow needed only for the HotpotQA parquet).
