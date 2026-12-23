# Multisource (conflicting evidence) validation

Protocol frozen before the run: `PROTOCOL.md`. BANKING77, Naive Bayes (unigrams+bigrams) + TF-IDF cosine kNN (k=15), both trained on 8005 rows; gate thresholds fitted on 1998 calibration rows; evaluated on the untouched official test split (3080 rows). Gate(score_type="probabilities", signal="margin"), cost_ratio=20, ask_budget=0.10.

## Conflict descriptives (test)

- Source top-choice agreement: 0.7692; mean disagreement 0.2501; disagreement alone as an error detector: AUROC 0.8754.
- Error rates: NB 0.2075, kNN 0.1815, fused mean_prob 0.1802.
- Sources agree (2369 cases): fused error 0.0625. Sources disagree on the top choice (711 cases): fused error 0.5724, NB error 0.6906, kNN error 0.5781; exactly one source right on 0.7314 of disagreeing cases, both wrong on 0.2686.

| disagreement bin | n | mean disagreement | mean margin | error rate |
|---|---|---|---|---|
| [0.0, 0.2) | 2164 | 0.0783 | 0.7525 | 0.0536 |
| [0.2, 0.4) | 205 | 0.2370 | 0.4855 | 0.1561 |
| [0.4, 0.6) | 36 | 0.5736 | 0.1252 | 0.5000 |
| [0.6, 0.8) | 373 | 0.7157 | 0.2444 | 0.4906 |
| [0.8, 1.0] | 302 | 0.8764 | 0.2230 | 0.6821 |

## Arms (test; delta_L negative is good, priced at cost_ratio=20)

| arm | error | AUROC | budget delta_L (ask rate) | price delta_L (ask rate) |
|---|---|---|---|---|
| nb_only | 0.2075 | 0.8698 | -1.4396 (0.125) | -3.4263 (0.606) |
| knn_only | 0.1815 | 0.8751 | -1.0539 (0.089) | -2.9110 (0.537) |
| mean_prob_margin_only | 0.1802 | 0.8937 | -1.3334 (0.121) | -2.9740 (0.455) |
| mean_prob_penalised_s1 | 0.1802 | 0.9042 | -1.5351 (0.121) | -2.9971 (0.470) |
| geometric_penalised_s1 | 0.1721 | 0.9031 | -1.4221 (0.117) | -2.8649 (0.460) |
| rank_penalised_s1 | 0.1718 | 0.8379 | -1.1227 (0.105) | -2.5455 (0.675) |
| primary_nb_penalised_s1 | 0.2075 | 0.9230 | -1.8747 (0.125) | -3.5299 (0.464) |
| mean_prob_penalised_s0.5 | 0.1802 | 0.8992 | -1.4549 (0.123) | -2.9802 (0.448) |
| mean_prob_penalised_s2 | 0.1802 | 0.8971 | -1.5279 (0.128) | -2.9737 (0.461) |

## Headline: penalised minus margin-only (mean_prob, strength 1.0)

- Budget door delta_L difference: -0.2016, paired 95% interval [-0.3312, -0.0766] (2,000 resamples, thresholds frozen). Negative means penalising conflict saves loss at the same ask budget.
- Price door delta_L difference: -0.0231, paired 95% interval [-0.0581, +0.0081].
- AUROC difference: +0.0105, paired 95% interval [+0.0062, +0.0150].

## Verdict (protocol decision rule)

Disagreement penalisation helps here: the budget-door difference is negative with its interval excluding 0. That licenses trying it on other source pairs, not a general claim -- one dataset, two sources trained on the same split.

## Limits

One dataset; both sources trained on the same split (correlated errors); fusion rule, equal weights and strength 1.0 chosen in advance, not learned; kNN vote shares are coarse (k=15); bootstrap intervals hold thresholds fixed (test sampling noise, not calibration noise). Strength 0.5/2.0 arms are sensitivity only -- picking the best-looking strength from this table would be test-set tuning.

Reproduce: `python run.py` (reads BANKING77 from `../real-data-2026-12-22/banking77/data/`).
