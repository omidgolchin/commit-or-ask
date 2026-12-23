# Score-free validation (2026-12-22)

Protocol frozen in PROTOCOL.md before the run. Scores hidden; labels resampled from raw softmax and from temperature-calibrated softmax (T fitted on calibration only); vote shares gated as probabilities. Means over 5 replicates. delta_L negative is good; budget door ask_budget=0.10 priced at cost_ratio=20.

## banking77 (top-10 truncated NB logits; cal 1998 / test 3080)

| signal | AUROC | err | dL cost20 | ask | dL budget10 | ask | unanimous |
|---|---|---|---|---|---|---|---|
| scores (hidden) | 0.879 | 0.212 | -3.558 | 0.617 | -1.441 | 0.118 | - |
| agreement raw_softmax n=5 | 0.776 | 0.219 | -3.374 | 1.000 | -1.347 | 0.108 | 0.749 |
| agreement raw_softmax_first n=5 | 0.749 | 0.212 | -3.234 | 1.000 | -1.107 | 0.093 | 0.768 |
| agreement raw_softmax n=10 | 0.812 | 0.217 | -3.338 | 1.000 | -1.424 | 0.110 | 0.694 |
| agreement raw_softmax_first n=10 | 0.800 | 0.212 | -3.234 | 1.000 | -1.380 | 0.113 | 0.705 |
| agreement calibrated_T n=5 | 0.841 | 0.241 | -3.838 | 0.890 | -0.926 | 0.067 | 0.553 |
| agreement calibrated_T_first n=5 | 0.805 | 0.212 | -3.234 | 1.000 | -0.811 | 0.071 | 0.582 |
| agreement calibrated_T n=10 | 0.861 | 0.228 | -3.712 | 0.533 | -1.584 | 0.121 | 0.467 |
| agreement calibrated_T_first n=10 | 0.845 | 0.212 | -3.408 | 0.520 | -1.179 | 0.095 | 0.480 |

Fitted temperature T=2.01. Net budget-door delta_L (n=5, calibrated) at call cost 0.01/0.1/1.0 asks: -0.886 / -0.526 / 3.074.

## agnews (centroid cosine scores, seeded half split; cal 3800 / test 3800)

| signal | AUROC | err | dL cost20 | ask | dL budget10 | ask | unanimous |
|---|---|---|---|---|---|---|---|
| scores (hidden) | 0.791 | 0.143 | -1.934 | 0.587 | -0.687 | 0.082 | - |
| agreement raw_softmax n=5 | 0.508 | 0.737 | -13.745 | 1.000 | 0.000 | 0.000 | 0.004 |
| agreement raw_softmax_first n=5 | 0.504 | 0.143 | -1.868 | 1.000 | 0.000 | 0.000 | 0.005 |
| agreement raw_softmax n=10 | 0.506 | 0.729 | -13.584 | 1.000 | 0.000 | 0.000 | 0.000 |
| agreement raw_softmax_first n=10 | 0.515 | 0.143 | -1.869 | 0.999 | -0.139 | 0.069 | 0.000 |
| agreement calibrated_T n=5 | 0.771 | 0.178 | -2.555 | 1.000 | -0.600 | 0.054 | 0.557 |
| agreement calibrated_T_first n=5 | 0.705 | 0.143 | -1.868 | 1.000 | -0.504 | 0.074 | 0.595 |
| agreement calibrated_T n=10 | 0.791 | 0.165 | -2.287 | 0.913 | -0.890 | 0.086 | 0.444 |
| agreement calibrated_T_first n=10 | 0.747 | 0.143 | -1.865 | 0.909 | -0.430 | 0.057 | 0.459 |

Fitted temperature T=0.0112. Net budget-door delta_L (n=5, calibrated) at call cost 0.01/0.1/1.0 asks: -0.560 / -0.200 / 3.400.

## fever (NB logits; cal 1499 / test 1501)

| signal | AUROC | err | dL cost20 | ask | dL budget10 | ask | unanimous |
|---|---|---|---|---|---|---|---|
| scores (hidden) | 0.637 | 0.424 | -7.488 | 1.000 | -0.710 | 0.076 | - |
| agreement raw_softmax n=5 | 0.593 | 0.434 | -7.677 | 1.000 | -0.379 | 0.032 | 0.572 |
| agreement raw_softmax_first n=5 | 0.582 | 0.424 | -7.488 | 1.000 | -0.580 | 0.055 | 0.608 |
| agreement raw_softmax n=10 | 0.620 | 0.431 | -7.610 | 1.000 | -0.761 | 0.067 | 0.463 |
| agreement raw_softmax_first n=10 | 0.607 | 0.424 | -7.488 | 1.000 | -0.677 | 0.064 | 0.475 |
| agreement calibrated_T n=5 | 0.603 | 0.504 | -9.079 | 1.000 | 0.000 | 0.000 | 0.111 |
| agreement calibrated_T_first n=5 | 0.571 | 0.424 | -7.488 | 1.000 | -0.567 | 0.057 | 0.141 |
| agreement calibrated_T n=10 | 0.614 | 0.482 | -8.634 | 1.000 | -0.470 | 0.042 | 0.030 |
| agreement calibrated_T_first n=10 | 0.593 | 0.424 | -7.488 | 1.000 | -0.294 | 0.028 | 0.037 |

Fitted temperature T=4.82. Net budget-door delta_L (n=5, calibrated) at call cost 0.01/0.1/1.0 asks: 0.040 / 0.400 / 4.000.

## hotpotqa (hop-2 TF-IDF scores, seeded half split; cal 3702 / test 3703)

| signal | AUROC | err | dL cost20 | ask | dL budget10 | ask | unanimous |
|---|---|---|---|---|---|---|---|
| scores (hidden) | 0.677 | 0.455 | -8.109 | 0.997 | -1.385 | 0.112 | - |
| agreement raw_softmax n=5 | 0.515 | 0.871 | -16.415 | 1.000 | -0.000 | 0.000 | 0.000 |
| agreement raw_softmax_first n=5 | 0.509 | 0.455 | -8.103 | 0.999 | 0.000 | 0.000 | 0.001 |
| agreement raw_softmax n=10 | 0.528 | 0.867 | -16.336 | 0.999 | 0.000 | 0.000 | 0.000 |
| agreement raw_softmax_first n=10 | 0.509 | 0.455 | -8.106 | 0.998 | 0.000 | 0.000 | 0.000 |
| agreement calibrated_T n=5 | 0.682 | 0.584 | -10.681 | 1.000 | 0.000 | 0.000 | 0.100 |
| agreement calibrated_T_first n=5 | 0.590 | 0.455 | -8.106 | 1.000 | 0.000 | 0.000 | 0.125 |
| agreement calibrated_T n=10 | 0.688 | 0.539 | -9.774 | 1.000 | 0.000 | 0.000 | 0.052 |
| agreement calibrated_T_first n=10 | 0.609 | 0.455 | -8.106 | 1.000 | -0.390 | 0.036 | 0.059 |

Fitted temperature T=0.0606. Net budget-door delta_L (n=5, calibrated) at call cost 0.01/0.1/1.0 asks: 0.040 / 0.400 / 4.000.

## Weak text signal

- banking77: n=2960, AUROC weak_uncertainty=0.495, AUROC word count=0.450
- agnews: n=3800, AUROC weak_uncertainty=0.532, AUROC word count=0.469
- fever_claim_vs_nei: n=3000, AUROC weak_uncertainty=0.501, AUROC word count=0.558 (sanity check vs NOT ENOUGH INFO label, not vs model error (claim order in log != cache order))

Limits: this simulates stochastic resampling from a distribution derived from the hidden scores. It does not measure paraphrase/perturbation agreement on a live system, where perturbation strength sets the signal. Plurality-of-samples is the commit candidate, so error rates differ from argmax-of-scores by construction.
