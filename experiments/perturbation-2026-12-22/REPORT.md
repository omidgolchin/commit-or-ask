# Perturbation calibration validation (2026-12-22)

Protocol frozen in PROTOCOL.md before the run. Deterministic black box = pure-Python Naive Bayes argmax, label only. n_samples=5, budget door ask_budget=0.10 priced at cost_ratio=20, gate dL is split-half held-out point estimate (negative is good).

## banking77 — kind=mixed

NB on full train (10,003); 800 seeded test cases. Original accuracy 0.775. Perturbation calibration (kind=mixed, n_samples=5, 800 cases, 32000 predict calls). Criteria: unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2.

| strength | agree mean | unanimous | flip | AUROC | perturbed acc | acc drop | gate dL (budget) | ask | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 0.000 | 0.500 | 0.775 | 0.000 | -0.000 | 0.000 | too_weak |
| 0.05 | 0.976 | 0.924 | 0.030 | 0.619 | 0.780 | -0.005 | -0.838 | 0.062 | too_weak |
| 0.1 | 0.956 | 0.866 | 0.055 | 0.705 | 0.782 | -0.007 | -0.740 | 0.060 | usable |
| 0.2 | 0.900 | 0.719 | 0.126 | 0.774 | 0.760 | 0.015 | -0.740 | 0.060 | usable |
| 0.3 | 0.818 | 0.525 | 0.228 | 0.829 | 0.716 | 0.059 | -0.703 | 0.048 | usable |
| 0.45 | 0.702 | 0.314 | 0.373 | 0.815 | 0.607 | 0.168 | -0.000 | 0.000 | usable |
| 0.6 | 0.604 | 0.176 | 0.495 | 0.777 | 0.494 | 0.281 | -0.000 | 0.000 | destructive |
| 0.8 | 0.472 | 0.051 | 0.660 | 0.723 | 0.328 | 0.447 | -0.000 | 0.000 | destructive |

Recommendation: **usable_strength_found** at strength 0.1 — weakest strength meeting all pre-stated criteria (unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2); stronger usable rungs exist but measure more perturbation, not more case

## banking77 — kind=word_dropout

NB on full train (10,003); 800 seeded test cases. Original accuracy 0.775. Perturbation calibration (kind=word_dropout, n_samples=5, 800 cases, 32000 predict calls). Criteria: unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2.

| strength | agree mean | unanimous | flip | AUROC | perturbed acc | acc drop | gate dL (budget) | ask | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 0.000 | 0.500 | 0.775 | 0.000 | -0.000 | 0.000 | too_weak |
| 0.05 | 0.963 | 0.844 | 0.046 | 0.633 | 0.759 | 0.016 | -0.220 | 0.030 | usable |
| 0.1 | 0.928 | 0.736 | 0.090 | 0.685 | 0.746 | 0.029 | -0.773 | 0.077 | usable |
| 0.2 | 0.871 | 0.595 | 0.161 | 0.740 | 0.709 | 0.066 | -0.450 | 0.050 | usable |
| 0.3 | 0.814 | 0.459 | 0.233 | 0.771 | 0.672 | 0.103 | -0.370 | 0.030 | usable |
| 0.45 | 0.721 | 0.285 | 0.349 | 0.717 | 0.573 | 0.202 | -0.763 | 0.087 | destructive |
| 0.6 | 0.616 | 0.169 | 0.480 | 0.744 | 0.475 | 0.300 | -0.000 | 0.000 | destructive |
| 0.8 | 0.448 | 0.045 | 0.690 | 0.646 | 0.284 | 0.491 | -0.000 | 0.000 | destructive |

Recommendation: **usable_strength_found** at strength 0.05 — weakest strength meeting all pre-stated criteria (unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2); stronger usable rungs exist but measure more perturbation, not more case

## agnews — kind=mixed

NB on seeded 30,000 train rows; 1,000 seeded test cases. Original accuracy 0.899. Perturbation calibration (kind=mixed, n_samples=5, 1000 cases, 40000 predict calls). Criteria: unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2.

| strength | agree mean | unanimous | flip | AUROC | perturbed acc | acc drop | gate dL (budget) | ask | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 0.000 | 0.500 | 0.899 | 0.000 | 0.000 | 0.000 | too_weak |
| 0.05 | 0.996 | 0.985 | 0.005 | 0.530 | 0.898 | 0.001 | -0.184 | 0.016 | too_weak |
| 0.1 | 0.994 | 0.985 | 0.008 | 0.525 | 0.896 | 0.003 | -0.144 | 0.016 | too_weak |
| 0.2 | 0.984 | 0.955 | 0.020 | 0.591 | 0.895 | 0.004 | -0.356 | 0.044 | too_weak |
| 0.3 | 0.976 | 0.922 | 0.030 | 0.660 | 0.894 | 0.005 | -0.490 | 0.070 | too_weak |
| 0.45 | 0.955 | 0.864 | 0.056 | 0.673 | 0.881 | 0.018 | -0.416 | 0.064 | usable |
| 0.6 | 0.936 | 0.795 | 0.080 | 0.721 | 0.866 | 0.033 | -0.474 | 0.086 | usable |
| 0.8 | 0.896 | 0.660 | 0.131 | 0.721 | 0.827 | 0.072 | -0.310 | 0.050 | usable |

Recommendation: **usable_strength_found** at strength 0.45 — weakest strength meeting all pre-stated criteria (unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2); stronger usable rungs exist but measure more perturbation, not more case

## agnews — kind=word_dropout

NB on seeded 30,000 train rows; 1,000 seeded test cases. Original accuracy 0.899. Perturbation calibration (kind=word_dropout, n_samples=5, 1000 cases, 40000 predict calls). Criteria: unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2.

| strength | agree mean | unanimous | flip | AUROC | perturbed acc | acc drop | gate dL (budget) | ask | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 0.000 | 0.500 | 0.899 | 0.000 | 0.000 | 0.000 | too_weak |
| 0.05 | 0.990 | 0.961 | 0.013 | 0.577 | 0.897 | 0.002 | -0.360 | 0.040 | too_weak |
| 0.1 | 0.986 | 0.952 | 0.018 | 0.561 | 0.892 | 0.007 | -0.162 | 0.038 | too_weak |
| 0.2 | 0.980 | 0.937 | 0.025 | 0.597 | 0.890 | 0.009 | -0.300 | 0.060 | too_weak |
| 0.3 | 0.972 | 0.907 | 0.035 | 0.647 | 0.889 | 0.010 | -0.472 | 0.088 | too_weak |
| 0.45 | 0.953 | 0.851 | 0.058 | 0.703 | 0.880 | 0.019 | -0.232 | 0.048 | usable |
| 0.6 | 0.935 | 0.787 | 0.081 | 0.713 | 0.861 | 0.038 | -0.434 | 0.086 | usable |
| 0.8 | 0.858 | 0.576 | 0.178 | 0.709 | 0.786 | 0.113 | -0.408 | 0.072 | usable |

Recommendation: **usable_strength_found** at strength 0.45 — weakest strength meeting all pre-stated criteria (unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2); stronger usable rungs exist but measure more perturbation, not more case

## fever_claim_only — kind=mixed

NB on 6,000 train claims, evidence ignored; 800 seeded validation claims. Original accuracy 0.480. Perturbation calibration (kind=mixed, n_samples=5, 800 cases, 32000 predict calls). Criteria: unanimous < 0.9, AUROC >= 0.6, flip <= 0.5, accuracy drop <= 0.2.

| strength | agree mean | unanimous | flip | AUROC | perturbed acc | acc drop | gate dL (budget) | ask | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 0.000 | 0.500 | 0.480 | 0.000 | 0.000 | 0.000 | too_weak |
| 0.05 | 0.980 | 0.922 | 0.025 | 0.527 | 0.485 | -0.005 | -0.930 | 0.070 | too_weak |
| 0.1 | 0.959 | 0.880 | 0.051 | 0.544 | 0.489 | -0.009 | -0.797 | 0.052 | no_signal |
| 0.2 | 0.899 | 0.703 | 0.126 | 0.558 | 0.485 | -0.005 | -0.705 | 0.045 | no_signal |
| 0.3 | 0.809 | 0.474 | 0.239 | 0.541 | 0.452 | 0.028 | -0.405 | 0.045 | no_signal |
| 0.45 | 0.718 | 0.289 | 0.352 | 0.541 | 0.427 | 0.053 | -0.840 | 0.060 | no_signal |
| 0.6 | 0.668 | 0.206 | 0.415 | 0.526 | 0.397 | 0.083 | -0.975 | 0.075 | no_signal |
| 0.8 | 0.618 | 0.125 | 0.477 | 0.546 | 0.388 | 0.092 | 0.000 | 0.000 | no_signal |

Recommendation: **no_signal_floor** (auroc_never_reaches) — perturbation moves the system but disagreement does not rank the original answer's errors at any non-destructive strength (AUROC < 0.6): no-signal floor for this family on this system

## Reading (written from the tables above)

- **BANKING77 (short texts, 77 labels, acc 0.775): usable band exists.** Mixed recommends strength 0.10 (unanimous 0.866, flip 0.055, AUROC 0.705, budget dL -0.740 at ask 0.060; net -0.700 at call cost 0.01 asks, -0.340 at 0.1). AUROC keeps rising to 0.829 at 0.30, but flip rate quadruples (0.228) and perturbed accuracy drops 0.059 — the weakest-usable rule trades ranking power for measuring the case rather than the perturbation; a deployer who prices AUROC over flip rate can pick a stronger rung inside the usable band with eyes open. At 0.45+ the budget door collapses to dL 0 / ask 0 despite AUROC 0.72-0.82: agreement takes only n+1 values, >10% of calibration cases tie at the lowest value, and the budget threshold undershoots to asking nobody. AUROC-usable is not gate-usable; read the achieved ask rate. Destruction criteria fire at 0.60 (accuracy drop 0.281).
- **AG News (long texts, 4 labels, acc 0.899): usable, but only strong.** Nothing below 0.45 moves the system enough (unanimous 0.922 at 0.30); 0.45 gives AUROC 0.673, flip 0.056, dL -0.416 (net -0.376 at call cost 0.01, -0.016 at 0.1 — resampling cost nearly eats it). Even 0.80 is not destructive (flip 0.131): long redundant text absorbs crude perturbation. The recommended strength differs 4.5x between sources — there is no universal strength; calibration per system is the point.
- **FEVER claim-only (acc 0.480): honest no-signal floor.** Perturbation moves the system plenty (flip 0.477 at 0.80, unanimous 0.125) but disagreement never ranks errors (AUROC 0.526-0.558 at every strength). Verdict `auroc_never_reaches`. Note the budget dL is still negative (-0.4 to -0.98): at cost_ratio=20, asking on any subset with >5% errors saves loss, so negative dL alone is not evidence of signal — the AUROC criterion is what refuses this floor. A weak system whose errors are not stability-shaped gets no score-free signal from this family; that is a finding, not a tuning failure.
- **Kind sensitivity:** word_dropout alone recommends 0.05 on BANKING77 (AUROC 0.633, weaker than mixed at its rung) and the same 0.45 on AG News (AUROC 0.703). Family matters at the weak end; the ladder verdict (usable vs floor) did not flip here, but that is two sources, not a law.
- **Limits:** NB argmax on text, crude perturbations, one seed, split-half dL point estimates without intervals, AUROC descriptive on all cases. A usable strength here does not transfer to LLM/vendor systems; it shows the calibration routine finds a band where one exists on real deterministic systems and refuses where none does. Paraphrase-based variation on a live system remains unproven.
