# Staleness validation on real time-split data (2026-12-22)

Protocol frozen in PROTOCOL.md before the run. Real timestamps, real drift, frozen classifier trained on an old period; age = time since the training period ended. Primary half-life = 0.5 x median test age per dataset (dates only, mirrors the simulation's hl=30d vs median age 60d); hl/2 and 2hl are sensitivity. Budget door (ask_budget=0.10, priced at cost 20) is primary, cost-20 door secondary. Negative delta_L diff = weighting saves loss. Bootstrap CIs: 2000 paired resamples of test cases, thresholds fixed (calibration noise excluded).

## Headline (weighted hl primary minus plain)

| dataset | test n / error | AUROC plain -> weighted (diff, 95% CI) | matched-ask10 dL diff (95% CI) | A budget dL diff (95% CI), ask plain -> weighted | perm. frac AUROC / matched |
|---|---|---|---|---|---|
| amazon_digital_music | 8000 / 0.068 | 0.921 -> 0.850 (-0.071, [-0.086, -0.058]) | +0.040 ([+0.005, +0.073]) | +0.514 ([+0.457, +0.570]), 0.139 -> 1.000 | 0.620 / 0.515 |
| arxiv_abstracts | 3979 / 0.225 | 0.764 -> 0.756 (-0.008, [-0.013, -0.003]) | +0.020 ([-0.020, +0.060]) | -0.773 ([-0.902, -0.655]), 0.129 -> 0.256 | 0.260 / 0.550 |
| reuters21578 | 637 / 0.049 | 0.965 -> 0.965 (+0.000, [+0.000, +0.001]) | +0.000 ([+0.000, +0.000]) | +0.014 ([-0.079, +0.083]), 0.111 -> 0.188 | 0.075 / 1.000 |

Permutation frac = fraction of 200 age permutations at least as favourable as the observed diff; small = real age carries error information beyond margin.

## Verdict

- **Drift between periods is real on both primaries; age weighting within the test period does not help on either.** Error rises cal_fresh -> test (Amazon 0.046 -> 0.068, arXiv 0.175 -> 0.225), but weighted AUROC is worse than plain (Amazon -0.071, arXiv -0.008) and matched-ask10 delta_L is worse or null (Amazon +0.040, arXiv +0.020). Permutation fractions near 1/2 say the same thing: within the test window, real age carries little or no error information beyond margin on these corpora — the drift is a level shift between periods (test-by-year error is roughly flat), and on arXiv the margin already falls with age. This is the opposite ranking result from the simulation, where drift was constructed to rise with each case's age.
- **Budget-door diffs are ask-rate extrapolation, not ranking gains.** Test ages exceed calibration ages, so weighted test margins shrink past the weighted-calibration threshold: Amazon scenario A collapses to always-ask (ask 0.139 -> 1.000, delta_L diff +0.514) and arXiv asks roughly double (ask 0.129 -> 0.256), which prices as a delta_L 'win' only because asking more at cost-20 pricing is cheap relative to a 0.225 error rate. B and B-consistent show the same artefact larger. Sensitivity half-lives do not rescue ranking: Amazon AUROC at 2hl is 0.892 (plain 0.921), arXiv 0.762 (plain 0.764).
- **Recalibrating the level on recent labelled data (plain) helps on Amazon, not arXiv.** A plain (cal_age) vs B plain (cal_fresh) budget delta_L: Amazon -0.869 vs -0.789 (ask 0.139 vs 0.114), arXiv -1.223 vs -1.359 (ask 0.129 vs 0.144; the fresher calibration asks more and prices better at cost 20). Per-age (oldest-bin) recalibration adds nothing over A plain on either primary (Amazon -0.797 at ask 0.115; arXiv -1.180 at ask 0.122).
- **Reuters is uninformative about within-test age**: its October test stories fall on 1987-10-19..1987-10-20 (age range 6.60..6.66 months), so weighted and plain rankings are near-identical by construction. It only shows no error rise Mar -> Oct (0.014 train in-sample, 0.051 cal_fresh, 0.049 test).
- Bounds the simulation honestly: age weighting pays when error rises with each case's own age inside the deployment window (the simulation's construction, and the library's motivating context-age case). Calendar-age drift in these three corpora does not behave that way at the pre-chosen half-lives; age_report's between-bin gradient alone would have suggested weighting on Amazon (confident-but-stale signature), and weighting would have hurt. The permutation / matched-ask check is the part that catches it.

## Amazon Digital Music reviews (binary sentiment, primary)

Labels: negative, positive. Reference date 2013-01-01, age unit years, primary half-life 4.33 years. Vocab 12000, logistic fit nit=53 success=True.

| period | n | dates | age median (range) | error | mean margin | AUROC |
|---|---|---|---|---|---|---|
| train (2008-2012) | 12000 | 2008-01-02..2012-12-31 | - (training) | 0.037 | 0.887 | 0.975 |
| cal_fresh (2013) | 6000 | 2013-01-01..2013-12-31 | 0.46 (0.00..1.00) | 0.046 | 0.891 | 0.924 |
| cal_age (2015-2018) | 8000 | 2015-01-01..2018-12-31 | 3.74 (2.00..6.00) | 0.051 | 0.909 | 0.935 |
| test (2020-2023) | 8000 | 2020-01-01..2023-09-01 | 8.66 (7.00..10.67) | 0.068 | 0.888 | 0.921 |

Test by year: 2020 n=2036 err=0.072 margin=0.885; 2021 n=2735 err=0.063 margin=0.893; 2022 n=2297 err=0.075 margin=0.886; 2023 n=932 err=0.056 margin=0.888

| arm | AUROC | dL budget10 | ask budget | dL cost20 | ask cost20 |
|---|---|---|---|---|---|
| A plain (cal_age) | 0.921 | -0.869 | 0.139 | -0.981 | 0.254 |
| A weighted hl/2 | 0.788 | -0.355 | 1.000 | -0.355 | 1.000 |
| A weighted hl (primary) | 0.850 | -0.355 | 1.000 | -0.355 | 1.000 |
| A weighted 2hl | 0.892 | -0.393 | 0.962 | -0.355 | 1.000 |
| B plain (cal_fresh) | 0.921 | -0.789 | 0.114 | -0.962 | 0.198 |
| B weighted hl (test only) | 0.850 | -0.355 | 1.000 | -0.355 | 1.000 |
| B-consistent weighted hl (both sides) | 0.850 | -0.355 | 1.000 | -0.355 | 1.000 |

Diffs weighted-primary minus plain, paired bootstrap 95% CI: AUROC -0.071 [-0.086, -0.058]; matched-ask10 dL +0.040 [+0.005, +0.073] (plain matched dL -0.745, weighted -0.705, asked error plain 0.422 -> weighted 0.403); A budget dL +0.514 [+0.457, +0.570]; A cost20 dL +0.626 [+0.592, +0.658]; B budget dL +0.434 [+0.366, +0.497] (ask 0.114 -> 1.000: artefact warning applies); B-consistent budget dL +0.434 [+0.366, +0.497] (ask 1.000).

Per-age recalibration (oldest cal_age quartile threshold 0.728 extrapolated to all test): budget dL -0.797 at ask 0.115, vs A plain dL -0.869 at ask 0.139. Cal bin error/threshold: age 2.00-2.80 err 0.042 thr 0.805; age 2.80-3.74 err 0.053 thr 0.786; age 3.74-4.73 err 0.049 thr 0.781; age 4.73-6.00 err 0.059 thr 0.728.

Age-permutation control (200 perms): AUROC diff permuted mean -0.070 (sd 0.006) vs observed -0.071, frac >= observed 0.620; matched dL diff permuted mean +0.041 (sd 0.013) vs observed +0.040, frac <= observed 0.515; A budget dL diff permuted mean +0.514 (sd 0.000) vs observed +0.514, frac <= observed 1.000.

stale_triage top-10% error 0.421 vs plain triage 0.422 (test error 0.068).

### age_report, all post-train labelled cases (age in years)

| age bin | n | error | mean margin | mean top1 | AUROC | overconf. gap |
|---|---|---|---|---|---|---|
| 0.00-1.00 | 6000 | 0.046 | 0.891 | 0.946 | 0.924 | -0.009 |
| 1.00-2.00 | 3 | 0.000 | 0.966 | 0.983 | n/a | -0.017 |
| 2.00-4.00 | 4567 | 0.046 | 0.913 | 0.956 | 0.935 | 0.003 |
| 4.00-6.00 | 3430 | 0.057 | 0.904 | 0.952 | 0.935 | 0.009 |
| 6.00-8.00 | 2036 | 0.072 | 0.885 | 0.942 | 0.928 | 0.014 |
| 8.00-11.50 | 5964 | 0.066 | 0.890 | 0.945 | 0.918 | 0.011 |

Trend youngest->oldest bin: error 0.046 -> 0.066 (+0.021), mean margin 0.891 -> 0.890 (-0.002).

Library suggestion: confident-but-stale signature: error rises with age (0.046 youngest bin to 0.066 oldest) while mean margin barely moves (-0.002) -- the gate cannot see these errors coming from the scores alone. Candidate defences: age_weighted_cases before the gate, per-age thresholds where bins have enough gold, or refreshing context past an age limit bins [1] have insufficient gold for per-bin recalibration (need >= 100 known-gold per bin); pool adjacent bins or label more cases at those ages instead of fitting thresholds on noise

## arXiv abstracts (primary category, primary)

Labels: cs.AI, cs.CL, cs.CV, cs.LG. Reference date 2016-01-01, age unit years, primary half-life 3.50 years. Vocab 5409, logistic fit nit=68 success=True.

| period | n | dates | age median (range) | error | mean margin | AUROC |
|---|---|---|---|---|---|---|
| train (2012-2015) | 3870 | 2012-01-01..2015-12-31 | - (training) | 0.040 | 0.584 | 0.906 |
| cal_fresh (2016) | 999 | 2016-01-01..2016-12-31 | 0.45 (0.00..1.00) | 0.175 | 0.481 | 0.778 |
| cal_age (2017-2020) | 3212 | 2017-01-01..2020-12-31 | 3.00 (1.00..5.00) | 0.201 | 0.448 | 0.810 |
| test (2021-2024) | 3979 | 2021-01-01..2024-12-25 | 6.99 (5.00..8.98) | 0.225 | 0.394 | 0.764 |

Test by year: 2021 n=1001 err=0.223 margin=0.411; 2022 n=1019 err=0.205 margin=0.397; 2023 n=1041 err=0.243 margin=0.393; 2024 n=918 err=0.230 margin=0.373

| arm | AUROC | dL budget10 | ask budget | dL cost20 | ask cost20 |
|---|---|---|---|---|---|
| A plain (cal_age) | 0.764 | -1.223 | 0.129 | -3.577 | 0.796 |
| A weighted hl/2 | 0.735 | -2.933 | 0.510 | -3.504 | 1.000 |
| A weighted hl (primary) | 0.756 | -1.996 | 0.256 | -3.504 | 1.000 |
| A weighted 2hl | 0.762 | -1.570 | 0.179 | -3.532 | 0.952 |
| B plain (cal_fresh) | 0.764 | -1.359 | 0.144 | -3.551 | 0.767 |
| B weighted hl (test only) | 0.756 | -3.059 | 0.495 | -3.504 | 1.000 |
| B-consistent weighted hl (both sides) | 0.756 | -2.962 | 0.461 | -3.504 | 1.000 |

Diffs weighted-primary minus plain, paired bootstrap 95% CI: AUROC -0.008 [-0.013, -0.003]; matched-ask10 dL +0.020 [-0.020, +0.060] (plain matched dL -1.006, weighted -0.986, asked error plain 0.553 -> weighted 0.543); A budget dL -0.773 [-0.902, -0.655]; A cost20 dL +0.074 [+0.019, +0.119]; B budget dL -1.700 [-1.882, -1.521] (ask 0.144 -> 0.495: artefact warning applies); B-consistent budget dL -1.603 [-1.777, -1.432] (ask 0.461).

Per-age recalibration (oldest cal_age quartile threshold 0.074 extrapolated to all test): budget dL -1.180 at ask 0.122, vs A plain dL -1.223 at ask 0.129. Cal bin error/threshold: age 1.00-1.99 err 0.189 thr 0.089; age 1.99-3.00 err 0.223 thr 0.062; age 3.00-4.00 err 0.187 thr 0.093; age 4.00-5.00 err 0.204 thr 0.074.

Age-permutation control (200 perms): AUROC diff permuted mean -0.010 (sd 0.003) vs observed -0.008, frac >= observed 0.260; matched dL diff permuted mean +0.020 (sd 0.018) vs observed +0.020, frac <= observed 0.550; A budget dL diff permuted mean -0.821 (sd 0.041) vs observed -0.773, frac <= observed 0.880.

stale_triage top-10% error 0.520 vs plain triage 0.553 (test error 0.225).

### age_report, all post-train labelled cases (age in years)

| age bin | n | error | mean margin | mean top1 | AUROC | overconf. gap |
|---|---|---|---|---|---|---|
| 0.00-1.00 | 994 | 0.176 | 0.480 | 0.660 | 0.778 | -0.164 |
| 1.00-2.00 | 817 | 0.186 | 0.455 | 0.644 | 0.827 | -0.170 |
| 2.00-4.00 | 1596 | 0.206 | 0.452 | 0.641 | 0.799 | -0.153 |
| 4.00-6.00 | 1800 | 0.214 | 0.421 | 0.617 | 0.788 | -0.169 |
| 6.00-9.50 | 2983 | 0.226 | 0.389 | 0.596 | 0.765 | -0.178 |

Trend youngest->oldest bin: error 0.176 -> 0.226 (+0.050), mean margin 0.480 -> 0.389 (-0.092).

Library suggestion: error rises with age (0.176 to 0.226) and margin falls with it (-0.092): the signal already sees part of the staleness. Per-age recalibration where bins allow, and age weighting as a sensitivity check, are the candidate defences

## Reuters-21578 top-8 topics (secondary, short horizon)

Labels: earn, acq, crude, trade, money-fx, interest, money-supply, ship. Reference date 1987-04-01, age unit months, primary half-life 3.32 months. Vocab 4729, logistic fit nit=65 success=True.

| period | n | dates | age median (range) | error | mean margin | AUROC |
|---|---|---|---|---|---|---|
| train (Mar 1987) | 4527 | 1987-03-01..1987-03-31 | - (training) | 0.014 | 0.809 | 0.960 |
| cal_fresh (Apr 1987) | 1641 | 1987-04-01..1987-04-29 | 0.25 (0.00..0.95) | 0.051 | 0.739 | 0.948 |
| cal_age (Jun 1987) | 665 | 1987-06-01..1987-06-29 | 2.58 (2.00..2.95) | 0.044 | 0.752 | 0.939 |
| test (Oct 1987) | 637 | 1987-10-19..1987-10-20 | 6.63 (6.60..6.66) | 0.049 | 0.821 | 0.965 |

Test by year: 1987 n=637 err=0.049 margin=0.821

| arm | AUROC | dL budget10 | ask budget | dL cost20 | ask cost20 |
|---|---|---|---|---|---|
| A plain (cal_age) | 0.965 | -0.768 | 0.111 | -0.810 | 0.132 |
| A weighted hl/2 | 0.965 | 0.027 | 1.000 | 0.027 | 1.000 |
| A weighted hl (primary) | 0.965 | -0.754 | 0.188 | -0.573 | 0.400 |
| A weighted 2hl | 0.965 | -0.808 | 0.133 | -0.768 | 0.174 |
| B plain (cal_fresh) | 0.965 | -0.670 | 0.083 | -0.816 | 0.126 |
| B weighted hl (test only) | 0.965 | -0.688 | 0.254 | 0.027 | 1.000 |
| B-consistent weighted hl (both sides) | 0.965 | -0.702 | 0.240 | 0.027 | 1.000 |

Diffs weighted-primary minus plain, paired bootstrap 95% CI: AUROC +0.000 [+0.000, +0.001]; matched-ask10 dL +0.000 [+0.000, +0.000] (plain matched dL -0.716, weighted -0.716, asked error plain 0.406 -> weighted 0.406); A budget dL +0.014 [-0.079, +0.083]; A cost20 dL +0.237 [+0.155, +0.295]; B budget dL -0.017 [-0.179, +0.113] (ask 0.083 -> 0.254: artefact warning applies); B-consistent budget dL -0.031 [-0.192, +0.097] (ask 0.240).

Per-age recalibration (oldest cal_age quartile threshold 0.435 extrapolated to all test): budget dL -0.808 at ask 0.133, vs A plain dL -0.768 at ask 0.111. Cal bin error/threshold: age 2.00-2.05 err 0.036 thr 0.237; age 2.05-2.58 err 0.078 thr 0.135; age 2.58-2.62 err 0.036 thr 0.397; age 2.62-2.95 err 0.024 thr 0.435.

Age-permutation control (200 perms): AUROC diff permuted mean -0.000 (sd 0.000) vs observed +0.000, frac >= observed 0.075; matched dL diff permuted mean +0.000 (sd 0.000) vs observed +0.000, frac <= observed 1.000; A budget dL diff permuted mean +0.014 (sd 0.004) vs observed +0.014, frac <= observed 0.405.

stale_triage top-10% error 0.406 vs plain triage 0.406 (test error 0.049).

### age_report, all post-train labelled cases (age in months)

| age bin | n | error | mean margin | mean top1 | AUROC | overconf. gap |
|---|---|---|---|---|---|---|
| 0.00-1.00 | 1641 | 0.051 | 0.739 | 0.817 | 0.948 | -0.132 |
| 1.00-2.00 | 0 | n/a | n/a | n/a | n/a | n/a |
| 2.00-3.00 | 665 | 0.044 | 0.752 | 0.827 | 0.939 | -0.130 |
| 3.00-6.00 | 0 | n/a | n/a | n/a | n/a | n/a |
| 6.00-7.50 | 637 | 0.049 | 0.821 | 0.870 | 0.965 | -0.081 |

Trend youngest->oldest bin: error 0.051 -> 0.049 (-0.003), mean margin 0.739 -> 0.821 (+0.082).

Library suggestion: no clear error gradient by age on this labelled sample (youngest 0.051, oldest 0.049): the age-weighting assumption is unsupported here, whatever the intuition -- weighting would spend asks on old cases without measured benefit

## Expectations vs outcome (protocol, stated pre-run)

- amazon_digital_music: error cal_fresh 0.046 -> cal_age 0.051 -> test 0.068; mean margin 0.891 -> 0.909 -> 0.888. AUROC diff -0.071; matched-ask dL diff +0.040; A budget ask 0.139 -> 1.000; B ask 0.114 -> 1.000, B-consistent ask 1.000.
- arxiv_abstracts: error cal_fresh 0.175 -> cal_age 0.201 -> test 0.225; mean margin 0.481 -> 0.448 -> 0.394. AUROC diff -0.008; matched-ask dL diff +0.020; A budget ask 0.129 -> 0.256; B ask 0.144 -> 0.495, B-consistent ask 0.461.
- reuters21578: error cal_fresh 0.051 -> cal_age 0.044 -> test 0.049; mean margin 0.739 -> 0.752 -> 0.821. AUROC diff +0.000; matched-ask dL diff +0.000; A budget ask 0.111 -> 0.188; B ask 0.083 -> 0.254, B-consistent ask 0.240.

## Reading this honestly

- Age here is calendar time since training, the real-data analogue of context age. It bundles every drift source (vocabulary, label prior where not balanced away, case mix, difficulty) and cannot separate them; case-mix confounding is stated in age_report's caveats and applies to every number above.
- Calibration ages cannot span test ages under calendar age, so scenario A extrapolates and per-age recalibration collapses to the oldest-bin threshold. A deployment whose context age varies within a period (the library's motivating case) is closer to the simulation's scenario A than to this design; this run prices the calendar-age version.
- arXiv classes are balanced by design (no label-prior drift) and sampled as start/middle/end slices of each category-year from a current snapshot (primary categories as listed today). Amazon retains natural prior drift and drops 3-star reviews. Reuters dates are a collection artefact with a months-long horizon; it is a secondary split, not pooled evidence.
- Bootstrap CIs hold thresholds fixed and resample test cases only; they exclude calibration and classifier-training uncertainty. Permutation fractions test age-vs-margin information on these fixed scores, not drift in general.
- Half-lives were chosen from dates only (0.5 x median test age). A half-life fitted on cal_age would be a different, post-hoc analysis and is not reported as validation.
