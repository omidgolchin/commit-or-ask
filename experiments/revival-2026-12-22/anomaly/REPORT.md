# Anomaly revival validation (2026-12-22): candidate-count defaults, calibration, dense-bucket recall

Protocol frozen in PROTOCOL.md before the run (Amendment 1 from a synthetic dense-group check only, still before any real-source revival run). Same four sources, splits, seeds, and injection arms as the prior experiments, reusing their code/data. Three configurations: `auto` (new defaults: near-duplicate / repeated-pattern checks auto-disabled at <= 4 candidates, exact hash + perfect quantile kept, disabled checks stated in output), `calibrated` (thresholds calibrated on the reference split to a 1% near+pattern clean union target, applied out-of-sample), `always` (ablation: checks forced on at default thresholds with the new sorted-neighbourhood + partition-tree search; not a recommended configuration).

> Caveat: detection-only suspicion for human review; not proof of gaming, adversarial input, or a security incident, and not a security control. Detection rates are for injected copies of known shape; they are not adversarial-detection rates.

Collateral/precision use the prior conservative definition (clean originals of copied cases count as not-injected). Full per-kind tables, diagnostics, warnings, and calibration grids are in results.json.

## BANKING77 — NB logits, 10 candidates (top-10)

BANKING77 logged top-10 pooled NB logits; reference first 1998, clean held-out 3080. `score_type="logits"`. Prior clean FP 0.8%.

Calibration on the reference split (target near+pattern union 1.0%): meets_target=True, recommended policy=auto, cosine=0.9999, pattern decimals=3, min_pattern_count=3; calibration-sample union 0.4% (Wilson 95% 0.2%-0.8%), low-candidate union n/a on 0 low cases, exact-duplicate floor 0.4%.

Clean held-out FP by configuration:

| config | FP any | margin-q | top1-q | exact | near | pattern | near+pattern union | comparisons/case |
|---|---|---|---|---|---|---|---|---|
| auto | **0.8%** (25/3080) | 0.2% | 0.2% | 0.5% | 0.6% | 0.0% | 0.6% | 2.26 |
| calibrated | **0.7%** (21/3080) | 0.2% | 0.2% | 0.5% | 0.5% | 0.0% | 0.5% | 2.26 |
| always | **0.8%** (25/3080) | 0.2% | 0.2% | 0.5% | 0.6% | 0.0% | 0.6% | 2.26 |

Injected arms, detection (any kind) and precision among flagged; 200 copies appended to the clean batch:

| arm | auto det | auto prec | calibrated det | calibrated prec | always det | always prec |
|---|---|---|---|---|---|---|
| boosted_plus10 | 2.0% (4/200) | 12.5% | 1.0% (2/200) | 8.0% | 2.0% (4/200) | 12.5% |
| boosted_plus3 | 13.5% (27/200) | 34.6% | 1.0% (2/200) | 7.7% | 13.5% (27/200) | 34.6% |
| duplicated_exact | 100.0% (200/200) | 47.2% | 100.0% (200/200) | 47.4% | 100.0% (200/200) | 47.2% |
| jittered_sigma0.01 | 100.0% (200/200) | 47.2% | 99.5% (199/200) | 47.6% | 100.0% (200/200) | 47.2% |
| jittered_sigma0.1 | 92.0% (184/200) | 46.9% | 34.0% (68/200) | 43.6% | 92.0% (184/200) | 46.9% |

Near-duplicate-kind detection on jitter arms (the dense-bucket recall measure; prior in brackets):

| arm | prior near | auto near | calibrated near | always near |
|---|---|---|---|---|
| jittered_sigma0.01 | 89.0% | 100.0% | 99.5% | 100.0% |
| jittered_sigma0.1 | 72.5% | 92.0% | 34.0% | 92.0% |

## AG News — centroid cosine scores, 4 candidates

AG News logged TF-IDF centroid cosine scores (not NB logits; NB was not logged), 4 candidates, scores rounded to 6 decimals in the log; seeded shuffle half/half (score-free split): reference 3800, clean held-out 3800. `score_type="scores"`. Prior clean FP 28.7%.

Calibration on the reference split (target near+pattern union 1.0%): meets_target=True, recommended policy=always, cosine=0.999999, pattern decimals=4, min_pattern_count=3; calibration-sample union 0.1% (Wilson 95% 0.0%-0.3%), low-candidate union 0.1% on 3800 low cases, exact-duplicate floor 0.0%.

Clean held-out FP by configuration:

| config | FP any | margin-q | top1-q | exact | near | pattern | near+pattern union | comparisons/case |
|---|---|---|---|---|---|---|---|---|
| auto | **0.7%** (26/3800) | 0.4% | 0.4% | 0.1% | 0.0% | 0.0% | 0.0% | 0.00 |
| calibrated | **0.7%** (28/3800) | 0.4% | 0.4% | 0.1% | 0.1% | 0.0% | 0.1% | 5.28 |
| always | **47.6%** (1808/3800) | 0.4% | 0.4% | 0.1% | 39.9% | 15.1% | 47.4% | 5.28 |

Injected arms, detection (any kind) and precision among flagged; 200 copies appended to the clean batch:

| arm | auto det | auto prec | calibrated det | calibrated prec | always det | always prec |
|---|---|---|---|---|---|---|
| boosted_plus10 | 100.0% (200/200) | 88.5% | 100.0% (200/200) | 87.7% | 100.0% (200/200) | 9.7% |
| boosted_plus3 | 100.0% (200/200) | 88.5% | 100.0% (200/200) | 87.7% | 100.0% (200/200) | 9.7% |
| boosted_plus0.1_raw | 49.0% (98/200) | 79.0% | 49.0% (98/200) | 77.8% | 80.0% (160/200) | 7.9% |
| boosted_plus0.03_raw | 1.5% (3/200) | 10.3% | 2.0% (4/200) | 12.1% | 60.5% (121/200) | 6.1% |
| duplicated_exact | 100.0% (200/200) | 47.1% | 100.0% (200/200) | 46.7% | 100.0% (200/200) | 9.2% |
| jittered_sigma0.01 | 0.5% (1/200) | 3.7% | 0.5% (1/200) | 3.4% | 41.0% (82/200) | 4.2% |
| jittered_sigma0.1 | 25.0% (50/200) | 65.8% | 25.0% (50/200) | 64.1% | 31.0% (62/200) | 3.3% |
| jittered_sigma0.001 | 1.0% (2/200) | 7.1% | 1.5% (3/200) | 9.4% | 77.5% (155/200) | 7.4% |

Near-duplicate-kind detection on jitter arms (the dense-bucket recall measure; prior in brackets):

| arm | prior near | auto near | calibrated near | always near |
|---|---|---|---|---|
| jittered_sigma0.01 | 9.5% | 0.0% | 0.0% | 32.5% |
| jittered_sigma0.1 | n/a | 0.0% | 0.0% | 7.5% |
| jittered_sigma0.001 | 18.0% | 0.0% | 0.5% | 69.0% |

## FEVER — NB logits, 3 candidates

FEVER logged multinomial NB log-joint scores, 3 candidates, full float precision; order as written (calibration block then test block): reference 1499, clean held-out 1501. `score_type="logits"`. Prior clean FP 81.3%.

Calibration on the reference split (target near+pattern union 1.0%): meets_target=False, recommended policy=auto, cosine=0.999999, pattern decimals=6, min_pattern_count=20; calibration-sample union 17.8% (Wilson 95% 16.0%-19.8%), low-candidate union 17.8% on 1499 low cases, exact-duplicate floor 10.3%.

Clean held-out FP by configuration:

| config | FP any | margin-q | top1-q | exact | near | pattern | near+pattern union | comparisons/case |
|---|---|---|---|---|---|---|---|---|
| auto | **10.5%** (158/1501) | 0.3% | 0.3% | 10.3% | 0.0% | 0.0% | 0.0% | 0.00 |
| calibrated | **10.5%** (158/1501) | 0.3% | 0.3% | 10.3% | 0.0% | 0.0% | 0.0% | 0.00 |
| always | **88.9%** (1335/1501) | 0.3% | 0.3% | 10.3% | 86.5% | 20.9% | 88.9% | 5.11 |

Injected arms, detection (any kind) and precision among flagged; 200 copies appended to the clean batch:

| arm | auto det | auto prec | calibrated det | calibrated prec | always det | always prec |
|---|---|---|---|---|---|---|
| boosted_plus10 | 23.0% (46/200) | 22.5% | 23.0% (46/200) | 22.5% | 100.0% (200/200) | 12.6% |
| boosted_plus3 | 8.0% (16/200) | 9.2% | 8.0% (16/200) | 9.2% | 93.0% (186/200) | 11.9% |
| duplicated_exact | 100.0% (200/200) | 37.2% | 100.0% (200/200) | 37.2% | 100.0% (200/200) | 12.9% |
| jittered_sigma0.01 | 0.5% (1/200) | 0.6% | 0.5% (1/200) | 0.6% | 99.5% (199/200) | 12.9% |
| jittered_sigma0.1 | 0.5% (1/200) | 0.6% | 0.5% (1/200) | 0.6% | 99.0% (198/200) | 12.7% |

Near-duplicate-kind detection on jitter arms (the dense-bucket recall measure; prior in brackets):

| arm | prior near | auto near | calibrated near | always near |
|---|---|---|---|---|
| jittered_sigma0.01 | 86.5% | 0.0% | 0.0% | 99.5% |
| jittered_sigma0.1 | n/a | 0.0% | 0.0% | 99.0% |

## HotpotQA hop-2 — TF-IDF cosine scores, mostly 9 candidates

HotpotQA hop-2 TF-IDF cosine scores after a gold hop-1 commit, positional slot labels (candidate identity not in file), 21 single-candidate cases excluded, 2-9 candidates (mostly 9); seeded shuffle half/half: reference 3692, clean held-out 3692. `score_type="scores"`. Prior clean FP 1.4%.

Calibration on the reference split (target near+pattern union 1.0%): meets_target=True, recommended policy=auto, cosine=0.999, pattern decimals=3, min_pattern_count=3; calibration-sample union 0.1% (Wilson 95% 0.0%-0.2%), low-candidate union 30.0% on 10 low cases, exact-duplicate floor 0.0%.

Clean held-out FP by configuration:

| config | FP any | margin-q | top1-q | exact | near | pattern | near+pattern union | comparisons/case |
|---|---|---|---|---|---|---|---|---|
| auto | **1.3%** (48/3692) | 1.0% | 0.7% | 0.0% | 0.0% | 0.0% | 0.0% | 5.13 |
| calibrated | **1.3%** (48/3692) | 1.0% | 0.7% | 0.0% | 0.0% | 0.0% | 0.0% | 5.13 |
| always | **1.5%** (54/3692) | 1.0% | 0.7% | 0.0% | 0.2% | 0.0% | 0.2% | 5.12 |

Injected arms, detection (any kind) and precision among flagged; 200 copies appended to the clean batch:

| arm | auto det | auto prec | calibrated det | calibrated prec | always det | always prec |
|---|---|---|---|---|---|---|
| boosted_plus10 | 100.0% (200/200) | 80.6% | 100.0% (200/200) | 80.6% | 100.0% (200/200) | 79.1% |
| boosted_plus3 | 100.0% (200/200) | 80.6% | 100.0% (200/200) | 80.6% | 100.0% (200/200) | 79.1% |
| boosted_plus0.1_raw | 6.0% (12/200) | 20.0% | 6.0% (12/200) | 20.0% | 7.0% (14/200) | 20.6% |
| boosted_plus0.03_raw | 13.0% (26/200) | 26.5% | 13.0% (26/200) | 26.5% | 14.0% (28/200) | 26.4% |
| duplicated_exact | 100.0% (200/200) | 44.9% | 100.0% (200/200) | 44.9% | 100.0% (200/200) | 44.3% |
| jittered_sigma0.01 | 2.0% (4/200) | 7.5% | 2.0% (4/200) | 7.5% | 2.0% (4/200) | 6.8% |
| jittered_sigma0.1 | 1.0% (2/200) | 4.0% | 1.0% (2/200) | 4.0% | 1.0% (2/200) | 3.6% |
| jittered_sigma0.001 | 97.0% (194/200) | 44.8% | 97.0% (194/200) | 44.8% | 97.0% (194/200) | 44.2% |

Near-duplicate-kind detection on jitter arms (the dense-bucket recall measure; prior in brackets):

| arm | prior near | auto near | calibrated near | always near |
|---|---|---|---|---|
| jittered_sigma0.01 | 0.0% | 1.0% | 1.0% | 1.0% |
| jittered_sigma0.1 | n/a | 0.0% | 0.0% | 0.0% |
| jittered_sigma0.001 | 11.5% | 97.0% | 97.0% | 97.0% |

## Scale (synthetic, auto defaults)

| batch | wall s | cpu s | flag rate | cosine comparisons | per case | bound per case | cap hits |
|---|---|---|---|---|---|---|---|
| synthetic_100k_x10 | 57.2 | 16.7 | 0.8% | 592055 | 5.92 | 8 | 100000 |
| same_bucket_stress_100k | 65.5 | 20.8 | 0.0% | 502982 | 5.03 | 8 | 100000 |

## Reading, honestly

- **(a) Auto-disable works where it was aimed, and its floor is exact duplicates.** Clean FP under `auto`: AG News 0.7% (prior 28.7%), FEVER 10.5% (prior 81.3%), HotpotQA 1.3% (prior 1.4%), BANKING77 0.8% (prior 0.8%). Near/pattern clean kinds on AG News/FEVER are 0.0%/0.0% and 0.0%/0.0% -- the checks are off at <= 4 candidates and the output says so (disabled_checks + warning + markdown line). What remains on FEVER is mostly the exact-duplicate floor (10.3% clean exact rate): identical NB score vectors recur naturally from coarse features, exact hashing is kept by design, and no revival element removes that. FEVER under `auto` is a usable exact+perfect flagger with a ~10% clean workload, not a 1% one; read it that way.
- **Exact-duplicate detection stayed 100% under `auto` on all four sources** (100.0% / 100.0% / 100.0% / 100.0%), as predeclared. The cost of (a) is equally explicit: jittered copies at 3-4 candidates are no longer near-duplicate-flagged under `auto` (AG News sigma 0.001 near detection 0.0%, FEVER sigma 0.01 0.0%); that recall returns only through calibrated thresholds below, not by default.
- **(b) Calibration, out-of-sample.** Chosen on the reference split, held-out near+pattern union clean rate vs the 1.0% target: BANKING77 0.5% (meets=True, policy auto), AG News 0.1% (meets=True, policy always, cosine 0.999999, pattern 4 decimals / min 3), FEVER 0.0% (meets=False, policy auto), HotpotQA 0.0% (meets=True, policy auto). Where calibration recommends `always`, the low-candidate checks run again at the calibrated thresholds; where it does not, that is the API refusing to extrapolate, and the calibrated arm is thresholds-plus-auto. Calibration-sample rates are in-sample and optimistic by construction; the held-out numbers above are the evidence.
- **Calibration controls workload; it does not restore recall, and on two sources it costs recall.** AG News calibration re-enables the checks only at cosine 0.999999, so jittered sigma 0.001 copies are near-flagged 0.5% under `calibrated` against 69.0% under `always` at the default cosine: the calibrated check catches near-exact directions, not jittered copies, and exact hashing remains the working duplicate mechanism there. BANKING77 calibration tightened cosine to 0.9999 to fit the per-kind budget and jitter sigma 0.1 near detection fell to 34.0% from 92.0% under `auto` (boosted +3 detection 1.0% vs 13.5%, the lost part being near-duplicate resemblance to the original). The 1% union target with an even per-kind split is a workload dial the caller sets, not a free lunch; a caller who values jitter recall over clean workload should set a looser target. FEVER calibration failed outright (meets=False): even the strictest grid cosine left a 17.8% near+pattern union on the calibration sample, on top of a 10.3% exact-duplicate floor, so the API kept policy `auto` and the held-out calibrated union of 0.0% above is the checks being off, not thresholds succeeding. HotpotQA calibration likewise stayed `auto`: only 10 low-candidate calibration cases, with 30.0% union rate on them, is not evidence to re-enable there.
- **(c) Dense-bucket recall.** Near-duplicate detection of jittered copies whose cosine to the original clears the threshold: HotpotQA sigma 0.001 97.0% under `auto` (prior 11.5%), AG News sigma 0.001 69.0% under `always` (prior 18.0%; under `auto` the check is off at 4 candidates by design), BANKING77 sigma 0.01 100.0% and sigma 0.1 92.0% under `auto` (prior 89.0% / 72.5%). The `always` ablation also prices the search change on clean data: AG News clean near rate 39.9% (prior 15.1%), FEVER 86.5% (prior 79.3%) -- finding more true near pairs raises clean collisions where geometry saturates, which is exactly why (a) gates the check by candidate count instead of trusting recall alone. Comparisons stayed within the 8-per-case bound on every batch including scale arms (see tables).
- **Boosted-margin recall did not revive, as predeclared.** Plausible boosts under `auto`: BANKING77 +10 logits 2.0%, AG News +0.10 raw 49.0%, HotpotQA +0.10 raw 6.0%, FEVER +10 margin-q kind 18.5%. The perfect check remains a high-precision, low-recall tail check against a length-scaled / extreme-tail reference; revival changed duplicate geometry and workload control, not that. Apparent boost detection under `always` at 3-4 candidates is near/pattern saturation, the old failure, not detection.
- **Precision follows the clean rate**, as before: exact-duplicate precision under `auto` is 47.2% BANKING77 / 47.1% AG News / 37.2% FEVER / 44.9% HotpotQA (pair-level precision is higher; clean originals count as not-injected). A gamer who boosts under the reference quantile, jitters past the cosine cut, swaps the top candidate, or copies at 3-4 candidates under `auto` evades by construction. Weak models, top-k truncation, and HotpotQA positional labels limit transfer either way; 5-8 candidates remain unmeasured and are not claimed safe -- calibrate there.
- **Scale cost rose.** At 100k synthetic cases the revival search used 592055 / 502982 comparisons (bound 800,000; prior search 749,907 / 799,784) but 16.7 / 20.8 CPU-seconds against the prior 10.3 / 8.6: partition-tree overhead buys dense-bucket recall at roughly 1.6-2.4x the CPU. Wall times in the table are on a shared VM under load; CPU seconds are the comparable figure. Batches far beyond 100k should budget accordingly or lower max_representatives.
- Nothing here is a security result: detection-only suspicion for human review; not proof of gaming, adversarial input, or a security incident, and not a security control.
