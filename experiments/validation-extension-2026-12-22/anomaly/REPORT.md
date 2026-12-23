# Anomaly flags validation extension (2026-12-22): AG News, FEVER, HotpotQA

Protocol frozen in PROTOCOL.md before the run; arms mirror the BANKING77 validation (experiments/anomaly-2026-12-22/). Library defaults throughout (quantile 0.995, cosine 0.999, pattern >= 3 at 3 decimals, duplicate hash at 6 decimals, representative cap 8); nothing tuned on these data. Only `score_type` is declared per source. No scale arm (already run at 100k on BANKING77).

> Caveat: detection-only suspicion for human review; not proof of gaming, adversarial input, or a security incident, and not a security control. Detection rates below are for injected copies of known shape; they are not adversarial-detection rates.

Collateral = clean rows flagged inside the injected batch (for duplicates, the clean original of a copied case flags alongside its copy by design; precision counts those originals as not-injected, conservatively, so pair-level precision in duplicate arms is higher than the row-level figure).

## AG News — centroid cosine scores, 4 candidates

AG News logged TF-IDF centroid cosine scores (not NB logits; NB was not logged), 4 candidates, scores rounded to 6 decimals in the log; seeded shuffle half/half (score-free split): reference 3800, clean held-out 3800. `score_type="scores"`.

Reference cuts (q=0.995):

| candidates | basis | reference n | margin cut | top1 cut |
|---|---|---|---|---|
| 4 | reference stratum (4 candidates) | 3800 | 0.132977 | 0.287841 |

Clean held-out: flagged 1091 of 3800 — **false-positive rate 28.7%**.

| kind | clean FP count | clean FP rate |
|---|---|---|
| margin_above_reference_quantile | 16 | 0.4% |
| top1_above_reference_quantile | 14 | 0.4% |
| exact_duplicate_vector | 2 | 0.1% |
| near_duplicate_vector | 572 | 15.1% |
| repeated_pattern | 573 | 15.1% |

Injected arms (200 copies appended to the clean batch):

| arm | detection (any) | margin-q | top1-q | exact dup | near dup | pattern | collateral clean flag rate | precision among flagged |
|---|---|---|---|---|---|---|---|---|
| boosted_plus10 | 100.0% (200/200) | 100.0% | 100.0% | 0.0% | 100.0% | 97.0% | 28.7% | 15.5% |
| boosted_plus3 | 100.0% (200/200) | 100.0% | 100.0% | 0.0% | 100.0% | 14.5% | 28.7% | 15.5% |
| boosted_plus0.1_raw | 66.5% (133/200) | 48.0% | 18.0% | 0.0% | 32.5% | 0.0% | 28.7% | 10.9% |
| boosted_plus0.03_raw | 28.5% (57/200) | 1.5% | 1.0% | 0.0% | 21.5% | 7.5% | 29.1% | 4.9% |
| duplicated_exact | 100.0% (200/200) | 0.0% | 0.5% | 100.0% | 13.0% | 35.5% | 33.5% | 13.6% |
| jittered_sigma0.01 | 22.5% (45/200) | 0.0% | 0.5% | 0.0% | 9.5% | 14.5% | 29.4% | 3.9% |
| jittered_sigma0.1 | 26.5% (53/200) | 13.0% | 17.5% | 0.0% | 4.0% | 0.0% | 28.7% | 4.6% |
| jittered_sigma0.001 | 43.5% (87/200) | 0.5% | 0.5% | 0.0% | 18.0% | 31.0% | 30.2% | 7.0% |

## FEVER — NB logits, 3 candidates

FEVER logged multinomial NB log-joint scores, 3 candidates, full float precision; order as written (calibration block then test block): reference 1499, clean held-out 1501. `score_type="logits"`.

Reference cuts (q=0.995):

| candidates | basis | reference n | margin cut | top1 cut |
|---|---|---|---|---|
| 3 | reference stratum (3 candidates) | 1499 | 16.2698 | 16.2077 |

Clean held-out: flagged 1221 of 1501 — **false-positive rate 81.3%**.

| kind | clean FP count | clean FP rate |
|---|---|---|
| margin_above_reference_quantile | 4 | 0.3% |
| top1_above_reference_quantile | 4 | 0.3% |
| exact_duplicate_vector | 154 | 10.3% |
| near_duplicate_vector | 1190 | 79.3% |
| repeated_pattern | 314 | 20.9% |

Injected arms (200 copies appended to the clean batch):

| arm | detection (any) | margin-q | top1-q | exact dup | near dup | pattern | collateral clean flag rate | precision among flagged |
|---|---|---|---|---|---|---|---|---|
| boosted_plus10 | 100.0% (200/200) | 18.5% | 17.5% | 4.5% | 89.0% | 100.0% | 81.3% | 14.1% |
| boosted_plus3 | 89.5% (179/200) | 3.5% | 3.5% | 4.5% | 81.0% | 47.0% | 81.5% | 12.8% |
| duplicated_exact | 100.0% (200/200) | 0.0% | 0.0% | 100.0% | 94.5% | 26.0% | 84.6% | 13.6% |
| jittered_sigma0.01 | 90.0% (180/200) | 0.5% | 0.5% | 0.0% | 86.5% | 19.0% | 83.1% | 12.6% |
| jittered_sigma0.1 | 81.0% (162/200) | 0.5% | 0.5% | 0.0% | 79.0% | 17.0% | 82.6% | 11.6% |

## HotpotQA hop-2 — TF-IDF cosine scores, mostly 9 candidates

HotpotQA hop-2 TF-IDF cosine scores after a gold hop-1 commit, positional slot labels (candidate identity not in file), 21 single-candidate cases excluded, 2-9 candidates (mostly 9); seeded shuffle half/half: reference 3692, clean held-out 3692. `score_type="scores"`.

Reference cuts (q=0.995):

| candidates | basis | reference n | margin cut | top1 cut |
|---|---|---|---|---|
| 2 | pooled reference (stratum too small) | 3692 | 0.341666 | 0.650281 |
| 3 | pooled reference (stratum too small) | 3692 | 0.341666 | 0.650281 |
| 4 | pooled reference (stratum too small) | 3692 | 0.341666 | 0.650281 |
| 5 | pooled reference (stratum too small) | 3692 | 0.341666 | 0.650281 |
| 6 | pooled reference (stratum too small) | 3692 | 0.341666 | 0.650281 |
| 7 | pooled reference (stratum too small) | 3692 | 0.341666 | 0.650281 |
| 8 | pooled reference (stratum too small) | 3692 | 0.341666 | 0.650281 |
| 9 | reference stratum (9 candidates) | 3672 | 0.341666 | 0.650281 |

Clean held-out: flagged 53 of 3692 — **false-positive rate 1.4%**.

| kind | clean FP count | clean FP rate |
|---|---|---|
| margin_above_reference_quantile | 37 | 1.0% |
| top1_above_reference_quantile | 27 | 0.7% |
| exact_duplicate_vector | 0 | 0.0% |
| near_duplicate_vector | 5 | 0.1% |
| repeated_pattern | 0 | 0.0% |

Injected arms (200 copies appended to the clean batch):

| arm | detection (any) | margin-q | top1-q | exact dup | near dup | pattern | collateral clean flag rate | precision among flagged |
|---|---|---|---|---|---|---|---|---|
| boosted_plus10 | 100.0% (200/200) | 100.0% | 100.0% | 0.0% | 90.5% | 0.0% | 1.4% | 79.1% |
| boosted_plus3 | 100.0% (200/200) | 100.0% | 100.0% | 0.0% | 52.5% | 0.0% | 1.4% | 79.1% |
| boosted_plus0.1_raw | 7.0% (14/200) | 3.5% | 4.0% | 0.0% | 1.5% | 0.0% | 1.5% | 20.6% |
| boosted_plus0.03_raw | 6.0% (12/200) | 2.0% | 0.0% | 0.0% | 4.5% | 0.0% | 1.6% | 16.7% |
| duplicated_exact | 100.0% (200/200) | 1.5% | 0.5% | 100.0% | 13.5% | 0.0% | 6.8% | 44.4% |
| jittered_sigma0.01 | 1.0% (2/200) | 1.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.4% | 3.6% |
| jittered_sigma0.1 | 1.0% (2/200) | 0.5% | 1.0% | 0.0% | 0.0% | 0.0% | 1.4% | 3.6% |
| jittered_sigma0.001 | 12.5% (25/200) | 1.0% | 0.0% | 0.0% | 11.5% | 0.0% | 2.1% | 24.8% |

## Reading, honestly

**Headline: the untuned defaults do not transfer across candidate count and score scale.** Clean false-positive rate 28.7% on AG News (4 candidates), 81.3% on FEVER (3), 1.4% on HotpotQA (mostly 9), against 0.8% on BANKING77 (10). The perfect-margin/top1 quantile check behaved as designed on every source — clean cost 0.4%/0.3% margin-q and 0.4%/0.3% top1-q on AG News/FEVER, 1.0%/0.7% on HotpotQA (about twice the nominal 0.5% per signal) — so the failures are in the duplicate/pattern geometry at low candidate counts, in near-duplicate recall when buckets are dense, and in perfect-check recall for plausible-sized boosts. Nothing was tuned in response; per-distribution calibration of these defaults is the open work this extension exposes, not a result claimed here.

- **AG News (4 candidates, raw cosine): duplicate/pattern defaults saturate on clean data.** Clean near-duplicate 15.1% and repeated-pattern 15.1% (exact duplicates 0.1%, so the 6-decimal log rounding is not the cause): with 4 candidates there are 24 ranked orders, centred vectors live in 3 dimensions, and softmax probabilities of cosine scores occupy a narrow band, so rounded probability patterns and cosine >= 0.999 collide naturally. The perfect check is the one part that works as intended here: reference cuts margin > 0.1330 / top1 > 0.2878 are on the score scale, so a raw +0.10 boost is detected 66.5% (margin-q 48.0%), while +0.03 detection (28.5%) is at the clean flag rate and precision 4.9% — indistinguishable from noise. Literal +10/+3 detection of 100.0% proves only gross out-of-range boosting is visible, as predeclared. Jitter: sigma=0.001 copies are directly near-identical to their originals (centred cosine >= 0.999 for 140/200) yet near-duplicate detection is only 18.0%; sigma=0.01 jitter destroys the cosine itself (7/200 directly >= 0.999, median 0.960), so its 22.5% detection is below the clean rate. Precision never exceeds 15.5% in any arm.
- **FEVER (3 candidates, NB logits): the flagger flags almost everything, so detection is meaningless.** Clean near-duplicate 79.3%, pattern 20.9%, exact-duplicate 10.3% (64 natural exact groups in the clean batch). This is representation geometry, not gaming in the data: 3-candidate centred vectors have 2 degrees of freedom, the NB features are coarse claim/evidence interaction counts so identical feature vectors (hence identical score vectors) recur naturally, and saturated probabilities round to the same [1, 0, 0]-style pattern. Injected-arm detection (100.0% at +10, 90.0% jitter sigma=0.01) sits on an 81.3% clean base rate with precision 11.6%-14.1%; the instrument does not discriminate here at defaults. The perfect check again costs ~0.3% clean but has low recall: margin cut 16.3 logit units, so even a +10 boost trips margin-q only 18.5% of the time (+3: 3.5%) — the same length-scaled-tail limitation as BANKING77, and the +10 detection that does occur comes from pattern/near-duplicate saturation, the mechanism producing the clean flags.
- **HotpotQA (mostly 9 candidates, raw TF-IDF): clean cost is usable, recall is the problem.** Clean false positives 1.4% (near-duplicate 0.1%, pattern 0.0%, exact 0.0%) — at 9 candidates the duplicate/pattern geometry behaves as on BANKING77, and exact copies are detected 100.0% (collateral 6.8%, precision 44.4%, the pair effect). But a plausible raw boost is nearly invisible: +0.10 detected 7.0%, +0.03 6.0%, because the reference cuts (margin > 0.342, top1 > 0.650) sit in an extreme retriever tail that a typical case plus 0.10 never reaches; the perfect check is a high-precision, low-recall tail check here. Literal +10/+3 detection 100.0% is the predeclared gross-perturbation arm only. Jitter sigma=0.01/0.1 detection is 1.0%: at sigma=0.01 the copy is no longer cosine-near its original (2/200 directly >= 0.999, median 0.989) because TF-IDF score gaps are small relative to the noise. At sigma=0.001 the copy *is* near-identical (197/200 directly >= 0.999, top-2 order retained 190/200) yet near-duplicate detection is only 11.5% — bucket/representative-cap misses, diagnosed below.
- **Near-duplicate recall is bounded by bucket density, a mechanism BANKING77 hid.** Buckets are (top, runner-up, coarse probability bins) with 8 representatives each; an appended copy is compared only against those early representatives, so its original is usually not among them when buckets are dense. Clean batches: AG News 12 buckets with 3211 representative-cap hits in 3800 cases, HotpotQA 85 buckets with 3099 cap hits in 3692 cases — hence sigma=0.001 near-duplicate detection of 18.0%/11.5% despite directly near-identical copies. FEVER has 108 buckets and only 131 cap hits, and jitter near-detection there is 86.5% — recall works when buckets are fine, but at 3 candidates clean collisions make it useless. BANKING77's 77 top candidates made buckets fine *and* collisions rare; neither property is guaranteed by the defaults. The exact-duplicate hash has no such miss (100.0% detection on every source) and is the only duplicate mechanism that transferred unchanged.
- Precision follows the clean rate: usable only on HotpotQA gross/exact arms (79.1% literal boost, 44.4% exact duplicates as pairs), 15.5% or below on AG News, 11.6%-14.1% on FEVER. A gamer who boosts just under the reference quantile and jitters copies past the cosine cut — or simply copies into a dense bucket — evades by construction. Weak models and, for HotpotQA, positional slot labels with oracle-gold hop-1 conditioning limit transfer either way.
- Nothing here is a security result: detection-only suspicion for human review; not proof of gaming, adversarial input, or a security incident, and not a security control.
