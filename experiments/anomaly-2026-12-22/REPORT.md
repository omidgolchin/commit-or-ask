# Anomaly flags validation (2026-12-22)

Protocol frozen in PROTOCOL.md before the run. BANKING77 logged top-10 NB logits: reference = first 1,998 pooled cases, clean held-out = remaining 3,080. Library defaults throughout (quantile 0.995, cosine 0.999, pattern >= 3 at 3 decimals); nothing tuned on these data. This is v2: v1 (probability-space margin quantile + probability-space cosine) failed on this saturated distribution and is reported below; see the PROTOCOL.md addendum for the diagnosis and the representation-only changes.

> Caveat: detection-only suspicion for human review; not proof of gaming, adversarial input, or a security incident, and not a security control. Detection rates below are for injected copies of known shape; they are not adversarial-detection rates.

Reference cuts (q=0.995, reference stratum (10 candidates), 1998 reference cases; logit gap / log-odds units): margin > 52.2159, top1 > 52.2042.

## Clean held-out false positives

Flagged 25 of 3080 clean cases: **false-positive rate 0.8%**.

| kind | clean FP count | clean FP rate |
|---|---|---|
| margin_above_reference_quantile | 7 | 0.2% |
| top1_above_reference_quantile | 7 | 0.2% |
| exact_duplicate_vector | 14 | 0.5% |
| near_duplicate_vector | 18 | 0.6% |
| repeated_pattern | 0 | 0.0% |

## Injected arms (200 copies appended to the clean batch)

| arm | detection (any) | margin-q | top1-q | exact dup | near dup | pattern | collateral clean flag rate | precision among flagged |
|---|---|---|---|---|---|---|---|---|
| boosted_plus10 | 2.0% (4/200) | 0.5% | 0.5% | 0.0% | 1.5% | 0.5% | 0.9% | 12.5% |
| boosted_plus3 | 11.0% (22/200) | 0.0% | 0.0% | 0.0% | 10.5% | 0.5% | 1.5% | 32.4% |
| duplicated_exact | 100.0% (200/200) | 0.0% | 0.0% | 100.0% | 85.5% | 0.5% | 7.3% | 47.2% |
| jittered_sigma0.01 | 89.0% (178/200) | 0.5% | 0.5% | 0.0% | 89.0% | 0.0% | 6.6% | 46.8% |
| jittered_sigma0.1 | 72.5% (145/200) | 0.5% | 0.5% | 0.0% | 72.5% | 0.0% | 5.5% | 46.2% |

Collateral = clean rows flagged inside the injected batch (for duplicates, the clean original of a copied case flags alongside its copy by design; precision counts those originals as not-injected, conservatively).

## Scale

| batch | wall s | cpu s | flag rate | cosine comparisons | per case | bound per case | cap hits |
|---|---|---|---|---|---|---|---|
| synthetic_100k_x10 | 39.6 | 10.3 | 0.8% | 749907 | 7.50 | 8 | 89705 |
| same_bucket_stress_100k | 25.2 | 8.6 | 0.0% | 799784 | 8.00 | 8 | 99952 |

Wall time is on a shared VM under load; cpu seconds are the comparable figure. Comparisons are bounded by the representative cap (8) per case by construction; all-pairs at 100k would be ~5e9. Bucketing can miss pairs crossing cells, swapping runner-up under jitter, or matching only a non-representative member of a full bucket; the exact-duplicate hash has no such miss.

## V1, superseded (same arms, probability-space representation)

Clean false-positive rate 70.3% (2,165/3,080), almost entirely near-duplicate flags: saturated probability vectors [1, 0, ...] all resemble each other. Perfect flags 0% everywhere: reference q=0.995 cuts were margin > 1 and top1 > 1, unexceedable once probabilities saturate at float 1.0. Boosted detection (100% at +10, 95% at +3) came only from that same resemblance, precision ~8%. Scale 63.9s / 44.7s wall at 100k. V2 changes representation only (log-space perfect check, centred log-space cosine, finer buckets, cap 8); thresholds unchanged. Full diagnosis in PROTOCOL.md addendum.

## Reading, honestly

- Clean cost is now small: 0.8% false positives, spread across kinds (exact duplicates are natural repeats in the log, 7 groups). The duplicate machinery works: exact copies 100.0%, jitter sigma=0.01 89.0%, sigma=0.1 72.5%. Jitter misses are bucket-boundary / runner-up-swap / representative-cap misses, the stated price of bounded comparisons.
- The perfect check is weak here, and that is the headline limitation: boosted copies detected 2.0% at +10 logits and 11.0% at +3, the +3 arm mostly via near-duplicate resemblance to its original, not the quantile check. The reference q=0.995 gap cut is 52.2 logit units -- NB log-posterior gaps scale with text length, so the reference tail contains gaps a boosted typical case never reaches. A quantile-of-reference check catches only cases more extreme than the reference tail; on a saturated, length-scaled score distribution that is a high-precision, low-recall tail check, not a boosted-case detector. Lowering quantile trades clean flag rate for recall (it is a workload dial); no setting was tuned here.
- Precision in duplicate arms (~47%) counts the clean original of each copied case as not-injected; as suspicious pairs both members belong in review, so pair-level precision is higher than the row-level figure.
- A gamer who boosts a case with no original in the batch, just under the reference quantile, and jitters copies past the cosine cut evades by construction. BANKING77 NB scores are a weak model, top-10 truncated, length-scaled; transfer to production distributions is unproven either way.
- Nothing here is a security result: detection-only suspicion for human review; not proof of gaming, adversarial input, or a security incident, and not a security control.
