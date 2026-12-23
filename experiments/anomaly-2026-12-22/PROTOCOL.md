# Anomaly / gamed-pattern flags validation — protocol (frozen before run, 2026-12-22)

## Question

When logged candidate scores may contain gamed or templated cases —
margins boosted to look certain, score vectors copied, patterns
repeated — can a detection-only flagger surface those cases for
human review at a clean-data flag rate low enough to be usable?
And where does it fail honestly (saturated scores, natural repeats)?

This is suspicion ranking for review. It is not a security control,
not adversarial detection, and a flag is never proof of gaming.
That caveat is part of the instrument: every row, the summary, and
the markdown report carry it.

## Instrument (defaults frozen here, before any run)

`commit_or_ask.anomaly.anomaly_flags` (new module, zero-dependency),
called with library defaults throughout — no parameter is tuned on
these data:

- `quantile=0.995`: flag margin / top1 strictly above the 0.995
  quantile of the reference distribution (per candidate-count
  stratum when that stratum has >= `min_reference=50` reference
  cases, else pooled). Empirical percentile vs reference reported
  per flag.
- Exact/rounded duplicates: canonical (label-aligned) raw score
  vector rounded to `duplicate_decimals=6`, hashed; groups of >= 2
  flagged. Exact in the sense of the rounded hash — no pairwise
  comparison needed.
- Near-duplicates: cosine >= `near_duplicate_cosine=0.999` between
  normalised probability vectors (softmax/renormalised; raw-logit
  cosine is meaningless when all logits are large-negative).
  Candidate pairs come from coarse buckets (top candidate x
  quantised top1-prob x quantised margin-prob, two offset grids),
  and each case is compared only against up to
  `max_representatives=16` representatives per bucket, so cosine
  comparisons are O(n x cap), never O(n^2). The comparison count
  is reported. Bucketing is approximate: pairs crossing cells or
  matching only a non-representative member can be missed; the
  exact hash has no such miss.
- Repeated patterns: same full ranked candidate order and same
  ranked probability vector rounded to `pattern_decimals=3`,
  group size >= `min_pattern_count=3`.
- `score_type="logits"` (BANKING77 NB log posteriors, top-10
  truncated). Duplicate/pattern detection is within the scored
  batch only; the reference set supplies the margin/top1
  distribution, nothing else.

## Data

BANKING77 logged top-10 pooled scores from
`experiments/real-data-2026-12-22/banking77/data/logged_top10_pooled.csv`
(gitignored cache, re-downloadable via that run.py; weak NB model,
77 intents, top-10 truncated logits). Order as written, as in the
scorefree protocol: first 1,998 = calibration = reference set;
remaining 3,080 = held-out test = clean batch. No text is read or
written; only scores and candidate labels.

## Arms (seed 20261222 throughout)

1. **Clean held-out**: `anomaly_flags(test, labels, reference=cal)`.
   Every flag here is a false positive for injection purposes
   (natural repeats/saturation count against the instrument, and
   are reported by kind so the source is visible).
2. **Boosted-margin copies**: 200 seeded test cases copied, top
   candidate's logit += 10 (primary), appended to the clean test
   batch. Sensitivity: += 3, same 200 sources, separate batch.
   A boosted copy may also trip duplicate/pattern flags if the
   source was already saturated; detection is reported overall
   and by kind, so the perfect-margin mechanism is not credited
   for duplicate catches.
3. **Duplicated vectors**: 200 seeded test cases copied exactly,
   appended. Both members of a duplicate pair flag by design;
   detection counts injected rows, and collateral flagging of the
   clean originals is reported separately, not hidden.
4. **Jittered duplicates**: 200 seeded copies with iid Gaussian
   jitter sigma=0.01 on every logit (primary near-duplicate arm);
   sensitivity sigma=0.1. Separate batches.
5. **Scale**: synthetic 100,000 cases x 10 candidates (seeded
   Gaussian logits), plus a same-bucket stress batch of 100,000
   cases sharing top candidate and coarse top1/margin bins with
   dissimilar tails. Wall time and cosine-comparison count
   reported; the claim under test is bounded comparisons
   (<= 2 grids x 16 representatives x n), not a specific runtime.

Injection sources are drawn without replacement per arm, seeded;
arms are separate batches (clean + 200) so detection attributes to
one mechanism. No combined arm: precision in a mixed batch follows
from the per-arm rates and is not separately estimated.

## Metrics

Per arm: detection rate on injected rows (any flag, and by kind),
clean flag rate (arm 1: any + by kind — the false-positive rate),
collateral flag rate on the clean rows inside each injected batch,
overall flag rate, and precision among flagged rows in injected
batches (flagged injected / all flagged; collateral originals of
duplicates count as not-injected, conservatively). Reference cuts
(margin/top1 at q=0.995) reported. Scale arm: seconds, comparisons,
comparisons per case.

## Reading rules (stated in advance)

- No tuning after seeing results. If a default performs badly
  (e.g. pattern flags saturate on clean data, or boosted copies
  evade because the reference itself is saturated), REPORT.md
  headlines that; any default change afterwards is an addendum
  with a rerun, labelled as such.
- A high detection rate on +10-logit boosts proves little beyond
  "gross boosting is visible"; the +3 and sigma=0.1 arms are the
  informative ones. A determined gamer who boosts just under the
  reference quantile and jitters copies evades by construction —
  stated in the report, not discovered there.
- Clean flag rate is the deployment cost: at q=0.995 the perfect
  flags alone should cost roughly 0.5% per signal on held-out
  clean data if the reference is representative; materially more
  means reference/test mismatch or saturation ties, and will be
  diagnosed as such.
- BANKING77 NB scores are weak-model, top-10 truncated, and
  possibly saturated; transfer to production score distributions
  is unproven either way.

## Addendum (after v1 run, disclosed; before v2 run)

V1 ran exactly as frozen and failed on this distribution, in the
way the reading rules anticipated might happen:

- Clean held-out false-positive rate 70.3% (2,165/3,080), almost
  entirely near-duplicate flags (70.3%); exact duplicates 0.5%
  (14 cases, 7 natural groups), repeated patterns 0%.
- Perfect-margin/top1 flags: 0% clean, 0% on boosted copies.
  The reference q=0.995 cuts were margin > 1 and top1 > 1 --
  NB probabilities saturate at float 1.0 for logit gaps above
  ~36, so more than 0.5% of the reference sits at exactly 1.0
  and nothing can exceed the cut. Boosted copies were caught
  only because saturated probability vectors all resemble each
  other (near-duplicate 100% at +10, 95% at +3), which is the
  same mechanism producing the 70% clean rate. Precision among
  flagged rows ~8%.
- Scale: 100k synthetic took 63.9s (3.05M cosine comparisons,
  30.5/case, near the 32 bound because coarse buckets fill their
  16 representatives and every later case compares against all
  of them); same-bucket stress 44.7s.

Diagnosis: two representation errors, not threshold errors.
(1) Probability-space margin/top1 saturate, destroying the tail
the quantile check exists to compare. (2) Probability-space
cosine destroys identity exactly when scores saturate: every
case with the same top candidate and p~1 has vector ~[1,0,...],
so distinct cases are "near-duplicates". No cosine threshold
fixes identical saturated vectors.

V2 changes representation only; quantile=0.995,
near_duplicate_cosine=0.999, pattern defaults unchanged, no
parameter grid-searched on these data:

- Perfect check in unsaturated units: for logits, margin value
  = top-runner logit gap and top1 value = log-odds of top vs
  rest; for probabilities, log ratio top/runner and log-odds
  (clipped, since p=1 in the input has already lost the tail);
  for raw scores, raw margin/top1 as before. Quantile, strict
  exceedance, and percentile reporting unchanged.
- Near-duplicate cosine in centred log space (logits centred
  per case; log-probabilities centred; raw scores centred),
  label-aligned, missing candidates imputed at the centre (0),
  minimum candidate overlap required. A jittered copy stays
  near-identical; distinct saturated cases differ in their tail
  logits and separate. Boosted copies should now be caught by
  the perfect check, not by resembling everything.
- Bucketing: single grid keyed by (top candidate, runner-up,
  coarse top1/margin probability bins), representative cap
  16 -> 8, dense tuple vectors with C-speed dot products when
  the candidate universe is moderate. Comparison bound becomes
  8 per case. Recall price stated: boundary-crossing pairs and
  runner-up swaps can miss; exact hash unaffected.

Same arms, seeds, metrics, and reading rules. V1 numbers stay in
REPORT.md alongside v2; if v2 also fails, that is the headline.
