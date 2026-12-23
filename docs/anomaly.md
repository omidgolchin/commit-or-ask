# Anomaly flags: gamed / templated score patterns (detection only)

The gate prices uncertainty: low margin means ask. This module
looks at the opposite tail — cases that look *too* certain, or
too similar to other cases, in ways gaming, templating, or a
broken logging pipeline produce. A gamed certain case is exactly
the one the gate would commit without asking, so flagged cases
rank first for human review, ahead of merely uncertain ones.

> **Caveat, everywhere:** detection-only suspicion for human
> review; not proof of gaming, adversarial input, or a security
> incident, and not a security control. Every row, the summary,
> and the markdown report carry this caveat, so a flag copied
> into a queue or spreadsheet cannot be misread as a verdict.
> Legitimate causes are common (saturated models, genuinely
> repeated inputs, a reference harder than the batch), and a
> gamer who boosts just under the reference quantile and jitters
> copies past the cosine cut evades by construction. Unflagged
> means nothing tripped these checks, never "clean".

Import from the submodule (top-level export is a separate step):

```python
from commit_or_ask.anomaly import (
    anomaly_flags, triage_anomalies, markdown_anomaly_report)

result = anomaly_flags(cases, labels=labels,
                       reference_cases=calibration_cases)
result["summary"]["flag_rate"]        # workload, by kind too
queue = triage_anomalies(result, limit=50)   # flagged, review order
print(markdown_anomaly_report(result))
```

`cases` are ordinary score lists; `labels` takes the usual flat
shared list or per-case label lists (top-k logs align by
candidate identity). `case_ids` ride along for joining back to
source cases. Rows come back in original order with `flagged`,
`flags` (kind + reason + evidence), `reasons`, margin/top1,
`suspicion_score` (a heuristic ranking number, not a probability
of gaming), `review_priority` among flagged cases, basis, and
the caveat. `triage_anomalies(..., include_unflagged=True)`
appends unflagged cases most-uncertain-first, so one queue
serves both reviews: suspicious-certain, then uncertain.

## The three checks

| kind | what trips it |
|---|---|
| `margin_above_reference_quantile`, `top1_above_reference_quantile` | margin/top1 strictly above the `quantile=0.995` quantile of the reference distribution |
| `exact_duplicate_vector` | raw score vector identical to another case after rounding to 6 decimals (label-aligned hash) |
| `near_duplicate_vector` | centred log-space cosine ≥ 0.999 with another case in the batch |
| `repeated_pattern` | same ranked candidate order and rounded (3-decimal) probability pattern in a group of ≥ 3 |

**Reference.** Pass `reference_cases` from a trusted, earlier, or
calibration batch. Without it the batch is its own reference and
the perfect flags mark roughly the top `1 − quantile` tail of
the batch by construction — a batch gamed throughout raises its
own cut and hides; the summary warns. Cuts are per
candidate-count stratum when that stratum has ≥ `min_reference`
(50) cases, else pooled, else the perfect check is skipped with
a warning rather than run on noise. The basis is stated on
every flag.

**Unsaturated units.** The perfect check compares logit gap /
log-odds (logits), log ratio / log-odds (probabilities, clipped
— p = 1 in the input has already lost the tail), or raw values
(scores), *not* probability-space margin. Probability margin
saturates at float 1.0 once the gap passes ~36, so a saturated
reference's 0.995 quantile is exactly 1.0 and nothing can exceed
it; the check would die precisely where boosting hides. Units
are stated on each flag and in `summary["reference"]`.

**Centred log-space cosine.** Near-duplicates compare centred
logits (or centred log-probabilities / raw scores), aligned by
candidate, missing candidates imputed at the centre, with a
minimum candidate overlap. Probability-space cosine is
deliberately not used: saturated cases all have vector
~[1, 0, …] and flag each other en masse (measured: 70% clean
flag rate on BANKING77, see below). Identity lives in the tail
logits. Centring makes the comparison invariant to a constant
shift of a copied vector.

**Scale.** Exact duplicates hash; near-duplicate candidate pairs
come from coarse buckets (top candidate × runner-up × quantised
top1/margin probability) and each case is compared only against
up to `max_representatives=8` representatives per bucket, so
cosine comparisons are bounded by 8 per case — linear, not
O(n²). At 100,000 synthetic cases that was ~750k comparisons
(bound 800k) and ~10 CPU-seconds; a same-bucket stress batch hit
the bound exactly. The actual count is in
`summary["diagnostics"]`. The price is approximate recall: pairs
crossing bucket cells, swapping runner-up under jitter, or
matching only a non-representative member of a full bucket can
be missed. The exact hash misses nothing at its rounding.
Duplicate/pattern checks run within the scored batch only; the
reference supplies a distribution, not a watchlist.

## Measured validation (2026-12-22)

Gaming injected into real BANKING77 logged top-10 scores
(reference 1,998 calibration cases, clean held-out 3,080, 200
injected copies per arm, defaults throughout, protocol frozen
pre-run in `experiments/anomaly-2026-12-22/`):

| arm | detection | clean false-positive rate |
|---|---|---|
| clean held-out | — | **0.8%** (25/3,080; exact duplicates 0.5% natural repeats, near-duplicates 0.6%, perfect 0.2% per signal, patterns 0%) |
| exact duplicated vectors | 100% | |
| jittered copies, σ=0.01 logits | 89% | |
| jittered copies, σ=0.1 logits | 72.5% | |
| boosted-margin copies, +10 logits | **2%** | |
| boosted-margin copies, +3 logits | 11% (mostly near-duplicate resemblance to the original) | |

Read the boosted row honestly: the perfect check is weak on
this distribution. The reference q=0.995 gap cut is 52 logit
units because NB log-posterior gaps scale with text length, so
the reference tail holds gaps a boosted typical case never
reaches. A quantile-of-reference check catches only cases more
extreme than the reference tail — high-precision, low-recall.
Lowering `quantile` trades clean flag rate for recall; it is a
workload dial, and no setting was tuned on these data. The
duplicate machinery is the strong part; jitter misses are the
bucketing price above. Precision in duplicate arms was ~47%
counting each copied case's clean original as not-injected
(pair-level precision is higher). An earlier probability-space
version failed outright on this saturated distribution (70%
clean flag rate, perfect check dead at a cut of 1.0); the
protocol addendum and report keep that failure on record.
BANKING77 NB scores are a weak model, top-10 truncated and
length-scaled; transfer to production distributions is
unproven either way.

## When it misleads

- **Few candidates.** With 3–4 candidates, centred vectors live
  in a small space and cosine ≥ 0.999 occurs by chance far more
  often; expect a higher clean flag rate, or raise
  `near_duplicate_cosine`. Repeated patterns likewise collide
  more when the ranked order has few permutations — raise
  `min_pattern_count` for small candidate sets.
- **Saturated probabilities as input.** If scores arrive as
  probabilities already rounded to 1.0/0.0, the tail identity
  the log-space checks need is gone before the library sees it.
  Log logits (or unrounded probabilities) when you can.
- **Reference mismatch.** A reference from an easier/harder
  period, a different candidate truncation, or a different
  score scale makes the quantile cut meaningless in either
  direction. The clean flag rate on a held-out slice is the
  diagnostic; measure it before trusting flags.
- **Genuinely repeated inputs** (retries, templated tickets,
  cached answers) flag as duplicates. That is the flag working
  as suspicion ranking; the human decides whether the repeat
  is legitimate.
- **Adversarial evasion** is trivial against any fixed cut:
  boost under the quantile, jitter past the cosine, vary the
  pattern. This module surfaces sloppy gaming and pipeline
  artefacts for review; it does not defend a system against a
  determined adversary, and must not be presented as doing so.

## Extension: AG News / FEVER / HotpotQA (2026-12-22) -- defaults do not transfer

Same arms, defaults untuned
(`experiments/validation-extension-2026-12-22/anomaly/`). Clean
false-positive rates: **AG News 28.7%** (4 candidates, TF-IDF
cosine scores), **FEVER 81.3%** (3 candidates, NB logits),
**HotpotQA 1.4%** (~9 candidates, TF-IDF cosines) vs BANKING77
0.8% (10 candidates). The perfect-quantile check behaved as
designed everywhere (clean margin/top1 flags ~0.3-1.0%); the
failures are duplicate/pattern geometry at 3-4 candidates,
where centred vectors collide by chance, and near-duplicate
recall under dense buckets (jittered copies directly
cosine-near their originals yet detected only 11.5-18% because
appended copies compare against 8 early bucket representatives
and rarely meet their original). Exact-duplicate hash caught
100% on every source -- the only mechanism that transferred
unchanged. Plausible boosts were mostly missed (AG News raw
+0.10 cosine: 66.5%; HotpotQA +0.10: 7.0%; FEVER +10 logits
trips the margin cut only 18.5%). `anomaly_flags` now warns
when the median candidate count is <= 4. Treat the defaults as
calibrated for ~10-candidate top-k logs; at 3-4 candidates,
raise `near_duplicate_cosine` / `min_pattern_count` and measure
the clean flag rate on your own reference before trusting flags.
