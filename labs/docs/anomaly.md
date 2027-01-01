# Anomaly flags: gamed / templated score patterns (experimental, detection only)

**Tier: experimental.** Kept and tested, but not router-prominent:
suspicion for human review is all it earns today. It may change
in a minor release (see README API tiers).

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
from commit_or_ask_labs.anomaly import (
    anomaly_flags, calibrate_anomaly_thresholds,
    triage_anomalies, markdown_anomaly_report)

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

**Scale and dense-bucket recall.** Exact duplicates hash.
Near-duplicate candidate pairs come from two generators sharing
the `max_representatives=8` per-case comparison budget (the name
is kept for compatibility; it is now a neighbour budget): a
sorted neighbourhood (grouped by top × runner-up candidate,
ordered by unsaturated margin/top1, each case paired with the
next neighbours in sorted order) and a deterministic partition
tree within each top-candidate group over standardised
margin/top1/unit-vector-coordinate features (leaves of at most
5 cases at the default budget, all pairs within a leaf).
Cosine comparisons are bounded by 8 per case — linear, not
O(n²); the actual count is in `summary["diagnostics"]`. This
replaced first-come bucket representatives, which missed
appended jittered copies in dense buckets (11.5–18% recall
where copies were directly cosine-near their originals) because
the original was rarely an early representative; sorted order
and multi-dimensional partition leaves both put a copy next to
its original. The price is still approximate recall: a pair
whose top candidate swaps under jitter, separated by a
partition threshold and beyond the sorted window, or whose
cosine itself falls below the threshold can be missed. The
exact hash misses nothing at its rounding. Duplicate/pattern
checks run within the scored batch only; the reference supplies
a distribution, not a watchlist.

**Candidate-count-aware defaults.** Near-duplicate and
repeated-pattern checks saturate on clean data at 3–4
candidates (measured clean flag rates 81.3% / 28.7%, vs 1.4% at
~9 and 0.8% at 10; centred vectors live in 2–3 dimensions and
ranked orders number 6–24, so collisions are geometry, not
suspicion). By default (`small_candidate_policy="auto"`) those
two checks do not run on cases with ≤ 4 candidates
(`SMALL_CANDIDATE_MAX`); eligibility is per case, so a mixed
batch keeps them where candidate count supports them.
Exact-duplicate hashing and the perfect-margin/top1 check run
at every candidate count — they are the mechanisms that
transferred. Disabling is never silent: `summary["disabled_checks"]`
names each disabled kind with the cases affected, a warning is
issued, and the markdown report states it. 5–8 candidates are
unmeasured: not disabled, and not claimed safe — calibrate
there. `"always"` forces the checks on at every count (use with
calibrated thresholds); `"never"` turns them off everywhere.

**Calibrating thresholds on your clean sample.**
`calibrate_anomaly_thresholds(clean_cases, labels=...,
score_type=..., target_rate=0.01)` chooses the least strict
near-duplicate cosine (grid 0.999 → 0.999999, never looser than
the default) and pattern setting (rounding 3 → 6 decimals, then
minimum group size 3 → 50) whose clean flag rates on your
sample each fit half the target union rate, measured with the
same candidate pairs the detector compares. It returns
`parameters` you can pass straight to `anomaly_flags`, the
measured rates with a Wilson interval, and the
exact-duplicate clean rate as a floor calibration cannot
remove (identical vectors recurring naturally stay flagged).
It recommends re-enabling the checks at ≤ 4 candidates
(`small_candidate_policy="always"`) only when the target is met
on the whole sample *and* on at least 100 low-candidate cases
in it; otherwise the policy stays `"auto"`. If no grid point
meets the budget it says so (`meets_target=False`) and returns
the strictest tried, rather than widening the search until
something passes. Two honest limits: the sample is trusted to
be clean — gaming inside it is calibrated away, not detected —
and calibration rates are in-sample for threshold selection, so
measure the flag rate on a held-out clean slice before trusting
the thresholds.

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

- **Few candidates.** With 3–4 candidates the near-duplicate /
  repeated-pattern checks are auto-disabled by default (above);
  forcing them on at default thresholds reproduces the measured
  28.7–81.3% clean flag rates. The remaining exact-duplicate
  floor can still be large when coarse features make identical
  score vectors recur naturally (FEVER: ~10% clean exact rate).
  At 5–8 candidates nothing was measured; calibrate on a clean
  sample and check the held-out flag rate.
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
trips the margin cut only 18.5%). That extension is what the
revival below responds to; its numbers are kept as the
pre-revival record.

## Revival validation (2026-12-22)

Same four sources, splits, seeds, and injection arms, protocol
frozen pre-run (`experiments/revival-2026-12-22/anomaly/`).
Three configurations: `auto` (new defaults), `calibrated`
(thresholds calibrated on the reference split to a 1%
near+pattern clean union target, applied out-of-sample), and
`always` (ablation forcing near/pattern on at default
thresholds with the new search).

Clean held-out false-positive rate under `auto`: **AG News
0.7%** (was 28.7%), **FEVER 10.5%** (was 81.3%; almost all of
it the 10.3% exact-duplicate floor from naturally recurring
identical NB vectors, which exact hashing keeps by design),
**HotpotQA 1.3%** (was 1.4%), **BANKING77 0.8%** (unchanged).
Exact-duplicate detection stayed **100% on all four sources**.
The cost is explicit: jittered copies at 3–4 candidates are not
near-duplicate-flagged under `auto`.

Dense-bucket recall, near-duplicate kind on jittered copies:
HotpotQA σ=0.001 **97.0%** (was 11.5%), AG News σ=0.001
**69.0%** under `always` (was 18.0%; off under `auto` at 4
candidates), BANKING77 σ=0.01 **100%** / σ=0.1 **92.0%** (was
89% / 72.5%). Forcing the checks on at 3–4 candidates with the
better search raises clean collisions further (AG News clean
FP 47.6%, FEVER 88.9% under `always`) — finding more true near
pairs is exactly why the check is gated by candidate count.

Calibration held its held-out near+pattern union at or under
the 1% target where it claimed to (BANKING77 0.5%, AG News
0.1%, HotpotQA 0.0%), and refused where it could not: FEVER
calibration failed outright (`meets_target=False`, 17.8% union
on the calibration sample even at the strictest grid cosine,
plus the exact floor), so policy stayed `auto`. But
calibration controls workload, it does not restore recall:
AG News re-enables only at cosine 0.999999, where σ=0.001
jittered copies are near-flagged 0.5% (vs 69.0% at the default
cosine under `always`), and BANKING77 tightening to 0.9999
cut σ=0.1 jitter detection from 92.0% to 34.0%. Set
`target_rate` as the workload/recall dial it is.

Boosted-margin recall did not revive: BANKING77 +10 logits
2.0%, HotpotQA +0.10 raw 6.0%, FEVER +10 trips the margin cut
18.5% under `auto`. The perfect check remains a
high-precision, low-recall tail check. Scale: 100k synthetic
cases used 592k/503k comparisons (bound 800k) at 16.7/20.8
CPU-seconds, roughly 1.6–2.4× the prior search's CPU —
partition overhead is the price of dense-bucket recall.
