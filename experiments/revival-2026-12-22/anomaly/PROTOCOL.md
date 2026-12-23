# Anomaly revival protocol (frozen 2026-12-22, before any revival run)

Status: frozen before implementation validation. No revival code has
been run on any of the four sources at freeze time. Design choices
below come from the two prior reports only
(`experiments/anomaly-2026-12-22/REPORT.md`,
`experiments/validation-extension-2026-12-22/anomaly/REPORT.md`):
clean false-positive (FP) rate AG News 28.7% (4 candidates),
FEVER 81.3% (3), HotpotQA 1.4% (~9), BANKING77 0.8% (10);
exact-duplicate hash detection 100% on every source;
perfect-margin/top1 quantile check behaved as designed everywhere
(clean cost ~0.3-1.0% per signal); near-duplicate recall under
dense buckets 11.5-18% for jittered copies that are directly
cosine-near their originals (appended copies compared only against
8 early bucket representatives and rarely met their original).

Approved scope (2026-12-22): anomaly revival only.
Detection-only caveat unchanged: a flag is suspicion for human
review, not proof of gaming, adversarial input, or a security
incident, and not a security control.

## Changes under test (exact definitions)

### (a) Candidate-count-aware defaults

- `SMALL_CANDIDATE_MAX = 4`. Justification: 3 and 4 candidates are
  the measured saturation regime (81.3% / 28.7% clean FP, driven by
  near-duplicate + repeated-pattern geometry: centred vectors in
  2-3 dimensions, 6-24 ranked orders); ~9-10 candidates are the
  measured usable regime (1.4% / 0.8%). No source measured 5-8
  candidates, so the threshold disables only where saturation was
  measured and does not claim 5-8 is safe; calibration (b) is the
  route there. A higher threshold would disable checks on
  unmeasured ground; a lower one would leave a measured failure on.
- New parameter `small_candidate_policy="auto"` (default):
  - `"auto"`: near-duplicate and repeated-pattern checks do not
    run on cases with <= 4 candidates. A near-duplicate pair or
    pattern group is eligible only if every member has > 4
    candidates. Eligibility is per case, not per batch, so a mixed
    batch (e.g. HotpotQA 2-9) keeps the checks where candidate
    count supports them.
  - `"always"`: old behaviour, checks run at every candidate
    count (explicit opt-in, e.g. with calibrated thresholds).
  - `"never"`: near-duplicate and repeated-pattern checks off for
    all cases.
- Perfect-margin/top1 quantile check and exact-duplicate hash run
  under every policy (exact hash was the one mechanism that
  transferred unchanged; perfect check behaved everywhere).
- Explicit notice whenever any check is disabled for any case:
  `summary["disabled_checks"]` (kind, reason, policy, threshold,
  n_cases_affected), `summary["candidate_count_policy"]`, a
  `UserWarning` + `summary["warnings"]` entry naming the disabled
  kinds and the cases affected, and a line in the markdown report.
  Silence is a failure of this change.

### (b) Calibration on a user clean sample

New API `calibrate_anomaly_thresholds(clean_cases, labels=None,
score_type="logits", target_rate=0.01, max_representatives=8)`.

- The user asserts `clean_cases` are clean. If they contain gaming,
  calibration calibrates it away; the result says so.
- `target_rate` is the budget for the union of near-duplicate +
  repeated-pattern clean flag rate on the calibration sample,
  split evenly: each kind must reach <= target_rate/2.
- Near-duplicate cosine grid, least strict first, never looser
  than the current default: 0.999, 0.9995, 0.9999, 0.99995,
  0.99999, 0.999999. First grid point meeting its budget wins;
  if none does, the strictest is reported with
  `meets_target=False`.
- Repeated-pattern path, each step stricter than the last,
  never looser than defaults: (pattern_decimals, min_pattern_count)
  = (3,3), (4,3), (5,3), (6,3), (6,5), (6,10), (6,20), (6,50).
  First step meeting its budget wins; else strictest +
  `meets_target=False`.
- Exact-duplicate clean rate on the sample is measured and
  reported as a floor calibration cannot remove (exact hash is
  kept by design). Perfect-quantile check is not calibrated here;
  it is already reference-quantile based.
- Recommended `parameters` dict is directly passable to
  `anomaly_flags`. It recommends `small_candidate_policy="always"`
  only if all of: near+pattern union on the whole calibration
  sample <= target_rate, at least 100 calibration cases have
  <= 4 candidates, and the near+pattern union rate on that
  low-candidate subset <= target_rate. Otherwise it recommends
  `"auto"` (calibrated thresholds still apply above 4 candidates).
  Rationale: re-enabling at low candidate count requires evidence
  at low candidate count, not extrapolation from a high-count
  sample.
- Result reports chosen thresholds, per-kind and union clean
  rates on the calibration sample, a Wilson 95% interval for the
  union rate, candidate-count distribution, exact-duplicate
  floor, grid/path actually tried, warnings (including when
  n * target_rate < 10, i.e. the target is a handful of cases),
  and the detection-only caveat.

### (c) Near-duplicate recall in dense buckets

Replace first-come bucket representatives with sorted-neighbourhood
candidate generation. A jittered copy has almost the same margin /
top1 / centred direction as its original, so it sits next to the
original in sorted order even when the coarse bucket holds
hundreds of cases; first-come representatives had no such property
for appended copies.

- Budget unchanged: at most `max_representatives` (default 8)
  cosine comparisons per case, total <= max_representatives * n.
  The parameter name is kept for compatibility; it is now a
  neighbour budget, split across two orderings (first ordering
  gets the remainder when odd; budget 1 uses only the first).
- Ordering 1: group by (top candidate, runner-up candidate);
  within group sort by perfect-margin value (unsaturated units),
  then perfect-top1 value, then case index. Compare each case
  with the next W1 cases in its group.
- Ordering 2 (runner-up-swap tolerant): group by top candidate;
  within group sort by centred unit-vector coordinate of the top
  candidate, then of the runner-up candidate, then index.
  Compare each case with the next W2 cases in its group.
- Pairs are deduplicated across orderings; a pair found in both
  is compared once. Cosine, centred log space, candidate
  alignment, minimum-overlap rule, and threshold are unchanged.
  Both members of a matching pair flag (as before).
- Known remaining misses, stated in docs/report: top-candidate
  swap under jitter (neither ordering groups the pair), original
  farther than the window in both orderings (very dense group,
  larger jitter), cosine itself below threshold (jitter too
  large for the score scale). The exact hash still misses
  nothing at its rounding.
- Diagnostics keep their keys: `near_duplicate_comparisons`,
  `comparisons_per_case`, `comparison_bound_per_case`
  (= max_representatives), `buckets` (ordering-1 groups),
  `representative_cap_hits` (now: eligible cases whose ordering-1
  group extends beyond their neighbour window, i.e. potential
  neighbours the budget did not reach), plus new keys for
  eligible-case count and window sizes.

## Validation design

Same four sources, same splits, same seeds, same injection arms
as the prior experiments, reusing their code/data
(`load_sources` from the extension `run.py`; BANKING77 pooled
top-10 file and split from `experiments/anomaly-2026-12-22/run.py`;
injection generation copied with identical seeds/offsets):

- BANKING77: reference first 1,998, clean held-out 3,080, logits.
  Arms: boosted +10, boosted +3, exact duplicates, jitter
  sigma 0.01, jitter sigma 0.1.
- AG News: seeded shuffle half/half, reference 3,800, held-out
  3,800, scores. Arms: boosted +10, +3, +0.10 raw, +0.03 raw,
  exact, jitter 0.01, 0.1, 0.001.
- FEVER: reference 1,499, held-out 1,501, logits. Arms: boosted
  +10, +3, exact, jitter 0.01, 0.1.
- HotpotQA: seeded shuffle half/half, reference 3,692, held-out
  3,692, scores. Arms as AG News.
- 200 injected copies appended to the clean held-out batch per
  arm, exactly as before. Reference for the perfect check is the
  reference split, as before.

Three configurations per source, everything else at defaults:

1. `auto` — new defaults (`small_candidate_policy="auto"`).
2. `calibrated` — `calibrate_anomaly_thresholds` on the reference
   split (the clean sample a user would calibrate on; labels and
   score_type as per source, target_rate=0.01), recommended
   parameters applied to held-out/injected batches. Calibration
   is out-of-sample with respect to every evaluated batch.
3. `always` — ablation: `small_candidate_policy="always"`,
   default thresholds, new neighbour search. Isolates (c) from
   (a): shows neighbour-search recall/FP where the old
   representative search produced 11.5-18% dense-bucket recall
   and 15.1%/79.3% clean near-duplicate FP (AG News/FEVER).
   Not a recommended configuration.

Scale arms (synthetic, as prior BANKING77 run, same seeds):
100k x 10 Gaussian cases and 100k same-bucket stress, auto
defaults; wall/cpu seconds, comparisons, bound, cap hits.

Metrics per source/configuration: clean held-out FP rate overall
and by kind; per injected arm detection rate overall and by kind,
collateral clean flag rate, precision among flagged (same
conservative definition as before: clean originals count as
not-injected); diagnostics (comparisons, buckets/groups, cap
hits, disabled checks); calibration record for configuration 2
(chosen thresholds, calibration-sample rates, meets_target,
recommended policy, exact floor).

## Reading criteria, declared in advance

These are interpretation criteria, not tuning targets. No
threshold, grid, window, or policy definition changes after
seeing revival results; a bug fix after the run requires rerunning
all sources/configurations and disclosing the fix in the report.

- (a) works if AG News / FEVER clean FP under `auto` falls to
  approximately the exact-duplicate + perfect-quantile floor
  (near/pattern kinds exactly 0 on <= 4-candidate cases), the
  disabled-check notice is present, and exact-duplicate detection
  stays 100% on all four sources.
- (b) works if calibrated thresholds chosen on the reference split
  hold held-out near+pattern clean rate near the 1% target
  (report the actual number either way) without collapsing
  exact-duplicate detection; failure to meet target on the
  calibration sample itself (e.g. an exact-duplicate floor above
  target, or pattern groups too large for the path) is a reported
  negative, not a reason to widen the grid post hoc.
- (c) works if jittered-copy near-duplicate detection rises
  materially where copies are directly cosine-near their
  originals (HotpotQA sigma 0.001, AG News sigma 0.001 under
  `always`/`calibrated`, BANKING77 sigma 0.01/0.1 maintained or
  improved) at a clean FP cost reported alongside; comparisons
  stay within bound on every batch including scale arms.
- Boosted-margin arms are expected to stay weak where they were
  weak (perfect check is a tail check); revival does not claim
  to fix plausible-boost recall, and any apparent improvement
  via near/pattern saturation at low candidate count is to be
  read as the old failure, not detection.
- All negatives are reported in `REPORT.md` with the same
  prominence as improvements. Nothing here is a security result.

## Amendment 1 (2026-12-22, before any revival run on real sources)

A synthetic dense-group check (2,000 cases sharing top and
runner-up, one appended jittered copy, sigma 0.001) showed the
two sorted orderings alone can leave the original 10-11 ranks
away in both orderings, beyond a window of 4: one-dimensional
orderings waste the budget when the group is dense and the
sorting scalars are narrow. Section (c) is therefore amended,
still before any real-source revival run, to a hybrid candidate
generation within the same per-case budget
(max_representatives, default 8):

- Half the budget (rounded up): ordering 1 as frozen above
  (group by top + runner-up, sort by perfect-margin/top1,
  compare next W neighbours).
- Half the budget (rounded down): a deterministic partition
  tree within each top-candidate group over standardised
  per-case features (perfect-margin, perfect-top1, centred
  unit-vector coordinates of winner, runner-up, and third
  candidate). Recursively split a group at the median of its
  widest-spread feature until leaves hold at most
  tree_budget + 1 cases; compare all pairs within a leaf.
  A jittered copy's features are almost identical to its
  original's, so the pair lands in the same leaf unless a split
  threshold falls between them; the sorted ordering covers
  many of those cases and vice versa.
- Pairs deduplicated across both generators; total comparisons
  <= max_representatives * n unchanged. Budget 1 uses only the
  sorted ordering. Diagnostics: `buckets` remains the number
  of (top, runner-up) groups for comparability with prior
  reports; `representative_cap_hits` now counts eligible cases
  whose same-top group is larger than the comparison budget
  (potential neighbours the budget cannot all reach).
- Known misses unchanged in kind: top-candidate swap under
  jitter, split threshold between copy and original plus
  sorted rank beyond the window, cosine itself below threshold.

No other protocol element changes. This amendment is based on
synthetic data only; no revival configuration has been run on
AG News, FEVER, HotpotQA, or BANKING77 at amendment time.

Clarification to Amendment 1 (same synthetic check, still before
any real-source revival run): partition features are robustly
standardised (median / IQR scale, clipped to [-6, 6]; a feature
with zero IQR is dropped). Mean/sd standardisation let a
near-constant feature (constant clean margin in the synthetic
stress construction) turn jittered copies into outliers that
partition splits isolated from their originals.
