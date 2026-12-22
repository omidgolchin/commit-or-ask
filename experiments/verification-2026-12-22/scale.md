# Scale verification: 100k+ logged cases (2026-12-22)

## Verdict

Two operations were unusable at 100k cases with defaults —
`evaluate` 48.7s and `compare_signals` 366s, both dominated by
bootstrap resampling O(n_boot x n) in pure Python. After fixes:
evaluate 2.4–3.5s, compare_signals ~12.5s, CLI evaluate ~12–13s
end to end on a 100k-case CSV, triage(limit=50) 4.9s -> ~1.0s.
fit/triage-full were already linear (~4s at 100k) and remain so;
no superlinear behaviour remains in the measured paths at
10k/100k/300k. One latent quadratic was found and removed
(`check_scores` rebuilt `set(bad_rows)` per case: O(n x bad_rows)).

## Method

`bench_scale.py`, one process per op. Synthetic (labelled)
realistic logs: candidate count 4–12, gold-advantage mixture
(easy/torn/hard), 5% unknown gold, 200 groups. n=100,000
calibration cases for fit/triage/escalation; 100,000 test cases
for evaluate (gate fitted on another 100k, cost ratios 5/20/100,
default n_boot=1000); 100k+100k for compare_signals (defaults);
CLI evaluate on a 100k-case logged-scores CSV (19.2MB, ~858k
candidate rows, default split/n_boot), plus a grouped variant
(group column -> grouped split, cluster bootstrap, group table).
Machine: shared VM, load average 2–5 during measurement (parallel
verification agents), so absolute times are inflated and ranges
are given where repeats exist; ratios for the bootstrap fixes are
far larger than load noise. Memory: process peak RSS and
tracemalloc peak (separate TRACE=1 runs; tracemalloc inflates
time several-fold, so its timings are not reported).

## Results (100k cases, defaults)

| op | before | after | RSS peak after | notes |
|---|---|---|---|---|
| Gate.fit (3 ratios + budget) | 4.0s | 4.0–4.5s | 93MB (58 before op) | already linear; check_scores is ~half |
| evaluate (3 ratios, n_boot=1000) | 48.7s | 2.4–3.5s | 129MB (102 before) | aggregated bootstrap |
| compare_signals (3 signals, n_boot=1000) | 366.3s | ~12.5s | 182MB (102 before) | aggregated delta + DeLong AUROC + one-pass rows |
| triage (all rows) | 4.7s | 4.1–4.7s | 155MB (58 before) | returns 100k row dicts; that is the product |
| triage(limit=50) | 4.9s | ~1.0s | 65MB (58 before) | was building all 100k rows to keep 50 |
| EscalationGate.fit (ask_capacity=0.10) | — (new) | 5.0s | 88MB | exact search; check_scores + rows dominate |
| CLI evaluate (100k-case CSV) | not measured pre-fix* | 11.8–12.9s | 186MB (60 before) | read+split+fit 50k+evaluate 50k+report |
| CLI evaluate, grouped | not measured pre-fix* | 13.1s | 245MB | grouped split + cluster bootstrap + group table |
| fit with 1% non-finite scores (raises) | 4.5s | 2.0s | 88MB | quadratic set() rebuild removed |

\* CLI baseline was not run before edits began; its evaluate
component alone at 50k test cases extrapolates to ~24s from the
measured 100k evaluate, so pre-fix CLI was >30s. Stated as an
extrapolation, not a measurement.

Scaling spot checks (after): fit 0.30s / ~4.2s / 14.0s at
10k/100k/300k; triage(limit=50) 0.10 / 1.0 / 2.6s; evaluate
0.40s at 10k (aggregated path; legacy path measured 6.3s at 10k
before the threshold was lowered to 2,000 units) and 7.5s at
300k test cases. Wide candidate lists: fit 100k cases x 77
candidates (7.7M scores) 17.9s — linear in total scores, the
remaining pure-Python cost of validation + signals + check_scores
passes. Memory peaks are dominated by the caller's own case
lists (~58MB at 100k in this generator) plus, for triage-full,
the returned row dicts (~97MB over baseline); no op showed
unbounded or quadratic memory. Tracemalloc peaks (Python
allocations during op): fit 31.8MB, evaluate 29.5MB,
triage-full 90.2MB (the returned rows), triage(limit=50) 7.3MB.

## Bottlenecks found and fixes

1. **Bootstrap index resampling (evaluate, compare, shift_check).**
   Per-case delta_L takes a handful of distinct values, so a
   bootstrap resample's type counts are multinomial: drawn as
   sequential binomials (own chop-down inversion sampler, exact
   distribution, all supported Pythons — `random.binomialvariate`
   is 3.12+). Same bootstrap distribution, different random
   stream; seeded endpoints move within Monte Carlo error
   (evaluate CI before [-5.529,-5.414], after [-5.532,-5.412]).
   Applied at >=2,000 resampling units with <=128 distinct types;
   below that the original index-draw sequence is kept, so seeded
   intervals at ordinary sizes are unchanged. Group-unit
   resampling aggregates the same way when types are few, else
   falls back. Sampler validated against exact binomial CDFs;
   aggregated vs index bootstrap endpoints agree within Monte
   Carlo error in tests.
2. **AUROC bootstrap sweep (compare_signals).** O(n_boot x n) per
   signal. At >=2,000 test cases, DeLong placement-value variance
   O(n log n), labelled `auroc_ci_method="delong"` per signal
   (never silent). Agreement with bootstrap CI checked at
   n=2,000/5,000: endpoints within ~0.0005; shipped test pins
   agreement at n=1,500 within 0.015.
3. **compare_signals row building** called `signals()` once per
   signal per case (3x, each computing all three signals) plus a
   second AUROC computation inside the bootstrap. Now one pass
   for all built-in signals, AUROC computed once.
4. **triage(limit/share) and review_queue(audit)** built full row
   dicts for every case to keep a few. Now a confidence-only pass
   (same validation: bad scores/misaligned labels anywhere still
   error), heapq selection, rows only for kept cases; audit pool
   order/ranks preserved so seeded samples are unchanged.
5. **check_scores** rescanned scores ~6 times, built a flat list
   of all scores, sorted probabilities per case for saturation,
   and rebuilt `set(bad_rows)` inside a per-case comprehension —
   O(n x bad_rows): in isolation that expression took 5.6s at
   1% bad rows and 59.8s at 10% bad rows (100k cases, loaded
   machine). Now single-pass statistics, margin from top-two raw
   scores, hoisted bad set.
6. **Gate.fit** re-sorted rows per cost ratio/budget/ceiling;
   one sorted-groups sweep is now shared. `_row`/decide compute
   only the watched signal (no entropy softmax for margin/top1;
   no softmax at all for score_type="scores" margin/top1) —
   numerics identical to `signals()`, pinned by an exact-equality
   sweep in verification.
7. **Logged-scores CSV reading** used DictReader (a dict per
   candidate row). Now csv.reader + column indices, last-case
   cache, interned candidate/gold/group names (RSS peak
   224MB -> 186MB on the CLI bench). Same validation/errors;
   blank lines skipped, short rows padded, duplicate column
   names last-wins as DictReader did. One difference: error row
   numbers are physical line numbers (DictReader's enumeration
   skipped blank lines, so numbers after a blank line shift).

## Remaining linear costs (not fixed, by design)

fit/check_scores/triage-full/compare row building are O(total
scores) in pure Python with zero dependencies: ~4s per 100k
typical cases, ~18s at 77 candidates/case. Removing check_scores
from fit would halve fit time but silence the sanity warnings
that are a stated feature. build_report recomputes test rows for
evaluate + risk_coverage (+ group_report); sharing them is a
larger refactor for ~1–2s of the CLI's ~12s. SequentialGate
bootstrap over episodes is unchanged (not in this area's scope):
episode losses have many distinct values, so type aggregation
usually falls back to index resampling there.

## Tests

`tests/test_verification_fixes.py`: binomial sampler moments/CDF,
aggregated-vs-index bootstrap agreement, large-n evaluate/compare
paths (DeLong labelled, intervals contain point estimates),
DeLong-vs-bootstrap agreement, triage limit/share equals full
ranking prefix under ties, review_queue audit ranks/slices.
Full suite after fixes: 146 passed (122 baseline + 14 here + 10
from parallel verification areas), 12 warnings, ~16s under load.
