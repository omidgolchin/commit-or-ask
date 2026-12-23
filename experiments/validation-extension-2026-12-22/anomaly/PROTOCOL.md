# Anomaly / gamed-pattern flags validation extension — protocol
# (frozen before run, 2026-12-22)

## Question

The BANKING77 run (`experiments/anomaly-2026-12-22/`) validated
`commit_or_ask.anomaly.anomaly_flags` at library defaults on one
distribution: weak NB top-10 truncated logits, 10 candidates,
saturated and length-scaled. Does the same untuned instrument
behave usably on three other logged-score distributions —
AG News (4 candidates, raw cosine scores), FEVER (3 candidates,
NB logits), and HotpotQA hop-2 retrieval (mostly 9 candidates,
raw TF-IDF cosine scores)? Specifically: clean held-out
false-positive rate by kind, detection of injected boosted /
duplicated / jittered copies by kind, collateral flagging of
clean rows, and precision among flagged rows.

This is suspicion ranking for human review. It is not a security
control, not adversarial detection, and a flag is never proof of
gaming. That caveat is part of the instrument and is carried in
the report.

Approved 2026-12-22 as an extension of the BANKING77
validation. No 100k scale arm: already run on BANKING77
(bounded comparisons by construction); not repeated here.

## Instrument (library defaults, frozen here, before any run)

`anomaly_flags` called with defaults throughout; the only
per-source argument is the honest `score_type` declaration:

- `quantile=0.995`, `min_reference=50`: margin / top1 strictly
  above the 0.995 quantile of the reference distribution, per
  candidate-count stratum when that stratum has >= 50 reference
  cases, else pooled. Perfect values in unsaturated units
  (logit gap / log-odds for logits; raw margin / raw top score
  for raw scores).
- `duplicate_decimals=6`: exact/rounded duplicate hash of the
  label-aligned raw vector, groups of >= 2 flagged.
- `near_duplicate_cosine=0.999`: cosine in centred log space
  (centred logits / centred raw scores), bucketed candidate
  pairs, `max_representatives=8` per bucket.
- `pattern_decimals=3`, `min_pattern_count=3`: same full ranked
  candidate order and same ranked probability vector rounded to
  3 decimals, group size >= 3.
- Duplicate/pattern detection is within the scored batch only;
  the reference set supplies the margin/top1 distribution,
  nothing else.

No parameter is tuned on these data, before or after seeing
results. Any change afterwards is a disclosed addendum with a
rerun, labelled as such.

## Sources, score types, splits

Logged scores from prior runs (gitignored caches,
re-downloadable / regenerable via those scripts). No text is
read or written; only scores and candidate labels. Splits mirror
the score-free validation (`experiments/scorefree-2026-12-22/`)
so sources are comparable across extensions.

1. **AG News** — `experiments/real-data-2026-12-22/agnews/data/`
   `logged_scores.csv`. Inspected before freezing: these are
   TF-IDF **centroid cosine scores** (the primary score set of
   that run), *not* NB logits; NB scores were computed there but
   not logged. Declared `score_type="scores"`. 4 candidates
   (World / Sports / Business / Sci/Tech) for all 7,600 cases;
   scores as logged are rounded to 6 decimals. Split: seeded
   shuffle of all 7,600 (`random.Random(20261222)`), first
   3,800 = reference, remaining 3,800 = clean held-out test.
2. **FEVER** — `experiments/real-data-2026-12-22/fever/data/`
   `logged_scores.csv`. Multinomial NB log-joint scores,
   declared `score_type="logits"`. 3 candidates (SUPPORTS /
   REFUTES / NOT ENOUGH INFO) for all 3,000 cases, full float
   precision. Order as written (calibration block then test
   block, grouped-by-claim split from that run): first 1,499 =
   reference, remaining 1,501 = clean held-out test.
3. **HotpotQA** — `experiments/hotpotqa/data/hop2_cases.json`.
   Hop-2 TF-IDF cosine scores over candidate paragraphs after
   committing a gold hop-1 paragraph (single remaining gold;
   exported by the verification ablation). Declared
   `score_type="scores"`. Candidate identity (paragraph titles)
   is not in the file, so candidates are positional slots
   ("0".."8"); duplicate/pattern checks therefore compare
   slot-aligned score vectors, not the same paragraphs — a
   copied log row preserves slots, and natural pattern repeats
   are slot patterns. Stated as a limitation, not hidden.
   7,405 cases: 7,345 with 9 candidates, the rest 1-8. The 21
   single-candidate cases are excluded before splitting (no
   margin/runner-up exists; no dummy candidate is invented),
   leaving 7,384 cases with 2-9 candidates. Split: seeded
   shuffle (`random.Random(20261222)`), first 3,692 =
   reference, remaining 3,692 = clean held-out test.
   Reference cuts are per candidate-count stratum where the
   stratum has >= 50 reference cases (the 9-candidate stratum),
   pooled otherwise (library default behaviour, reported).

## Arms (injection seed 20261222 throughout, per source)

Mirroring the BANKING77 arms exactly. 200 injected copies per
arm, drawn without replacement from the clean test batch;
arms are separate batches (clean + 200) so detection attributes
to one mechanism. Source offsets as in the BANKING77 run:
boosted sources `Random(seed+1)`, exact-duplicate sources
`Random(seed+2)`, jitter sources `Random(seed+3)`, jitter draws
`Random(seed+103)` reset per jitter arm (same Gaussian draws,
scaled by sigma).

1. **Clean held-out**: `anomaly_flags(test, reference=ref)`.
   Every flag is a false positive for injection purposes
   (natural repeats / saturation count against the instrument),
   reported overall and by kind.
2. **Boosted copies**: 200 test cases copied, top candidate's
   score += 10 (primary), appended to the clean batch.
   Sensitivity: += 3, same 200 sources, separate batch.
3. **Exact duplicates**: 200 test cases copied exactly,
   appended. Both members of a duplicate pair flag by design;
   detection counts injected rows, collateral flagging of the
   clean originals is reported separately.
4. **Jittered duplicates**: 200 copies with iid Gaussian jitter
   sigma=0.01 on every candidate score (primary);
   sensitivity sigma=0.1. Separate batches.

### Predeclared scale caveat and raw-score sensitivity arms

Arms 2 and 4 are literal mirrors. On FEVER (NB logits) +10/+3
and sigma 0.01/0.1 are native logit units, as on BANKING77. On
AG News and HotpotQA the scores are cosines on a [0, 1]-ish
scale (AG News logged range roughly 0.01-0.35), so a literal
+10/+3 boost is a gross out-of-range perturbation and
sigma=0.1 jitter is large relative to the score scale. Those
arms are kept for exact comparability and will be read as
"gross perturbation" arms only. To measure the informative
regime on the raw-score sources, two sensitivity arm families
are predeclared here, before any run, chosen from the cosine
unit scale alone (not from any result):

5. **Raw-scale boosted copies** (AG News, HotpotQA only): top
   score += 0.10 (primary sensitivity) and += 0.03, same 200
   boosted sources.
6. **Raw-scale jittered duplicates** (AG News, HotpotQA only):
   sigma=0.001, same 200 jitter sources and draws.

No other arms. No combined arm: precision in a mixed batch
follows from the per-arm rates and is not separately estimated.

## Metrics

Per source: reference cuts (margin/top1 at q=0.995, per stratum
where applicable, with basis and reference n). Per arm:
detection rate on injected rows (any flag, and by kind), clean
flag rate (arm 1: any + by kind — the false-positive rate),
collateral flag rate on the clean rows inside each injected
batch (any + by kind in results.json), overall flag rate, and
precision among flagged rows in injected batches (flagged
injected / all flagged; collateral originals of duplicates
count as not-injected, conservatively). Diagnostics
(near-duplicate comparison count etc.) and warnings recorded
in results.json.

## Reading rules (stated in advance)

- No tuning after seeing results. If a default performs badly
  on a source (e.g. pattern flags saturate at 3-4 candidates,
  where ranked orders are few and rounded probability vectors
  collide naturally; or the perfect check is dead because the
  reference tail is saturated / length-scaled), REPORT.md
  headlines that per source.
- Candidate count is a geometry change, not a detail: with 3-4
  candidates there are only 6-24 ranked orders, centred vectors
  live in 2-3 dimensions, and cosine >= 0.999 / pattern >= 3
  may collide naturally far more than at 9-10 candidates. Clean
  rates by kind are the evidence; no cross-source ranking of
  the instrument without that context.
- A high detection rate on literal +10/+3 boosts of cosine
  scores proves only that gross out-of-range boosting is
  visible; the raw-scale +0.10/+0.03 arms are the informative
  ones there, as +3 is on logits. Likewise sigma=0.1 jitter on
  cosine scores destroys the vector; sigma=0.01/0.001 are the
  informative near-duplicate tests.
- Clean flag rate is the deployment cost: at q=0.995 the
  perfect flags alone should cost roughly 0.5% per signal on
  held-out clean data if the reference is representative and
  ties are rare; materially more means reference/test mismatch,
  saturation ties, or rounding collisions, and will be
  diagnosed as such.
- AG News scores are rounded to 6 decimals in the log, the same
  precision as the duplicate hash; natural exact duplicates
  there may be rounding artefacts of the log, not copied cases.
- HotpotQA slot labels (above) and the oracle-gold hop-1
  conditioning limit transfer: this tests the flagger on
  retriever-shaped score vectors, not on a production log with
  document identities.
- A determined gamer who boosts just under the reference
  quantile and jitters copies past the cosine cut evades by
  construction — stated in the report, not discovered there.
- Weak models throughout (centroid / NB / TF-IDF); transfer to
  production score distributions is unproven either way.

## Addendum (after first run, disclosed; diagnostics only)

The first run completed exactly as frozen. To diagnose *why*
jittered-copy detection did or did not fire (cosine threshold
vs bucket/representative-cap misses — a distinction the reading
rules require), `run.py` was extended after that run to record,
per jitter arm, post-run diagnostics in results.json: direct
centred cosine between each injected copy and its own original
(count >= 0.999, median), and how many copies retained the
original's top-2 candidate order. No arm, split, seed,
threshold, or default changed; arm results were verified
unchanged against the first run's results.json after the
rerun. The REPORT.md reading section is rendered by `run.py`
from results.json; its narrative was written after the first
run, as in the BANKING77 report.
