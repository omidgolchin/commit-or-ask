# Multisource (conflicting evidence) validation extension protocol

Frozen 2026-12-22 (America/New_York), before any multisource run
on these three datasets. No tuning after seeing results; negative
or inconclusive findings are reported as found. Any change after
the first run is an addendum below, disclosed as such.

This extends `experiments/multisource-2026-12-22/` (BANKING77,
where the budget-door difference was -0.2016, paired 95% interval
[-0.3312, -0.0766]) to AG News, FEVER and HotpotQA, mirroring its
design exactly: same arms, same gate, same prices, same decision
rule, same bootstrap. Single-source results for these datasets
from `experiments/real-data-2026-12-22/` and
`experiments/hotpotqa/` were already known when this protocol was
written; no fused, disagreement or penalised number on any of the
three datasets had been computed.

## Question

Same as BANKING77: two different sources score the same cases.
Fusing their probabilities already shrinks the fused margin when
they disagree, so a margin-only gate on the fused scores prices
*some* conflict for free. Does an explicit disagreement penalty
(`apply_disagreement`, shrink toward uniform by disagreement,
strength 1.0 predeclared) price conflict *better* than the fused
margin alone, at the same ask budget and at the same price?
Asked separately on each dataset; there is no pooled headline.

## Common design (all three datasets)

- Gate: `Gate(score_type="probabilities", signal="margin")`,
  cost_ratio=20 (price door), ask_budget=0.10 fitted alongside
  (budget door, priced at 20). Thresholds fitted on calibration
  only; evaluated on the held-out test split. Neither source nor
  any threshold sees test labels.
- Equal source weights. Disagreement definition fixed in the
  module, not fitted: 0.5 * pairwise top-choice disagreement
  + 0.5 * pairwise Jensen-Shannon divergence (base 2).
- Arms:
  1. Source A only (softmax/share probabilities) -- baseline.
  2. Source B only -- baseline.
  3. Fused `mean_prob`, margin only (strength 0) -- comparator.
  4. Fused `mean_prob` + disagreement penalty, strength 1.0 --
     headline arm, predeclared, not chosen from results.
  5. Fused `geometric` + penalty, strength 1.0.
  6. Fused `rank` + penalty, strength 1.0.
  7. `primary` (A is the commit candidate; B contributes only
     disagreement) + penalty, strength 1.0.
  8. Sensitivity only, no selection claim: arm 4 at strength
     0.5 and 2.0.
- Per arm: always-commit error rate, margin AUROC, delta_L at
  the price door and at the budget door, achieved ask rates,
  fitted thresholds, degeneracy flags (`evaluate`, n_boot=1000,
  seed 20261222, as in the BANKING77 run).
- Conflict descriptives (test, fused mean_prob): source
  top-choice agreement rate; mean disagreement; AUROC of
  disagreement alone as an error detector; error rate of each
  source and of the fused choice, overall and on the agree vs
  top-disagree subsets; on disagreeing cases, how often exactly
  one source is right and how often both are wrong; error rate
  by disagreement bin (5 equal-width bins).
- Headline comparison per dataset: arm 4 minus arm 3 delta_L,
  budget door (primary) and price door (secondary), plus AUROC
  difference. Paired bootstrap over test cases (2,000 resamples,
  seed 20261222, thresholds frozen) for 95% percentile intervals.
  The bootstrap holds thresholds fixed, so intervals reflect test
  sampling noise, not calibration noise.

## Decision rule, stated in advance (per dataset)

Disagreement penalisation "helps here" only if the budget-door
delta_L difference (arm 4 - arm 3) is negative with its paired
95% interval excluding 0. Anything else -- positive, or an
interval covering 0 -- is reported as not demonstrated on this
testbed, with the numbers. AUROC and price-door results are
supporting evidence, not substitutes. Three datasets are three
separate verdicts; no multiplicity adjustment is claimed, and a
single positive among three is read accordingly.

## Dataset 1: AG News (4 classes)

Data on disk: `experiments/real-data-2026-12-22/agnews/data/`
(`train.csv` 120,000 rows, `test.csv` 7,600 rows; label 1-4,
title + description). No download, $0, CPU.

Split (seed 20261222, stratified by label): a seeded stratified
subsample of 24,000 train rows (6,000/class), split 20,000
classifier-train (5,000/class) / 4,000 calibration
(1,000/class), disjoint. Subsampling is for CPU only and is
predeclared here. Evaluation on the full untouched official
test split (7,600 rows).

Sources (different families, same classifier-train split, so
correlated through shared training data -- a stated limit):

- A: multinomial Naive Bayes, alpha=1, unigrams+bigrams,
  min_df=2 on classifier-train, empirical priors. Scores are
  log posteriors (`score_type="logits"`).
- B: TF-IDF cosine kNN, unigrams, min_df=2, max_df=0.5,
  sublinear TF, k=15 neighbours, neighbour weight = cosine
  similarity, label vote shares as probabilities
  (`score_type="probabilities"`). No neighbour with positive
  similarity -> uniform probabilities. (Same source definitions
  as BANKING77; computed with numpy/scipy sparse matrices
  instead of an inverted index, same arithmetic.)

Tokeniser: `[a-z0-9']+` on lowercased title + description.

## Dataset 2: FEVER (3 classes)

Data on disk:
`experiments/real-data-2026-12-22/fever/data/fever_sample.json`
(train sample 6,000; validation sample 3,000; test-split sample
1,000, unused here). Labels SUPPORTS / REFUTES / NOT ENOUGH
INFO; each row carries gold evidence sentence(s). This is the
claim+evidence label task of `fever/run.py`: the classifier sees
the gold evidence, so this prices conflict in verdicts given
evidence, not in retrieval.

Split: sources trained on the train sample (6,000) only.
Validation sample split calibration/test grouped by
`original_id` (the same claim recurs with different evidence
sets) and stratified by label, seed 20261222, half/half, as in
`fever/run.py` (about 1,499 / 1,501; exact counts reported).

Sources:

- A: interaction-feature multinomial Naive Bayes exactly as in
  `fever/run.py` (claim tokens, shared claim/evidence tokens
  weighted x2, claim-only tokens, overlap-ratio bucket,
  negation and number-match flags, evidence count; alpha=1,
  min_df=3, uniform prior). Scores are log joints
  (`score_type="logits"`).
- B: TF-IDF cosine kNN over the concatenated claim + evidence
  text, unigrams, min_df=2, max_df=0.5, sublinear TF, k=15,
  cosine-weighted label vote shares
  (`score_type="probabilities"`), uniform if no neighbour has
  positive similarity. Tokeniser `[a-z0-9]+` lowercased.

A sees claim/evidence interaction features; B sees only pooled
text similarity to labelled examples. Same training rows, so
correlated errors remain a stated limit.

## Dataset 3: HotpotQA (retrieval, candidate set = paragraphs)

Data on disk: `experiments/hotpotqa/data/validation.parquet`
(dev distractor, 7,405 questions, up to 10 candidate paragraphs
each, 2 gold supporting paragraphs per question; reading the
parquet needs pyarrow, as in the earlier HotpotQA run) and
`hop2_cases.json` (not used: it holds one retriever's hop-2
scores, no text). Single-step retrieval only -- no hop-2
conditioning: the commit candidate is one paragraph, and it is
correct iff it is one of the gold supporting paragraphs.

Split: seeded shuffle (seed 20261222) of all questions, half
calibration / half test (about 3,702 / 3,703 before exclusions).
Retrievers are unsupervised and per-question (statistics over
that question's candidate paragraphs only), so there is no
training set and no cross-question leakage; only gate
thresholds are fitted, on calibration only.

Exclusions, predeclared and counted in the report: questions
with fewer than 2 candidate paragraphs (no margin exists), and
questions with no gold paragraph among the candidates (no
commit can be correct).

Sources (both lexical retrievers over title + paragraph text,
query = question; tokeniser `[a-z0-9]+` lowercased):

- A: TF-IDF cosine, unigrams, sublinear TF, IDF
  `log((1+N)/(1+df)) + 1` over the N candidate paragraphs
  (the retriever of `experiments/hotpotqa/run_hotpotqa.py`).
  Cosine scores clipped at 0 and renormalised to shares over
  candidates (`score_type="probabilities"`); uniform if all
  cosines are 0.
- B: BM25-style scoring, k1=1.5, b=0.75, IDF
  `log(1 + (N-df+0.5)/(df+0.5))` over the candidate paragraphs,
  document length = token count of title + text, average length
  over candidates. Scores clipped at 0 and renormalised to
  shares (`score_type="probabilities"`); uniform if all scores
  are 0.

Share renormalisation is the predeclared common scale for both
retrievers (no temperature is fitted or chosen per dataset).
Both sources are lexical, so their errors are expected to be
more correlated than a retriever+classifier pair; that is a
stated limit, and it biases this testbed against finding a
penalty gain.

Gold encoding: correctness is set-valued (pick in gold set),
which the single-index Gate does not take directly. For each
arm, calibration/test gold is passed to `Gate.fit`/`evaluate`
as the arm's own choice index when the pick is correct and as
the documented `KNOWN_WRONG` marker ("wrong") when it is not,
so the gate sees exactly the (margin, correct) rows the loss
model prices. This encoding is verified in `run.py` on AG News
(one arm fitted both ways must give identical thresholds and
delta_L) before any HotpotQA number is produced. Descriptives
and the paired bootstrap use set-valued correctness directly.
AG News and FEVER use plain gold indices.

## Limits stated in advance

Two sources per dataset, trained on the same split where
training exists (correlated errors blunt disagreement exactly
where both are wrong together); HotpotQA sources are both
lexical. Fusion rule, equal weights and strength 1.0 are
chosen, not learned. kNN vote shares are coarse (k=15). AG News
classifier-train is a 20,000-row subsample, so source quality is
below full-train quality. FEVER sources see gold evidence.
HotpotQA is single-step paragraph choice, not two-hop QA, and
share renormalisation is one arbitrary common scale. Bootstrap
intervals hold thresholds fixed. A positive result licenses
"worth trying on your sources", not a general claim; a negative
result does not rule out less-correlated sources (different
data, retriever + classifier, model + rules).

## Addenda

Addendum 1 (after the first complete run, disclosed): report
text only. The FEVER run showed disagreement AUROC below 0.5
with a much weaker second source, which the generic verdict
paragraph did not explain. `run.py`'s report generator now adds
a conditional "Reading" paragraph whenever a dataset's
disagreement AUROC is below 0.5, computed from that dataset's
descriptives. No design, source, arm, threshold or number
changed; the run was repeated after the edit (see Addendum 2
for the rerun outcome).

Environment note (not a design change): pyarrow was not
installed in the run environment and the current pyarrow
release requires NumPy 2 while this environment has NumPy
1.26.4 / SciPy 1.11.4, so the HotpotQA parquet was read with
pyarrow 16.1.0 installed into a temporary directory. The first
attempt crashed at the HotpotQA import after AG News and FEVER
had printed; the reported numbers are from the subsequent
complete run, whose AG News and FEVER numbers matched the first
attempt's exactly.

Addendum 2 (after the first complete run, disclosed): the
report-text rerun was OOM-killed in the AG News kNN, which
densified the whole TF-IDF training matrix before multiplying.
The kNN now multiplies sparse x sparse and densifies only
500-query chunks -- same arithmetic, different floating-point
summation order at most. Outcome: the rerun's `results.json`
diffed against the first complete run's differs only in the
last ~1e-15 of a few FEVER thresholds and bin means; every
reported (4-decimal) number, interval and verdict is unchanged.
Runtime fell from ~168s to ~58s.
