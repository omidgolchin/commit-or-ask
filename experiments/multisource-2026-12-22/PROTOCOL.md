# Multisource (conflicting evidence) validation protocol

Frozen 2026-12-22 (America/New_York), before any multisource run.
No tuning after seeing results; negative or inconclusive findings
are reported as found. Any change after the first run is an
addendum below, disclosed as such.

## Question

Two different classifiers score the same cases. Fusing their
probabilities already shrinks the fused margin when they disagree,
so a margin-only gate on the fused scores prices *some* conflict
for free. Does an explicit disagreement penalty
(`apply_disagreement`, shrink toward uniform by disagreement)
price conflict *better* than the fused margin alone, at the same
ask budget and at the same price?

## Data and sources

BANKING77 (77 intents), files already on disk under
`experiments/real-data-2026-12-22/banking77/data/`
(`train.csv` 10,003 parsed rows, `test.csv` 3,080 parsed rows
-- a few quoted fields span lines, so line counts are higher;
`categories.json`). No download, $0, CPU, pure Python.
(Correction made before any results were seen: an earlier
draft quoted line counts as row counts.)

Split (seed 20261222, stratified by label): `train.csv` -> 80%
classifier-train / 20% calibration. Gate thresholds are fitted on
calibration only. Everything is evaluated on the untouched
official `test.csv`. Neither classifier nor any threshold sees
test labels.

Sources (different families, same classifier-train split -- so
correlated through shared training data; that is a stated limit,
not hidden):

- A: multinomial Naive Bayes, alpha=1, unigrams+bigrams,
  min_df=2. Scores are log posteriors (`score_type="logits"`).
- B: TF-IDF cosine kNN, unigrams, min_df=2, terms in over
  half the training documents dropped (max_df=0.5; added before
  any results were seen, for runtime -- such terms carry the
  smallest IDF weights), k=15 neighbours, neighbour weight =
  cosine similarity, label vote shares as probabilities
  (`score_type="probabilities"`). No neighbour with positive
  similarity -> uniform probabilities.

## Arms (all Gate(score_type="probabilities", signal="margin"),
## cost_ratio=20 primary, ask_budget=0.10 fitted alongside)

1. NB only (softmax probabilities) -- single-source baseline.
2. kNN only -- single-source baseline.
3. Fused `mean_prob`, margin only (strength 0) -- the comparator.
4. Fused `mean_prob` + disagreement penalty, strength 1.0 --
   the headline arm. Strength is predeclared here, not chosen
   from test results.
5. Fused `geometric` + disagreement penalty, strength 1.0.
6. Fused `rank` + disagreement penalty, strength 1.0.
7. `primary` (NB is the commit candidate; kNN contributes only
   disagreement) + disagreement penalty, strength 1.0.
8. Sensitivity only, no selection claim: arm 4 at strength
   0.5 and 2.0.

Disagreement definition (fixed in the module, not fitted):
per case, 0.5 * weighted pairwise top-choice disagreement
+ 0.5 * weighted pairwise Jensen-Shannon divergence (base 2).
Equal source weights throughout.

## Metrics (test split)

Per arm: always-commit error rate, margin AUROC (error ranking),
delta_L at the price door (cost_ratio=20) and at the budget door
(ask_budget=0.10, priced at 20), achieved ask rates, fitted
thresholds, degeneracy flags. Price doors may degenerate to
always-ask at cost_ratio=20; if so that is reported, and the
budget door is the deployable comparison (as in prior runs).

Conflict descriptives (fused mean_prob): source top-choice
agreement rate; error rate of each source, of the fused choice,
and on the agree vs top-disagree subsets; on disagreeing cases,
how often exactly one source is right; error rate by
disagreement bin (`disagreement_report`, 5 equal-width bins);
AUROC of disagreement alone as an error detector.

Headline comparison: arm 4 minus arm 3 delta_L, budget door
(primary) and price door (secondary), plus AUROC difference.
Paired bootstrap over test cases (2,000 resamples, seed
20261222, thresholds frozen) for 95% percentile intervals on the
delta_L differences and the AUROC difference. The bootstrap
holds thresholds fixed, so intervals reflect test sampling noise,
not calibration noise.

## Decision rule, stated in advance

Disagreement penalisation "helps here" only if the budget-door
delta_L difference (arm 4 - arm 3) is negative with its paired
95% interval excluding 0. Anything else -- positive, or an
interval covering 0 -- is reported as not demonstrated on this
testbed, with the numbers. AUROC and price-door results are
supporting evidence, not substitutes for the headline rule.

## Limits stated in advance

One dataset, two sources, both trained on the same split
(correlated errors blunt disagreement exactly where both are
wrong together). Fusion rule and penalty strength are chosen,
not learned. kNN vote shares are coarse (k=15). A positive
result licenses "worth trying on your sources", not a general
claim; a negative result does not rule out less-correlated
sources (different data, retriever + classifier, model + rules).

## Addendum (after first run, disclosed)

The first run's strength-2.0 sensitivity arm exposed a bug in
apply_disagreement: alpha capped at 1.0 made maximally
conflicted cases exactly uniform, so argmax tied and the commit
candidate silently became candidate 0 (that arm's error rate
rose to 0.276 and its AUROC was meaningless). Alpha now caps at
0.999, preserving candidate ordering exactly as documented.
All arms were rerun after the fix; the numbers in REPORT.md and
results.json are from the rerun. The headline arm (strength
1.0) is affected only on cases with disagreement above 0.999.
