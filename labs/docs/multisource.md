# Conflicting evidence: several sources, one gate

Two systems score the same candidates — a classifier and a
retriever, two models, a model and a rule engine — and they do
not always agree. Averaging them upstream and gating the average
hides the conflict: source A sure of candidate 1 and source B
sure of candidate 2 can average into the same fused scores as
both mildly preferring candidate 1. This module keeps conflict
explicit and lets the ordinary gate price it.

## The three steps

```python
from commit_or_ask import Gate, evaluate, triage
from commit_or_ask_labs.multisource import (
    disagreement_report, fuse_sources)

# sources: [source][case][candidate], same cases and candidate
# order for every source. Declare each source's scale honestly.
cal = fuse_sources(
    [cal_classifier_logits, cal_retriever_probs],
    score_types=["logits", "probabilities"],
    fusion="mean_prob",          # or geometric / rank / primary
)
test = fuse_sources(
    [test_classifier_logits, test_retriever_probs],
    score_types=["logits", "probabilities"],
    fusion="mean_prob",
)

# Check on labelled data whether conflict predicts error here.
print(disagreement_report(cal, gold=cal_gold)["bins"])

# Shrink fused probabilities toward uniform by disagreement,
# then fit/evaluate/triage exactly as with any other scores.
gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(cal.penalised(), cal_gold, ask_budget=0.10)
result = evaluate(gate, test.penalised(), test_gold,
                  threshold_names=["ask_budget=0.1"])
rows = triage(test.penalised(), score_type="probabilities")
```

1. **`fuse_sources(sources, weights=None, fusion=...,
   score_types=None)`** converts each source to probabilities
   its own way (softmax for logits, renormalise for
   probabilities, softmax as a stated convenience for raw
   `"scores"`), fuses them, and measures per-case disagreement
   in [0, 1]:

   ```
   disagreement = 0.5 * weighted fraction of source pairs whose
                        top choices differ
                + 0.5 * weighted mean pairwise Jensen-Shannon
                        divergence (base 2)
   ```

   Both components come back separately
   (`result.top_disagreement`, `result.js_divergence`), along
   with `result.cases` (fused probabilities),
   `result.source_choices` (each source's top pick per case),
   `result.fused_choices`, normalised `result.weights` and
   `result.warnings`. The equal halves are fixed and stated,
   not learned: top-choice disagreement is the
   decision-relevant part, JS divergence catches sources that
   pick the same winner with very different spreads.

2. **`apply_disagreement(cases, disagreement, strength=1.0)`**
   (or `result.penalised(strength)`) shrinks each case toward
   uniform: `alpha = min(0.999, strength * disagreement)`,
   `p' = (1 - alpha) * p + alpha / K`. Exactly: the candidate
   ordering and commit candidate never change (the 0.999 cap
   stops maximal conflict tying every candidate at uniform,
   which would flip argmax to candidate 0), the margin is
   multiplied by `1 - alpha`, top1 shrinks toward `1/K`. A
   margin gate fitted on penalised calibration cases therefore
   asks more where sources conflict, and the budget/price/
   target doors price those asks with the usual loss model.
   `strength=0` is the margin-only comparator — run both arms
   on calibration/test before believing the penalty earns its
   asks. Apply the same strength to calibration and test;
   mixing penalised and unpenalised cases makes the fitted
   threshold meaningless.

3. **`disagreement_report(result, gold=...)`** (or
   `disagreement_report(cases, disagreement, gold=...)`) gives
   error rate by disagreement bin, agree vs disagree subset
   error rates, pairwise source top-choice agreement, and the
   AUROC of disagreement alone as an error detector. Without
   gold, error fields are `None` — unknown, not zero. Flat
   bins mean conflict does not predict error on *these*
   sources, whatever it does elsewhere; penalising it then
   just spends asks.

## Fusion choices

- **`mean_prob`** (default): weighted arithmetic mean of
  probabilities. The fused margin already shrinks when sources
  conflict, so the explicit penalty has to beat a comparator
  that prices some conflict for free.
- **`geometric`**: weighted geometric mean (log-opinion pool).
  Sharper when sources agree; a zero probability from any
  weighted source vetoes that candidate, and cases where every
  candidate is vetoed fall back to `mean_prob` with a warning.
  Smooth sources first if zeros are not meant as vetoes.
- **`rank`**: weighted Borda rank shares. Ignores score scale
  and confidence magnitude — right when scales are
  incomparable (cosine similarities vs logits), wasteful when
  magnitudes are meaningful. Shares are not probabilities.
- **`primary`**: the first source's probabilities are the
  fused cases untouched; other sources contribute only
  disagreement. For pipelines that already commit to the
  primary's answer (router + checker, model + rules) — the
  penalty can make the gate ask, never flip the answer to the
  checker's pick.

`weights` are per-source trust weights, normalised; weight 0
excludes a source from fusion *and* disagreement, with a
warning. Plain weights, the fusion rule and strength are
chosen by the caller, not learned here — checking a choice on
a calibration split is the discipline, and choosing them on
test outcomes invalidates delta_L like any other test-set
fitting. The one declared exception is reliability weighting
below, estimated from calibration accuracy only.

## Earned penalty, triage-only, reliability weights

The always-on penalty helped on BANKING77 and was not
demonstrated on AG News, FEVER or HotpotQA (measured sections
below): dissent is only worth pricing when the weaker
source's dissent is itself informative. Three pieces follow.

```python
from commit_or_ask_labs.multisource import (
    disagreement_triage, earned_penalty, fuse_sources,
    reliability_weights)

# (a) Earned penalty: verdict from calibration dissent only.
verdict = earned_penalty(cal, cal_gold, mode="penalty")  # opt-in; default triage_only
print(verdict.summary())                  # apply / abstain, with evidence
gate.fit(verdict.apply(cal), cal_gold, ask_budget=0.10)
result = evaluate(gate, verdict.apply(test), test_gold,
                  threshold_names=["ask_budget=0.1"])

# (b) Triage-only: rank conflict for review, decide nothing.
rows = disagreement_triage(test, share=0.10)   # or test.disagreement_triage(...)
rows = earned_penalty(cal, cal_gold, mode="triage_only").triage(test)

# (c) Reliability weights: declared option, calibration only.
cal = fuse_sources([cal_a, cal_b], weights="reliability",
                   calibration_gold=cal_gold)
test = fuse_sources([test_a, test_b], weights=cal.weights)
# ...or compute once and pass the object as weights= anywhere:
weights = reliability_weights(cal, cal_gold)
```

**Earned penalty (opt-in since 2026-12-30; default is triage-only ranking, because the penalty paid on BANKING77 only).** `earned_penalty(calibration, gold, mode="penalty",
strength=1.0, mode="penalty", min_auroc=0.55, min_subset=30)`
estimates dissent informativeness on the calibration split
and returns an `EarnedPenalty` with verdict `"apply"` only if
all of the pre-stated criterion holds on known-gold
calibration cases: at least 30 agree and 30 top-disagree
cases, disagreement AUROC at least 0.55 (0.5 is chance), and
fused error on disagree cases strictly above agree cases.
Otherwise verdict `"abstain"`, effective strength 0, and
`verdict.apply(...)` returns the fused cases unchanged — the
margin-only comparator, chosen explicitly. No gold,
single-class gold and thin subsets abstain. `verdict.reasons`
states each check with its calibration numbers;
`verdict.summary()` is the one-line version. Gold may be an
index, a set of acceptable indices, `None`, or `"wrong"` per
case. The criterion checks that dissent predicts error, not
that the penalty beats the fused margin, which already
shrinks under conflict — dissent can predict error and still
add nothing over the margin (AG News below).

**Triage-only.** `disagreement_triage(result, limit=... /
share=... / min_disagreement=..., case_ids=...)` ranks cases
most-conflicted first (rank, index, disagreement and its
components, source choices, fused choice, margin, scores) and
changes no scores and no gate decision.
`earned_penalty(..., mode="triage_only")` forces that stance:
verdict `"triage_only"` at strength 0 whatever the criterion
says, evidence still reported. Whether the top of the ranking
is where the errors are is a labelled-data question — on
FEVER the disagreement ranking was worse than base rate
(enrichment 0.68x in the top decile, vs 1.31x for lowest
margin), because the dissent there anti-predicts error.

**Reliability weights.** `weights="reliability"` with
`calibration_gold=...` in `fuse_sources`, or
`reliability_weights(calibration, gold)`: weight per source
proportional to Laplace-smoothed calibration accuracy
`(correct + 1) / (known + 2)`, normalised. Estimate on
calibration, reuse `result.weights` for test; re-estimating
on test gold is test-set fitting. `result.reliability`
carries accuracies and counts. Honest limits: near-equal
accuracies give near-equal weights (AG News weights were
0.4997/0.5003 and changed no gate decision), a near-chance
source in a few-class task still gets real weight (FEVER's
kNN, accuracy 0.337, still got 0.374; at-or-below-chance and
thin-calibration sources are warned about), and accuracy
says nothing about correlation.

## When it helps, when it cannot

Helps when: sources are genuinely diverse (different data,
different family, retriever + classifier), so conflict is
information; and calibration labels exist to fit the threshold
and to check the disagreement bins.

Cannot help when:

- **Sources are correlated.** Two models trained on the same
  data with the same features are wrong together, and their
  agreement is weak evidence. Identical or near-identical
  sources (mean disagreement under 0.01) are warned about, but
  subtler correlation is invisible to the disagreement number
  — it is the caller's to judge.
- **The fused/primary choice is the wrong side of conflicts.**
  Penalising disagreement only buys asks; it never flips the
  commit candidate. Systematic wrong-side fusion is a fusion
  or weighting problem.
- **Scales are declared dishonestly.** Softmaxing raw scores
  makes a source with larger raw gaps look more certain and
  disagree more; that is warned about, and `fusion="rank"`
  avoids the scale question. Truncated top-k probabilities
  renormalise upward and inflate margins, fused cases included.
- **There is no calibration split.** Fused probabilities are
  not calibrated probabilities; the fitted threshold is what
  prices the decision.

## Measured on BANKING77 (2026-12-22)

Two different classifier families — multinomial Naive Bayes
(unigrams+bigrams) and TF-IDF cosine kNN (k=15) — trained on
the same 8,005 rows, thresholds fitted on 1,998 calibration
rows, evaluated on the untouched official test split (3,080
rows, 77 intents). Protocol frozen before the run
(`experiments/multisource-2026-12-22/`, report and results
there). The sources agreed on the top choice on 76.9% of test
cases; fused error was 0.063 when they agreed and 0.572 when
they disagreed, and disagreement alone ranked errors at AUROC
0.875. Error rate rose across disagreement bins from 0.054
(bin [0, 0.2), n=2,164) to 0.682 (bin [0.8, 1], n=302).

Headline comparison, fused `mean_prob` margin-only vs the same
fusion plus disagreement penalty at the predeclared strength
1.0, same ask budget (10%, achieved ask rate 0.121 both arms):

| arm | error | AUROC | budget delta_L | price delta_L (cost 20) |
|---|---|---|---|---|
| NB only | 0.208 | 0.870 | -1.440 | -3.426 |
| kNN only | 0.182 | 0.875 | -1.054 | -2.911 |
| fused, margin only | 0.180 | 0.894 | -1.333 | -2.974 |
| fused + disagreement | 0.180 | 0.904 | -1.535 | -2.997 |
| geometric + disagreement | 0.172 | 0.903 | -1.422 | -2.865 |
| rank + disagreement | 0.172 | 0.838 | -1.123 | -2.546 |
| primary NB + disagreement | 0.208 | 0.923 | -1.875 | -3.530 |

Penalised minus margin-only: budget delta_L -0.202, paired
95% interval [-0.331, -0.077] (2,000 resamples, thresholds
frozen) — the penalty saved loss at the same ask budget on
this testbed, by the decision rule stated in advance. Price
door difference -0.023 [-0.058, +0.008] is inconclusive; AUROC
difference +0.011 [+0.006, +0.015]. Two honest readings:
`primary` (NB commits, kNN only checks) gated best of all
despite NB's higher raw error — conflict with a checker was a
stronger signal than the fused margin; and rank fusion had
the lowest raw error but the worst gate, because Borda shares
discard the confidence magnitudes the margin needs. One
dataset, sources sharing training data: this licenses trying
the penalty on your source pair and checking the bins, not a
general claim.

## Extension: AG News / FEVER / HotpotQA (2026-12-22) -- not demonstrated

Same frozen design on three more sources
(`experiments/validation-extension-2026-12-22/multisource/`):
penalised minus margin-only budget delta_L was **+0.004
[-0.016, +0.021] AG News** (NB + kNN; sources agree 92.6%,
disagreement AUROC 0.822, but the fused margin already prices
the conflict), **-0.043 [-0.158, +0.067] FEVER** (kNN source
near-chance, error 0.662; its dissent anti-predicts fused error,
disagreement AUROC 0.403, and penalising it significantly hurt
AUROC, -0.050 [-0.062, -0.038]), and **+0.014 [-0.043, +0.070]
HotpotQA** (TF-IDF vs BM25 retrievers; price door and AUROC
disagree in sign). By the pre-stated decision rule the penalty
is **not demonstrated on any of the three**; BANKING77 remains
the one positive. Reading: penalising conflict pays only when
the weaker source's dissent is itself informative and the fused
margin has not already priced it. `disagreement_report` now
warns when disagreement anti-predicts error (AUROC < 0.5) on
labelled data. Check the bins and that AUROC before applying
the penalty to a new source pair.

## Revival: earned penalty / triage-only / reliability (2026-12-22)

Protocol frozen before the run
(`experiments/revival-2026-12-22/multisource/`, report and
results there); same four datasets, splits, sources and gate
as above, and the always-on headline replicated exactly on
all four. Same test sets with prior results known, so this
checks guard behaviour, not independent confirmation. Budget
delta_L differences vs margin-only, paired 95% intervals:

| dataset | earned verdict (calibration AUROC) | earned vs margin | reliability vs margin | triage top-decile enrichment, disagreement vs margin |
|---|---|---|---|---|
| BANKING77 | apply (0.875) | -0.202 [-0.326, -0.078] helps | -0.013 [-0.039, +0.012] not demonstrated | 3.77x vs 3.33x |
| AG News | apply (0.840) | +0.004 [-0.016, +0.021] not demonstrated | +0.000 (no gate decision changed) | 4.46x vs 4.70x |
| FEVER | abstain (0.418) | 0 exactly, margin-only preserved | +0.009 [-0.237, +0.244] not demonstrated | 0.68x vs 1.31x |
| HotpotQA | apply (0.592) | +0.014 [-0.043, +0.070] not demonstrated | -0.004 [-0.016, +0.002] not demonstrated | 1.86x vs 2.93x |

Reading, negatives included. The earned penalty did its
guard job and no more: it applied where calibration dissent
predicted error (retaining the BANKING77 gain) and abstained
on FEVER, where calibration dissent anti-predicted (AUROC
0.418, disagree error 0.435 below agree 0.462), so the
always-on arm's significant AUROC harm there (-0.050) was not
bought; abstention forfeited the always-on budget point
estimate (-0.043, interval covering 0) in exchange. It did
not make the penalty help on AG News or HotpotQA, where
dissent predicts error but the fused margin already prices
it — that limit is stated in the criterion itself.
Reliability weighting was not demonstrated on any dataset
(weights 0.497/0.503 BANKING77, 0.500/0.500 AG News,
0.626/0.374 FEVER, 0.505/0.495 HotpotQA); on FEVER it raised
AUROC (+0.033 [+0.017, +0.049]) while budget delta_L moved
the other way within a wide interval, and reliability plus
earned on BANKING77 (-0.208 [-0.334, -0.079]) is the earned
gain, not a weighting gain. Disagreement triage enriched the
top decile for errors on three datasets but beat the
lowest-margin ranking only on BANKING77, and on FEVER ranked
worse than base rate — triage by conflict is a review queue
to check on labelled data, not a substitute for the margin.
