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
from commit_or_ask.multisource import (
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
gate = Gate(score_type="probabilities", cost_ratio=20)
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
warning. Weights, fusion rule and strength are chosen by the
caller, not learned here — checking a choice on a calibration
split is the discipline, and choosing them on test outcomes
invalidates delta_L like any other test-set fitting.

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
