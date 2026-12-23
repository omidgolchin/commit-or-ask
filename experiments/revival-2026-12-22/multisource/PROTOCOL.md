# Multisource (conflicting evidence) revival protocol

Frozen 2026-12-22 (America/New_York), before any revival
validation run and before any calibration statistic for the new
arms was computed. No tuning after
seeing results; negative or inconclusive findings are reported
as found. Any change after the first run is an addendum below,
disclosed as such.

## Why a revival, and what is already known

Prior results, known when this protocol was written (same four
test sets are reused, so this is a guard-behaviour check on
known testbeds, not independent confirmation on fresh data):

- BANKING77 (`experiments/multisource-2026-12-22/`): always-on
  disagreement penalty (strength 1.0) minus fused margin-only,
  budget-door delta_L -0.2016, paired 95% interval
  [-0.3312, -0.0766] -- helped.
- AG News / FEVER / HotpotQA
  (`experiments/validation-extension-2026-12-22/multisource/`):
  +0.0037 [-0.0155, +0.0213], -0.0433 [-0.1579, +0.0673],
  +0.0143 [-0.0427, +0.0699] -- not demonstrated on any of the
  three. On FEVER the weaker source's dissent anti-predicts
  fused error (disagreement AUROC 0.4026 on test) and the
  penalty significantly hurt AUROC (-0.0495
  [-0.0619, -0.0384]).

Reading: penalising conflict pays only when the weaker
source's dissent is itself informative. The revival asks
whether three changes make the module safe to use without
knowing in advance which regime a source pair is in:

(a) **Earned penalty.** Estimate dissent informativeness on
    the calibration split; apply the penalty only when a
    pre-stated criterion says dissent predicts error there;
    otherwise abstain from penalising, with an explicit
    verdict and the calibration evidence behind it.
(b) **Disagreement triage-only mode.** Rank cases by
    disagreement for human review; change no scores and no
    gate decision.
(c) **Reliability-weighted sources (declared option).**
    Source weights proportional to calibration accuracy
    (Laplace-smoothed), estimated on calibration only and
    reused unchanged for test; never re-estimated on test.

## Pre-stated earned-penalty criterion (fixed defaults)

`earned_penalty(calibration_fusion, calibration_gold,
strength=1.0)` returns verdict `"apply"` only if **all** hold
on calibration known-gold cases:

1. at least 30 known-gold cases where sources agree on the
   top choice and at least 30 where they disagree
   (`min_subset=30`; below that the split rates are too noisy
   to earn a penalty);
2. AUROC of disagreement alone as an error detector
   >= 0.55 (`min_auroc=0.55`; 0.5 is chance, so this demands
   materially better than chance, not merely positive);
3. fused error rate on top-disagree cases strictly greater
   than on agree cases.

Otherwise verdict is `"abstain"`, effective strength is 0,
and applying it returns the fused cases unchanged. No gold,
single-class gold, or too few known cases also abstain (with
the reason stated), never silently penalise. In
`mode="triage_only"` the verdict is `"triage_only"`, effective
strength is 0 regardless of the criterion, and the calibration
evidence is still reported. The criterion parameters are
caller-visible defaults, chosen here before the run; changing
them after seeing test outcomes would be test-set fitting.

Note what the criterion does **not** test: whether the penalty
adds anything beyond the fused margin (which already shrinks
under conflict). Dissent can predict error and still add
nothing over the margin -- AG News is the prior example. The
validation below measures that gap rather than assuming the
criterion closes it.

## Reliability weights (fixed formula)

Per source, calibration accuracy = correct top choices /
known-gold calibration cases (set-valued gold: correct iff
the pick is in the gold set; unknown / known-wrong-only gold
excluded and counted). Weight is proportional to the
Laplace-smoothed accuracy `(correct + 1) / (known + 2)`,
normalised to sum to 1. Declared in code as
`fuse_sources(..., weights="reliability",
calibration_gold=...)` or computed once via
`reliability_weights(calibration, gold)` and passed as plain
weights thereafter. Accuracy-proportional weighting is a
stated, simple choice: it barely moves weights when sources
are similarly accurate, and it does not zero a near-chance
source in a few-class task. Whether that is enough is part of
what the validation measures.

## Data and sources (exact reuse)

Same four datasets, splits, sources, seeds (20261222) and
gate as the prior runs; builders are imported from the prior
experiment code where they exist as functions
(AG News / FEVER / HotpotQA from
`validation-extension-2026-12-22/multisource/run.py`; BANKING77
source classes from `multisource-2026-12-22/run.py` with its
documented stratified 80/20 classifier-train/calibration
split and official test split). No download, $0, CPU.
pyarrow is needed only to read the HotpotQA parquet (16.1.0 in
a temporary directory, as in the prior run, because current
pyarrow needs NumPy 2 and this environment has NumPy 1.26.4).

- BANKING77: NB (unigrams+bigrams) + TF-IDF cosine kNN
  (k=15); calibration 1,998; test 3,080.
- AG News: NB + TF-IDF cosine kNN (k=15); calibration 4,000;
  test 7,600.
- FEVER: interaction-feature NB + TF-IDF cosine kNN (k=15),
  gold evidence given; calibration 1,499; test 1,501.
- HotpotQA: TF-IDF cosine vs BM25 paragraph retrievers,
  single-step, set-valued gold; calibration 3,702; test 3,703
  (after the prior run's predeclared exclusions).

Replication check, stated in advance: arms 1-2 below must
reproduce the prior headline budget-door differences
(-0.2016 / +0.0037 / -0.0433 / +0.0143) to within 0.001; any
larger mismatch is reported as a replication failure, not
smoothed over. (Bootstrap intervals may differ slightly: the
paired bootstrap here is generalised to arms whose commit
candidate can differ, with the same seed and 2,000 resamples.)

## Arms (all fused mean_prob, Gate(score_type="probabilities",
## signal="margin"), cost_ratio=20, ask_budget=0.10, thresholds
## fitted on calibration only)

1. `margin_only` -- equal weights, strength 0. Comparator.
2. `always_penalised_s1` -- equal weights, strength 1.0.
   Replication of the prior headline arm.
3. `earned_penalty` -- equal weights; verdict and effective
   strength from the calibration criterion above. By
   construction this equals arm 2 where the verdict is
   "apply" and arm 1 where it is "abstain"; the report says
   which, per dataset, instead of presenting it as a new
   signal.
4. `triage_only` -- gate cases identical to arm 1 (verified
   in the run); disagreement used only as a review ranking.
   Measured as a ranking: error rate and share of all errors
   captured in the top 10% by disagreement (share matched to
   the 0.10 ask budget), against the top 10% by lowest fused
   margin and against the base error rate. This is a
   different job from gating; no delta_L claim is made for it.
5. `reliability_margin_only` -- reliability weights from
   calibration accuracy, strength 0.
6. `reliability_earned` -- reliability fusion plus earned
   penalty assessed on the reliability-fused calibration
   cases (its verdict may differ from arm 3's).

Calibration descriptives reported per dataset: disagreement
AUROC, agree/disagree fused error rates and counts, earned
verdict with reasons, per-source calibration accuracy and
reliability weights. Test descriptives: source agreement,
disagreement AUROC, fused error (equal and reliability
weights).

## Comparisons and decision rules, stated in advance

Paired bootstrap over test cases (2,000 resamples, seed
20261222, thresholds frozen) for budget-door (primary),
price-door and AUROC differences: arms 2, 3, 5, 6 each minus
arm 1, and arm 3 minus arm 2 (what abstention avoided or
forfeited). Intervals reflect test sampling noise, not
calibration noise -- in particular not verdict-flip noise.

Per dataset and comparison: "helps" only if the budget-door
difference is negative with its paired 95% interval excluding
0; "harms" only if positive with interval excluding 0;
otherwise "not demonstrated / inconclusive". An abstaining
earned arm has difference exactly 0 against arm 1 and is
reported as "abstained -- margin-only preserved", never as
helping. Four datasets are four separate verdicts; no pooled
headline, no multiplicity adjustment claimed.

Revival reading, stated in advance: the earned penalty is a
guard, not a new signal. It succeeds as a guard if it
abstains wherever calibration dissent does not predict error
(so the FEVER-style AUROC harm cannot be bought unknowingly)
and retains the always-on result wherever it applies. It
does not succeed -- and will be reported as not succeeding --
as a way to make the penalty help on datasets where dissent
predicts error but the fused margin already prices it.
Reliability weighting succeeds only under the same
helps/harms rule against arm 1. Triage-only succeeds as a
ranking if its top decile is enriched for errors over base
rate; comparison with the margin ranking is reported either
way.

## Limits stated in advance

Same test sets as the prior runs, with prior results known
when the criterion and formula above were chosen: this checks
guard behaviour, it does not independently confirm a benefit.
Two sources per dataset, correlated through shared training
data or lexical signal. Criterion thresholds (0.55, 30) and
the accuracy-proportional formula are stated choices, not
learned or optimised. Earned verdict and reliability weights
and gate thresholds all come from the same calibration split,
so calibration reuse optimism is possible and unmeasured.
Bootstrap holds thresholds (and verdict/weights) fixed.

## Addenda

(none yet)
