# Stale context: when the scores are older than the world

Some cases are scored against context that ages: a cached
retrieval result, a customer record refreshed irregularly, a plan
made against last quarter's prices, a document read before the
policy changed. The scores look exactly as confident as fresh
ones — staleness does not show up in the margin. What the caller
often does know is the age of the context behind each case. This
module (`commit_or_ask.staleness`) lets that age discount the
scores before the gate sees them, ranks cases for
re-verification, and measures — where gold labels exist — whether
error actually rises with age on your system.

## The transform

`age_weighted_cases(cases, ages, half_life, score_type=...)`
interpolates each case's probabilities toward uniform:

```
w(age) = 0.5 ** (age / half_life)
p'(candidate) = w * p(candidate) + (1 - w) / K
```

At age 0 the case is unchanged; at age = half_life it sits
halfway to uniform; as age grows it approaches uniform (no
information). The top candidate never changes (while w > 0) and
the margin scales exactly by w, so an old case needs a
proportionally larger raw margin to clear the same threshold —
the ask budget gets spent on old cases first. Output is always
probabilities, in the original candidate order, so gold indices
and labels carry over and Gate / evaluate / triage work unchanged
with `score_type="probabilities"`.

```python
from commit_or_ask import Gate, evaluate
from commit_or_ask.staleness import age_weighted_cases

cal_w = age_weighted_cases(cal_cases, cal_ages, half_life=30)   # days
test_w = age_weighted_cases(test_cases, test_ages, half_life=30)
gate = Gate(signal="margin", score_type="probabilities",
            cost_ratio=20)
gate.fit(cal_w, cal_gold, ask_budget=0.10)
result = evaluate(gate, test_w, test_gold,
                  threshold_names=["ask_budget=0.1"])
```

Transform calibration and live cases the same way. Transforming
only the live side (fresh calibration, stale deployment) breaks
the threshold's margin scale: shrunk live margins clear a
fresh-fitted cut far less often, so the ask rate inflates well
past any fitted budget — in validation below, a 10% budget door
asked on 70% of stale cases. That may be the intent (ask much
more when context is old), but price the ask volume first, and
never read the resulting delta_L as a budget-door improvement:
it is mostly "asking more".

## The three honest limits

- **Age is a proxy, not a measurement.** Old context is often
  still right; fresh context can already be wrong. The transform
  prices a suspicion; it does not detect that any particular
  case went stale.
- **half_life is caller-chosen, not learned.** Nothing here fits
  it to your data, because without age-labelled gold there is
  nothing to fit it to — and with such gold, per-bin
  recalibration (below) is usually the better tool. Age units
  are also the caller's (days, hours, versions since refresh);
  the library only sees age / half_life, so state the unit
  wherever you report numbers.
- **Confident-but-stale is undetectable per case without gold.**
  A case whose world changed can carry margin 0.99 and be wrong.
  Age weighting only makes the gate ask more often on old cases
  as a class. Whether staleness actually bites, and at what age,
  needs labelled cases across ages: that is `age_report`.

## Re-verification queue: stale_triage

`stale_triage(cases, ages, half_life, labels=..., limit=...)`
ranks by staleness × uncertainty, where
staleness = 1 − 0.5^(age/half_life) and uncertainty = 1 − margin.
Old-and-unsure ranks first: refreshing the context or asking a
human is most likely to change those answers. Rows carry every
component (age, decay weight, margin, age-weighted margin,
top-two question) and the caveat.

It is a re-verification queue, not an error ranking and not a
gate. Fresh-but-uncertain cases rank low by design — plain
`triage` and the gate already handle those. Old-but-confident
cases also rank low, because their uncertainty is small; if the
world moved under a confident case, this ranking will not
surface it.

## The labelled check: age_report

`age_report(cases, gold, ages, bins=[0, 30, 60, 90, 120])`
reports per age bin: n, known/unknown/known-wrong gold counts,
error rate, mean margin/top1/entropy, AUROC within the bin, and
the overconfidence gap (mean top1 − accuracy). `bins` is an
integer (equal-width over the observed range) or explicit edges
in your age units; ages outside explicit edges are an error,
never silently dropped — dropping the oldest cases would hide
exactly what is being measured. `markdown_age_report(report)`
renders it.

Per bin, a recalibration suggestion: with at least
`min_gold_per_bin` (default 100) known-gold cases and both
outcomes present, a margin threshold fitted on the bin (priced
at `cost_ratio`, and at `ask_budget`) and, with enough
gold-index cases, a temperature for the bin. Otherwise the bin
says `insufficient_gold` and why — pool adjacent bins or label
more cases at that age instead of fitting thresholds on noise.
Per-bin fits are measured on the same bin; validate held-out
before deploying per-age thresholds.

The trend summary compares youngest vs oldest labelled bins,
descriptively. Error rising with age while margin stays flat is
the confident-but-stale signature: the gate cannot see those
errors coming, and age weighting / context refresh / per-age
thresholds are the candidate defences. Error flat in age means
the weighting assumption is unsupported on your labelled sample,
whatever the intuition — weighting would spend asks without
measured benefit. Run this before trusting a half-life.

## Measured: simulation on real scores (2026-12-22)

**Labelled simulation on real scores, not a real time-split**
(`experiments/staleness-2026-12-22/`, protocol frozen pre-run).
BANKING77 logged top-10 scores (cal 1,998 / test 3,080); ages
Uniform(0, 120) days and gold drift
q(age) = 0.6 · (1 − exp(−age/45d)) — with probability q the gold
is redrawn uniformly over the candidates, so a fully stale case
is right 10% of the time however confident it looks. The drift
formula deliberately differs from the weighting formula (cap
0.6, timescale 45d vs half-life 30d). Means over 20 replicates.

| scenario (hl=30) | AUROC plain → weighted | budget-10% dL plain → weighted | ask rate plain → weighted |
|---|---|---|---|
| A. age-labelled cal, drift | 0.656 → 0.680 | −1.662 → −1.642 | 0.118 → 0.116 |
| B. fresh cal, stale test, drift | 0.656 → 0.680 | −1.662 → −7.273 | 0.118 → **0.700** |
| A control, no drift | 0.879 → 0.694 | −1.441 → −1.315 | 0.118 → 0.116 |
| B control, no drift | 0.879 → 0.694 | −1.441 → −2.870 | 0.118 → **0.700** |

Read honestly:

- Under drift, weighting improved the error ranking (AUROC
  +0.025 paired) but **not** budget-door delta_L at matched ask
  rate in scenario A (+0.020, sd 0.071): the pre-chosen 30d
  half-life is too aggressive for ages up to 120d under this
  drift (hl=60 improved budget dL slightly, hl=15 worsened it),
  and AUROC gains need not land in the asked decile.
- Scenario B's large delta_L "win" is an ask-rate artefact:
  transforming only the test side asked on 70% of cases against
  a 10% budget. It is a blunt ask-more dial, not a
  budget-respecting improvement.
- The cost-20 door degenerated under drift (error rate 0.484
  makes always-asking cheapest at that price), so cost-20
  delta_L there prices always-asking, not signal quality.
- The no-drift cost is large: AUROC −0.185, budget dL +0.126 at
  matched ask rate. When age carries no error information,
  shrinking margins by age destroys ranking the gate already
  had. This is why `age_report` comes first.
- `stale_triage` top-decile error 0.780 vs plain triage 0.766
  (test error 0.484 under drift): a small surfacing gain.
- `age_report` on the drifted test half showed the signature
  cleanly: error 0.317 → 0.585 from youngest to oldest bin,
  mean margin flat (0.828 → 0.831), overconfidence gap
  0.213 → 0.481, per-bin temperature 3.9 → 9.3.

None of this shows a real deployment drifts, or at what rate.
It prices the mechanism under the stated drift and, just as
importantly, prices being wrong about it.

## Real time splits (2026-12-22) -- age weighting did not help

Three real timestamped datasets, protocol frozen pre-run
(`experiments/validation-extension-2026-12-22/staleness/`):
Amazon Digital Music reviews (train 2008-12, test 2020-23),
arXiv abstracts by category (train 2012-15, test 2021-24),
Reuters-21578 (1987, secondary; test window too narrow to be
informative). Drift between periods is real (Amazon error
0.046 fresh-calibration to 0.068 test with flat margin -- the
confident-but-stale signature; arXiv 0.175 to 0.225), **but age
weighting within the test period hurt or did nothing on both
primaries**: AUROC diff -0.071 [-0.086, -0.058] Amazon, -0.008
[-0.013, -0.003] arXiv; matched-ask delta_L +0.040 / +0.020;
age-permutation controls ~1/2. Budget-door diffs were ask-rate
artefacts (Amazon collapsed to always-ask; arXiv's apparent win
asked double). Plain recalibration on recent data helped Amazon,
not arXiv; per-age recalibration added nothing. Lesson: real
drift here is a **level shift between periods**, not an age
gradient within the deployment window -- the opposite of the
simulation's construction. The simulation mechanism is bounded
to deployments where error rises with each case's own age inside
the window. `age_report`'s between-bin gradient alone would
have suggested weighting on Amazon, and weighting would have
hurt; verify with matched-ask delta_L and an age-permutation
control on held-out gold before weighting (the report's
suggestion now says so).
