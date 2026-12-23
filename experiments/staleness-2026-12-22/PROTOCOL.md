# Staleness validation protocol (frozen 2026-12-22, before run)

Question: when the context behind a case is old -- the scores were
computed against a world that may have moved -- does shrinking the
scores toward uniform by age (`age_weighted_cases`) buy anything
over the plain gate, and what does it cost when the world did not
move?

This is a **labelled simulation on real scores, not a real
time-split**. BANKING77 has no timestamps and no observed drift.
Ages and drift are simulated on top of logged scores; the result
prices the mechanism under the stated drift, nothing more. It is
not evidence that any real deployment drifts this way, at this
rate, or that age predicts error there. That check needs
age-labelled gold from the deployment itself (`age_report`).

## Source

- BANKING77 top-10 pooled log
  (`experiments/real-data-2026-12-22/banking77/data/logged_top10_pooled.csv`,
  gitignored, re-downloadable via that folder's `run.py`):
  calibration = first 1,998 cases, test = remaining 3,080, order as
  written (same split as `experiments/scorefree-2026-12-22/`).
- Scores are Naive Bayes logits truncated to top-10. Both arms use
  softmax probabilities (`to_probabilities(..., "logits")`) and
  `Gate(signal="margin", score_type="probabilities", cost_ratio=20)`,
  so the only difference between arms is the age transform.
- Gold is a candidate index, or known-wrong when the correct intent
  is outside the logged top-10.

## Simulated ages and drift (frozen)

- Age per case: Uniform(0, 120) days, drawn independently of scores
  and gold, separately for calibration and test, per replicate.
  Age units are days because the caller owns the units; nothing in
  the library knows what a day is.
- Primary half-life: 30 days, chosen before the run as a round
  "context is half-trusted after a month" setting. It is **not**
  fitted to the drift below. Sensitivity half-lives 15 and 60 days
  are reported alongside; no half-life is selected from results.
- Drift ("the world changed"): each case independently, with
  probability

      q(age) = 0.6 * (1 - exp(-age / 45 days))

  the gold label is redrawn uniformly from the case's 10 logged
  candidates; with probability 1 - q(age) the gold is unchanged
  (known-wrong stays known-wrong). So a fully stale case's correct
  answer is effectively random among the candidates the stale
  context produced, and the top pick is right 10% of the time
  however confident the stale scores look -- the confident-but-stale
  failure, by construction. q is deliberately **not** the weighting
  formula (different shape, different timescale, cap 0.6 not 1.0):
  the transform does not get to invert its own generative process.
  Even so, any drift whose error rate rises with age favours an
  age-aware ranking; the numbers below price magnitude under this
  drift, they do not prove the premise.
- No-drift control: q(age) = 0 for all ages, ages and weighting
  unchanged. This prices the false assumption: asking spent on
  old-but-fine cases.

## Scenarios (frozen)

A. **Age-labelled calibration.** Calibration ages as drawn,
   calibration gold drifted by the same process. Plain arm fits on
   unweighted calibration probabilities; age-weighted arm fits on
   `age_weighted_cases(cal, cal_ages, half_life)` and evaluates on
   `age_weighted_cases(test, test_ages, half_life)`. This is the
   deployment that collects labels across ages and could also
   recalibrate per age bin.
B. **Fresh calibration, stale deployment.** Calibration context is
   fresh: calibration gold undrifted and calibration ages 0 for the
   transform (weighting is the identity there). Test ages as drawn,
   test gold drifted; only the age-weighted arm transforms test
   cases. This is the motivating stale-context case: the gate was
   calibrated when the context was current, and age weighting is
   the only defence at decision time.

Both scenarios are also run under the no-drift control (scenario B
control = fresh calibration, undrifted test, ages still drawn and
weighting still applied).

## Metrics (frozen)

Per replicate, per arm: AUROC (margin ranking of errors),
delta_L at cost_ratio=20, delta_L at ask_budget=0.10 priced at 20,
ask rates for both doors, always-commit error rate, and degeneracy
flags (always-ask/always-commit) from `evaluate`. The budget door
is the primary delta_L comparison (the priced door can degenerate
to always-ask when drift pushes the error rate up; if it does,
that is reported, not hidden).

Also per replicate (test, drifted gold): error rate among the top
10% of `stale_triage` (age x uncertainty) vs the top 10% of plain
`triage` on unweighted probabilities -- does the stale ranking
surface errors the plain ranking misses?

Replicates: 20, seeds 20261222 + replicate index, one RNG stream
per replicate drawing calibration ages, test ages, then drift
uniforms for calibration and test in that order. Means and
standard deviations across replicates are reported; scores are
fixed across replicates, so the spread is age/drift simulation
noise only, not score sampling noise.

## age_report (frozen)

`age_report` on the test half of replicate 0 under drift
(unweighted probabilities, drifted gold, drawn ages), bins at
edges [0, 30, 60, 90, 120] days, default `min_gold_per_bin`.
Reported in full in REPORT.md / results.json: per-bin n, error
rate, mean margin/top1, AUROC, overconfidence gap, and the
recalibration suggestion per bin. One replicate, not pooled
across replicates (pooling would duplicate cases and inflate
per-bin gold counts).

## Expectations stated in advance

- Under drift, age weighting raises AUROC and improves (lowers)
  budget-door delta_L in both scenarios, more in B than A (in A
  the plain gate's threshold already adapts to the average drift).
- Under no drift, age weighting lowers AUROC and worsens delta_L:
  it spends asks on old cases that were fine. The size of that
  loss is the price of the assumption.
- Half-life misspecification (15/60 vs 30) degrades the gain
  gracefully rather than reversing it.
- `age_report` shows error rate rising with age bin while mean
  margin stays roughly flat (ages were drawn independent of
  scores): the confident-but-stale signature.

No tuning after seeing results; whatever comes out is reported,
including if the expectations above are wrong.
