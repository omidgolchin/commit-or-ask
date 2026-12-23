# Perturbation calibration validation — protocol (frozen before run, 2026-12-22)

## Question

Score-free mode needs something to vary between calls. For a
*deterministic* black box (same input -> same label, no scores),
input perturbation is the variation. How strong must text
perturbation be before disagreement carries signal about the
original answer being wrong — and at what strength does it stop
measuring the case and start measuring the perturbation
(destroying the input)? Does a usable strength exist at all on
real text classifiers, or is there an honest no-signal floor?

## Instrument

`commit_or_ask.perturb.calibrate_perturbation` (new module,
zero-dependency): for each strength in a ladder, sample each case
through `BlackBoxSampler` (original call + perturbed calls,
`candidate="first"` semantics: the original answer is the commit
candidate, agreement-with-first is the signal) and measure, per
strength:

- agreement distribution (mean/median/quantiles/histogram of
  agreement-with-first) and unanimous rate;
- flip rate: share of perturbed samples whose label differs from
  the original label;
- AUROC of disagreement (1 − agreement-with-first) vs the
  original answer being wrong (Mann–Whitney, ties half);
- perturbed-sample accuracy and its drop vs original accuracy;
- budget-door gate ΔL: seeded split-half, threshold fitted on the
  calibration half at ask_budget=0.10 priced at cost_ratio=20,
  ΔL point estimate on the held-out half (negative is good),
  achieved ask rate, and net ΔL at call_cost_in_asks=0.01/0.1.

## Pre-stated signal criteria (defaults, frozen)

A strength is **usable** iff all of:

1. unanimous rate < 0.90 (something actually varies);
2. AUROC ≥ 0.60 (disagreement ranks errors better than weakly);
3. flip rate ≤ 0.50 (most perturbed calls still answer the
   original case);
4. perturbed accuracy drop ≤ 0.20 vs original accuracy
   (input not destroyed).

Recommendation rule: the **weakest** usable strength. If none is
usable, the verdict is an honest no-signal result, classified as:
all strengths too weak (unanimous), AUROC never reaches 0.60, or
signal only at destructive strengths (criteria 1–2 met only where
3–4 fail). No post-hoc criterion changes; any change after seeing
results is an addendum, labelled as such.

## Systems under test (deterministic black boxes)

Pure-Python multinomial Naive Bayes argmax (no sklearn on this
machine; same family as `experiments/real-data-2026-12-22/`).
Only the argmax label is exposed to the calibration routine —
scores never leave the predictor. $0, CPU.

- **BANKING77**: NB trained on the full official train split
  (10,003) from the real-data cache; calibration cases = seeded
  sample of 800 from the official test split (3,080).
- **AG News**: NB trained on a seeded 30,000-row subsample of the
  train split (title + description); cases = seeded sample of
  1,000 from the test split (7,600).
- **FEVER (claim-only)**: NB trained on the 6,000 cached train
  claims (claim text only, evidence ignored — a deliberately weak
  deterministic system); cases = seeded sample of 800 from the
  cached validation claims (3,000).

Data are the gitignored caches from
`experiments/real-data-2026-12-22/`; no article/claim text is
written to any artefact.

## Design (frozen)

- Primary arm: `kind="mixed"` (surface -> stopword/synonym ->
  word dropout -> typo/swap composition, strength in [0, 1]).
- Sensitivity arm: `kind="word_dropout"` on BANKING77 + AG News
  only (does the answer depend on perturbation family?).
- Strength ladder: 0, 0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80.
  Strength 0 is the identity control (deterministic box must be
  unanimous, flip 0, AUROC 0.5 by ties).
- n_samples=5 per case per strength (1 original + 4 perturbed),
  seed=20261222 throughout; case sampling seed=20261222.
- Gate ΔL split-half seed fixed inside the routine (seed+1
  shuffle of labelled cases).

## Reading rules

- AUROC/unanimous/flip are descriptive on all labelled cases;
  ΔL is split-half held-out point estimate (no interval claimed).
- A usable strength on NB text classifiers does not transfer to
  LLM/vendor systems; it shows the calibration routine can find
  (or honestly fail to find) a strength on real deterministic
  systems. Transfer is unproven and will be stated as such.
- If no strength is usable on a source, REPORT.md says so as the
  headline for that source, with the classification above.
