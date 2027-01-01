# Perturbation calibration: deterministic black box, no scores

Score-free mode ([scorefree.md](scorefree.md)) gates on agreement
across repeated calls. That needs something to vary. A stochastic
system varies on its own; a **deterministic** one — same input,
same label, no scores exposed — agrees with itself perfectly and
says nothing. Perturbing the input is the variation, and
perturbation strength sets the signal:

- **Too weak:** every resample agrees. Unanimous rate ~1, no
  signal, and `from_agreement` warns.
- **Too strong:** disagreement measures the perturbation
  destroying the input, not the case being hard.
- **In between, sometimes:** disagreement ranks the original
  answer's errors. Sometimes there is no such band, and the
  honest answer is a no-signal floor — not a stronger shove,
  which manufactures disagreement about the perturbation.

`commit_or_ask.perturb` provides the ladder and the calibration
routine that tells these apart on labelled cases before you
deploy anything.

## The ladder

`make_perturbation(strength, kind="mixed")` returns a
`perturb(x, rng, i)` compatible with
`BlackBoxSampler(perturb=...)`. Strength is in [0, 1]; 0 is the
identity for every kind. It is a probability-like dial, not a
semantic distance: 0.2 does not mean "20% different meaning" on
any system.

| level | strength | `kind="mixed"` does |
|---|---|---|
| 0 | 0 | identity (control; a deterministic box is unanimous) |
| 1 | 0.05 | surface only: case flips, punctuation stripping |
| 2 | 0.10 | + light stopword drop / synonym-lite |
| 3 | 0.20 | + light word dropout |
| 4 | 0.30 | + character typos |
| 5 | 0.45 | heavier dropout/typos + adjacent word swaps |
| 6 | 0.60 | strong; destruction likely |
| 7 | 0.80 | very strong; a destruction probe, not a candidate |

Single-mechanism kinds are available for sensitivity checks:
`surface`, `stopword_drop`, `synonym`, `word_dropout`,
`word_swap`, `char_typo`, `truncation` (random contiguous window
of about `1-strength` of the words), `none`. For those, strength
is roughly the per-word probability the mechanism fires.
Perturbations are seeded through the sampler's rng (same seed,
same perturbations) and never return empty text for non-empty
input — at least one word survives, so extreme strength measures
a mangled case, not the system's empty-input path.

These perturbations are deliberately crude. They are a measuring
instrument for "does disagreement carry signal on this system",
not a claim that perturbed text means the same thing. A
paraphrase model preserves meaning better and costs a call per
sample. Calibrate whichever variation you will actually deploy:
the strength that works for one family says little about another.

## Calibration

```python
from commit_or_ask_labs import (
    calibrate_perturbation, markdown_perturbation_report,
)

report = calibrate_perturbation(
    predict,                 # x -> one label, deterministic
    cal_inputs, cal_gold,    # labelled cases
    kind="mixed", n_samples=5, seed=0,
    call_cost_in_asks=0.05,  # price the extra calls
    cost_ratio=20, answer_reliability=1.0,
)
print(markdown_perturbation_report(report))
rec = report["recommendation"]   # weakest usable strength, or floor
```

For each strength in the ladder, every case is sampled through
`BlackBoxSampler` (original call first, then perturbed;
`candidate="first"` semantics — the original answer is the commit
candidate and agreement-with-first is the signal). Each row
reports:

- agreement distribution (mean/median/quantiles/histogram) and
  **unanimous rate**;
- **flip rate** — share of perturbed samples whose label differs
  from the original — and case flip rate;
- **AUROC of disagreement vs the original answer being wrong**;
- original / plurality / perturbed accuracy and the **accuracy
  drop** under perturbation;
- **budget-door gate ΔL** (split-half: threshold fitted on a
  seeded calibration half at `ask_budget=0.10`, priced at
  `cost_ratio=20`, ΔL point estimate on the held-out half),
  achieved ask rate, and net ΔL after resampling cost.

Cost: `len(strengths) × n_cases × n_samples` predict calls,
reported in the result. The original call repeats per strength,
so subsample cases first if calls are expensive or rate-limited.

### Criteria and recommendation

Pre-state your criteria before running; defaults:

1. unanimous rate < 0.90 — something actually varies;
2. AUROC ≥ 0.60 — disagreement ranks errors;
3. flip rate ≤ 0.50 — most perturbed calls still answer the
   original case;
4. accuracy drop ≤ 0.20 — the input is not destroyed.

The recommendation is the **weakest** strength meeting all four.
Stronger rungs often rank errors better (higher AUROC) while
measuring more perturbation; the band of usable rungs is in the
report, and picking a stronger rung inside it is a priced choice,
not a default.

If no strength qualifies, the verdict is `no_signal_floor`,
classified as:

- `all_too_weak` — this family does not move this system; try a
  different variation (paraphrase, modality-native noise), not
  just more of the same;
- `auroc_never_reaches` — perturbation moves the system but
  disagreement does not rank errors at any non-destructive
  strength;
- `signal_only_destructive` — AUROC clears the bar only where
  flip/accuracy criteria fail; that signal is about the
  perturbation, do not deploy it;
- `insufficient_labels` — no gold, so AUROC/accuracy cannot be
  judged (agreement/flip are still measured).

Two reading traps, both seen in validation: negative budget ΔL
alone is not evidence of signal (at cost_ratio=20, asking on any
subset with >5% errors saves loss — the AUROC criterion is the
guard), and AUROC-usable is not gate-usable (agreement takes only
n+1 values; ties can undershoot the ask budget to zero asks —
read the achieved ask rate).

## Non-text inputs

The ladder is text-only by design. For images, structured
records, plans, or a paraphrase model, write your own
`perturb(x, rng, i)` for your modality — noise, dropout,
reordering, paraphrase — and pass
`perturb_for_strength=lambda s: your_perturb_at(s)` to
`calibrate_perturbation`. The measurement, criteria, and floor
verdict are modality-free. What transfers across modalities is
the calibration discipline, not any strength number. Calling the
text perturbation on a non-string raises `TypeError` saying so.

## Measured (2026-12-22)

Deterministic black box = pure-Python Naive Bayes argmax, label
only; protocol frozen pre-run
(`experiments/perturbation-2026-12-22/`):

| source | original acc | recommended | unanimous | flip | AUROC | budget ΔL |
|---|---|---|---|---|---|---|
| BANKING77 (800 cases) | 0.775 | mixed 0.10 | 0.866 | 0.055 | 0.705 | -0.740 (ask 0.060) |
| AG News (1,000 cases) | 0.899 | mixed 0.45 | 0.864 | 0.056 | 0.673 | -0.416 (ask 0.064) |
| FEVER claim-only (800) | 0.480 | **no-signal floor** | — | — | 0.526–0.558 at all strengths | — |

Read honestly: a usable band existed on two of three real
deterministic systems, at strengths differing 4.5× (short
77-label texts vs long redundant 4-label texts) — there is no
universal strength, calibration per system is the point. On
FEVER claim-only, perturbation moved the system plenty (flip
0.477 at 0.80) but disagreement never ranked errors: an honest
floor, reported as such. BANKING77 AUROC peaked at 0.829
(strength 0.30) but the budget door collapsed to ΔL 0 at 0.45+
from vote-share ties. Net of resampling at call cost 0.1 asks,
the recommended rungs keep -0.340 (BANKING77) and -0.016
(AG News) — cheap calls are the regime where this pays, as with
score-free mode generally. NB text classifiers with crude
perturbations, one seed, split-half ΔL without intervals: a
usable strength here does not transfer to LLM/vendor systems,
and paraphrase-based variation on a live system remains
unproven.

Worked example: `examples/perturbation.py` (synthetic).
