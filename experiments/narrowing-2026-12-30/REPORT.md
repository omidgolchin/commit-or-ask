# Weak-section narrowings validation (2026-12-30)

Real sources already in repo; `run_validation.py`, `results.json`.
Weak/negative sections narrowed to earned-or-abstain, deprecated,
or removed; this checks the new guards fire correctly on the
same sources that produced the negatives.

## Score discrimination check (new)
- BANKING77: AUROC 0.877, verdict earned, most-confident-quartile
  error 0.3%.
- AG News: AUROC 0.821, earned, confident-quartile error 2.4%.
- FEVER claim-only: AUROC 0.563, earned barely, but
  most-confident-quartile error 44.4% -- aggregate discrimination
  passes while the confident slice is still error-heavy. That
  quartile number is reported precisely so this is visible.
  (Motivating failure mode: arXiv:2612.42876, abstract-only --
  retrieval similarity stops separating answerable from
  unanswerable hard negatives.)

## Selective regression signal validity
Budget-10% door, gated (Spearman prerequisite 0.10) vs ungated:
- Concrete strength: rho +0.247 earned; delta -0.120
  [-0.233, -0.033], unchanged.
- Superconductivity: rho -0.208 abstain, asks nothing, delta 0;
  ungated delta +0.030 [+0.017, +0.044] harmful -- the guard
  removes a measured harm.
- AI4I: rho -0.020 abstain, delta 0; ungated +0.000 null.

## Referral insurance price
AI4I machine-failure, crude torque+wear score (mechanism check,
declared): both exact-bound and point floors ask 99.7% (score too
weak for either), insurance price extra ask rate 0.0 -- reported,
not hidden. Unit test with informative scores checks the field
populates and point/no-floor modes report None.

## Sequential damage prerequisite
Stored HotpotQA measured damage 0.084 < prerequisite 0.25: the
damage policy would now refuse there and error-only is the
recommendation, matching the real-data ablation (MuSiQue
point-hurt, HotpotQA near zero). Strong synthetic contamination
still earns it (unit test: measured damage >= 0.25, recommended
policy flips to estimated).

## Removed/deprecated, no new validation needed
Reserve pacing (worse than proportional BANKING77 + AG News),
age weighting (hurt/abstained real splits), disagreement penalty
default (paid BANKING77 only) -- narrowings follow those stored
results; defaults changed, knowing overrides kept.
