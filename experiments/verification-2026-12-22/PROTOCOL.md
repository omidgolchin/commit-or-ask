# Verification protocol — sequential damage + temperature (FROZEN)

Frozen 2026-12-22 before any ablation in this directory was run.
$0/CPU only. Nothing pushed/published/sent by this work.
Sign convention: differences are (treatment − control) loss in
ask-units; negative is good. Intervals: paired cluster bootstrap
over whole episodes (sequential) / whole cases (temperature),
percentile 95%, seed fixed in scripts. Achieved ask rates are
always reported next to losses; the priced loss already charges
1 per ask, so a small ask-rate mismatch is priced, not hidden —
any arm pair differing by >0.5pp ask rate is flagged in the
report and read with that caveat.

## 1. Sequential damage weighting

Question: does the `(1 + damage)` factor in the estimated weight
`err * (1 + damage)` add value beyond `err` alone, where/when?
Only *relative* weights across steps-remaining buckets matter
(a common factor cancels in the budget quantile), so flat
damage is predicted a priori to do ~nothing except vs the last
bucket (damage ≡ 0 there). Materiality (SESOI): |delta| >=
0.01 ask-units/step (0.05/episode at 5 steps, 0.02 at 2 hops)
with CI excluding 0 = material; CI inside ±SESOI = negligible;
otherwise inconclusive. Primary contrast in every regime:
`err*(1+damage)` (library `estimated`) − `err-only`, identical
budget-quantile construction, identical calibration episodes,
paired test episodes (common random numbers). Independent and
position-allocated arms are context, not the estimand.
Calibration always matched to the test regime (same
contamination), generated always-commit, as a real log would be.

Regimes (all cost_ratio=20, ask_budget=0.15, reliability=1
unless stated; cal 3,000 / test 6,000 episodes per replicate):

- S1 library simulator dose-response: contamination
  c ∈ {0, 0.3, 0.6, 1.0, 1.5, 2.0}, 5 steps, difficulty 1.0,
  5 cal/test seed pairs. Also record measured err/damage by
  bucket (is contamination actually measured as damage?).
- S2 designed heterogeneous damage (best case for the term):
  a wrong commit's contamination increment is
  c * steps_remaining/(n_steps-1) — early errors poison much
  more than late ones — c ∈ {0, 0.5, 1, 2, 3}, else as S1.
  Custom simulator in the script, labelled synthetic/designed.
- S3 confounded, no causal damage: shared per-episode
  difficulty shift (sd ∈ {0, 0.5, 1.0, 1.5} added to every
  step's gold advantage), contamination 0. Measured damage
  here is associational (hard episodes fail repeatedly), not
  causal; the term should ideally do nothing.
- S4 one-factor sensitivities at c=1.0 (library simulator):
  n_steps ∈ {2, 10}, difficulty ∈ {0.7, 1.4},
  ask_budget ∈ {0.05, 0.25}; 3 seed pairs each.
- R1 real multi-step: HotpotQA TF-IDF 2-hop interactive
  retrieval, original split (seed 20261221, half/half),
  budgets {0.15 primary, 0.10, 0.25}, arms err-only vs
  err*(1+damage) (+ independent/position context), oracle ask
  answer, flat wrong-hop cost 20 (experiment loss model, as in
  prior reports — disclosed, not the library propagation
  model). No other real multi-step source is locally feasible
  at $0: BANKING77/AG News/FEVER are single-decision; tau-bench
  traces carry no per-step candidate scores and asking cannot
  be replayed (experiments/taubench/FEASIBILITY_2026-12-21.md).

Verdict rule: damage "adds value" only where the primary
contrast is material-negative. If that happens only in S2
(designed), the verdict is mechanism-possible but unproven in
the library simulator and on real data, and docs/code must say
so (and expose the err-only ablation so users can test it).
If it is material-negative in S1 at strong c and/or R1, keep
the term as evidenced there, with the dose/condition stated.

## 2. Temperature scaling

Question: keep / relabel / remove `fit_temperature` /
`apply_temperature`? Per source: T fitted by library
`fit_temperature` on calibration half only; gate refit on
scaled calibration; everything measured on held-out half.
Seeded 50/50 split of the logged-score pool (new split, stated
as such; not a reproduction of the original cal/test split).
Arms: unscaled vs scaled, same cases (paired).

Sources (4 real): BANKING77 NB log-joints, top-10 logged
(5,078 cases, known-wrong gold excluded from NLL fit as the
library does, kept for gate correctness); FEVER NB log-joints
(3,000); AG News centroid cosines (7,600; read both as logits —
what the function mechanically does — and note
`score_type="scores"`, where scaling is a pure rescaling and
provably cannot change ranking/delta_L) plus AG News NB
log-joints reconstructed with the original run.py recipe if
feasible on CPU (the saturated score set temperature is for);
HotpotQA hop-2 TF-IDF cosines conditional on an oracle gold
hop-1 commit (single remaining gold, so library
`fit_temperature` applies directly; hop-1 is multi-gold and
the function cannot express it — stated as a limit).

Endpoints per source (held-out): primary gate delta_L at
ask_budget=0.10 (matched ask by construction on calibration;
achieved rates reported) and at cost_ratio=20; margin AUROC
(error detection); NLL; top-1 ECE (10 equal-width bins);
legibility: share of margins >0.99, fitted threshold value.
Paired bootstrap CIs for scaled−unscaled on delta_L (both
doors), AUROC, NLL. SESOIs: delta_L 0.02/case, AUROC 0.005,
NLL 0.01, ECE 0.01.

Decision rule, stated before running:
- Keep as gate benefit: delta_L improves >= SESOI with CI
  excluding 0 in >=2 of 4 sources (budget door) and materially
  worsens (same bar) in none.
- Relabel keep-as-calibration/legibility: gate rule fails, but
  held-out NLL improves >= SESOI with CI excluding 0 in >=2
  sources, or saturation/threshold legibility clearly improves
  where scores were saturated, without material gate harm in
  >1 source. Docs must then not imply a delta_L benefit and
  must tell users to re-check delta_L after scaling.
- Remove (deprecate): neither gate nor calibration/legibility
  benefit, or material gate harm dominates.
