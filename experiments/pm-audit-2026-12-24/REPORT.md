# Product-manager audit, 2026-12-24

Three read-only audits (performance at 10k/100k/1M, adoption friction
per persona, literature grounding), then fixes. Method caveat:
shared 1.5-CPU VM, process CPU seconds; absolutes are lower bounds,
exponents are the findings.

## Performance

Core gate path was already healthy and linear (decide ~3.5 us/case,
aggregated bootstrap makes default evaluate ~n_boot=0 cost even at
1M). Burdens were elsewhere; all fixed:

| Workload | Before | After |
|---|---:|---:|
| SetGate.decide_many 10k, per-case labels | 21.12s CPU | 0.28s (76x) |
| fit_group_thresholds 5k distinct | 1.80s | 0.03s (60x) |
| RequirementGate.fit 2k distinct | 4.43s | 0.06s (74x) |
| evaluate_action 2k, default | 2.09s | 0.16s |
| evaluate_sequential 2k episodes, default | 2.38s | 0.38s |
| evaluate_screening 2k, default | 1.71s | 0.57s |
| ScreeningSession family=2000 | +154 MB RSS | peak 34 MB |
| anomaly_flags 10k | 39.5 MB peak | 22.1 MB peak |
| import commit_or_ask | 46.1 ms | 0.40 ms (lazy, PEP 562) |

Three O(n^2) paths became sweeps with brute-force equivalence tests.
Naive bootstraps became aggregated; evaluate_action n_boot=0 crashed
(IndexError), now returns delta_ci95=None. evaluate_screening
n_random default adapts to candidate count. ScreeningSession warns
above 500-member correlated families, refuses above 10000
(max_family_size). Defaults changed: evaluate_action n_boot
2000->1000, evaluate_screening n_random=None adaptive; seeded CI
endpoints change within Monte Carlo error where method changed.

Not done, deliberately: __slots__ (py3.9 compat), lazy-greedy
screening, anomaly row-dict opt-out.

## Adoption friction

Library friction was low (zero deps, partial ladder, error messages
name the fix); front-door friction was high. Fixed: README
888 -> 523 lines with persona router, TOC, clickable docs links,
core doors/DeltaL/worked example before expansion modes, runnable
self-contained snippet (all 6 README snippets executed), code blocks
for action/requirements/groups/referral, install section states git
install carries unreleased code with pinning suggestion.
`commit-or-ask demo` generates synthetic data in code, no clone or
sample file needed. Grouped-split warning no longer duplicated.
Stale user-stories reconciled; friction-audit/persona-panel stamped
as 2026-12-21 snapshots; docs/index.md added.

Still open (maintainer decisions): PyPI publish + version bump/fold
changelog (git installs silently get unreleased code labelled
0.5.0); cost-default philosophy differs across doors (ActionGate
never assumes costs, ScreeningGate/RequirementGate invent defaults).

## Literature grounding

Most citations existed and were roughly accurate; honest-limits
disclosures were a strength. Corrections: screening payoff stated
as max(v-tau,0) in docs vs linear v-tau accept / 0 reject in code;
guarantee boundary (ceilings/budgets are calibration point
estimates, no finite-sample guarantee, contrasted with Geifman &
El-Yaniv SGR, conformal risk control, Learn-then-Test, KnowNo
conditions; set-valued coverage is not conformal coverage);
referral pathway sensitivity defined, Clopper-Pearson bound
post-selection so not certification; Ask-to-Act is Ramrakhya et
al.'s task/benchmark name, paper title corrected; Guo ECE anchor
(15 bins, ECE 0.046 was miscalibrated), top-label vs full-vector
ECE, in-sample calibration caveat, Platt = logistic on logit(p);
EEMUA 191/ISA-18.2 qualifiers (alarms are not asks, batch capacity
has no time window); INCOSE GtWR v4 + ISO/IEC/IEEE 29148, will =
fact not binding. Missing citations added (Howard, Raiffa &
Schlaifer, Vovk, Angelopoulos, Madras, Mozannar & Sontag, Balandat,
Olson, DeLong, Clopper-Pearson, Wang). docs/citation.md gives
paste-ready BibTeX plus per-method citation table.

## Tests

392 passed (365 + 17 perf + 10 friction). CI matrix on push.
