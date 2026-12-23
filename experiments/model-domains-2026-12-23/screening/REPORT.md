# Screening improvement — report (2026-12-23)

Protocol frozen pre-run (`PROTOCOL.md`). Raw numbers:
`results.json`. Rerun: download concrete `data/concrete.csv`
(UCI 165 data.csv) and superconductivity zip (UCI 464) into
`data/` (or reuse the discipline-expansion copy), run
`run_screening.py` (~5 min, hand-rolled ridge). Costs/test_sd
overlays are declared, not field costs: mechanics and cost
sensitivity, not field efficacy.

## What was wrong, what changed

Old correlated greedy only shrank group-mates' sd after a pick.
It never credited spillover (a test informing untested mates'
decisions), priced mates against the uninformed prior baseline,
and evaluation decided untested candidates on prior means — so
diversification was all penalty, no payoff (12.98 vs 14.41
independent, earlier run). Now: exact conditional marginal EVSI
(own + spillover, redundancy against the already-planned/
observed baseline, Gaussian conditioning on the declared group
factor), posterior decision rule in evaluation, sequential
test-then-commit with VoI<cost stopping, batch marginal curve,
and duck-typed BoTorch/Ax/skopt bridge adapters (wrap, don't
rebuild; no hard imports).

A first implementation of conditional marginals was itself
wrong for batches (priced against prior instead of planned
baseline, overstating second-in-family value ~3x in a check
case); caught by a Monte Carlo test, fixed with planned-
variance tracking, now unit-tested against MC and order
invariance.

## Correlated simulation (200 reps, paired, common random numbers)

Payoff = summed (true - tau) over accepted, budget 20 tests,
20 families x 10, shared_sd 1.5, test_sd 0.5.

| Arm | Shape 1 identical means | Shape 2 heterogeneous means |
|---|---|---|
| conditional greedy | 102.6 | 133.0 |
| legacy selection + posterior decisions | 102.6 | 132.6 |
| legacy selection + old decisions | 14.4 | 94.4 |
| independent greedy (correlation hidden) | 15.0 | 119.4 |
| random | 70.1 | 118.2 |
| no test | 0.0 | 81.4 |

Paired: conditional - independent +87.7 [82.0, 93.4] shape 1,
+13.6 [11.9, 15.2] shape 2. Conditional - legacy-with-posterior
-decisions 0.0 shape 1 (identical picks), +0.45 [0.07, 0.84]
shape 2. Honest read: most of the fix is (a) using posterior
decisions for untested mates and (b) not hiding correlation;
the selection improvement over legacy sd-shrink, once decisions
are fixed, is small in these shapes because legacy already
diversified. Cap-2 arm was non-binding (greedy already picks
<=1/family at this budget) — uninformative, reported as such.
Sequential = batch exactly in both shapes: with one pick per
family, outcomes only re-rank already-touched families, so the
set is unchanged. Sequential value is stopping and adaptation
when re-testing a family is on the table (see concrete), not
better selection in general. For independent candidates
sequential selection is likewise identical to batch absent
stopping — stated in docs, not oversold.

Misspecification (shape 2, first 100 reps, paired vs correct):
declared shared_sd 0: -36.3; half (0.75): -20.9; all-shared
(shared=sd): -2.5; sd x0.5: -1.0; sd x2: -0.04. Underestimating
correlation is far more damaging than overestimating it, because
the decision rule then ignores spillover. If unsure, declare
more shared_sd, not less — within these shapes.

Cost arm (shape 2, cost 0.05/0.2 per test): stopping never
triggered (marginal EVSI stayed above cost through budget 20);
net payoff identical stopping vs forced. Stopping was not
exercised by the simulation at these costs — see real pools.

Marginal-curve diminishing check: 0 violations (later pick's
marginal exceeding previous) in sim first rep and both real
first pools. Empirical observation only; no submodularity claim.

## Superconductivity (UCI 464, real; tau 77 K, budget 50/500, 20 pools)

VoI 824.2, sequential 824.2 (identical sets, independent
candidates), mean/UCB 813.2, uncertainty 568.9, random median
555.7, no-test 467.6. VoI - mean +11.1 [-19.2, 41.3]: modest,
CI includes 0, as before. Heteroscedastic-sd variant (labelled):
VoI 844.2 vs mean 813.2, paired +31.1 [6.5, 55.6] — the VoI edge
appears when predictive sd actually varies across candidates;
constant sd limits discrimination.

Stopping grid: n_tested stays 50 until cost 5.0 payoff-units/test,
then drops to 24.9 — but realised net payoff of stopping was
**below** forced full-budget by -37.8 [-68.6, -7.1]. Negative,
against the pre-stated criterion. The priced marginal EVSI fell
below cost while realised later picks still paid: the stopping
rule inherits predictive calibration (constant resid sd 17.4 K,
shrunk ridge means), and here it stopped too early in realised
terms. Mechanical behaviour is correct (n drops monotonically);
realised benefit is calibration-dependent and was negative at
the one grid point where it triggered on this dataset.

## Concrete (UCI 165, real second source; tau 40 MPa, budget 30/300, 20 pools)

Ridge resid sd 10.5 MPa. Age-group train-residual ICC 0.59,
shared_sd 8.0 MPa (estimated on train, declared). Caution: age
is a model feature and strength is nonlinear in age, so much of
this "shared" component is systematic model bias at each age,
not physical family correlation; one test updating ~124 same-age
pool decisions is the model speaking, and gains should be read
with that discount.

Sequential 1183.2, uncertainty 1123.1, random median 1112.0,
batch VoI 1085.2, mean/UCB 1029.0, no-test 1009.2. Sequential -
batch VoI +98.0 [46.3, 149.7]: adaptation pays here because
groups are huge and outcomes re-rank within group. **Negative:**
batch VoI underperformed random median and uncertainty on this
pool shape — concentrated representative picks plus huge-group
decision swings are high-variance, and the declared factor model
is only approximately the residual structure. VoI - mean +56.2
[3.9, 108.5]. Stopping never triggered on the cost grid
(0.05-1.0): spillover to large groups keeps marginal EVSI above
these costs through budget 30.

## Verdict against pre-stated criteria

- Conditional > independent: yes, both shapes, CIs exclude 0.
- Conditional >= legacy: yes (equal shape 1, +0.45 shape 2).
- Sequential >= batch or within CI spending no more: equal in
  sim/superconductivity, clearly above on concrete.
- Stopping reduces n monotonically: yes where it triggers
  (superconductivity cost 5). Net payoff >= forced: **no** at
  that point (-37.8) — calibration-dependent negative, kept.
- Diminishing curve: 0 violations observed; no theorem claimed.

Not validated: field costs, calibrated predictive distributions
from a real materials model, small-family real data (concrete
age groups are model-bias groups), BO-bridge against live
BoTorch/Ax/skopt installs (duck-typed fakes in unit tests only).
