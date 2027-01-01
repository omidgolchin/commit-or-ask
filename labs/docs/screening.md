# Experiment screening: when asking creates information

The priced gate assumes asking reveals a label that already
exists. Materials/experiment screening breaks that: testing a
candidate alloy/compound/formulation *creates* the measurement.
Before the test there is only a predictive distribution; the test
is noisy, slow and budgeted. This module prices that different
ask — value of information, not label revelation.

Real workflows this matches: a fixed candidate list from a model
or expert prior, tests run in batches (plates, furnace runs,
crush tests) or one round at a time with results feeding the
next round, a budget in money/slots/days, and an accept/reject
threshold (77 K for liquid-nitrogen superconductors, 40 MPa for
high-strength concrete). It does not match continuous design-space
search — that is Bayesian optimisation (BoTorch: Balandat et al.,
NeurIPS 2020; Ax: Olson et al., AutoML 2025), which fits a
surrogate and updates a model of the whole space.

Omitting `test_sd`, the test cost, or `expert_reliability` raises
(no silent prices): perfect/free is an assumption to declare (pass
`0`/`1.0` explicitly), or use `illustrative_prices=True` labelled. Loss models (expert = flip,
test = information-creating): [reliability.md](../../docs/reliability.md).

```python
from commit_or_ask_labs.screening import (
    ScreenCandidate, ScreeningSession, select_batch,
    sequential_screen, value_of_test)

c = ScreenCandidate(mean=72.0, sd=9.0, cost=1.0, label="alloy-114")
value_of_test(c, tau=77.0, test_sd=2.0, test_cost_payoff=0.4)
# evsi: expected payoff gain from testing before accept/reject
batch = select_batch(candidates, tau=77.0, budget=50,
                     test_sd=2.0, cost_in_payoff=0.05)
```

## Model, declared

- Candidate: predictive `mean`/`sd` from your model. Threshold
  `tau`. Payoff is **linear**: accepting a candidate whose true
  value is v pays `v - tau` (negative when v < tau — accepting a
  below-threshold candidate loses, it does not pay 0); rejecting
  pays 0. `max(v-tau, 0)` is not the accept payoff; it is the
  payoff under the *oracle/posterior-optimal* choice between
  accept and reject, and its expectation is the option value the
  EVPI/EVSI arithmetic prices. Different payoff shape (capped,
  convex, asymmetric around tau) = this module does not apply.
  Foundations: Raiffa & Schlaifer, *Applied Statistical Decision
  Theory* (1961); Howard, "Information Value Theory," IEEE
  Transactions on Systems Science and Cybernetics, 1966. Cite
  those for EVPI/EVSI, not this package (see `citation.md`).
- `value_of_test`: EVSI of one noisy test alone (closed form, no
  sampling noise), EVPI ceiling at `test_sd=0`, net of declared
  test cost in payoff units.
- `compare_ask_vs_test`: expert ask (label-revealing, reliability
  is the noise) vs test (information-creating, `test_sd` is noise
  in created information), priced side by side. Different
  purchases; numbers not interchangeable.
- `select_batch`: greedy by net VoI per cost under budget,
  positive-net only; `max_per_group` caps per family/plate.
  Strategies mean/ucb/uncertainty included as baselines. Picks
  carry `marginal_curve` / `cumulative_evsi` — the
  diminishing-returns curve of the batch — and `stop_reason`
  (`voi_below_cost` when the next test's VoI no longer exceeds
  its cost, `budget_exhausted`, `group_cap_exhausted`,
  `no_candidates`).

## Correlated candidates: proper conditional EVSI

Set `group` + `shared_sd` (the group-shared part of sd). The
declared model is a factor model,
`v_i = mean_i + shared_sd_i * g_group + idiosyncratic`, so
`Cov(v_i, v_j) = shared_sd_i * shared_sd_j` within a family.
Greedy then prices each next test by its *conditional marginal
EVSI over all candidates' decisions*:

- **Own value**: the tested candidate's accept/reject improves.
- **Spillover**: group-mates' decisions also improve, because
  the result informs the shared offset — a first test in a large
  family is worth more than its standalone EVSI.
- **Redundancy**: a second test in the family is priced against
  the already-informed baseline (planned tests included), not
  the prior — worth less, so greedy diversifies across families
  on its own; `max_per_group` remains for operational caps.

`marginal_value_of_test(candidates, i, tau, selected=[...])`
exposes this for one candidate given a partial batch, with the
own/spillover split; `batch_evsi(candidates, selected, tau)`
values a set as a set (order-invariant total, per-pick marginal
curve in the order given); `should_stop(...)` is the standalone
VoI<cost check for a partial batch.

An earlier version only shrank mates' sd after a pick: it never
credited spillover, priced mates against the uninformed
baseline, and evaluation never updated untested mates'
decisions — and it lost to independence-assuming greedy in
simulation (12.98 vs 14.41, 2026-12-23). That approximation is
removed; see Measured below for the retest.

## Sequential test-then-commit and stopping

```python
out = sequential_screen(
    candidates, tau=77.0,
    observe=lambda i, c: run_lab_test(c),   # your lab / queue
    budget=50, test_sd=2.0, cost_in_payoff=0.05)
out["tested"], out["stop_reason"], out["decisions"]
```

Loop: price every remaining candidate's conditional marginal
EVSI given results so far, test the best net-per-cost, update
the whole family's posterior from the measurement, repeat.
**Stopping rule**: stop when the best marginal EVSI no longer
exceeds its cost (`net <= min_net`, default 0), then commit —
accept iff posterior mean > tau. Sequential adapts picks to
outcomes and can stop early and save budget; batch commits the
whole list before any outcome. One-step lookahead
(knowledge-gradient style), not Bellman-optimal: under strong
complementarities a myopic stop can be early. That is stated in
every result's caveat.

`ScreeningSession` is the stateful form for round-based labs:
`next_test()` (best pick or stop verdict), `plan(i)` for a batch
round, `record(i, measured)` when results arrive (planned
results in plan order), `decisions()` / `expected_payoff()` at
commit time. `evaluate_screening` books held-out payoff with
the same posterior decision rule for every strategy, so
spillover is payable in evaluation too.

Complexity: pricing one candidate is O(family size); a greedy
round is O(pool × family size). Families are normally small; a
single group of thousands makes greedy quadratic per pick —
split such pools or cap the group.

## Honest boundary vs Bayesian optimisation

No surrogate is fitted, no design space searched, correlation
beyond the declared group factor is not modelled (undeclared
correlation still overstates batch value). If candidates are
points in a continuous space and each test should update a model
of the whole space, use Bayesian optimisation. This covers the
fixed-candidate-list shape: predictive mean/sd in hand, a test
budget, "which tests are worth paying for, in what order, and
when is testing no longer worth it versus committing on the
prediction?"


## BO bridge: wrap, don't rebuild

BoTorch / Ax / scikit-optimize already fit surrogates, search
design spaces and compute acquisition functions. This module
does none of that; the core stays commit/ask pricing. Duck-typed
adapters (no imports of those libraries, zero-dep core preserved)
consume their outputs and price them:

```python
from commit_or_ask_labs.screening import (
    candidates_from_botorch_posterior,   # posterior.mean/.variance
    candidates_from_covariance,          # full posterior covariance
    candidates_from_skopt_gp,            # gp.predict(X, return_std=True)
    candidates_from_ax_predictions,      # Ax predict() dicts
    candidates_from_posterior,           # generic means + sds/variances
    compare_acquisition_to_voi)          # price an acquisition ranking

cands = candidates_from_botorch_posterior(model.posterior(X),
                                          groups=families,
                                          costs=test_costs)
batch = select_batch(cands, tau=77.0, budget=50,
                     test_sd=2.0, cost_in_payoff=0.05)
```

`candidates_from_covariance` approximates a full posterior
covariance by the group factor (shared_sd from mean within-group
off-diagonal covariance, declared approximation).
`compare_acquisition_to_voi` puts an acquisition ranking (EI/UCB
values, any array/tensor) next to VoI pricing: top picks, batch
overlap, batch EVSI of each. Acquisition says where the
surrogate wants data; VoI says whether the test is worth its
cost for the accept/reject decision and when to stop the
campaign. Different questions; disagreement is information.
Adapters are unit-tested with duck-typed fakes, not live
BoTorch/Ax/skopt installs.

## Measured (2026-12-23, `experiments/model-domains-2026-12-23/screening/`)

Protocol frozen pre-run; paired comparisons, common random
numbers. Full report with negatives in that folder's `REPORT.md`.

- **Correlated simulation** (20 families x 10, budget 20, 200
  reps): conditional greedy 102.6 / 133.0 payoff (identical /
  heterogeneous means) vs independent greedy 15.0 / 119.4
  (paired +87.7 / +13.6, CIs exclude 0) and legacy sd-shrink
  with old decisions 14.4 / 94.4. Legacy selection with the new
  posterior decision rule: 102.6 / 132.6 — most of the fix is
  posterior decisions for untested mates plus not hiding
  correlation; selection gain over legacy alone is small
  (+0.45 [0.07, 0.84] heterogeneous, equal identical-means).
  Underestimating shared_sd is far more damaging than
  overestimating it (-36.3 at declared 0, -2.5 at all-shared,
  paired vs correct). Sequential = batch exactly here: one pick
  per family means outcomes only re-rank touched families.
- **Superconductivity** (UCI 464, tau 77 K, budget 50/500, 20
  pools): VoI 824.2 vs mean/UCB 813.2 (paired +11.1, CI
  includes 0), random 555.7, no-test 467.6. Heteroscedastic-sd
  variant: VoI - mean +31.1 [6.5, 55.6] — the edge appears when
  sd varies. Sequential identical to batch (independent
  candidates; adaptation needs correlation or stopping).
  **Stopping negative:** at cost 5/test stopping cut n 50 ->
  24.9 but realised net was -37.8 [-68.6, -7.1] vs forced
  full budget — priced EVSI fell below cost while realised
  picks still paid. The rule inherits predictive calibration;
  here it stopped too early in realised terms.
- **Concrete** (UCI 165, tau 40 MPa, budget 30/300, 20 pools;
  age-group residual ICC 0.59, shared_sd 8.0 MPa estimated on
  train — largely systematic model bias by age, read with that
  discount): sequential 1183.2 vs batch VoI 1085.2 (paired
  +98.0 [46.3, 149.7]; adaptation pays with huge groups),
  mean 1029.0, no-test 1009.2. **Negative:** batch VoI
  underperformed random median (1112.0) and uncertainty
  (1123.1) on this pool shape. Stopping never triggered at
  costs 0.05-1.0 (spillover keeps marginal EVSI high).
- Marginal-EVSI curve: 0 diminishing-returns violations in the
  checked pools. Empirical only; no submodularity claim.

Earlier measured section (2026-12-23, discipline expansion) is
superseded by the above; its correlated negative is diagnosed
and retested in the report.
