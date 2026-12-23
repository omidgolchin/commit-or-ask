# Experiment screening: when asking creates information

The priced gate assumes asking reveals a label that already
exists. Materials/experiment screening breaks that: testing a
candidate alloy/compound/formulation *creates* the measurement.
Before the test there is only a predictive distribution; the test
is noisy, slow and budgeted. This module prices that different
ask — value of information, not label revelation.

```python
from commit_or_ask import ScreenCandidate, select_batch, value_of_test

c = ScreenCandidate(mean=72.0, sd=9.0, cost=1.0, label="alloy-114")
value_of_test(c, tau=77.0, test_sd=2.0, test_cost_payoff=0.4)
# evsi: expected payoff gain from testing before accept/reject
batch = select_batch(candidates, tau=77.0, budget=50,
                     test_sd=2.0, cost_in_payoff=0.05)
```

## Model, declared

- Candidate: predictive `mean`/`sd` from your model. Threshold
  `tau` (e.g. 77 K, liquid-nitrogen temperature, for
  superconductors). Payoff of accepting true value v is
  `max(v-tau, 0)`; rejecting pays 0. Different payoff shape =
  this module does not apply.
- `value_of_test`: EVSI of one noisy test (deterministic
  quadrature, no sampling noise), EVPI ceiling at `test_sd=0`,
  net of declared test cost in payoff units.
- `compare_ask_vs_test`: expert ask (label-revealing, reliability
  is the noise) vs test (information-creating, `test_sd` is noise
  in created information), priced side by side. Different
  purchases; numbers not interchangeable.
- `select_batch`: greedy by net VoI per cost under budget,
  positive-net only; `max_per_group` caps per family/plate.
  Strategies mean/ucb/uncertainty included as baselines.
- **Correlated candidates:** set `group` + `shared_sd` (the
  group-shared part of sd) and greedy becomes correlated-aware:
  testing one candidate shrinks group-mates' shared uncertainty,
  so their marginal test value falls. Declared latent-offset
  approximation; means are not updated at selection time.

## Honest boundary vs Bayesian optimisation

No surrogate is fitted, no design space searched, candidate
correlation beyond the declared group offset is not modelled.
If candidates are points in a continuous space and each test
should update a model of the whole space, use Bayesian
optimisation (BoTorch, Ax). This covers the fixed-candidate-list
shape: predictive mean/sd in hand, a test budget, "which tests
are worth paying for, and is testing worth it at all versus
committing on the prediction?"

## Measured (2026-12-23, `experiments/discipline-expansion-2026-12-23/`)

Protocol frozen pre-run. Superconductivity (UCI 464), ridge
predictions, tau=77 K, budget 50 tests per 500-candidate pool,
20 replicated pools, test_sd=2 K:

- VoI mean payoff 783.8 vs mean-strategy 764.3, UCB 764.5,
  uncertainty 504.2, random 511.9, no-test 433.3 (payoff units
  are summed K above tau). VoI beats random/no-test clearly and
  mean/UCB slightly on this pool shape; intervals across pools
  are wide and overlapping — a modest, conditional edge, not a
  universal win. Constant predictive sd (residual sd 17.4 K)
  limits what VoI can distinguish.
- Correlated simulation (labelled, families sharing a latent
  offset): correlated greedy 12.98 vs independent greedy 14.41
  vs random 13.30 mean payoff — **negative**: the correlated
  approximation did not beat independence-assuming greedy in
  this shape, because means were identical and payoff booked
  only on tested candidates. Kept, documented, not oversold:
  use group caps for operational diversity; do not expect the
  correlated adjustment to pay by itself.
