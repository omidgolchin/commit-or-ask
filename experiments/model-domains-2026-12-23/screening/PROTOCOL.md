# Protocol — screening improvement (frozen 2026-12-23, before run)

Scope: `src/commit_or_ask/screening.py` only. Question: does proper
conditional EVSI (own + spillover to group-mates, redundancy priced
against the already-informed baseline) fix the correlated-greedy
negative of 2026-12-23 (correlated 12.98 < independent 14.41 <
random-ish 13.30), and do sequential test-then-commit + a
VoI<cost stopping rule behave as priced on real pools?

Diagnosis being tested (stated pre-run): the old correlated greedy
only shrank group-mates' sd after a pick. It (a) never credited a
test with the spillover value of informing untested mates'
accept/reject decisions, (b) priced a mate's marginal test against
the uninformed prior baseline instead of the already-informed one,
and (c) evaluation never updated untested mates' decisions from a
mate's result, so the diversification penalty had no payoff side.

## Arms (all selection arms share one decision rule unless labelled)

Decision rule after tests: accept iff posterior mean > tau, with
posterior means/covariances updated by exact Gaussian conditioning
on the declared factor model v_i = mean_i + shared_sd_i * g_group
+ idiosyncratic. Payoff booked on true values: sum over accepted
of (true - tau), minus cost_in_payoff * tests spent.

- `legacy_correlated_old_decision`: old sd-shrink greedy
  (reimplemented in the script, labelled) + old decision rule
  (untested accept iff prior mean > tau). Reproduces the negative.
- `legacy_correlated_posterior_decision`: old selection, new
  decision rule. Isolates selection vs decision-rule effect.
- `independent_greedy`: shared structure hidden from selection
  (shared_sd=0), posterior decision rule still uses true declared
  structure. Isolates selection value of correlation.
- `conditional_greedy`: new proper conditional-EVSI greedy
  (marginal = own + spillover, net per cost, positive-net only).
- `conditional_greedy_cap2`: same + max_per_group=2.
- `sequential`: one test at a time, outcome observed, posterior
  updated, next pick re-priced; same budget cap; stops when best
  marginal net <= 0.
- `mean`, `ucb`, `random_median`, `no_test`: baselines.

Common random numbers: per replication, truths and per-candidate
measurement noise are drawn once and shared across arms; paired
differences with normal-approx 95% CIs on the mean difference.

## A. Correlated simulation (labelled simulation)

Shape 1 (old shape): 20 families x 10, mean 10 for all,
sd = sqrt(1.5^2+1), shared_sd 1.5, true = 10 + family offset
N(0,1.5) + idio N(0,1), tau 10, budget 20, test_sd 0.5,
cost_in_payoff 0. 200 replications, seed 7.
Shape 2 (heterogeneous means): mean_i ~ N(10,1) drawn per
candidate, true = mean_i + offset + idio, rest identical.
Cost arm (shape 2): cost_in_payoff in {0.05, 0.2} for
conditional_greedy vs sequential (stopping saves spend).

Pre-stated success: conditional_greedy - independent_greedy paired
mean > 0 with CI excluding 0 in at least one shape and not
significantly negative in the other; conditional >= legacy arms.
Sequential >= conditional_greedy paired (same budget cap) or
within CI of 0 while spending no more. If not, report negative.

Misspecification sensitivity (shape 2, labelled): declared
shared_sd in {0, 0.75, 1.5 (true), sd (all shared)} and declared
sd scaled x0.5 / x2 (shared scaled likewise), conditional greedy
only, payoff vs correctly specified. Degradation reported either
way; no tuning on results.

## B. Superconductivity (UCI 464, real)

As 2026-12-23: ridge on standardised features, train 8000 /
test 3000 seed 0, sd = train residual sd (constant), tau 77 K,
pool 500 (bootstrap resample), budget 50, test_sd 2 K,
cost_in_payoff 0.05, 20 pools. Arms: conditional (=independent
here, no groups), sequential, mean, ucb, uncertainty,
random_median, no_test. Heteroscedastic variant (labelled model
variant): sd_i = resid_sd * (0.7 + 0.6 * distance-to-train-
centroid quantile), renormalised to mean resid_sd; voi vs mean.
Stopping grid: cost_in_payoff in {0.05, 0.5, 2, 5}, batch and
sequential: n_tested, payoff net of cost. Pre-stated: sequential
payoff >= batch at matched cost grid point or CI includes 0;
stopping reduces n_tested monotonically in cost; net payoff at
the stopping-chosen spend >= net payoff of spending full budget
at that cost (else negative reported).

## C. Concrete compressive strength (UCI 165, real, second source)

1,030 mixes, 8 features, target MPa. Ridge, train/test split
seed 0 (630/400), sd = train residual sd, tau 40 MPa (declared
high-strength threshold), pool 300 bootstrap, budget 30,
test_sd 2 MPa (declared lab noise), cost_in_payoff 0.05,
20 pools. Arms as B. Groups: age-at-test value; shared_sd from
train-residual intraclass correlation by age group,
shared_sd = sd * sqrt(max(ICC,0)), estimated on train only,
declared in results; if ICC <= 0.01 the correlated arm is
reported as not applicable rather than forced. Stopping grid
cost_in_payoff in {0.05, 0.2, 0.5, 1}.

## D. Diminishing returns check

Marginal-EVSI curve of conditional greedy picks (equal costs):
count steps where a later pick's marginal EVSI exceeds the
previous pick's (complementarity violations), in sim shape 2 and
both real pools (first pool). Reported as measured; no
submodularity claim unless violations are 0 everywhere, and even
then only as an empirical observation on these pools.

Data: downloaded, not redistributed (`data/` gitignored).
Superconductivity zip reused from
`experiments/discipline-expansion-2026-12-23/data/` if present,
else `data/supercon.zip`; concrete `data/concrete.csv` from
https://archive.ics.uci.edu/static/public/165/data.csv .
Costs/test_sd overlays are declared, not measured field costs:
this validates mechanics and cost sensitivity, not field efficacy.
