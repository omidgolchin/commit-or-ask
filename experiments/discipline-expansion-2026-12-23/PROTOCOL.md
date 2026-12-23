# Protocol — discipline expansion validation (frozen 2026-12-23, before run)

## Action commits (robotics/manufacturing)
- SECOM (UCI 179, CC BY 4.0, real semiconductor line, 1,567 entities,
  104 fails): Gaussian NB on sensor features (median impute, variance
  floor), 50/50 stratified split seed 0. Candidates pass/scrap.
  Declared synthetic cost overlay (no public dataset joins scores,
  costs, latency, outcome): escape (pass a fail) 100, false scrap
  (scrap a pass) 10, ask (hold for inspection) 1, stop (quarantine) 3.
  Arms: gate vs always-commit vs always-ask vs random matched
  intervention. Latency arm: ask_latency 30s vs deadline 10s on a
  safety_critical subset -> must route stop, never commit/ask.
  Capacity arm: ask_capacity = 5% of batch.
- AI4I 2020 (UCI 601, synthetic predictive maintenance, labelled as
  such): same NB shape, failure vs no failure, escape 50, false
  alarm 5, ask 1, stop 4. Mechanics only, not field evidence.
- Success criterion pre-stated: gate mean loss < always-commit with
  bootstrap CI excluding 0 on SECOM; if not, report negative.

## Screening (materials)
- Superconductivity (UCI 464): critical temperature regression.
  Ridge regression on standardised features (hand-rolled, zero-dep
  experiment), train/test split seed 0. Test candidates: predictive
  mean = ridge prediction, sd = train residual sd (constant) and a
  heteroscedastic variant sd scaled by distance-to-train-centroid
  quantile. tau = 77K (liquid nitrogen, a real screening threshold).
  Budget 50 tests, test_sd 2K, cost_in_payoff declared grid.
  Strategies voi/mean/ucb/uncertainty/random/no_test, replicated
  over 20 candidate pools (bootstrap resample of test set) for CIs.
- Correlated-candidate simulation (labelled): candidates in families
  sharing a latent offset; greedy VoI independence assumption
  expected to overstate; group cap arm included. Negative expected
  and reported if found.
- Success criterion: voi payoff > random median and > no_test on
  replicated pools; comparison vs mean/ucb reported either way.

## Third door
- Decided after research handoff; protocol addendum before its run.

Data files are downloaded, not redistributed in the repo (data/
excluded from push). Costs/latency overlays are synthetic and
labelled; this validates mechanics and cost sensitivity, not
field efficacy.

## Addendum (after first run, before reporting)
SECOM NB probabilities saturated and mostly wrong (73.6% wrong
commits always-commit); gate asked 1.7% and delta CI included 0.
Revival arm, labelled post-hoc: NB log-joints as logits +
fit_temperature on a calibration slice of train, then same gate.
This tests the calibration dependency, not a tuned SECOM claim.

## Addendum 2 — third door (before its run)
Group-constrained thresholds: AI4I product Type (L/M/H) as real
groups, NB probabilities, ceiling 0.01 wrong commits/case,
calibration = train half, held-out = test half. Compare per-group
vs single threshold worst-group wrong rate, ask rate, loss at
cost 20. Success: worst-group held-out wrong rate lower under
group thresholds without ask rate exploding (>2x single = fail).

## Addendum 3 — referral door (before its run)
ScreeningGate on AI4I failure probabilities (NB, train/test
halves), fn=100 fp=5 ask=1, sensitivity floor 0.95, quality =
synthetic ungradable score (labelled). Compare held-out loss/
sensitivity/ask vs symmetric single-threshold commit/ask at
matched ask rate. Success: floor met held-out, loss <= symmetric.
