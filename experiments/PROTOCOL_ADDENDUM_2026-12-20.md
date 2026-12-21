# Addendum to sequential protocol (2026-12-20, after first run)

First run violated the frozen matched-rate criterion: achieved test
ask rates 0.141 (allocated) vs 0.115 (independent), difference
0.026 > 0.01, so no allocated-beats-independent claim was licensed.
Cause: Lagrangian threshold fitting (common shadow price) cannot hit
some ask budgets -- empirical marginal benefit is non-monotone, so
the independent policy calibrated at 0.118 against a 0.15 budget.
The contamination-0 control showed the same artefact (allocated
"advantage" -1.26 driven by asking more), which is what the control
was for.

Change, disclosed: budget fitting is now quantile-based. Independent
threshold = budget quantile of confidence. Allocated threshold =
budget quantile of confidence / (1 + propagation*steps_remaining),
scaled back per remaining-steps bucket. Both meet the budget on
calibration by construction. Oracle per-episode budget rounding
fixed (round-half-up; banker's rounding gave 0 asks at budget 0.10).

Everything else in the frozen protocol is unchanged: estimand,
testbed, seeds, parameters, power, interpretation rules. The first
run's numbers are retained in sequential_results_v1.json for the
record and are not claimed.
