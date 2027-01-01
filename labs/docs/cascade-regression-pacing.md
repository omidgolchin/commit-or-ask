# Cascade, selective regression, budget pacing

Three more shapes of the same priced commit decision
(validation: `experiments/ranked-scenarios-2026-12-26/REPORT.md`).

## Defer to a model, not a human (`cascade.py`)
Cheap model commits when sure; expensive model takes the rest.
Deferral is priced compute (`defer_cost`, latency optional), and
the expensive model's measured error stays in the loss -- it is
not a human answer. `CascadeGate.fit` on calibration cases with
both models' scores; `evaluate_cascade` vs always-cheap,
always-expensive and random deferral at the matched rate.
Learning-to-defer models (Madras et al.; Mozannar & Sontag) emit
a deferral score: `from_deferral_scores` adapts it (confidence =
1 - score); training that model is their ground, pricing its
threshold is ours. Adapter tested on documented shapes, not live
installs. Measured: BANKING77 delta -0.33 [-0.59,-0.04], AG News
-0.27 [-0.42,-0.12] vs always-cheap at ~22% deferral; FEVER weak
(defer 0.6%, margin saturation). Cascade pays only when the
expensive model is actually stronger on the deferred slice --
two earlier arms where it was not are documented in the report.

## Selective regression (`regression.py`)
Numeric prediction commits to a plan; over/under-prediction cost
differently. `RegressionGate(ask_cost, over_cost, under_cost,
signal=width|relative_width|tail_risk)`; price door or
`ask_budget` door. Interval construction is your interval
library's job (see interop); width is not P(correct) and
conformal coverage does not transfer to the committed subset.
Measured budget-10% door: concrete strength delta -0.12
[-0.24,-0.04]; superconductivity +0.03 (width anti-ranked loss
there); AI4I null. Since 2026-12-30 the gate checks itself:
calibration Spearman(signal, realised loss) must reach 0.10
(`REGRESSION_MIN_SPEARMAN`) or it abstains -- asks nothing,
delta 0, verdict in `signal_validity` -- instead of spending
asks on an unranked signal. Validation
(`experiments/narrowing-2026-12-30/`): concrete rho 0.25 earned,
delta -0.12; superconductivity rho -0.21 abstained (ungated
+0.03 harmful); AI4I rho -0.02 abstained (ungated null).
`require_valid_signal=False` runs the arm knowingly. When the
gate abstains, `decide()` returns `action="abstain_commit"` with
`abstained=True` and `auto_commit=False` (semantics unchanged:
nothing asked, prediction stands) — a caller branching on
`action == "commit"` cannot silently auto-commit on an unearned
signal. Ask loss model: perfect resolution at flat `ask_cost`;
see [reliability.md](../../docs/reliability.md).
Price door degenerates when ask_cost is cheap vs scaled loss:
declare ask_cost in loss units deliberately.

## Budget pacing (`pacing.py`)
Fixed review budget, uneven arrivals, offline planning (not live
streaming). `pacing_plan(arrivals, budget, equal|proportional)`;
`evaluate_pacing` vs front-loaded greedy and oracle-global upper
bound. Measured on real scored cases with a labelled synthetic
surge overlay: proportional beat front-loaded on BANKING77
(2.83 vs 3.77) and AG News (1.98 vs 2.74), near oracle. The
reserve strategy was removed 2026-12-30: worse than proportional
on both. If later cases really are worse, that is measured
evidence to encode in the arrival forecast, not a default.
