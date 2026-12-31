# Reliability: what "asking" is assumed to do, door by door

"Ask" is not one loss model in this library. Each door prices a
different human/test/model on the other side, and the numbers are
**not interchangeable** between doors. This table is the unified
statement; each module docstring names its model and points here.
If your ask behaves differently from the row you are using, the
threshold is priced for someone else's pipeline.

## The models

| Door(s) | Model name | Ask/review/defer loss | Reliability parameter (default) |
|---|---|---|---|
| `Gate`, `EscalationGate`, `SetGate`, `SequentialGate`, `ShadowGate`, `compare_signals`, `audit_scalar_log`, `expected_loss_queue`, assurance `sensitivity_curves`/`break_even_prices` | **unresolved-wrong** | `price + (1 - p) * cost_ratio` per ask (audit: per-row `ask_cost + (1 - p) * error_cost`). With probability `p` the answer resolves the case; unresolved, the case is booked wrong at full cost — **even if the top pick was right** (no fallback-to-top-pick). Conservative if your system falls back. | `answer_reliability` / `escalate_reliability` = 1.0. `evaluate()` ships sensitivity rows at 1.0/0.9/0.8 by default — read them. |
| `ActionGate` | **residual expected commit loss** | `ask_cost + delay + (1 - r) * E[commit loss]` (same for escalate). The human sometimes confirms the wrong action, so a fraction of *this case's* expected commit loss survives — unlike unresolved-wrong, a case that was probably right keeps little residual. | `operator_reliability` / `escalate_reliability` = 1.0 per case. |
| Teams inspection (`inspection_band/decisions`, `evaluate_inspection`) | **residual expected commit loss** | `minutes * minute_cost + (1 - r) * (p*escape + (1-p)*scrap)` expected; realised evaluation charges `(1 - r) * wrong` in expectation, labelled, not coin-flipped. | `review_reliability` = 1.0. |
| Teams `QueuePolicy` | **covered fraction** | Review covers `r * expected_loss`; selection ranks by expected loss per minute, coverage reported scaled by `r`. | `review_reliability` = 1.0. |
| Teams `intervention_budget` | **uplift fraction** | Benefit `p_failure * uplift * failure_cost - minutes * minute_cost`. Intervention prevents the stated fraction of failures. | `uplift` = 1.0 (intervention always works) — caller-stated, reported back as `uplift_assumption`; declare yours. |
| Teams `materials_decisions` | **perfect test, declared** | `test_cost` flat; test assumed to reveal pass/fail exactly (`test_assumption` in result). Noisy test → screening, not here. | none — assumption stated in result. |
| Screening expert (`compare_ask_vs_test` expert side) | **flip** | Expert reveals the label; wrong with probability `1 - r` and the decision flips: gross `r * option_value - (1 - r) * downside`, net of `expert_cost_payoff`. Different from unresolved-wrong: a wrong expert actively sends you the wrong way. | `expert_reliability`: **omitting warns** (perfect expert assumed); pass explicitly, `1.0` declares it. |
| Screening test (`value_of_test`, `ScreeningSession`, `select_batch`, …) | **information-creating noisy test** | Test creates a measurement `y = v + noise`, `noise sd = test_sd`; EVSI of deciding on the posterior, net of test cost in payoff units. `test_sd=0` is EVPI, the perfect-test ceiling. | `test_sd` / cost: **omitting warns** (perfect/free test assumed, old values kept); pass explicitly, `0` declares it. |
| `ScreeningGate` referral, `RequirementGate`, `RegressionGate`, `evaluate_pacing`, groups mean loss | **perfect resolution, flat ask cost** | `ask_cost` per ask (pacing/groups: 1), asked case booked resolved — no reliability parameter. If your grader/stakeholder/expert is noisy, inflate `ask_cost` to cover the residual, or use a door with a reliability parameter. | none. |
| `CascadeGate` | **measured-error deferral** | `cheap_cost + defer_cost + latency_price*latency + cost_ratio` if the *expensive model's* pick is wrong. No human; the expensive error is measured from supplied outputs. If no expensive outputs are supplied, deferral is priced always-correct and `fit()` warns — supply them. | none; `defer_cost` = 1.0 (one ask unit) unless declared. |
| Score-free (`BlackBoxSampler`, `calibrate_perturbation`) | **priced resampling** | Extra calls `(n_samples - 1) * call_cost_in_asks` per case, charged commit or ask; `net_delta_l` subtracts it. The gate on top then uses unresolved-wrong for the human ask. | `call_cost_in_asks`: **omitting warns** (free resampling, gross figures); pass explicitly, `0` declares gross-only. |
| Partial (`triage`, `review_queue`, `flag_cases`) | **no ask priced** | Ranking/flagging only; `review_queue(order="expected_loss")` ranks by `(1 - top1) * error_cost - ask_cost` with the uncalibrated proxy labelled. No threshold, no ΔL claim. | none. |
| Anomaly, multisource, staleness, interop, assurance certificates | **no ask loss of their own** | Detection/triage/adapters/certificates; when they feed a gate, that gate's row above applies. Multisource "reliability weights" are source-accuracy weights, not answer reliability. | — |

## Defaults that warn (0.7.0)

Perfect/free assumptions used to be silent defaults in screening
and score-free. They are now sentinel defaults: omitting the
parameter keeps the old value (non-breaking) but warns loudly
naming the assumption; passing `0` / `1.0` explicitly declares it
and does not warn. Requiring the parameter outright was rejected
as a breaking change for a documentation-grade hazard — the
warning plus this table is the fix, stated plainly.

Other doors keep `reliability=1.0` defaults without a warning
because their results already report the assumption and
`evaluate()` re-prices at lower reliability by default; the
hazard there is reading the headline without the sensitivity
rows.

## Choosing

- Human answer, unresolved = case lost: unresolved-wrong doors.
- Human confirms/overrides an action: residual-expected-loss.
- Expert can actively mislead: flip (screening expert) — or
  unresolved-wrong as the conservative approximation.
- Test creates the measurement: screening test with your real
  `test_sd` and cost. Never read EVPI as EVSI.
- Bigger model instead of a human: cascade, with its measured
  error supplied.
- No reliability parameter on your door: your `ask_cost` must
  already contain the residual, or you are pricing a perfect
  human.
