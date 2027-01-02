# Reliability: what "asking" is assumed to do, door by door

"Ask" is not one loss model in this library. Each door prices a
different human/test/model on the other side, and the numbers are
**not interchangeable** between doors. This table is the unified
statement; each module docstring names its model and points here.
If your ask behaves differently from the row you are using, the
threshold is priced for someone else's pipeline.

## The models

| Door(s) | Model name | Ask/review/defer loss | Reliability parameter (required, or illustrative 1.0 labelled) |
|---|---|---|---|
| `Gate`, `model_check`, `MissingInfoGate`, `EscalationGate`, `SetGate`, `SequentialGate`, `ShadowGate`, `compare_signals`, `audit_scalar_log`, `expected_loss_queue`, assurance `sensitivity_curves`/`break_even_prices` | **unresolved-wrong** | `price + (1 - p) * cost_ratio` per ask (audit: per-row `ask_cost + (1 - p) * error_cost`). With probability `p` the answer resolves the case; unresolved, the case is booked wrong at full cost — **even if the top pick was right** (no fallback-to-top-pick). Conservative if your system falls back. | `answer_reliability` / `escalate_reliability` required (illustrative fills 1.0, labelled). `evaluate()` ships sensitivity rows at 1.0/0.9/0.8 by default — read them. |
| `ActionGate` | **residual expected commit loss** | `ask_cost + delay + (1 - r) * E[commit loss]` (same for escalate). The human sometimes confirms the wrong action, so a fraction of *this case's* expected commit loss survives — unlike unresolved-wrong, a case that was probably right keeps little residual. | `operator_reliability` / `escalate_reliability` required (illustrative fills 1.0, labelled) per case. |
| Teams inspection (`inspection_band/decisions`, `evaluate_inspection`) | **residual expected commit loss** | `minutes * minute_cost + (1 - r) * (p*escape + (1-p)*scrap)` expected; realised evaluation charges `(1 - r) * wrong` in expectation, labelled, not coin-flipped. | `review_reliability` required (illustrative fills 1.0, labelled). |
| Teams `QueuePolicy` | **covered fraction** | Review covers `r * expected_loss`; selection ranks by expected loss per minute, coverage reported scaled by `r`. | `review_reliability` required (illustrative fills 1.0, labelled). |
| Teams `intervention_budget` | **uplift fraction** | Benefit `p_failure * uplift * failure_cost - minutes * minute_cost`. Intervention prevents the stated fraction of failures. | `uplift` required (illustrative fills 1.0, labelled) (intervention always works) — caller-stated, reported back as `uplift_assumption`; declare yours. |
| Teams `materials_decisions` | **residual test** | `test_cost + (1 - r) * cheaper commit/reject loss`; `test_assumption` in result. Information-creating noisy test → screening. | `test_reliability` required (illustrative fills 1.0, labelled). |
| Screening expert (`compare_ask_vs_test` expert side) | **flip** | Expert reveals the label; wrong with probability `1 - r` and the decision flips: gross `r * option_value - (1 - r) * downside`, net of `expert_cost_payoff`. Different from unresolved-wrong: a wrong expert actively sends you the wrong way. | `expert_reliability`: **omitting raises**; pass explicitly (`1.0` declares perfect) or illustrative mode. |
| Screening test (`value_of_test`, `ScreeningSession`, `select_batch`, …) | **information-creating noisy test** | Test creates a measurement `y = v + noise`, `noise sd = test_sd`; EVSI of deciding on the posterior, net of test cost in payoff units. `test_sd=0` is EVPI, the perfect-test ceiling. | `test_sd` / cost: **omitting raises**; pass explicitly (`0` declares perfect/free) or illustrative mode. |
| `ScreeningGate` referral, `RequirementGate`, `RegressionGate`, `evaluate_pacing`, groups mean loss | **perfect resolution, flat ask cost** | `ask_cost` per ask (pacing/groups: 1), asked case booked resolved — no reliability parameter. If your grader/stakeholder/expert is noisy, inflate `ask_cost` to cover the residual, or use a door with a reliability parameter. | none. |
| `CascadeGate` | **measured-error deferral** | `cheap_cost + defer_cost + latency_price*latency + cost_ratio` if the *expensive model's* pick is wrong. No human; the expensive error is measured from supplied outputs. If no expensive outputs are supplied, deferral would be priced always-correct: `fit()`/`evaluate_cascade` raise unless `illustrative_prices=True`, which labels `expensive_outputs: perfect (assumed)` in fit, decision and evaluation — supply real outputs for a measured claim. | none; `defer_cost` must be declared or illustrative (1.0). |
| Score-free (`BlackBoxSampler`, `calibrate_perturbation`) | **priced resampling** | Extra calls `(n_samples - 1) * call_cost_in_asks` per case, charged commit or ask; `net_delta_l` subtracts it. The gate on top then uses unresolved-wrong for the human ask. | `call_cost_in_asks` and `calibrate_perturbation` `cost_ratio`/`answer_reliability`: **omitting raises**; pass explicitly or illustrative mode. |
| Partial (`triage`, `review_queue`, `flag_cases`) | **no ask priced, except expected-loss ordering** | Ranking/flagging only; `review_queue(order="expected_loss")` ranks by `(1 - top1) * error_cost - ask_cost` (perfect-resolution ask, stated in caveat) with the uncalibrated proxy labelled. No threshold, no ΔL claim. | none; prices required for expected-loss ordering. |
| Anomaly, multisource, assurance certificates | **no ask loss of their own** | Detection/triage/certificates; when they feed a gate, that gate's row above applies. Multisource "reliability weights" are source-accuracy weights, not answer reliability. | — |
| Outer ring `design_ask` | **partition answerer** | question price + `(1 - r * sum of partition bests) * error_cost`; answerer names correct partition w.p. `r`, else uniform wrong partition | per-shape reliability required (illustrative 0.98/0.95/0.92/0.90 labelled) |
| Outer ring `route_to_expert`/`assign_experts` | **expert override** | `price + latency*latency_price + (1 - r) * error_cost`; expert answer replaces the pick | expert reliability required, per group allowed (illustrative 0.95 labelled) |
| Outer ring `correct_later_decision` | **priced correction** | flag + `p_error*(correction + (1-success)*residual_harm)`; ask side unresolved-wrong | correction success required (illustrative 0.9 labelled) |
| Interop priced summaries, staleness priced reports | **perfect resolution, flat ask cost** | Ask costs 1 and fully resolves; stated as `ask_loss_model` in every priced output. | none; `cost_ratio` required or illustrative. |

## No silent prices (0.9.0, breaking)

Every priced door requires its costs explicitly, or
`illustrative_prices=True` (CLI `--illustrative-prices`), which
fills the old defaults and labels them `illustrative_prices` /
`prices_assumed` in every verdict, report and decision. Omitting
prices without the flag raises `ValueError: no silent prices
(<door>): ...`. This replaces the 0.7.0 warn-and-keep behaviour
for screening perfect/free test and score-free free resampling,
and removes the invented defaults everywhere else (cost ratio
20, referral fn/fp/ask 100/5/1, requirements wrong/ask 10/1,
regression symmetric 1/1/1, cascade defer 1, …). Reliability
parameters (`answer_reliability`, `review_reliability`, `uplift`,
test/expert reliability, …) are prices too: omitting them raises,
and illustrative mode fills 1.0 labelled in `prices_assumed`;
`evaluate()` also re-prices at lower reliability. The CLI requires
`--answer-reliability` explicitly (or `--illustrative-prices`). The synthetic `demo`
defaults to illustrative prices and labels them at the top.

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
