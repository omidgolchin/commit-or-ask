# EscalationGate dominated tier — verification and redesign (2026-12-22)

## Verdict

The domination claim is **proved, not just observed**: uncapped, one
tier is unreachable at every confidence for every dataset, price and
reliability. The redesign chosen by evidence is a **capacity on the
cheaper tier** (`ask_capacity` / `escalate_capacity`), not
confidence-band reliability and not deprecation. With a binding
capacity all three actions fire and held-out loss beats every
capacity-respecting two-action alternative in all scenarios tested
(paired mean advantage 0.20–0.55 ask-units/case; 2.14 in the
symmetric cheap-escalate scenario). Defaults are unchanged
(capacities `None`): uncapped behaviour, including the
dominated-tier warning, is preserved.

## The maths

Effective tier prices: `A = ask_price + (1-answer_reliability)*C`,
`E = escalate_price + (1-escalate_reliability)*C`, `C = cost_ratio`.
For thresholds `t_e <= t_a`, with `n_e` = cases below `t_e`,
`n_a` = cases below `t_a`, empirical mean loss is

    [ E*n_e + A*(n_a - n_e) + C*wrong_above(t_a) ] / n
      = [ A*n_a + (E-A)*n_e + C*wrong_above(t_a) ] / n.

The commit boundary (`t_a`) and the ask/escalate split (`n_e`)
separate. If `E >= A`, loss is minimised at the smallest feasible
`n_e`, i.e. 0 uncapped: escalate never fires. If `E < A`, at the
largest feasible `n_e = n_a`: ask never fires. So the middle tier
is dominated whenever ask is the expensive tier, and escalate is
dominated whenever ask is cheaper-or-equal — for *any* confidence
distribution, because neither tier loss depends on confidence.
Numerical confirmation: 144 price/reliability configurations
(ask/escalate price in {0.5,1,3,8}, reliabilities in
{1.0,0.9,0.7} x {1.0,0.99,0.8}), dominated-tier calibration rate
exactly 0 in 144/144 (`escalation_capacity.py`, results in
`escalation_capacity.jsonl`).

A capacity breaks the separation exactly where it binds: with
`n_ask = n_a - n_e <= cap*n` and `A < E`, choosing `n_a > cap*n`
forces `n_e >= n_a - cap*n > 0`. The marginal ask beyond capacity
effectively costs the escalate price — the tier loss stops being
constant at the capacity boundary, which is the non-constant-loss
ingredient the model was missing. Which non-commits ask vs escalate
does not change expected loss under constant tier prices (only the
counts do); the gate escalates the lowest-confidence band and asks
the next, a loss-neutral ordering that puts the hardest cases with
the expensive tier. That ordering is a convention, stated in the
docstring, not a loss-derived claim.

The same separability makes exact fitting O(n log n): sweep the
commit-boundary prefix `n_a`, take `n_e` at the feasible endpoint
(smallest if `E >= A`, largest if `E < A`, bisect over tied-group
prefix counts). This replaces the 41-point quantile grid, which
could miss a capacity by up to a grid step (2.5 points) and put the
dominated threshold at -inf only by construction; the exact search
canonicalises empty bands to ±inf so a dominated tier cannot fire
on out-of-calibration-range confidences (a regression the first
exact version introduced and a test caught: escalate rate 0.002 on
test at escalate_price=1000). Exactness is pinned by brute-force
comparison over all threshold pairs on tied-confidence cases with
random prices/reliabilities/capacities (300 trials in verification,
60 in the shipped test).

## Why capacity, not band reliability or deprecation (admission gate)

Full entry: `docs/admission-gate.md` section E. Summary:
confidence-band reliability (ask resolves easy cases, not hard
ones) also breaks domination mathematically, but logged scores
contain no ask outcomes, so band reliabilities would be invented
inputs the user cannot estimate from the data the library takes —
rejected. Deprecating the tier was rejected because the capacity
constraint is real and common (cheap reviewers / cheap strong
model with limited throughput, expensive fallback for overflow),
is a number operations already knows (share of cases), and the
library already has the concept (ask_budget, triage limit).
Stranger/no-study-numbers/removal/source tests are in the
admission-gate entry. Complexity: two optional parameters,
default off; warnings when a capacity is on the expensive tier
(rescues nothing), does not bind on calibration, or neither tier
is used — the gate never silently pretends three actions happened.

## Evidence (synthetic, labelled)

`escalation_capacity.py`: mixture-difficulty synthetic logs
(candidate count 4–12, 5% unknown gold), 8 seeds, 8,000
calibration + 8,000 test cases per seed, cost_ratio=20. Loss in
ask-units/case on held-out data, mean over seeds. "Best two-action"
is chosen per seed among capacity-respecting rivals
(always-commit, ask-only capped, escalate-only), so the paired
difference is conservative for the three-action gate.

| scenario | three-action loss | ask/escalate rates | best two-action | paired diff (mean ± SE) |
|---|---|---|---|---|
| ask cap 10%, esc price 5 | 2.752 | 0.101 / 0.419 | escalate-only 3.155 | -0.403 ± 0.009 |
| ask cap 5%, esc price 5 | 2.955 | 0.050 / 0.470 | escalate-only 3.155 | -0.200 ± 0.007 |
| ask cap 20%, esc price 3 | 1.652 | 0.201 / 0.389 | escalate-only 2.053 | -0.401 ± 0.004 |
| ask cap 10%, esc price 10 | 4.366 | 0.099 / 0.226 | ask-only capped 4.911 | -0.545 ± 0.025 |
| ask cap 10%, ask rel 0.9, esc rel 0.99 | 3.044 | 0.100 / 0.414 | escalate-only 3.264 | -0.220 ± 0.005 |
| cap 10% on expensive tier (ask 5, esc 1) | 0.781 (= escalate-only) | 0.000 / 0.711 | escalate-only 0.781 | 0.000 (no rescue, warned) |
| escalate cap 10%, esc cheap (ask 5, esc 1) | 2.768 | 0.423 / 0.097 | escalate-only capped 4.911 | -2.143 ± 0.040 |

Reference, not a competitor: uncapped ask-only loss 0.781 at ask
rate 0.711 — it violates the 10% capacity sevenfold, which is the
whole point. Always-commit loss 6.217. Note the synthetic system
is hard (71% ask rate uncapped at these prices); the numbers
demonstrate the mechanism under stated prices, they estimate
nothing about a real deployment. Ask rates on test slightly exceed
the calibration cap in some scenarios (0.101 vs 0.10): capacities
bind on calibration, like the budget door, and `evaluate()`
reports `capacity_exceeded` rather than hiding drift.

## What changed in code/docs

- `EscalationGate(..., ask_capacity=None, escalate_capacity=None)`
  (after `top_k`, positional compatibility kept); validated to
  [0,1], changing them invalidates fitted thresholds.
- `dominated_tier` is None when the cheaper tier is capped below
  1; `capacity_binding` (counterfactual: removing that cap would
  route more than the capacity to the tier — correct under tied
  confidences, where the fitted rate undershoots the cap);
  `evaluate()` adds capacities + `capacity_exceeded`.
- Exact constrained threshold search (above); fit warnings:
  `escalation_tier_dominated`, `escalation_capacity_not_binding`,
  `escalation_tiers_unused`.
- README, `docs/api.md`, `docs/usage.md`, admission-gate entry E,
  CHANGELOG. Tests: `tests/test_verification_fixes.py`
  (domination sweep incl. out-of-range decide, binding/symmetric/
  no-rescue/non-binding capacities, validation/invalidation,
  brute-force exactness, held-out beats two-action rivals).

## Limits

Capacities are shares of calibration cases, not absolute counts:
volume or mix shift can exceed them (reported, not prevented).
If escalate reliability truly varies with difficulty, the model
is still misspecified — capacity does not express that, by design
(unidentifiable from logged scores). The escalate-lowest ordering
is loss-neutral under the model; if the expensive tier is worse
on the hardest cases in reality, the model cannot see it.
