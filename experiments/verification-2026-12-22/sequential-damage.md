# Sequential damage weighting — verification (2026-12-22)

Protocol frozen before runs: `PROTOCOL.md` in this directory.
Scripts: `run_sequential_ablation.py` (synthetic),
`run_hotpot_ablation.py` (HotpotQA, needs the sequential-three
venv for pyarrow). Results: `sequential_results.json`,
`hotpot_results.json`. $0/CPU. Sign: loss difference in
ask-units/episode, negative is good. Primary contrast everywhere:
`err*(1+damage)` (library `estimated`) − `err-only`, identical
budget-quantile construction, identical calibration episodes,
paired test episodes, cluster bootstrap over episodes.
Materiality pre-stated: ≥0.01 ask-units/step with CI excluding 0.

## Verdict

**The damage term adds real value beyond error-rate weighting
where contamination is strong — and has not been shown to add
value on real data.** Keep the term, with the condition map
below stated wherever the policy is described, and with the
err-only ablation exposed as `policy="estimated_error"` (added
in this verification; previously the ablation required private
internals) so users can run the same contrast on their own
calibration episodes (`estimated_vs_estimated_error` in
`evaluate_sequential` / `compare_policies_simulated`).

Three facts must travel together:

1. Synthetic dose-response is monotone and material from
   contamination 0.6 up (table below), negligible at 0.
2. Even where damage helps, `estimated` still loses to the
   independent gate on the library simulator (damage only
   partly offsets error-rate weighting's late tilt; see
   Mechanism). "Damage helps vs err-only" ≠ "estimated is the
   right policy there" — position-allocated still wins that
   testbed (prior result, docs/sequential.md).
3. On the one feasible real multi-step testbed (HotpotQA),
   err-only was point-better at every budget and the damage
   contrast is inconclusive-to-slightly-harmful. What carried
   the HotpotQA estimated win was error-rate weighting alone.

## S1 — library simulator dose-response (primary)

5 steps, difficulty 1.0, budget 0.15, cost 20, matched
calibration contamination, 5 seed pairs × (cal 3,000 / test
6,000 episodes). Achieved ask-rate differences ≤0.1pp in every
cell (matched).

| contamination | measured damage (early→last) | damage − err-only [95% CI] | err-only − independent | err+damage − independent |
|---|---|---|---|---|
| 0 | 0.01, 0.02, 0.00, 0.02, 0 | +0.006 [−0.007, +0.019] | +0.007 | +0.013 |
| 0.3 | 0.08, 0.08, 0.07, 0.10, 0 | −0.020 [−0.047, +0.005] | +0.081 | +0.061 |
| 0.6 | 0.16, 0.16, 0.17, 0.21, 0 | −0.056 [−0.095, −0.017] | +0.184 | +0.129 |
| 1.0 | 0.25, 0.28, 0.31, 0.35, 0 | −0.115 [−0.171, −0.058] | +0.488 | +0.373 |
| 1.5 | 0.36, 0.41, 0.44, 0.47, 0 | −0.157 [−0.232, −0.085] | +0.706 | +0.549 |
| 2.0 | 0.45, 0.50, 0.52, 0.55, 0 | −0.207 [−0.286, −0.128] | +0.801 | +0.594 |

At contamination 1.0 all five replicates were negative
(−0.09…−0.16); at 2.0, four of five. At 0 the contrast is
negligible by the pre-stated SESOI (CI inside ±0.05): the term
does not invent value when there is no contamination, beyond
estimation noise in floored-at-zero damage (~0.01).

Mechanism: only relative weights matter, and measured damage is
near-flat across non-last buckets, so most of the term's action
is boosting every non-last bucket against the last (damage ≡ 0
there). That is exactly the correction err-only needs on this
testbed: calibration error rates rise downstream
(0.32→0.69 at c=1.0) because always-commit logs accumulate
contamination, so err-only tilts asks late (last/first weight
ratio 2.1), while the downstream cost of an error is early.
`(1+damage)` cuts that ratio to ~1.7 — a partial correction,
capped because damage measures only the next step and
`1+damage ≤ 2` regardless of how many steps remain. Hence
estimated still loses to independent here, and to allocated
(weights tilt early without bound in steps remaining).

## S2 — designed heterogeneous damage (best case)

Contamination increment per wrong commit ∝ steps remaining
(early errors poison much more), same sizes/seeds. Damage −
err-only: c=0.5 −0.039 [−0.071, −0.008]; c=1 −0.135
[−0.184, −0.085]; c=2 −0.174 [−0.247, −0.100]; c=3 −0.306
[−0.393, −0.217]. (c=0 cell is identical to S1 c=0 by
construction — same latent draws, not an independent
replication.) When damage genuinely varies by position, the
term captures more of it; measured damage then declines by
position as designed (0.25→0.18 at c=1, vs rising in S1).

## S3 — confounded difficulty, no causal damage (boundary)

Shared per-episode difficulty shift, contamination 0. Measured
damage is then purely associational (hard episodes fail
repeatedly): 0.05 / 0.16 / 0.29 at shift sd 0.5 / 1.0 / 1.5.
Damage − err-only: −0.003 [−0.021, +0.015], −0.008
[−0.038, +0.023], **+0.036 [−0.001, +0.075]** respectively.
Flat spurious damage mostly cancels (only the last-bucket
contrast acts), but at strong confounding the term point-hurts
and the CI does not exclude material harm. Damage estimated
from logs is not causal damage; where episode difficulty varies
a lot and steps do not actually poison each other, the term can
tilt asks away from the last step for no reason. This caveat is
now in the module docstring and docs/sequential.md.

## S4 — sensitivities at contamination 1.0 (3 seed pairs)

All material-negative, ask-rate diffs ≤0.1pp: 2 steps −0.047
[−0.092, −0.004]; 10 steps −0.179 [−0.292, −0.063];
difficulty 0.7 −0.086 [−0.149, −0.025]; difficulty 1.4 −0.102
[−0.180, −0.026]; budget 0.05 −0.062 [−0.109, −0.018];
budget 0.25 −0.157 [−0.249, −0.065]. The value is not an
artefact of one episode length, difficulty, or budget. Note
10 steps: damage still helps vs err-only while estimated loses
badly to independent (+1.41) — the next-step-only cap binds
harder as episodes lengthen.

## R1 — HotpotQA real multi-step (TF-IDF, interactive)

Original split (cal 3,702 / test 3,703), oracle ask answer,
flat wrong-hop cost 20 (experiment loss model, disclosed in
docs/sequential.md). Calibration err [0.158, 0.515] by hop,
measured damage 0.084 — so the damage factor tilts hop-1
weight by only 1.084× against a 3.3× error-rate ratio.

| budget | err-only − independent | err+damage − independent | damage − err-only [95% CI] | ask diff |
|---|---|---|---|---|
| 0.15 | −0.324 [−0.488, −0.156] | −0.312 [−0.476, −0.145] | +0.012 [−0.019, +0.044] | +0.07pp |
| 0.10 | −0.178 [−0.314, −0.043] | −0.161 [−0.291, −0.025] | +0.017 [−0.019, +0.053] | +0.04pp |
| 0.25 | −0.529 [−0.729, −0.322] | −0.489 [−0.680, −0.287] | +0.040 [−0.013, +0.092] | +0.11pp |

Prior headline numbers reproduce (estimated −0.312, position
+0.093). The ablation the prior reports could not run: the
damage term added nothing here — point-harmful at all three
budgets, growing with budget, CIs include 0 and (at 0.15) do
not exclude the 0.02 SESOI in either direction, so
"inconclusive, no demonstrated value", not "proven harmful".
Asking hop 1 more takes budget from hop 2, where the errors
are; the measured downstream benefit (0.084) is too small to
pay for that trade at these prices. No other real multi-step
source is locally feasible at $0 (single-decision sources;
tau-bench has no per-step scores and asking cannot be
replayed — experiments/taubench/FEASIBILITY_2026-12-21.md).

## Where/when — condition map for the damage term

- **Helps**: strong causal contamination (measured damage
  ≳0.15), especially when damage varies by position or the
  last step would otherwise absorb the budget. Dose-response
  monotone; robust across length/difficulty/budget in S4.
- **Does ~nothing**: no/weak contamination (damage ≲0.05);
  flat damage across buckets (cancels except vs last step);
  small damage next to a large error-rate ratio (HotpotQA).
- **Can hurt**: strong episode-difficulty confounding with no
  causal poisoning (associational damage); real setting where
  later-step errors dominate and early asks starve them.
- **Never sufficient alone**: next-step-only, capped at 2×,
  floored at 0 (upward noise bias in small buckets), estimated
  from contaminated always-commit logs. Where damage compounds
  by position over many steps, position allocation's unbounded
  early tilt beats it (simulator).

## Code/doc fixes applied locally (not pushed)

- `policy="estimated_error"` added (fit/threshold/decide_step/
  evaluate_sequential/simulate_policy/
  compare_policies_simulated), with
  `estimated_error_weights`/`estimated_error_thresholds`,
  fit_info rate, and `estimated_vs_estimated_error` +
  `estimated_error_vs_independent` contrasts. Default policy
  unchanged (`estimated`): evidence is mixed by setting, and
  the ablation is now one argument away.
- Module docstring: damage is associational, not causal;
  ablation guidance. docs/sequential.md, README, docs/usage.md
  condition map updated with these numbers.
- Tests: err-only weights/thresholds hand-checked, contrasts
  present, invalidation clears ablation; policy-set assertion
  updated. Full suite after these changes: 132 passed
  (concurrent verification areas included).

## Limits

Synthetic regimes are the library's own simulator plus two
designed variants — they show the term works when its
assumptions hold, not that real systems contaminate like this.
One real testbed, 2 hops, TF-IDF, oracle answers. Calibration
always matched to test regime; mismatched-calibration damage
(e.g. logs from a different contamination level) untested.
Reliability <1 untested for the ablation. Power: S1 pooled
30,000 test episodes/cell; HotpotQA paired SD ≈1.0, so
effects below ~0.05/episode are not resolvable there.
