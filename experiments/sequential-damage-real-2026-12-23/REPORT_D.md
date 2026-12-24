# Arm D — confirmation: adj_cum / adj_cum_se on real 3–4 hops + fresh-seed simulator (2026-12-23)

Protocol frozen before runs: `PROTOCOL_D.md` (adoption rule D1–D6,
form choice F1–F3, opt-in/reject rules pre-stated there). Scripts
`run_d_musique.py`, `run_d_sim.py`, `verify_d.py`; results
`results_d_musique.json`, `results_d_sim.json`,
`per_episode_primary_d.json`, console logs `run_d_*_output.txt`.
$0/CPU, no `src/`/`docs/` edits, nothing pushed. Sign: loss
difference in ask-units/episode, negative is good. MuSiQue primary
V1 budget 0.15, matched ask, paired episodes, cluster bootstrap
5,000; simulator budget 0.15, fresh seed_offset 20000, bootstrap
2,000. **Pilot label (pre-stated):** MuSiQue cannot resolve the
0.01/step materiality SESOI (≈0.032/episode); see Power.

## Verdict

**`adj_cum` passes all six frozen default-gate criteria —
recommend replacing `current` as the src default damage estimator**
(implementation is a separate approved step, not done here).
**`adj_cum_se` fails the gate (D1 and D4) and is rejected even as
opt-in under the frozen rule.** The honest claim is narrow, exactly
as pre-stated: adj_cum is no worse than current point-wise on real
3–4 hops at pilot precision (primary adj_cum − current **+0.006
[−0.028, +0.041]**), keeps a large simulator gain under strong
contamination (fresh seeds c=1: adj_cum − err-only **−0.573** vs
current −0.112; c=2: −0.708 vs −0.215), and is no worse
confounded/small-calibration. It is **not** shown to help on real
data: adj_cum − err-only on MuSiQue primary is **+0.046
[−0.055, +0.141]**, point-harmful and above the 0.032 SESOI, so
the "point-harmful vs err-only on real data, benefit unproven
there" wording and the `estimated_error` ablation must stay.
adj_cum_se retains the simulator gain (c=1 −0.563, se − adj_cum
+0.010 [−0.014, +0.034]) and has the cleanest small-calibration
bias (pooled D_small_c0 ≈ 0.000), but on MuSiQue primary it is
worse than both err-only (+0.079 [−0.008, +0.164]) and current
(+0.040, failing D1's ≤+0.02), and its pooled confounded harm
(+0.028) exceeds D4's ≤+0.025. The D4 miss is by 0.003 on a
two-batch pool; the rule was frozen and is applied as written —
overriding it for the SE guard would be a new maintainer decision,
with the trade-off priced below.

Gate-by-gate (values; thresholds in PROTOCOL_D):

| gate | adj_cum | adj_cum_se |
|---|---|---|
| D1 MuSiQue primary X−current ≤ +0.02, ask ≤0.5pp | **pass** +0.006, ask −0.01pp | **fail** +0.040, ask −0.06pp |
| D2 sensitivities X−current ≤ +0.05 each | **pass** +0.010 / +0.022 / +0.044 (V2) | pass +0.010 / −0.063 / +0.043 |
| D3 sim c=1,2 retain ≥80% adj_cum gain, beat current | **pass** −0.573 / −0.708 vs err | pass −0.563 / −0.713 (98% / 101%) |
| D4 confounded fresh ≤ +0.04, pooled ≤ +0.025 | **pass** +0.027, pooled +0.018 | **fail** +0.033, pooled +0.028 |
| D5 sim c=0 \|X−err\| ≤ 0.02 | **pass** +0.005 | pass +0.010 |
| D6 mixed X−current ≤ +0.03 | **pass** −0.538 | pass −0.551 |
| **outcome** | **default** | **reject (fails D1, D4)** |

Form choice F1–F3 is moot (only one candidate passes); for the
record F1 pass, F2 pass, F3 fail (se−current exceeds
adj_cum−current by 0.034 > 0.02 margin).

## MuSiQue arm (Arm A construction, same split)

Data hashes match `results_a.json` exactly (no re-download);
primary 6,727 (3-hop 5,147, 4-hop 1,580), cal 3,363 / test 3,364,
mean steps 3.235. Replication check exact: current − err-only
+0.0398, identical to Arm A (CI differs in the third decimal,
bootstrap seed only). Estimator `current` damage equals Arm A
damage by bucket (asserted in script). Same episodes/split as Arm
A — a frozen-estimator confirmation, not an independent-population
replication.

Calibration (V1; err by r=0..3: 0.774 / 0.653 / 0.389 / 0.303;
bucket counts 3,363 / 3,363 / 3,363 / 790):

| damage by r | r=1 | r=2 | r=3 |
|---|---|---|---|
| current | 0.091 | 0.127 | 0.116 |
| adj_cum | 0.088 | 0.101 | 0.097 |
| adj_cum_se | 0.072 | 0.069 | 0.000 |

Cumulative summation did **not** raise early-bucket damage on real
data: difficulty adjustment plus weak adjusted excess at lags ≥2
more than offsets summing lags, so adj_cum damage sits slightly
*below* current in every bucket, and the SE guard zeroes r=3
(only 790 calibration pairs, three SEs subtracted). Descriptive
per-lag decomposition of the V1 calibration log (no test outcomes):
adjusted excess at lag 1 is 0.088/0.105/0.099 for r=1/2/3, but at
lag 2 it is −0.005 (r=2) and −0.013 (r=3), lag 3 +0.011 — on this
testbed a wrong hop predicts the *next* hop's failure, not failures
two-plus hops later (unadjusted lag ≥2 excess is also ≤0 except
lag 3). The cumulative mechanism the simulator rewards is simply
absent beyond one lag in MuSiQue calibration. MuSiQue
therefore tests the estimator as applied to a calibration where
all damage estimates are ≈0.1 — it does not exercise the large
cumulative multipliers (≈1.1 at r=4) that drive the simulator
gain. V2 chain-only damage: current 0.149/0.166/0.123, adj_cum
0.148/0.128/0.004, adj_cum_se 0.133/0.098/0.000 (r=1/2/3).

Primary cell (V1, budget 0.15; losses/episode, ask rates matched
within 0.12pp for every damage contrast, no matched-ask failure):

| arm | loss | ask rate | asks/ep by r=0/1/2/3 |
|---|---|---|---|
| never_ask | 38.24 | 0 | — |
| independent | 31.39 | 0.155 | 0.199/0.149/0.124/0.031 |
| err_only | 30.95 | 0.158 | 0.252/0.160/0.086/0.015 |
| current | 30.99 | 0.158 | 0.240/0.164/0.091/0.015 |
| adj_cum | 30.99 | 0.158 | 0.241/0.165/0.089/0.015 |
| adj_cum_se | 31.03 | 0.157 | 0.243/0.164/0.088/0.014 |

Contrasts (primary + sensitivities; ask-rate diffs in pp):

| contrast | V1 0.15 (primary) | V1 0.10 | V1 0.25 | V2 0.15 |
|---|---|---|---|---|
| adj_cum − err_only | +0.046 [−.055,+.141], −0.06pp | +0.012 [−.057,+.075] | +0.111 [+.002,+.218] | +0.006 [−.101,+.112] |
| adj_cum_se − err_only | +0.079 [−.008,+.164], −0.12pp | +0.012 [−.040,+.064] | +0.026 [−.073,+.118] | +0.005 [−.097,+.102] |
| adj_cum − current | +0.006 [−.028,+.041], −0.01pp | +0.010 [−.002,+.034] | +0.022 [−.018,+.068] | +0.044 [−.025,+.131] |
| adj_cum_se − current | +0.040 [−.024,+.108], −0.06pp | +0.010 [−.030,+.060] | −0.063 [−.128,+.005] | +0.043 [−.028,+.130] |
| adj_cum_se − adj_cum | +0.034 [−.022,+.099] | 0.000 [−.034,+.046] | −0.085 [−.139,−.036] | −0.001 [−.029,+.028] |
| current − err_only | +0.040 [−.068,+.138] | +0.002 [−.070,+.068] | +0.088 [−.026,+.200] | −0.038 [−.171,+.088] |

Reading: every damage arm is point-harmful vs err-only in the
primary cell, adj_cum least-but-one; at budget 0.25 adj_cum's harm
CI excludes 0 (+0.111), the same high-budget pattern as HotpotQA
and current here — adjustment/cumulation does not fix it, and the
condition map must keep saying so. adj_cum_se is best at 0.25 and
worst at the primary budget; sign flips across budgets are seed/
path noise at this precision, not a budget interaction claim.
4-hop-only subset (n=790, descriptive): adj_cum − err-only −0.071
[−0.291, +0.120], adj_cum_se − err-only +0.075 [−0.142, +0.270],
adj_cum − current −0.001 [−0.004, 0.000] (near-identical policies
on 4-hop episodes), adj_cum_se − current +0.144 [−0.004, +0.322].
Context: err_only − independent −0.442 [−0.653, −0.226] primary —
error-rate weighting still carries the win over independent.

## Power / MDE (MuSiQue, pre-stated formula, observed paired SD)

SESOI 0.032/episode (0.01/step). Primary cell:

| contrast | paired SD | MDE80/ep | MDE80/step | n_test for SESOI |
|---|---|---|---|---|
| adj_cum − err_only | 2.87 | 0.139 | 0.043 | ≈61,700 |
| adj_cum_se − err_only | 2.55 | 0.123 | 0.038 | ≈48,700 |
| adj_cum − current | 1.00 | 0.048 | 0.015 | ≈7,400 |
| adj_cum_se − current | 1.96 | 0.095 | 0.029 | ≈28,800 |
| adj_cum_se − adj_cum | 1.75 | 0.085 | 0.026 | ≈23,000 |

Pilot, as labelled: vs err-only the arm resolves only effects
≳4× SESOI; even adj_cum vs current (the tightest contrast, arms
nearly identical here) has MDE80 1.5× SESOI. "No worse than
current" is a point-estimate statement inside a ±0.04 CI, not
material non-inferiority. Resolving SESOI vs err-only needs
≈15–18× this test set — no feasible $0 real multi-hop pool
(REPORT_A's resolvability bound stands).

## Simulator arm (fresh seeds, offset 20000)

Arm − err-only [95% CI], 30,000 test episodes/cell (60,000 for
D_small), ask-rate diffs ≤0.16pp except mixed (flagged below):

| cell | current | adj_cum | adj_cum_se | se − adj_cum |
|---|---|---|---|---|
| c=0 | +0.010 [−.001,+.021] | +0.005 [−.013,+.023] | +0.010 [0.000,+.020] | +0.005 [−.010,+.021] |
| c=1 | −0.112 [−.170,−.052] | **−0.573 [−.685,−.466]** | −0.563 [−.672,−.456] | +0.010 [−.014,+.034] |
| c=2 | −0.215 [−.296,−.138] | **−0.708 [−.844,−.577]** | −0.713 [−.842,−.587] | −0.005 [−.022,+.013] |
| confounded σ=1.5 | +0.018 [−.020,+.055] | +0.027 [−.041,+.097] | +0.033 [−.034,+.101] | +0.007 [−.007,+.020] |
| mixed c=1, σ=1 | −0.223 [−.291,−.152] | −0.761 [−.880,−.643] | −0.774 [−.894,−.668] | −0.013 [−.029,+.004] |
| D_small c=0 (cal 250) | −0.024 [−.039,−.009] | −0.003 [−.023,+.016] | +0.001 [−.003,+.006] | +0.005 [−.013,+.022] |
| D_small c=1 (cal 250) | −0.023 [−.065,+.022] | −0.551 [−.626,−.474] | −0.403 [−.474,−.331] | +0.148 [+.118,+.179] |

Strong contamination replicates on fresh seeds at full size:
adj_cum keeps ~5.1×/3.3× current's gain at c=1/c=2, beats
independent at c=1 (+0.000 vs current +0.462 vs independent) and
in mixed (−0.283), still loses to independent at c=2 (+0.157) —
the err factor's late tilt remains, as in REPORT_C. Mean adj_cum
damage at c=1 is 1.09/0.85/0.58/0.29 by r=4..1 (adj_cum_se
1.02/0.80/0.55/0.27). Mixed-cell ask-rate diffs vs err-only are
+0.21pp (adj_cum) and +0.24pp (adj_cum_se), just over the 0.2pp
matched-ask flag; ≈0.01 extra asks/episode cannot explain a
−0.76 gain, but the flag is reported, not waived. All other cells
matched within 0.16pp.

Confounded harm, pooled across seed batches (pre-stated equal
weight; adj_cum_se has two batches, it did not exist at offset 0):
current +0.021 (batches +0.036/+0.010/+0.018), adj_cum +0.018
(+0.011/+0.016/+0.027), adj_cum_se +0.028 (+0.024/+0.033). Fresh
batch alone, adj_cum (+0.027) is point-worse than current
(+0.018); pooled it is slightly better. Honest statement
unchanged from REPORT_C: cumulative arms' confounded harm is no
worse than current's and probably slightly less for adj_cum;
adjustment does not eliminate it, and adj_cum damage under
confounding (1.17 at r=4, σ=1.5) must not be described as causal.

Small calibration: adj_cum's frozen-run D_small_c0 bias (+0.054)
did not replicate in either fresh batch (−0.018, −0.003; pooled
+0.011); adj_cum_se pooled ≈0.000 with near-zero damage
(0.007 at r=4 vs adj_cum 0.113). But at cal=250, c=1 the SE guard
costs real gain: −0.403 vs adj_cum −0.551 (73% retained,
se − adj_cum +0.148 CI excluding 0), replicating the replication
batch's trade-off. The guard buys ~0.01/episode of bias insurance
at c=0 and pays ~0.15/episode under small-cal strong
contamination — on this evidence a bad trade as a default, which
is what D1/D4 already decided on other cells.

Simulator MDE80 (paired SD): vs err-only at c=1, 0.15/episode
(SD ≈9.4) — gains are ~4× MDE; se − adj_cum MDE80 0.033 at c=1,
0.025 at c=2, 0.019 confounded, so the form comparison is
resolved at the 0.03 margin (F1 CI upper +0.034 ≤ +0.06).

## Recommendation and limits

- **Adopt adj_cum as the src default** in a separately approved
  implementation step (REPORT_C implementation notes apply:
  cumulative semantics can exceed 1, cap = steps remaining, rename
  or document loudly, per-bucket fallback rules with tests,
  O(steps²) calibration pairs noted). Keep `estimated_error`
  ablation; condition map: large gain only under strong sustained
  contamination/long chains in simulation, point-harmful vs
  err-only on HotpotQA and MuSiQue (worse at budget 0.25),
  confounded harm ≈ current's, damage associational not causal.
- **Do not ship adj_cum_se**, default or opt-in, on this evidence
  (frozen rule). Revisit only with a design that protects small
  buckets without subtracting an SE at every lag, tested under a
  new frozen protocol.
- Limits: MuSiQue pilot precision (above), same split as Arm A,
  TF-IDF retriever with steep downstream err gradient, oracle ask,
  flat cost 20, one real dataset family, cumulative multiplier
  barely exercised on real calibration (damage ≈0.1); simulator is
  the library's own (flat contamination, matched calibration, one
  budget/cost); pooled confounded/small-cal points are equal-weight
  batch means, adj_cum_se pooled over two batches vs three for
  adj_cum; difficulty proxy = margin history, quality
  regime-dependent. Nothing here shows real systems contaminate
  like the simulator — it shows adj_cum prices that regime far
  better than current at no measured point cost vs current where
  they do not, and that err-only remains the better point estimate
  on the real data available.
- Verification: `verify_d.py` recomputes all primary MuSiQue
  contrasts from saved per-episode losses (exact match),
  replication/hash checks, and re-evaluates D1–D6/F1–F3 from the
  results JSONs — all pass.
