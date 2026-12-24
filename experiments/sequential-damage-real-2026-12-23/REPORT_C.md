# Arm C — improved sequential damage estimators (report, 2026-12-23)

Protocol frozen before candidate runs: `PROTOCOL_C.md`. Scripts:
`estimators.py`, `run_sim.py`, `run_hotpot.py`, plus post-protocol
fresh-seed replication `run_replication.py` (labelled exploratory).
Results: `results_sim.json`, `results_hotpot.json`,
`results_replication.json`, `results_hotpot_se.json`. Prototype
only — no `src/` edits, nothing pushed. $0/CPU. Sign: loss
difference in ask-units/episode vs err-only unless stated, negative
is good. Budget 0.15, cost 20, paired episodes, cluster bootstrap.

## Verdict

**Implement `adj_cum`: difficulty-adjusted cumulative damage.**
It is the only candidate passing all five pre-stated adoption
criteria, and the gain is not marginal: under strong contamination
it keeps ~4.5x the current damage term's gain over err-only
(c=1: −0.513 vs −0.115; c=2: −0.672 vs −0.207), beats the
independent gate where current loses badly to it (c=1: −0.025 vs
+0.373 vs independent; mixed contamination+confounding: −0.249 vs
+0.152), reduces the confounded-boundary point harm (+0.011 vs
+0.036 at shift sd 1.5), and removes the HotpotQA point harm
(+0.001 vs +0.012 at budget 0.15). A post-hoc SE-guarded variant
(`adj_cum_se`, below) looks like the right final form for small
calibration sets but was not a frozen candidate; it needs one
frozen confirmation run before replacing plain `adj_cum`.

Per-estimator recommendation:

| estimator | verdict | one-line reason |
|---|---|---|
| `adj_strat` (stratified next-step) | reject standalone; keep as component | retains gain, Hotpot harm → ~0, but confounded harm only 0.036→0.022 (criterion ≤0.018) and unstable at cal=250 |
| `adj_reg` (regression next-step) | reject | same as strat, no advantage, worse Hotpot at budgets 0.10/0.25 |
| `se_shrink` (max(0, d−SE)) | reject | fails non-inferiority at c=2 (CI upper +0.032 > +0.03), confounded harm worse (+0.050); only a small-bucket bias guard |
| `gate` (z>1.96) | reject | identical to current wherever calibration is large (spurious damage is precisely estimated); loses gain at cal=250 |
| `cum` (unadjusted cumulative) | reject as default | huge contamination gain but fails confounded criterion (+0.033 > 0.018) and is dominated by `adj_cum` on HotpotQA |
| `adj_cum` (adjusted cumulative) | **implement** | passes all five frozen criteria; fresh-seed replication confirms gains |
| `adj_cum_se` (post-hoc) | promising; confirm first | retains gains on fresh seeds, HotpotQA ≡ err-only, small-cal bias ~0; not frozen |

## What the candidates are

Only the damage number changes; weight = `err*(1+damage)` and the
budget-quantile threshold construction are the library's.
`adj_*`: within bucket, pairs stratified into quintiles of a
pre-treatment difficulty proxy (mean confidence of earlier steps;
conf_t at t=0 — downstream confidences are mediators, not
conditioned on), stratum differences standardised by pair share.
`cum`: sum over all downstream lags of the excess wrong
probability, floored at 0, capped at steps-remaining. `adj_cum`:
both. `se_shrink`/`gate`: as named. Harness check: `current`
reproduces the verification numbers exactly in overlapping cells
(c=0 +0.006, c=1 −0.115, c=2 −0.207, sigma=1.5 +0.036, HotpotQA
+0.012/+0.017/+0.040), and `estimators.current` equals library
`estimated_damage` to 1e-12.

## Main results (arm − err-only [95% CI])

Simulator, 5 steps, cal 3,000/test 6,000, 5 reps (30,000 test
episodes/cell), ask-rate diffs ≤0.16pp everywhere:

| cell | current | adj_strat | se_shrink | gate | cum | adj_cum |
|---|---|---|---|---|---|---|
| c=0 | +0.006 [−.007,+.020] | +0.004 | −0.000 | −0.001 | −0.001 | −0.005 [−.024,+.015] |
| c=0.6 | −0.055 | −0.056 | −0.049 | −0.055 | −0.162 | −0.174 [−.245,−.103] |
| c=1.0 | −0.115 [−.172,−.062] | −0.142 | −0.119 | −0.115 | −0.507 | **−0.513 [−.621,−.409]** |
| c=2.0 | −0.207 [−.290,−.128] | −0.214 | −0.193 | −0.207 | −0.680 | **−0.672 [−.804,−.542]** |
| confounded sd=1.0, c=0 | −0.008 | −0.031 | −0.013 | −0.008 | +0.011 | +0.031 [−.026,+.090] |
| confounded sd=1.5, c=0 | +0.036 [−.002,+.074] | +0.022 | +0.050 | +0.036 | +0.033 | **+0.011 [−.059,+.084]** |
| mixed c=1, sd=1.0 | −0.197 | −0.188 | −0.183 | −0.197 | −0.569 | **−0.598 [−.715,−.485]** |
| 10 steps, c=1 (3 reps) | −0.179 | −0.245 | −0.184 | −0.179 | −1.413 | **−1.441 [−1.685,−1.190]** |

(`adj_reg` tracks `adj_strat` within ~0.01 in every simulator
cell; full numbers in `results_sim.json`.)

HotpotQA (cal 3,702/test 3,703; at 2 hops cum≡current,
adj_cum≡adj_strat): calibration damage hop1 current 0.084 →
adj_strat 0.023, adj_reg 0.048, se_shrink 0.062, gate 0.084.
Arm − err-only at budget 0.15: current +0.012 [−.019,+.043],
adj_cum +0.001 [−.015,+.016], se_shrink +0.006. At 0.10 adj_cum
+0.016 vs current +0.017; at 0.25 adj_cum +0.043 vs current
+0.040 — adjustment does not fix the high-budget HotpotQA harm,
it removes the primary-budget point harm. CIs include 0
throughout: "not hurt", not "helped", on real data. Cumulative
damage is untested on real data (only 2 hops available).

Adoption criteria (frozen): adj_cum passes 1–5 (retains ≥80%
gain at c=1/2 — actually ~4.5x/3.2x; confounded +0.011 ≤ 0.018;
HotpotQA adj_cum−current −0.012 ≤ +0.02; c=0 |−0.005| ≤ 0.02;
ask diffs ≤0.2pp). adj_strat/adj_reg/gate/cum fail only criterion
2; se_shrink fails 1 (marginally) and 2.

## Mechanism, and what adjustment does not do

The cumulative term is the big lever, for the reason the
verification report identified: next-step damage is capped
(`1+damage ≤ 2`, in practice ~1.25) while true cumulative excess
downstream wrongs at c=1 are 1.11/0.74/0.43/0.18 by
steps-remaining 4→1 (counterfactual branching diagnostic,
20,000 episodes). Estimated `cum` damage at c=1 is
1.16/0.87/0.63/0.35 — close to truth — so early buckets finally
get a multiplier (~2.2) that counteracts err-only's late tilt
(calibration err rises 0.32→0.69 downstream in contaminated
logs). Even so adj_cum still loses to independent at c=2
(+0.128) and at 10 steps (+0.147): the remaining distortion is
the `err` factor itself tilting asks late, which no damage
estimator inside `err*(1+damage)` fully offsets. That is the
next design question, not a reason to reject adj_cum.

Difficulty adjustment is weak in the simulator and strong on
HotpotQA. At sigma=1.5 the estimated next-step damage barely
moves in early buckets (0.291→0.282 at remaining=4, where the
proxy is conf_0 alone) and moves most at remaining=1
(0.286→0.175, proxy = mean of 3 earlier confidences). In the
mixed cell adj_cum damage (1.59 at remaining=4) still far
exceeds true causal cumulative damage (0.90): the proxy does
not identify causal damage. The policy still gains because the
tilt direction is right and over-tilting early is cheap in
these regimes — but do not describe adj_cum damage as causal.
On HotpotQA, hop-1 margin is a strong difficulty proxy and
adjustment cuts damage 0.084→0.023.

Confounded-harm evidence is point-pass, CI-weak: adj_cum at
sd=1.5 is +0.011 [−.059,+.084], at sd=1.0 +0.031 (worse than
current's −0.008). Fresh-seed replication (seed offset 5000,
post-protocol) gave sd=1.5: current +0.009, cum −0.004, adj_cum
+0.016; pooled frozen+fresh: current +0.023, cum +0.014,
adj_cum +0.013. So the honest statement is: cumulative arms'
confounded harm is no worse than current's and probably
slightly less, not that adjustment eliminates it. The frozen
criterion was point-based and adj_cum met it; the replication
does not overturn that, but a claim of "reduced confounded
harm" should carry the pooled numbers, not the single cell.

## Small calibration and the SE guard (post-hoc)

At cal=250, c=0: current damage bias ~0.02–0.04/bucket, policy
+0.022 vs err-only; se_shrink/gate remove it (−0.012) but lose
gain at cal=250, c=1 (−0.036/−0.039 vs current −0.057).
adj_cum frozen D_small_c0 was +0.054 (strata noise summed over
lags; damage 0.224 at remaining=4) but did not replicate on
fresh seeds (−0.018; pooled +0.018). `adj_cum_se` (per-lag
adjusted difference minus its unadjusted SE, summed, floored —
defined after seeing D_small, before replication) on fresh
seeds: c=1 −0.597 (adj_cum −0.605), mixed −0.602 (−0.611),
D_small_c0 −0.001, D_small_c1 −0.373 (adj_cum −0.494, some
small-cal gain traded away), confounded sd=1.5 +0.024 (no
improvement), HotpotQA damage 0.0004 and policy identical to
err-only at all three budgets. Recommendation: implement
adj_cum now; run one frozen confirmation of adj_cum_se vs
adj_cum (cells A c=1, B sd=1.5, D cal=250 c=0/c=1, HotpotQA
0.15) and adopt the SE form if it is non-inferior at c=1
within 0.03 and better at D_small_c0 — that is a design
maintainer decision, not made here.

## Implementation notes (for the src change, not done here)

- `_estimate_weights` needs per-step confidence and all
  downstream lags: O(steps^2) pairs per calibration episode
  worst case; fine at library scale, note it in the docstring.
- `estimated_damage` semantics change: cumulative excess
  downstream wrongs, can exceed 1 (cap = steps remaining).
  Rename or document loudly; `estimated_damage_known` needs a
  per-bucket rule when some lags are unusable (prototype:
  unusable lag contributes 0, stratum fallback to unadjusted
  when coverage <50% or <100 pairs — both need tests).
- Keep `estimated_error` ablation and the associational-not-
  causal caveat; update docs/sequential.md condition map with
  the c=1/c=2/mixed/HotpotQA numbers above and the pooled
  confounded numbers.
- Tests: hand-computed adj_cum on a 3-step fixture, cap,
  fallback, 2-step identity adj_cum = adj_strat next-step.

## Limits

Simulator is the library's own (flat contamination, matched
calibration, reliability 1, one budget/cost in primary cells);
cumulative damage has no real-data test beyond 2 hops; HotpotQA
CIs are wide (effects <~0.05/episode unresolvable); confounded
harm differences are within seed noise at 30,000 episodes/cell;
proxy quality depends on confidence carrying difficulty, which
held on HotpotQA and weakly in the simulator. Nothing here
shows real systems contaminate like the simulator — it shows
that if they do, cumulative adjusted damage prices it far
better than next-step damage, at no measured cost where they
do not.
