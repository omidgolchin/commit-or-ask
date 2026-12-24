# Arm D — frozen confirmation: adj_cum / adj_cum_se on real 3–4 hops + fresh-seed simulator (FROZEN)

Frozen 2026-12-23, before any Arm D run. Prior evidence is known and
motivated this arm: REPORT_A (MuSiQue 3–4 hop, current damage
+0.040/episode vs err-only at budget 0.15), REPORT_C (`adj_cum`
passed all five frozen PROTOCOL_C adoption criteria on simulator +
HotpotQA; `adj_cum_se` post-hoc, needs frozen confirmation;
cumulative damage untested on real >2 hops), and the post-protocol
fresh-seed replication (seed_offset 5000). No `adj_cum`/`adj_cum_se`
arm has been run on MuSiQue, and the simulator seeds below are fresh.
Prototype only: no `src/`/`docs/` edits, nothing pushed. $0/CPU.
Sign: loss difference in ask-units/episode, negative is good.

## Question

1. Real data: on the Arm A MuSiQue construction (3–4 hops, where
   cumulative damage first differs from next-step damage on real
   data), are `adj_cum` and `adj_cum_se` worse than err-only, and
   worse than the current damage term they would replace?
2. Simulator: on fresh seeds, does `adj_cum_se` retain `adj_cum`'s
   strong-contamination gain and behave no worse under confounding
   and small calibration (the cells its SE guard was built for)?

## Estimators (definitions fixed; `estimators.py` as-is)

Only the damage number changes; weight = `err_r * (1 + damage_r)`,
bucket r = steps remaining, damage_0 = 0, identical
budget-quantile threshold construction for every arm. Arms:
`err_only` (damage 0), `current` (library next-step damage),
`adj_cum` (per-lag difficulty-adjusted excess downstream-wrong
probability summed over lags 1..r, floored at 0, capped at r;
adjustment = rank-quintile strata of the pre-treatment difficulty
proxy — mean confidence/margin of earlier steps, own margin at
t=0 — standardised by pair share, fallback to the unadjusted lag
difference if usable strata cover <50% of pairs or <100 pairs,
unusable lag contributes 0), `adj_cum_se` (as `adj_cum` but each
lag's adjusted difference minus that lag's *unadjusted* binomial
SE, summed unfloored, floored at 0, capped at r — the exact
post-hoc form from REPORT_C, not redefined here). `independent`
(flat threshold) and never-ask are context arms on MuSiQue only.
Damage is associational, not causal, in every arm.

## MuSiQue arm (Arm A construction reused verbatim)

Reuse `run_arm_a.py` (`Question`, `logged`, `run_episode`,
`quantile_threshold`, `stratified_split`): MuSiQue-Ans v1.0
train+dev pooled (CC BY 4.0 upstream; HF mirror `bdsaglam/musique`
pinned `22873a405dd809893b22ada0b499299fb612d2df`), answerable
3–4 hop primary population, stratified half/half split seed
20261223 (cal 3,363 / test 3,364 expected), interactive TF-IDF,
margin gate, oracle ask, flat wrong-hop cost 20. Data in
`/tmp/musique` (not committed); SHA-256 must match `results_a.json`
(train `83a75b1e…248490a`, dev `15fa6379…8abf3b`) or the arm halts
and reports instead of proceeding. Calibration input to
`estimators.estimate_damage` is the always-commit log as
(margin, correct) per hop; err_r from the same log (Arm A
construction, no half-error floor needed as err_r > 0).

- **Primary cell: V1 standard, budget 0.15.** Primary contrasts:
  `adj_cum − err_only`, `adj_cum_se − err_only`,
  `adj_cum − current`, `adj_cum_se − current`,
  `adj_cum_se − adj_cum`. Replication check (not a result):
  `current − err_only` must reproduce REPORT_A's +0.040 and
  estimator `current` damage must equal Arm A damage by bucket;
  mismatch halts the arm for diagnosis, no silent repair.
- Sensitivities (pre-stated, secondary): V1 budgets 0.10 and 0.25;
  V2 chain-only (strong contamination) budget 0.15; 4-hop-only
  subset of the primary test set at primary thresholds
  (descriptive only, n=790 expected). No other variant/budget/
  subset is added after seeing contrasts.
- Matched ask: achieved ask rate per arm reported with every loss;
  any primary/sensitivity contrast pair differing by >0.5pp ask
  rate is flagged as a matched-rate failure (Arm A rule).
- Inference: paired test episodes, cluster bootstrap over whole
  episodes, 5,000 resamples, percentile 95% CI, fixed seeds in
  script. Per-episode losses for the primary cell saved.
- **Pilot label and power (pre-stated):** materiality SESOI =
  0.01/step ≈ 0.032/episode at 3.235 mean steps. Arm A's paired SD
  for current−err-only was 3.00, MDE80 = 2.8·SD/√n = 0.145/episode
  (0.045/step, 4.5× SESOI); resolving SESOI would need ≈67,500 test
  episodes, 10× the pool. This arm is therefore a **pilot for
  materiality-sized effects**: it can detect gross harm/benefit vs
  err-only or current, not prove material benefit or material
  non-harm. MDE80 and required-n recomputed per contrast from the
  observed paired SD (formula pre-stated) and reported. A CI
  including 0 is inconclusive, not proof of no value; the adoption
  rule below is point-based against `current` (the status quo a
  default change replaces) for exactly this reason, and no outcome
  of this arm licenses a "helps on real data" claim.
- Same episodes/split as Arm A: this is a frozen-estimator
  confirmation on the only real 3–4 hop pool available, not an
  independent-population replication. Stated in the report.

## Simulator arm (fresh seeds)

Library latent simulator + confounded variant exactly as
`run_sim.py` (5 steps, 4 candidates, advantage gauss(1.6, 1.1),
flat contamination c per wrong commit, shared difficulty shift
sd sigma, budget 0.15, cost 20, matched calibration, paired latent
episodes, thresholds via the library budget-quantile construction).
**seed_offset = 20000** (cal seeds 21000+rep, test 22000+rep;
unused by PROTOCOL_C offset 0 and the replication offset 5000).
Arms: `err_only`, `current`, `adj_cum`, `adj_cum_se`,
`independent` (context). Cells:

| cell | c | sigma | n_cal | n_test/rep | reps | role |
|---|---|---|---|---|---|---|
| A_c0 | 0 | 0 | 3,000 | 6,000 | 5 | invents nothing |
| A_c1 | 1.0 | 0 | 3,000 | 6,000 | 5 | strong contamination |
| A_c2 | 2.0 | 0 | 3,000 | 6,000 | 5 | strong contamination |
| B_sigma1.5 | 0 | 1.5 | 3,000 | 6,000 | 5 | confounded boundary |
| C_mixed | 1.0 | 1.0 | 3,000 | 6,000 | 5 | mixed (supporting) |
| D_small_c0 | 0 | 0 | 250 | 6,000 | 10 | small-cal bias (SE guard's purpose) |
| D_small_c1 | 1.0 | 0 | 250 | 6,000 | 10 | small-cal gain retained |

Contrasts per cell: each arm − err_only, each candidate − current,
`adj_cum_se − adj_cum`; paired episodes pooled across reps,
cluster bootstrap 2,000 resamples, fixed seeds; ask-rate
differences reported (>0.2pp flags matched-rate failure, PROTOCOL_C
rule); mean estimated damage by bucket per arm; paired SD and
MDE80 per contrast. Confounded and small-cal point estimates are
noisy at these sizes (REPORT_C), so two pooled quantities are
pre-stated now: equal-weight mean of the per-batch point estimates
across seed batches (PROTOCOL_C offset 0 where the arm existed,
replication offset 5000, this arm offset 20000; equal n per batch)
for B_sigma1.5 arm−err_only and D_small_c0 arm−err_only. Pooled
values are computed from the saved prior results JSONs, not rerun.

## Adoption rule (pre-stated; src default vs opt-in vs reject)

Evaluated separately for each candidate X ∈ {adj_cum, adj_cum_se}.
Margins: 0.02/episode ≈ 0.006/step on MuSiQue (below SESOI);
0.03 simulator non-inferiority margin and 80% gain retention from
PROTOCOL_C/REPORT_C. All criteria point-based unless a CI is named.

X **passes the default gate** (recommend replacing `current` as the
src default damage estimator) iff ALL hold:

- D1 MuSiQue primary (V1, 0.15): X − current ≤ +0.02, and ask-rate
  differences vs err_only and vs current each ≤0.5pp in absolute
  value.
- D2 MuSiQue sensitivities: X − current ≤ +0.05 in each of V1
  budget 0.10, V1 budget 0.25, V2 budget 0.15.
- D3 Simulator strong contamination: at c=1 and c=2, X − err_only
  ≤ 0.8 × (adj_cum − err_only) (retains ≥80% of adj_cum's gain;
  identity for adj_cum itself) and X − current < 0 at both.
- D4 Simulator confounded (sigma=1.5): fresh X − err_only ≤ +0.04
  and pooled-batches X − err_only ≤ +0.025.
- D5 Simulator c=0: |X − err_only| ≤ 0.02.
- D6 Simulator mixed (supporting): X − current ≤ +0.03.

**Form choice** if both pass the default gate: choose `adj_cum_se`
iff all of F1 simulator c=1 adj_cum_se − adj_cum point ≤ +0.03 with
95% CI upper ≤ +0.06; F2 D_small_c0 pooled adj_cum_se − err_only <
pooled adj_cum − err_only and fresh adj_cum_se − err_only ≤ +0.02;
F3 MuSiQue primary adj_cum_se − current ≤ (adj_cum − current) +
0.02. Otherwise choose `adj_cum`. If exactly one candidate passes
the default gate, that candidate is the recommended default
regardless of F1–F3.

**Opt-in only** (ship behind an explicit option, `current` stays
default, condition map states the strong-contamination/long-chain
regime): X fails the default gate only on D1/D2 (real-data cost vs
current), passes D3–D6, and MuSiQue primary X − err_only ≤ +0.10
(bounded point harm). Form choice between two opt-in candidates by
F1–F3 as above.

**Reject on this evidence** (do not ship even opt-in): X fails any
of D3–D6, or MuSiQue primary X − err_only > +0.10.

Claim discipline, whatever passes: a default change is justified
only as "no worse than current point-wise on MuSiQue 3–4 hops
(pilot precision) + large simulator gain under strong
contamination + no worse confounded/small-cal behaviour" — never
"shown to help on real data". If the chosen X − err_only primary
point exceeds +0.032 (SESOI/episode), docs must keep the
"point-harmful vs err-only on real data, benefit unproven there"
wording and keep the `estimated_error` ablation exposed. The
implementation itself (src change, tests, docs) is a separate,
separately approved step; this arm only recommends.

## Reporting

`REPORT_D.md` + scripts + results JSONs in this directory:
damage/err by bucket per arm and variant, losses, ask rates (and
asks by bucket, primary cell), every contrast with CI, paired SD,
MDE80, required-n (MuSiQue), matched-ask flags, identity/
replication checks, gate-by-gate adoption evaluation, and limits.
Negatives with the same prominence as positives. No estimator,
cell, margin or contrast is changed after seeing results; any
deviation is labelled post-hoc in the report.
