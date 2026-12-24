# Arm A — sequential damage on real 3–4 hop QA (MuSiQue) (2026-12-23)

Protocol frozen before runs: `PROTOCOL_A.md`. Script
`run_arm_a.py`, results `results_a.json`, primary per-episode
losses `per_episode_primary.json` (recomputed exactly by
`verify_a.py`), console log `run_a_output.txt`. $0/CPU, no
`src/`/`docs/` edits, nothing pushed.
Sign: loss difference in ask-units/episode, negative is good.
Primary contrast everywhere: `err×(1+damage)` − `err-only`,
identical budget-quantile construction, matched calibration,
paired test episodes, cluster bootstrap over episodes
(5,000). Materiality pre-stated: 0.01/step = 0.032/episode
at 3.235 mean steps, CI excluding 0.

## Verdict

**No demonstrated value of the damage term on real 3–4 hop
data either — and this testbed cannot resolve a
materiality-sized effect.** The primary contrast is
point-harmful, as on HotpotQA: **+0.040 [−0.063, +0.137]**
at budget 0.15, ask-rate difference −0.06pp (matched).
Measured damage is larger than HotpotQA's 0.084
(0.09–0.13 by bucket, 0.12–0.17 in the chain-only strong-
contamination variant) but still well below the synthetic
regime where the term paid (≳0.15 with monotone dose-response,
material from contamination 0.6), and the error-rate gradient
downstream is steep (err 0.30 early → 0.77 last bucket), so
the 9–13% non-last boost again takes asks from the last hop,
where the errors are. The one point-negative cell
(chain-only, budget 0.15: −0.038) reverses sign at the other
two budgets (+0.078, +0.061); no cell in any variant,
budget, or subset is material-negative, and every CI
includes 0 and both material benefit and material harm.
Pre-labelled pilot, and worse than the a-priori power calc:
paired SD is 3.00 (assumed ~1.0 from HotpotQA), so
MDE80 = 0.145/episode = 0.045/step, 4.5× materiality;
resolving 0.01/step would need ≈67,500 test episodes —
10× the entire MuSiQue 3–4 hop pool. Read as: inconclusive
at materiality, point estimates against the term, consistent
with HotpotQA. What carries the estimated-weight win over
independent here is again error-rate weighting alone
(err-only − independent −0.442 [−0.657, −0.230] at 0.15).

## Data, licence, population

MuSiQue-Ans v1.0 train+dev pooled (Trivedi et al., TACL
2022), authors' distribution **CC BY 4.0**; fetched from HF
mirror `bdsaglam/musique` pinned
`22873a405dd809893b22ada0b499299fb612d2df` (mirror carries
no licence field; upstream licence governs; seed datasets
have their own terms). SHA-256 train
`83a75b1e…248490a`, dev `15fa6379…8abf3b` (full hashes in
`results_a.json`). Data downloaded to /tmp, not committed.
2WikiMultiHopQA not used: it is 2-hop, so it cannot test the
3+ hop question (repo Apache-2.0, data licence unstated in
README, Wikipedia text CC BY-SA underneath) — recorded in
the protocol.

Pool 22,355 answerable, 0 duplicate ids. Primary 3–4 hop:
6,727 (3-hop 5,147; 4-hop 1,580); stratified half/half
seed 20261223 → cal 3,363 / test 3,364 (test 3-hop 2,574,
4-hop 790). Secondary 2-hop pool 15,628 (cal/test 7,814
each, own split, V1 only — implementation choice within the
protocol's secondary arm).

## Construction

Interactive TF-IDF retrieval generalised from the HotpotQA
arms: per hop, TF-IDF cosine of the query against every
uncommitted paragraph (20 candidates), gate score = top1−top2
margin, commit top pick unless asked; ask = pay 1, oracle
commits highest-scored remaining supporting paragraph;
wrong hop costs 20 (flat, disclosed). Gold = any supporting
paragraph (order-free). Buckets by steps remaining after the
hop, r ∈ {0,1,2,3}; err/damage per bucket from calibration
always-commit logs, damage floored at 0, damage_0 ≡ 0,
associational not causal. Variants, each with own
calibration: **V1 standard** (query = question + all
committed title+text), **V2 chain-only** (hop>0 query = last
committed paragraph only; pre-stated strong contamination),
**V3 title-only** weak retriever (docs = title only).

Contamination is real and measured: never-ask next-hop
accuracy given correct vs wrong commit is 0.357 vs 0.231
(V1 test), 0.373 vs 0.181 (V2 — chain-only does cascade
harder), but 0.219 vs 0.264 in V3 (associational damage
negative there; see below). Never-ask hop accuracy V1:
0.669 / 0.372 / 0.230 / 0.224 by hop; all-gold rate 5.9%.
TF-IDF is a weak retriever on MuSiQue by design of the
dataset (later gold paragraphs are lexically disconnected
from the question); losses are correspondingly large and
this is a test of the weighting contrast, not of retrieval
quality.

Calibration err by r (0=last … 3=first): V1
[0.774, 0.653, 0.389, 0.303], damage [0, 0.091, 0.127,
0.116]; V2 err [0.802, 0.661, 0.391, 0.303], damage
[0, 0.149, 0.166, 0.123]; V3 err [0.791, 0.740, 0.449,
0.356], damage [0, 0, 0, 0] (floored; unfloored negative —
a correct title-only pick removes a question-matching title
and the next hop does worse, so measured "damage" has the
wrong sign and the floor correctly zeroes the term, making
err+damage ≡ err-only in V3 by construction).

## Results — primary population (3–4 hop, n_test 3,364)

Loss/episode at budget 0.15 (ask rates matched within
0.3pp in every contrast pair; no pair flagged >0.5pp):

| variant | never | independent | position | err-only | err+damage | damage − err-only [95% CI] | ask diff |
|---|---|---|---|---|---|---|---|
| V1 standard | 38.24 | 31.39 | 31.69 | 30.95 | 30.99 | **+0.040 [−0.063, +0.137]** | −0.06pp |
| V2 chain-only | 39.03 | 31.71 | 32.15 | 31.54 | 31.50 | −0.038 [−0.170, +0.086] | +0.11pp |
| V3 title-only | 40.90 | 40.90 | 40.90 | 40.90 | 40.90 | 0.000 [0, 0] (degenerate, below) | 0 |

Damage − err-only at all budgets:

| variant | budget 0.10 | budget 0.15 | budget 0.25 |
|---|---|---|---|
| V1 | +0.002 [−0.068, +0.070] | +0.040 [−0.063, +0.137] | +0.088 [−0.026, +0.203] |
| V2 | +0.078 [−0.038, +0.180] | −0.038 [−0.170, +0.086] | +0.061 [−0.083, +0.198] |
| V3 | 0 (degenerate) | 0 (degenerate) | 0 (damage ≡ 0) |

Context contrasts at 0.15: err-only − independent
−0.442 [−0.657, −0.230] (V1), −0.178 [−0.417, +0.065] (V2);
err+damage − independent −0.402 [−0.601, −0.198] (V1),
−0.216 [−0.428, +0.003] (V2); position − independent
+0.303 [+0.081, +0.510] (V1) and point-harmful in every
cell of every variant — early-tilt by position alone loses
again, as on HotpotQA. Asks by bucket (V1, 0.15, per
episode): err-only r0..r3 = 0.252/0.160/0.086/0.015;
err+damage 0.240/0.164/0.091/0.015 — the term moves ~1.2pp
of asks off the last hop (err 0.77) to earlier hops, and
that trade does not pay at cost 20 in point estimate.

**V3 degeneracy (reported, not repaired — protocol
frozen):** title-only margins have a large tie mass at
exactly 0, so the budget-quantile thresholds at budgets
0.10/0.15 are exactly 0.0 and no arm ever asks (all losses
= never-ask 40.90); at 0.25 thresholds turn positive, ask
rate overshoots to ~29% (the zero-margin mass asks at
once), err-only − independent −0.062 [−0.230, +0.110], and
damage − err-only is identically 0 because floored damage
is 0 in every bucket. V3 therefore tests nothing about the
damage term; it does show the floor behaving as designed
when associational damage is negative, and that margin ties
can silently disable a quantile gate — a user-facing
caveat worth carrying.

**4-hop-only subset** (n=790, primary thresholds): V1
damage − err-only −0.070 [−0.301, +0.123] at 0.15,
−0.018 / −0.014 at 0.10/0.25; V2 −0.072 [−0.432, +0.239]
at 0.15, +0.068 / −0.123 at 0.10/0.25. Point-negative more
often than the pooled primary but CIs are ~±0.3; no
material-negative cell. Longer chains do not rescue the
term at resolvable precision.

**Secondary 2-hop MuSiQue** (n_test 7,814, V1, own split;
cal err [0.682, 0.325], damage 0.102): damage − err-only
+0.018 [−0.028, +0.060] at 0.15, −0.004 [−0.030, +0.021]
at 0.10, +0.003 [−0.051, +0.055] at 0.25 — same
point-harmful/inconclusive pattern as HotpotQA 2-hop
(+0.012/+0.017/+0.040), now on a second dataset. Paired SD
2.01 at 0.15, MDE80 0.064/episode = 0.032/step, still
3× materiality.

## Power (pre-stated formula, observed paired SD)

| cell | paired SD | MDE80/ep | MDE80/step | n_test needed for 0.01/step |
|---|---|---|---|---|
| V1 primary 0.15 | 3.00 | 0.145 | 0.045 | ≈67,500 |
| V1 0.10 / 0.25 | 2.04 / 3.40 | 0.098 / 0.164 | 0.030 / 0.051 | ≈31,100 / 86,700 |
| V2 0.15 | 3.80 | 0.184 | 0.057 | ≈108,300 |
| 2-hop V1 0.15 | 2.01 | 0.064 | 0.032 | ≈79,300* |

*per-episode SESOI 0.02 at 2 steps. The a-priori calc
(SD≈1.0 from HotpotQA) already labelled this a pilot; the
observed SD is 3× that because the damage boost now acts
on three buckets and path divergence compounds over 3–4
hops at cost 20. No feasible real multi-hop QA pool at $0
resolves 0.01/step for this contrast under this loss model;
a materiality claim either way would need a lower-variance
design (e.g. common-random-number ask resolution is already
deterministic here — the variance is genuine path
divergence), a cheaper wrong-hop cost, or pooled datasets
with harmonised construction. That is a finding about
resolvability, stated plainly rather than smoothed over.

## Interpretation and limits

- Extends the HotpotQA result: at 2, 3 and 4 real hops,
  with measured damage 0.08–0.17, the `(1+damage)` factor
  has no demonstrated value beyond err-only; point
  estimates are mostly harmful and grow with budget in V1,
  mirroring HotpotQA. The synthetic benefit regime
  (damage ≳0.15 sustained, err gradient not steep
  downstream) was approached only in V2's middle buckets,
  and even there the sign flips across budgets.
- Mechanism is the same as before: damage is near-flat
  across non-last buckets, so its only real action is
  boosting non-last vs last; here the last hop's err (0.77)
  is 2.6× the first bucket's, so starving it is expensive.
  Where err rises steeply downstream — both real testbeds —
  err-only already tilts asks to where errors are, and
  damage partially undoes that.
- Limits: TF-IDF retriever (weak; downstream err 0.65–0.80
  is far above a modern retriever's), oracle ask answers,
  flat wrong-hop cost 20, order-free gold, associational
  damage, train+dev pooled (no held-out official test —
  MuSiQue test answers are not in the Ans release used),
  one dataset family. A stronger retriever would lower err
  and plausibly change the err gradient; that cell is
  untested here and would need its own frozen protocol.
- Nothing here overturns keeping the term with its
  condition map and the `estimated_error` ablation exposed;
  it strengthens the "not shown on real data" half of that
  statement from 2 hops to 2–4 hops, and adds the
  resolvability bound above.
