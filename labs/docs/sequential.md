# Sequential gates (research-grade)

Sign convention throughout: policy − independent episode loss
difference in ask-units; negative is good. Experiment scripts,
protocols, reports and result JSONs are in `experiments/`
(data and per-episode dumps are excluded; see each protocol for
its public data source).

**Which policy? Error-only by default (narrowed 2026-12-30).**
`decide_step` defaults to `policy="estimated_error"` (error-rate
weights only). The damage term (`policy="estimated"`) is an
opt-in that refuses unless measured calibration damage clears
`DAMAGE_PREREQUISITE` (0.25 step-weighted mean excess downstream
wrongs); `fit_info["recommended_policy"]` reports which your
calibration earned, `allow_weak_damage=True` overrides knowingly,
and `evaluate_sequential` still reports every arm for comparison.
Stored HotpotQA damage was 0.084 -- under the prerequisite, as
the real-data evidence (point-hurt MuSiQue, near-zero HotpotQA)
says it should be. Read the condition map both ways:

- Where per-step error rates differ strongly, estimated weights
  helped and position-assumed allocation failed (HotpotQA below:
  estimated −0.312, allocated +0.093; that estimated number used
  the legacy next-step damage estimator, and err-only weighting
  carried the win — see the damage ablation below).
- Where downstream damage compounds by position, position
  allocation can win and estimated weights can lose: on this
  library's own simulator with the legacy next-step damage
  estimator (`damage_estimator="next_step"`), estimated −
  allocated was +0.90 [0.61, 1.20] at test seed 2 (+0.98 and
  +0.72 at seeds 3–4), and estimated − independent was
  +0.21 [0.050, 0.392] — estimated was worse than allocated at
  all three seeds, and no better than independent. Mechanism:
  calibration error rates rise downstream (always-commit logs
  accumulate contamination) while next-step damage is near-flat
  and capped at a 2x multiplier, so estimated weights tilt late
  instead of early. The default damage estimator is now
  difficulty-adjusted cumulative damage (below), which prices
  that regime far better in simulation — estimated ≈ tied
  independent at contamination 1.0 on fresh seeds (+0.000 vs
  independent, where legacy was +0.462) — but still lost to
  independent at contamination 2.0 (+0.157): the error-rate
  factor's late tilt remains. Reproduce the legacy numbers:
  `cal = latent_to_episodes(make_latent_episodes(3000, seed=1), contamination=0.6)`;
  `gate = SequentialGate(cost_ratio=20, damage_estimator="next_step").fit(cal, ask_budget=0.15)`;
  `compare_policies_simulated(gate, make_latent_episodes(6000, seed=2), contamination=0.6, n_boot=2000, seed=0)`. The synthetic paragraph below
  reports allocated vs independent; estimated was not the winner
  on that testbed.

Compare policies on your own calibration episodes
(`evaluate_sequential` / `compare_policies_simulated`) and choose
from that, not from the default. That comparison now includes
`policy="estimated_error"` -- the err-only ablation of estimated
(weight = error rate alone) -- and the
`estimated_vs_estimated_error` contrast, which isolates what the
`(1 + damage)` factor itself buys in your setting. Verification
2026-12-22 (`experiments/verification-2026-12-22/sequential-damage.md`,
protocol frozen pre-run), with the legacy next-step damage
estimator: on the library simulator the damage term beat
err-only by a monotone dose-response in contamination
(+0.006 at 0, −0.056 [−0.095, −0.017] at 0.6, −0.115 at 1.0,
−0.207 at 2.0 ask-units/episode, matched ask rates) -- mostly by
boosting non-last buckets against the last, partly offsetting
err-only's late tilt -- yet estimated still lost to independent
there. On HotpotQA the same ablation point-hurt (+0.012
[−0.019, +0.044] at budget 0.15; err-only −0.324 vs independent
carried the whole estimated win). Under strong episode-difficulty
confounding with no causal poisoning, measured (associational)
damage reached 0.29 and the term point-hurt (+0.036
[−0.001, +0.075]): damage from logs is not causal damage.

The default damage estimator changed 2026-12-23
(`experiments/sequential-damage-real-2026-12-23/REPORT_C.md` and
`REPORT_D.md`, adoption criteria frozen pre-run in both arms).
`damage_estimator="adjusted_cumulative"` sums, over all
downstream lags, the excess wrong probability after a wrong
commit versus a correct one, difficulty-adjusted per lag by
rank-quintile strata of a proxy (mean confidence of earlier
steps; this step's confidence at the first step), falling back
to a lag's unadjusted difference under 100 usable pairs or under
half coverage by usable strata; the sum is floored at 0 and
capped at steps remaining, so `estimated_damage` is cumulative
excess downstream wrongs and can exceed 1 — it is not a
probability, and it is associational, not causal.
`damage_estimator="next_step"` keeps the legacy estimator. On
fresh simulator seeds the adjusted-cumulative term beat err-only
by −0.573 ask-units/episode at contamination 1.0 and −0.708 at
2.0 (legacy: −0.112 and −0.215), was near zero with no
contamination (+0.005), and its pooled confounded harm
(+0.018) was no worse than legacy's (+0.021) — adjustment does
not eliminate associational harm. An SE-guarded variant
(`adj_cum_se`) failed the frozen adoption gate and is not
shipped, not even as an option. **On real data the damage term
still has no demonstrated value, under either estimator:**
adjusted-cumulative versus err-only point-hurt on MuSiQue
3–4-hop retrieval (+0.046 [−0.055, +0.141] at budget 0.15,
pilot precision; +0.111 at budget 0.25, interval excluding 0)
and was near zero on HotpotQA (+0.001 [−0.015, +0.016]; legacy
+0.012). Adjusted-cumulative was no worse than legacy
point-wise on MuSiQue (+0.006 [−0.028, +0.041] versus legacy),
part of why it passed the adoption gate — but err-only remains the
better point estimate on the real data available, so run
`estimated_vs_estimated_error` on your own episodes before
trusting the damage term there.

**Sequential gates (research-grade).** Agents commit step after
step, and an early wrong commit can poison everything downstream.
`SequentialGate` works on episodes (sequences of steps, each with
candidate scores and gold): wrong commits cost
`cost_ratio * (1 + propagation * steps_remaining)`, and an ask
budget is allocated across steps by downstream weight -- early steps
ask at higher raw confidence than late steps. Policies compared at
approximately matched ask rate (achieved rates reported):
never-ask, independent per-step gate, allocated
gate (weight assumed from position), estimated gate
(`policy="estimated"`, damage opt-in: weight per
steps-remaining bucket estimated from calibration as error rate x
(1 + measured downstream damage), where damage is by default
cumulative excess downstream wrongs — the per-lag excess wrong
probability after a wrong commit versus a correct one,
difficulty-adjusted, summed over lags, floored at 0 and capped
at steps remaining, so it can exceed 1 — or, with
`damage_estimator="next_step"`, the legacy lag-1 excess
probability alone), its err-only ablation
(`policy="estimated_error"`), and an oracle bound. Policies are fitted to
the same calibration budget; achieved ask rates differ (ties at
the budget quantile, shift) and are reported alongside the losses.
The oracle is not a matched-rate policy. In the simulator
(`compare_policies_simulated`) it gets a per-episode cap of
round(budget x steps) asks spent on wrong steps first, which
rounds to 1 ask per 5-step episode for any budget from 0.10 to
0.29 -- so its achieved ask rate (about 0.17) can exceed the
budget. It asks less than the cap when fewer steps are wrong.
No simulator oracle number is cited below.
`decide_step(scores, remaining)` returns the action string
"commit"/"ask" (unlike `Gate.decide`, which returns a `Decision`).
`evaluate_sequential` reports episode loss differences with
cluster bootstrap over episodes. A synthetic
simulator (`make_latent_episodes`, `compare_policies_simulated`)
lets early errors literally contaminate later steps, policies paired
on identical latent episodes.

On that synthetic testbed (protocol and addendum in
`experiments/`, 6,000 test episodes, ask budget 15%, contamination
0.6): allocated − independent was −0.47 ask-units per episode
[−0.70, −0.23] (negative is good, as everywhere in this library) at near-matched achieved ask rates (0.144 vs 0.143),
with a
dose-response in contamination (−0.19 / −0.25 / −0.47 / −0.80 at
contamination 0 / 0.3 / 0.6 / 1.0). The contamination-0 control in
that run was not zero (−0.19) because calibration logs were always
generated at contamination 0.6; a post-hoc matched-calibration
check over five seed pairs (`experiments/PROTOCOL_ADDENDUM2_2026-12-20.md`)
puts the control at −0.02 with a monotone dose-response
(−0.02 / −0.26 / −0.44 / −0.63), so the advantage tracks compounding,
not the fitting procedure. At a 25% ask budget the
advantage was not demonstrated (interval includes zero). Synthetic
results demonstrate the mechanism under stated assumptions; they
estimate nothing about any real system.

On real data (two-hop retrieval question answering, HotpotQA; ask
budget 15%, episode loss difference versus the independent gate in
ask-units per episode, negative is good; achieved test ask rates
were close to but not exactly the budget -- e.g. 0.154 independent
vs 0.152 estimated in the TF-IDF arm): allocating by position
alone failed (+0.093 [-0.018, +0.206], interval includes zero) --
the second hop was where the errors were, and position weighting
asks early. Estimating the weights from calibration (error rates
0.158 and 0.515 by hop, legacy next-step damage 0.084, weights
[0.171, 0.515]; adjusted-cumulative damage there is 0.023, since
at two hops only the adjusted lag-1 term exists) worked on the
same testbed: -0.312 [-0.475,
-0.147] with TF-IDF retrieval and -0.547 [-0.708, -0.381] with a
weaker MiniLM retriever (paragraph text truncated to 256
characters / 64 tokens for embedding -- text truncation, not
candidate-list truncation). On MuSiQue 3–4-hop retrieval
(2026-12-23, same construction generalised; pilot precision —
the test set cannot resolve a 0.01/step effect) err-only beat
independent by −0.442 [−0.653, −0.226] while both damage
estimators point-hurt against err-only (above); calibration
damage there was ≈0.1 per bucket under either estimator, with
adjusted excess at lags ≥ 2 near zero or negative, so the
cumulative multiplier the simulator rewards was barely
exercised on real calibration. On observational agent traces
(tau-bench; logged actions, no live asking, accounting only)
estimated allocation showed no advantage: +0.205 [-0.051, +0.599],
underpowered, with near-flat estimated weights.

How those real-data numbers were produced -- read before citing
them as library behaviour. They come from the experiment scripts
in `experiments/`, not from `evaluate_sequential`, and their loss
model differs from the library's sequential model. In the scripts
each episode is a live retrieval chain (HotpotQA two hops,
MuSiQue three to four): each hop scores candidate
paragraphs against the question plus committed text (TF-IDF
cosine, or MiniLM embedding
cosine on HotpotQA; the signal is the raw cosine margin, not this
library's softmax probability margin), and asking commits the
higher-scored remaining gold paragraph (an oracle answer). A wrong hop costs a
flat cost_ratio=20 -- there is no propagation multiplier -- and an
ask costs 1, with the primary arms at answer reliability 1.0 (a
separate noisy arm used 0.85, where an unresolved ask falls back
to the top pick). The library's `evaluate_sequential`, by
contrast, scores logged steps statically: later steps do not
change when an early step asks, a wrong commit costs
cost_ratio x (1 + propagation x steps_remaining), and an ask is
charged 1 + (1 - reliability) x cost_ratio in expectation on every
ask. The tau-bench arm is accounting on logged traces with a flat
wrong-step cost of 20 and the same expected ask charge; no asking
actually happened. So the experiments support the allocation
idea under their stated conditions; they are not measurements of
this library's sequential loss model on real data.

The condition map, as far as these tests reach: allocation pays
when per-position error rates differ strongly and the weights are
estimated from calibration rather than assumed from position.
The damage factor itself (ablated 2026-12-22 and 2026-12-23, see
above) adds material value under strong synthetic contamination
— far more as adjusted-cumulative damage than as the legacy
next-step term, whose 2x cap only partly offset the late tilt of
contaminated calibration logs — and nothing demonstrated on
real data: point-harmful versus err-only on MuSiQue, near zero
on HotpotQA, worse at a 25% ask budget on both, where what
carried the estimated win was error-rate weighting alone. It
can hurt when measured damage is associational (hard episodes)
rather than causal; difficulty adjustment reduces that only
partly, and its quality depends on confidence carrying
difficulty. Even adjusted-cumulative estimated weights still
lost to independent under the strongest synthetic contamination,
because the error-rate factor itself tilts asks late. Asking versus
never asking saved loss in the synthetic, HotpotQA (both
retrievers) and tau-bench accounting arms at cost_ratio=20, a 15%
ask budget and (except the noisy arm) perfectly reliable oracle
answers; that is evidence about those testbeds and prices, not a
general promise that asking pays. How the budget is allocated
across steps is second-order and conditional.

Sequential limits: one signal, threshold policies only (no learned
value function), ask budget fitted on calibration and only
approximately matched on test (achieved rates reported; the oracle
is a cap, not a matched rate),
propagation weight is a modelling choice the user must defend,
estimated weights inherit calibration noise (a bucket with few
calibration steps gets a noisy weight; a lag with under 100
usable pairs or under half stratum coverage falls back to its
unadjusted difference, and an unusable lag contributes 0 to
cumulative damage, as does a whole bucket whose lag-1
difference cannot be formed — `estimated_damage_known` marks
those), damage estimation costs O(steps^2) calibration pairs
per episode in the worst case, and calibration logs
recorded under always-commit are contaminated in ways the fit does
not correct for.
