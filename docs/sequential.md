# Sequential gates (research-grade)

Sign convention throughout: policy − independent episode loss
difference in ask-units; negative is good. Experiment scripts,
protocols, reports and result JSONs are in `experiments/`
(data and per-episode dumps are excluded; see each protocol for
its public data source).

**Which policy? No policy wins everywhere.** `decide_step`
defaults to `policy="estimated"` (weights estimated from
calibration), but read the condition map both ways before
trusting the default:

- Where per-step error rates differ strongly, estimated weights
  helped and position-assumed allocation failed (HotpotQA below:
  estimated −0.312, allocated +0.093).
- Where downstream damage compounds by position, position
  allocation wins and estimated weights can lose: on this
  library's own simulator, estimated − allocated was
  +0.90 [0.61, 1.20] at test seed 2 (+0.98 and +0.72 at seeds
  3–4), and estimated − independent was +0.21 [0.050, 0.392] —
  estimated was worse than allocated at all three seeds, and no
  better than independent. Mechanism: calibration
  error rates rise downstream (always-commit logs accumulate
  contamination) while measured damage is near-flat, so estimated
  weights tilt late instead of early. Reproduce:
  `cal = latent_to_episodes(make_latent_episodes(3000, seed=1), contamination=0.6)`;
  `gate = SequentialGate(cost_ratio=20).fit(cal, ask_budget=0.15)`;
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
protocol frozen pre-run): on the library simulator the damage
term beat err-only by a monotone dose-response in contamination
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
(`policy="estimated"`, the `decide_step` default: weight per
steps-remaining bucket estimated from calibration as error rate x
(1 + measured downstream damage), where damage is the excess
probability that the next step is wrong after a wrong commit
versus a correct one), its err-only ablation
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
0.158 and 0.515 by hop, measured downstream damage 0.084, weights
[0.171, 0.515]) worked on the same testbed: -0.312 [-0.475,
-0.147] with TF-IDF retrieval and -0.547 [-0.708, -0.381] with a
weaker MiniLM retriever (paragraph text truncated to 256
characters / 64 tokens for embedding -- text truncation, not
candidate-list truncation). On observational agent traces
(tau-bench; logged actions, no live asking, accounting only)
estimated allocation showed no advantage: +0.205 [-0.051, +0.599],
underpowered, with near-flat estimated weights.

How those real-data numbers were produced -- read before citing
them as library behaviour. They come from the experiment scripts
in `experiments/`, not from `evaluate_sequential`, and their loss
model differs from the library's sequential model. In the scripts
each episode is a live two-hop retrieval: hop 1 scores 10 candidate
paragraphs against the question (TF-IDF cosine, or MiniLM embedding
cosine; the signal is the raw cosine margin, not this library's
softmax probability margin), the committed paragraph is appended
to the query for hop 2, and asking commits the higher-scored
remaining gold paragraph (an oracle answer). A wrong hop costs a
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
The damage factor itself (ablated 2026-12-22, see above) adds
material value under strong synthetic contamination, nothing
demonstrated on HotpotQA -- what carried that result was
error-rate weighting alone -- and can hurt when measured damage
is associational (hard episodes) rather than causal. It is
next-step-only and capped at 2x, so it only partly offsets the
late tilt of contaminated calibration logs. Asking versus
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
calibration steps gets a noisy weight, and damage measures only
the next step, not all downstream steps), and calibration logs
recorded under always-commit are contaminated in ways the fit does
not correct for.
