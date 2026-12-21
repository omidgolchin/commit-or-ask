# Protocol 2 — τ-bench longer chains, observational (frozen 2026-12-21, before run)
Feasibility: experiments/taubench/FEASIBILITY_2026-12-21.md — interventional
version infeasible $0/CPU (no candidate scores, no local model, ask
counterfactual needs live LLMs). This is the degraded observational version;
estimand limits below are part of the result.

## Data
Original τ-bench historical trajectories (MIT), shallow clone, 4 files,
1,980 episodes (GPT-4o + Sonnet-3.5, retail+airline). Steps = agent
tool calls. Primary: write-tool calls only (name contains modify/cancel/
return/exchange/update/create/delete/book/transfer/send or known write
list from data inspection of tool names only, frozen in code before
outcomes). Correctness: exact name+kwargs match to a not-yet-consumed
gold action in task info; else wrong (mislabels legitimate deviations —
stated limit). Episodes with zero write steps excluded, count reported.

## Constructed confidence signal (ours, post-hoc — stated)
Cross-fitted correctness predictor: logistic regression (own implementation,
L2=1.0, standardized) on features [step index, step fraction, steps
remaining, prior wrong count in episode, tool-name one-hot top tools,
domain, model], cross-fitted by task_id (5 folds, seeded): confidence =
predicted P(correct) out-of-fold. This is not the agent's uncertainty.

## Policies / estimand (accounting only, no intervention)
Calibration/test split by task_id (seeded, half tasks each; all episodes
of a task same side). Budget 0.15 asks/step primary (0.10/0.25 sens.),
cost_ratio 20, ask resolves with reliability 1.0 primary / 0.85 sens.
Loss per episode = asks*1 + wrong commits not asked *20 (+ (1-p)*20
expected per ask under noisy). Asked wrong step counts resolved (accounting
assumption). Policies: never, independent (pooled confidence threshold),
position-allocated (weight 1+0.5*steps_remaining normalized by mean),
estimated-weight (weight by position bucket [first/middle/last third]:
calibration err_bucket*(1+damage), damage = P(episode reward 0 | wrong
in bucket)-P(reward 0 | no wrong in bucket), clipped >=0; threshold
scaled by weight as Exp1). Matched ask rates required |diff|<0.01.
Primary: estimated minus independent paired loss/episode, bootstrap
clustered by task_id (2,000). Secondary vs position, vs never.
Claim only if CI excludes 0 and rates match.

## Power
Effective n ~165 tasks. If paired SD 2, MDE~0.44/episode at task level.
Report interval as bound; inconclusive is a valid result. No retune.

## Limits (frozen)
No causal ask effect; propagation is pricing/accounting, recorded later
steps not repaired; signal post-hoc; gold matching mislabels; outdated
tasks; clustering by task. Mechanism/accounting on real traces only.
Verification: independent recomputation from saved per-episode losses.
