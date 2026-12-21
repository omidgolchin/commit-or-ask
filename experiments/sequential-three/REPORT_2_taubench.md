# Exp 2 — τ-bench longer chains (2026-12-21)
Interventional version INFEASIBLE $0/CPU — see
../taubench/FEASIBILITY_2026-12-21.md (no candidate scores in published
trajectories; no local model fits/runs; ask counterfactual needs live
agent+user LLMs). Observational degraded version run per frozen
PROTOCOL_2_taubench_observational_2026-12-21.md.

Data: 1,542 episodes with write steps (of 1,980), 153 tasks, 2,762
write steps, mean 1.79 write steps/episode — write-chain is short even
though full trajectories are long. Step correct rate 64.4% (exact
gold match; mislabels legitimate deviations). Constructed confidence
(cross-fitted by task) AUROC 0.707 for correctness.
Estimated bucket weights ~[0.53,0.53,0.60] — nearly flat: error rates
and reward-damage barely differ by position bucket.

Primary budget 0.15 (ask est 0.1636 vs ind 0.1717, matched within 0.01):
loss/ep never 13.269, independent 9.444, position 9.867, estimated 9.648.
**Estimated−independent = +0.205 [−0.051,+0.599]** cluster bootstrap by
task — includes 0, point favours independent: NO demonstrated advantage.
Budget 0.10: −0.004 [−0.195,+0.213]; 0.25: +0.047 [−0.148,+0.190]
(ask rates 0.2871 vs 0.2768, |diff|=0.0102 — just over the 0.01 match
rule, so that arm supports no claim either way);
noisy: +0.159 [−0.056,+0.494]. Task-level MDE ~0.78 — underpowered
for effects of Exp1 size (0.31); interval is the bound.
Verification: recomputed from saved per-episode losses exactly.
Limits (frozen): accounting only, no causal ask effect, post-hoc signal,
gold-matching mislabels, outdated tasks, clustering. Why it didn't work:
weights near-flat (nothing to allocate by), short write chains, weak
constructed signal, low effective n. This does not test live sequential
allocation; it bounds the observational version.
