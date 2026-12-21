# Sequential gates — three experiments synthesis (2026-12-21)
Prior: position-allocated vs independent on HotpotQA TF-IDF +0.093
[−0.018,+0.206] (failed). Synthetic: allocated won under strong
contamination. All protocols frozen pre-run, matched ask rates,
cluster bootstrap, independent recomputation, $0, nothing pushed.

## 1. Estimated-weight HotpotQA TF-IDF — WORKED
w=[0.171,0.515] (err 0.158/0.515, damage 0.084).
Est−ind −0.312 [−0.475,−0.147]; est−position −0.405 [−0.603,−0.210].
Consistent budgets/noisy. Asks shift to hop2 (24.8% vs 5.5%).

## 2. τ-bench longer chains — INFEASIBLE live; observational NO
Live infeasible $0/CPU (no scores, no local model, ask needs live LLMs;
feasibility report). Observational: 1,542 eps, 153 tasks, mean 1.79
write steps, constructed signal AUROC 0.707, weights near-flat
[0.53,0.53,0.60]. Est−ind +0.205 [−0.051,+0.599] task-clustered,
underpowered (MDE~0.78). No demonstrated advantage; accounting only.

## 3. MiniLM HotpotQA — WORKED (but retriever not stronger)
Truncated MiniLM base worse (hop2 43.0% vs TF-IDF 47.0%), damage=0,
w=[0.174,0.583]. Est−ind −0.547 [−0.708,−0.381], consistent arms.

## Condition map — when sequential allocation pays
Pays when: per-position error rates differ strongly AND weights are
estimated from calibration (err × measured damage). Effect here is
dominated by error-rate weighting; damage term small (Exp1) or zero
(Exp3) — downstream-damage weighting remains unproven on real data.
Doesn't pay / unproven when: weights assumed from position (prior
failure), weights near-flat (τ-bench buckets), signal constructed/
weak, effective n small (task clustering), write chains short.
Asking itself pays in all testbeds; allocation is second-order and
conditional. Next honest test: live multi-step with real scores
(GPU-tier open model on τ-bench) or a testbed with strong measured
contamination + comparable per-step error rates, separating err vs
damage weighting (ablate w=err only vs err×(1+damage)).
Checker: fresh-context check of Reports 1–2 found one mismatch
(Exp2 budget-0.25 ask rates unmatched 0.0102>0.01) — fixed in report;
all other numbers verified.
