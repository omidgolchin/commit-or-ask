# Exp 1 — estimated-weight allocation, HotpotQA TF-IDF (2026-12-21)
Protocol frozen pre-run: PROTOCOL_1_estimated_weight_2026-12-21.md.
Calibration weights: err hop1 0.158, hop2 0.515; measured downstream
damage d1=0.084; w=[0.171, 0.515] (hop2 weighted ~3x hop1).
Thresholds: independent 0.0114; position [0.0144,0.0096];
estimated [0.0052,0.0156]. Estimated asks by hop: 5.5% / 24.8%
(vs independent 11.7%/19.0%, position 14.4%/16.4%).

Primary (budget 0.15, ask rates est 0.1516 vs ind 0.1537, matched):
loss/ep never 13.935, independent 10.639, position 10.732,
**estimated 10.328. Estimated−independent = −0.312 [−0.475,−0.147]**
— CI excludes 0: estimated-weight allocation beats independent.
Estimated−position = −0.405 [−0.603,−0.210]. Both-gold 55.1% vs 53.0%.
Sensitivity: budget 0.10 −0.161 [−0.293,−0.025]; 0.25 −0.489
[−0.674,−0.299]; noisy-ask 0.85 −0.396 [−0.594,−0.187]. Consistent.
Paired SD 5.09, MDE80 0.234 < observed 0.312.
Verification: verify_exp1.py recomputes deltas from saved per-episode
losses exactly. Limits: oracle-ask, TF-IDF, 2 hops, one benchmark.
Interpretation: allocation pays when weights reflect where errors are
(error rate) and measured damage, not position assumed. Note weight is
dominated by err ratio (3.3x); damage term is small (1.084x) — this
experiment cannot separate err-weighting from damage-weighting.
