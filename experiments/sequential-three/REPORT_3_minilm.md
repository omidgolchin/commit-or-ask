# Exp 3 — MiniLM retriever, HotpotQA (2026-12-21)
Protocol frozen pre-run + addendum (256 chars/64 tokens truncation).
Base test: hop1 81.3%, hop2 43.0% (worse than TF-IDF 83.3/47.0 —
truncated MiniLM is not stronger here; both-gold never 34.5% vs 39.9%).
Propagation: hop2 acc 42.5% given hop1 correct vs 45.5% given wrong —
no measured contamination (calibration damage clipped to 0).
Weights w=[0.174,0.583] (pure error-rate ratio 3.3x).
Primary budget 0.15 (ask est 0.1431 vs ind 0.1438 matched):
loss never 15.134, independent 12.148, position 12.312, estimated 11.601.
**Estimated−independent = −0.547 [−0.708,−0.381]**; est−position
−0.711 [−0.901,−0.502]. Both-gold 49.4% vs 46.4%.
Sensitivity consistent: 0.10 −0.298, 0.25 −0.801, noisy −0.438, all CIs excl 0.
Verification: delta recomputed from saved per-episode losses exactly.
Interpretation: estimated-weight advantage replicates and grows, but
mechanism is error-rate weighting (damage=0), not downstream damage.
Stronger-retriever hypothesis not tested as intended because truncated
MiniLM underperformed TF-IDF; allocation effect is robust to retriever.
