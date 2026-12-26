# Ranked scenarios validation (2026-12-26)
Protocol + addenda in PROTOCOL.md; numbers in results.json;
rerun: python3 run_validation.py (pure Python, data already in repo).

Cascade (cost 20, defer 1): BANKING77 defer 23.3%, delta vs
always-cheap -0.326 [-0.588,-0.038], vs random -0.465; AG News
defer 21.3%, -0.266 [-0.422,-0.118], vs random -0.370; FEVER
defer 0.6%, -0.074 [-0.188,0.004] weak (margin saturation).
Negatives kept: v1/v2 expensive models not stronger than cheap,
cascade correctly refused to defer / lost; pays only when
expensive is stronger on deferred slice. Cheap = small-vocab NB,
expensive = NB+centroid ensemble, weak models by design.

Selective regression (ridge, leverage-scaled interval): price
door degenerate at ask_cost=1 scaled (ask 65-99.9%). Budget-10%
addendum: concrete -0.123 [-0.236,-0.036]; superconductivity
+0.030 [0.016,0.043] harmful (width anti-ranks); AI4I +0.000 null.

Pacing (real cases, synthetic surge overlay, budget 10%):
proportional 2.834/1.976 vs front-loaded 3.769/2.737 vs oracle
2.853/1.968 (BANKING77/AG News); reserve worse than proportional
both. Forecast = realised arrivals; forecast error unmodelled.

Learning-to-defer adapter: unit tests on documented shape only.
