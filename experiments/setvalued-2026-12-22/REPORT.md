# Set-valued validation (2026-12-22)

Protocol frozen in PROTOCOL.md before the run. Budget door ask_budget=0.10 priced at cost_ratio=20 is the primary comparison; delta_L negative is good; CIs are 95% bootstrap (1,000 resamples, threshold frozen). Primary signal predeclared: set_margin.

## hotpotqa top-2, loss=missing [primary] (TF-IDF question vs 10 paragraphs, seeded half split; cal 3702 / test 3703)

Always-commit wrong-set rate 0.664; single-candidate top1-top2 margin AUROC vs wrong set 0.522; mean missing gold 0.728, mean false members 0.728, exact-set rate 0.336 (recorded-gold cases).

| signal | AUROC | budget dL [CI] | ask | wrong sets/100 | dL vs random [CI] | price5 dL (ask) | price20 dL (ask) |
|---|---|---|---|---|---|---|---|
| set_margin | 0.715 | -1.555 [-1.724, -1.386] | 0.098 | 58.1 | -0.355 [-0.530, -0.190] | -2.312 (0.979) | -12.266 (0.999) |
| weakest | 0.644 | -1.602 [-1.773, -1.419] | 0.110 | 57.8 | -0.253 [-0.425, -0.084] | -2.317 (0.999) | -12.265 (0.999) |
| coverage | 0.656 | -1.704 [-1.878, -1.523] | 0.106 | 57.3 | -0.408 [-0.587, -0.240] | -2.320 (0.997) | -12.273 (0.997) |
| mean_member | 0.626 | -1.538 [-1.708, -1.371] | 0.104 | 58.2 | -0.258 [-0.423, -0.100] | -2.319 (1.000) | -12.276 (1.000) always-ask |

## hotpotqa top-1, loss=any_false [secondary] (TF-IDF question vs 10 paragraphs, seeded half split; cal 3702 / test 3703)

Always-commit wrong-set rate 0.162; single-candidate top1-top2 margin AUROC vs wrong set 0.823; mean missing gold 1.162, mean false members 0.162, exact-set rate 0.000 (recorded-gold cases).

| signal | AUROC | budget dL [CI] | ask | wrong sets/100 | dL vs random [CI] | price5 dL (ask) | price20 dL (ask) |
|---|---|---|---|---|---|---|---|
| set_margin | 0.823 | -0.702 [-0.823, -0.588] | 0.081 | 12.3 | -0.521 [-0.637, -0.409] | -0.272 (0.365) | -2.478 (0.681) |
| weakest | 0.759 | -0.700 [-0.818, -0.571] | 0.105 | 12.2 | -0.465 [-0.585, -0.356] | -0.193 (0.320) | -2.330 (0.700) |
| coverage | 0.816 | -0.869 [-0.995, -0.740] | 0.103 | 11.3 | -0.639 [-0.759, -0.509] | -0.280 (0.309) | -2.419 (0.617) |
| mean_member | 0.759 | -0.700 [-0.818, -0.571] | 0.105 | 12.2 | -0.465 [-0.585, -0.356] | -0.193 (0.320) | -2.330 (0.700) |

## hotpotqa top-3, loss=missing [secondary] (TF-IDF question vs 10 paragraphs, seeded half split; cal 3702 / test 3703)

Always-commit wrong-set rate 0.502; single-candidate top1-top2 margin AUROC vs wrong set 0.514; mean missing gold 0.537, mean false members 1.535, exact-set rate 0.002 (recorded-gold cases).

| signal | AUROC | budget dL [CI] | ask | wrong sets/100 | dL vs random [CI] | price5 dL (ask) | price20 dL (ask) |
|---|---|---|---|---|---|---|---|
| set_margin | 0.595 | -1.116 [-1.259, -0.969] | 0.105 | 44.1 | -0.171 [-0.320, -0.031] | -1.514 (0.984) | -9.048 (0.998) |
| weakest | 0.541 | -1.048 [-1.203, -0.905] | 0.107 | 44.5 | -0.076 [-0.223, 0.061] | -1.511 (1.000) | -9.046 (1.000) always-ask |
| coverage | 0.638 | -1.332 [-1.494, -1.165] | 0.105 | 43.0 | -0.384 [-0.538, -0.236] | -1.515 (0.996) | -9.050 (0.996) |
| mean_member | 0.595 | -1.092 [-1.243, -0.954] | 0.102 | 44.3 | -0.168 [-0.313, -0.031] | -1.511 (1.000) | -9.046 (1.000) always-ask |

## banking77 top-3, loss=missing [primary] (top-10 truncated NB logits, split as logged; cal 1998 / test 3080)

Always-commit wrong-set rate 0.098; single-candidate top1-top2 margin AUROC vs wrong set 0.835; mean missing gold 0.061, mean false members 2.061, exact-set rate 0.000 (recorded-gold cases).

| signal | AUROC | budget dL [CI] | ask | wrong sets/100 | dL vs random [CI] | price5 dL (ask) | price20 dL (ask) |
|---|---|---|---|---|---|---|---|
| set_margin | 0.152 | 0.080 [0.070, 0.090] | 0.080 | 9.8 | 0.157 [0.138, 0.177] | 0.000 (0.000) | -0.956 (0.998) |
| weakest | 0.129 | 0.082 [0.073, 0.093] | 0.082 | 9.8 | 0.161 [0.143, 0.182] | 0.000 (0.000) | -0.950 (0.998) |
| coverage | 0.885 | -0.953 [-1.112, -0.802] | 0.125 | 4.4 | -0.834 [-0.964, -0.698] | -0.108 (0.066) | -1.406 (0.341) |
| mean_member | 0.885 | -0.953 [-1.112, -0.802] | 0.125 | 4.4 | -0.834 [-0.964, -0.698] | -0.108 (0.066) | -1.406 (0.341) |

## banking77 top-5, loss=missing [secondary] (top-10 truncated NB logits, split as logged; cal 1998 / test 3080)

Always-commit wrong-set rate 0.062; single-candidate top1-top2 margin AUROC vs wrong set 0.821; mean missing gold 0.024, mean false members 4.024, exact-set rate 0.000 (recorded-gold cases).

| signal | AUROC | budget dL [CI] | ask | wrong sets/100 | dL vs random [CI] | price5 dL (ask) | price20 dL (ask) |
|---|---|---|---|---|---|---|---|
| set_margin | 0.135 | 0.081 [0.070, 0.090] | 0.081 | 6.2 | 0.099 [0.083, 0.116] | 0.000 (0.000) | 0.000 (0.000) |
| weakest | 0.121 | 0.081 [0.072, 0.091] | 0.081 | 6.2 | 0.100 [0.084, 0.117] | 0.000 (0.000) | 0.000 (0.000) |
| coverage | 0.878 | -0.605 [-0.730, -0.479] | 0.129 | 2.5 | -0.575 [-0.690, -0.457] | -0.043 (0.048) | -0.755 (0.278) |
| mean_member | 0.878 | -0.605 [-0.730, -0.479] | 0.129 | 2.5 | -0.575 [-0.690, -0.457] | -0.043 (0.048) | -0.755 (0.278) |

## fever top-2, loss=missing [primary] (NB logits, 3 candidates, split as logged; cal 1499 / test 1501)

Always-commit wrong-set rate 0.143; single-candidate top1-top2 margin AUROC vs wrong set 0.578; mean missing gold 0.143, mean false members 1.143, exact-set rate 0.000 (recorded-gold cases).

| signal | AUROC | budget dL [CI] | ask | wrong sets/100 | dL vs random [CI] | price5 dL (ask) | price20 dL (ask) |
|---|---|---|---|---|---|---|---|
| set_margin | 0.451 | -0.059 [-0.150, 0.021] | 0.088 | 13.6 | 0.105 [0.019, 0.184] | 0.000 (0.000) | -1.867 (0.997) |
| weakest | 0.426 | -0.049 [-0.135, 0.024] | 0.085 | 13.7 | 0.109 [0.027, 0.185] | 0.000 (0.000) | -1.867 (0.997) |
| coverage | 0.626 | -0.318 [-0.464, -0.191] | 0.081 | 12.3 | -0.167 [-0.302, -0.046] | -0.029 (0.121) | -1.831 (0.967) |
| mean_member | 0.626 | -0.318 [-0.464, -0.191] | 0.081 | 12.3 | -0.167 [-0.302, -0.046] | -0.029 (0.121) | -1.831 (0.967) |

## Interpretation (post-run)

The predeclared primary signal failed where scores are saturated probabilities. set_margin AUROC 0.152 on BANKING77 top-3 and 0.451 on FEVER top-2 -- inverted: when the top candidate takes ~all the mass, weakest member and boundary gap are ~0, and larger values mean a flatter distribution, i.e. a harder case. Its budget door there is worse than random (BANKING77 dL 0.080, vs random 0.157; FEVER dL -0.059 with CI including 0, vs random 0.105). Coverage (mass in set) won the budget door on all three primary arms (HotpotQA -1.704, BANKING77 -0.953, FEVER -0.318, all CIs excluding 0 and beating random), including HotpotQA cosines where set_margin had the best AUROC (0.715 vs coverage 0.656) but not the best budget saving. mean_member is coverage/k exactly on probability scales with fixed k (identical rows on BANKING77/FEVER), not a separate signal there. The single-candidate top1-top2 margin ranks wrong sets near chance on HotpotQA top-2 (0.522) -- the second paragraph is invisible to it -- and well on BANKING77 (0.835), where top-1 confidence proxies mass-in-top-3. Price doors at cost_ratio=20 ask ~everything wherever the wrong-set rate is high (HotpotQA ask 0.997), pricing always-asking; the budget door is the deployable comparison, as in prior runs. Design response, disclosed in PROTOCOL.md addendum 2: default signal is coverage, fit() warns on a calibration-inverted signal.

HotpotQA gold-set sizes in the cached validation split: {"2": 7405} (paragraph indices whose title is a supporting title; duplicate titles can make a gold set larger than 2).

Limits: TF-IDF is a weak retriever, NB logits are saturated, BANKING77 scores are a truncated top-10 (coverage mass renormalised over 10 of 77 candidates). HotpotQA top-2 cannot distinguish loss modes (|committed| = |gold| = 2 for nearly all cases: missing = any_false = exact there); exact/any_false as distinct modes get real-data evidence only from the HotpotQA top-1 any_false secondary arm, the rest is unit/synthetic. No source has variable-size multi-label gold. Ask resolves the set at reliability 1.0 in these numbers. Binary set loss: missing three gold members costs the same as missing one.
