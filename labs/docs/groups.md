# Group-constrained thresholds

One threshold can meet an overall wrong-commit budget while one
subgroup — clinical site, scanner, product type, demographic
group — carries a far higher wrong-commit rate. Selective
prediction can magnify subgroup disparities as coverage falls,
and deployed clinical triage performance varies by site and
subgroup at a fixed threshold (a 2026 TB CAD review: threshold
is "not a portable algorithm property but a context-specific
clinical resource-allocation policy", recommending operating
points under explicit sensitivity/capacity constraints with
subgroup audit). `group_report` diagnoses; this door acts.

```python
from commit_or_ask_labs import fit_group_thresholds, evaluate_group_gate

fit = fit_group_thresholds(cal_cases, cal_gold, cal_groups,
                           ceiling=0.01, signal="top1",
                           score_type="probabilities")
out = evaluate_group_gate(fit, test_cases, test_gold, test_groups,
                          cost_ratio=20)
# worst-group wrong rate, ask rate, loss: group vs single threshold
```

Per-group threshold = least-asking threshold meeting the declared
wrong-commit ceiling on calibration. Small groups get the overall
threshold and are named; unseen groups at evaluation likewise.
Calibration constraints do not guarantee held-out rates: the
per-group ceiling is met on calibration point estimates, with
no finite-sample guarantee per group (small groups have the
noisiest estimates, which is where a guarantee would matter
most; certified subgroup risk control is Learn-then-Test /
conformal territory, not this door). The evaluation reports the
gap and per-group ceiling compliance held-out.

Governance: group definitions and whether per-group thresholds
are permissible are your decision; in regulated settings this may
need legal/ethical review. Audit/pricing tool, not a fairness
certification.

Measured 2026-12-23 (`experiments/discipline-expansion-2026-12-23/`,
addendum protocol): AI4I product types L/M/H (synthetic dataset,
real group structure), ceiling 1% wrong commits/case. Held-out:
worst-group wrong rate 1.15% (single) -> 1.00% (group), all 3
groups meet ceiling vs 2/3 single, ask rate 20.6% -> 21.0%,
loss at cost 20: 0.394 -> 0.382. Modest, conditional — groups
here differed little; the door matters when they differ more,
and the evaluation says so either way.
