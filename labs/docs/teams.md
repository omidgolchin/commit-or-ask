# Research-team pipelines: priced bands, queues, minutes

Field study 2 (2026-12-30,
`experiments/repo-field-study2-2026-12-30/`) read agent-lab,
inspection, materials, annotation and HIL-robotics repos. Scores
exist in-frame; candidate sets are rarely logged; thresholds are
constants, coverage targets, F1, argmax or turn caps; human help
is unpriced; ask-rate versus error avoided is reported nowhere.
`teams.py` prices those decisions around the pipeline you already
run. It trains nothing, plans nothing, platforms nothing —
acquisition, query strategies, conformal sets and deferral
training stay with their owners.

Prices are always yours. No scrap, escape, test or minute cost is
invented here, because a default would be a claim about someone
else's line. Probabilities must be calibrated; audit first when
unsure.

## Ask-rate metric (agent labs)

Clarification and escalation are asks; approval is a commit. Report them like one:

```python
from commit_or_ask_labs import ask_rate_report

report = ask_rate_report(decisions)  # dicts with action, correct?
report["asks_per_100"], report["errors_avoided_per_100_labelled_asks"]
```

Without gold, errors-avoided is `None`, never estimated. Inspect
approver recipe: [recipes.md](../../docs/recipes.md).

## Inspection PASS / REVIEW / REJECT

An F1-adaptive threshold weights false scrap and escaped defect
symmetrically. Price them separately, with inspector minutes:

```python
from commit_or_ask_labs import inspection_band, inspection_decisions

band = inspection_band(scrap_cost=10, escape_cost=100,
                       review_minutes=2, inspector_minute_cost=1,
                       review_reliability=1.0)
# pass below p_defect 0.02, reject above 0.80, review between;
# band_exists is False when inspector time is too expensive
# for a review tier to pay at all.

result = inspection_decisions(
    rows, scrap_cost=10, escape_cost=100, review_minutes=2,
    inspector_minute_cost=1, review_reliability=1.0,
    category_costs={"cosmetic": {"escape_cost": 1, "scrap_cost": 1}},
    capacity_minutes=480)  # human-time cap, downgrades flagged
```

`evaluate_inspection` prices the band against the incumbent
`(pass_below, reject_above)` pair on labelled parts, paired
bootstrap CI included.

## Materials pred + sigma

Pool screening emits pred+sigma, then top-k. Convert to a
calibrated pass probability, check sigma earns its band, then
commit / test / reject priced:

```python
from commit_or_ask_labs import materials_decisions, sigma_validity_check

check = sigma_validity_check(rows, tau=5.0)   # earned / abstain
# abstain when AUROC < 0.55 or ECE > 0.10: an overconfident
# sigma does not get a test band.
result = materials_decisions(rows, tau=5.0,
                             false_commit_cost=100,
                             missed_cost=100, test_cost=5,
                             test_budget=50, test_reliability=1.0)
```

`test_reliability` is required: 1.0 declares a validation assay
revealing pass/fail exactly; lower values price residual error.
Noisy information-creating tests belong in `screening.value_of_test`. This is
the stop/commit gate around a planner, not another acquisition
function. `direction="below"` for pass-is-low properties (energy
above hull).

## Embeddable queue policy

In front of the annotation/review queue you already have:

```python
from commit_or_ask_labs import QueuePolicy

selection = QueuePolicy(budget_minutes=480, audit_share=0.1,
            review_reliability=1.0).select(rows)
# active: expected loss avoided per reviewer minute, highest first
# audit: random slice, minutes reserved, kept separate from
#        active labels -- auditing only flagged cases teaches
#        you about suspicion, not the population
```

Rows carry `expected_loss` (or `p_error` + `error_cost`) and
`review_minutes`. The budget is a hard human-time cap.

## Intervention-minute budgeting (HIL)

```python
from commit_or_ask_labs import intervention_budget

result = intervention_budget(episodes, minute_budget=120,
                             minute_cost=1, failure_cost=100,
                             uplift=0.9)
```

Greedy by net benefit per minute under the cap, labelled greedy.
Interventions that do not pay even uncapped are never selected.
Safety stops are never priced here: a hard safety gate stays a
hard gate; this budgets discretionary interventions around it.
`uplift` is your stated assumption, reported back.

## Per-candidate logging

Log the candidate set, not just the winner, so tomorrow's audit
has something to audit:

```python
from commit_or_ask_labs import (
    candidate_log_rows, from_candidate_log, from_detection_log,
    write_candidate_log,
)

rows = candidate_log_rows(cases, labels=labels, gold=gold)
write_candidate_log(rows, "candidates.jsonl")
back = from_candidate_log("candidates.jsonl")  # rank order
```

`from_detection_log` groups Ultralytics-style detection rows by
image (best score per class) with the stated caveat: detections
are not mutually exclusive candidates.

## Threshold-semantics translation

What does your incumbent constant actually promise?

```python
from commit_or_ask_labs import translate_threshold

translate_threshold(0.75, "confidence_cut")
# implied_max_cost_ratio 4.0: committing at p >= 0.75 is
# priced-consistent only if a wrong commit costs at most
# 4 asks. Agree with your own constant, or re-cut.
translate_threshold(0.1, "coverage_target")
# guarantee stays with the conformal set; singleton filtering
# changes conditional error -- no priced equivalent is faked.
```

Semantics: `confidence_cut`, `verbalised_0_100`,
`coverage_target`, `risk_alpha`, `f1_threshold`, `reject_share`,
`margin_cut`. `threshold_semantics_table()` returns all of them.
No semantics is converted into another's guarantee.

## Validation and limits

Known-truth simulation (`experiments/teams-2026-12-30/`): priced
inspection band loss/part 1.94 vs symmetric incumbent 15.22 at
scrap 10 / escape 100 / review 2 — with review on 92% of parts,
because review is cheap at those prices; that rate is the price
talking, and `capacity_minutes` is how you cap it. Sigma check:
calibrated earned (AUROC 0.924, ECE 0.017), sigma/4 overconfident
abstains (ECE 0.123). Materials realised loss 3.61/candidate.
Queue policy covered expected loss 4482 vs 1113 uncertainty-order
under heterogeneous costs (simulation, labelled). Tau-bench
write-gate: accounting only on stored observational results —
constructed confidence AUROC 0.707, no demonstrated allocation
advantage, trajectories carry no per-step scores; a live priced
write gate remains untested. No real deployed system was
measured; these are arithmetic checks, not deployment evidence.
