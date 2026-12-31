# Audit the constant you already run

Most systems that commit-or-ask already have a threshold: 0.75,
0.8, 0.5, 0.6 — a constant somebody chose, in a config file,
with no priced derivation in the repo (field study of 24 public
repos, 2026-12-30, `experiments/repo-field-study-2026-12-30/`).
Threshold *finding* is occupied ground. This guide is the other
job: **audit the incumbent constant offline, in your cost units,
before changing any serving behaviour.**

## The log you already have

One row per case, the shape review/moderation/routing systems
already log:

```csv
id,score,correct,route,error_cost,ask_cost
t-101,0.93,1,commit,20,1
t-102,0.41,0,review,20,1
t-103,0.87,,commit,20,1
```

- `score` — confidence-like, higher = more commit-worthy.
  0–1, or 0–100 verbalised confidence (normalised, scale
  reported; pass `--incumbent 75` on that scale).
- `correct` — would committing the top pick have been right?
  `1/0`, `true/false`, `correct/wrong`; blank = unknown,
  excluded from pricing, never counted wrong. Aliases
  (`confidence`, `is_correct`, prediction vs gold) are accepted;
  see `from_scalar_log`.
- `route` — what the incumbent did, when logged.
- `error_cost` / `ask_cost` — per-row prices, optional. A queue
  where one wrong commit costs 100 and another costs 2 is priced
  as such; without them, `--cost-ratio 20` prices one wrong
  commit as twenty asks.

## Run it

```bash
commit-or-ask audit log.csv --incumbent 0.75 --cost-ratio 20 --answer-reliability 1
commit-or-ask audit log.csv --incumbent 75 --cost-ratio 20 --answer-reliability 1 \
    --queue-out queue.csv --decision-record record.md
```

```python
from commit_or_ask import audit_scalar_log, markdown_audit_report

result = audit_scalar_log("log.csv", incumbent_threshold=0.75,
                          cost_ratio=20, answer_reliability=1.0)
print(result["recommendation"])
print(markdown_audit_report(result))
```

Known-correctness rows split calibration/test (whole groups held
out when a complete group column is present, with the groups on
each side named and achieved share reported; an incomplete
group column falls back to shuffle with a leakage warning).
The discrimination verdict is computed on calibration rows
only, so the earned/abstain gate does not peek at test labels. The priced threshold is
fitted on calibration only; the loss table — incumbent, priced,
always-commit, always-ask, random asking at the matched rate —
is measured on test, with a paired bootstrap interval for
priced-minus-incumbent. Fewer than 40 known rows: everything is
labelled in-sample/exploratory instead of pretending to a split.

## The refusal

If the score does not separate right from wrong (AUROC below
0.55, or too few labelled wrong/correct cases), the
recommendation is **do not price a gate from this score yet** —
the priced threshold is shown as a descriptive number only. A
threshold on a non-discriminating score spends asks
near-randomly, however clean the constant looks. The report also
shows error rate in the most-confident quartile: if the
confident slice is still error-heavy, no cut on this score makes
committing safe.

## Expected-loss queue

`result["queue"]` (or `--queue-out`) orders the priced gate's
ask set — unknown-correctness rows when the log has them (the
queue to work and label), else held-out rows descriptively;
`queue_basis` states which — by **expected loss avoided**,
`p_error_est × error_cost − ask_loss`, with `p_error_est` binned
empirically from calibration rows. A 0.99-confidence case whose
error costs 100 outranks a 0.81 borderline case whose error
costs 2 — the order recency and uncertainty queues get
backwards. Standalone: `expected_loss_queue(rows,
calibration_rows=...)`; in candidate-score space,
`review_queue(..., order="expected_loss", error_costs=[...])`
(uncalibrated `1 − top1_prob` proxy there, labelled per row).

## Assurance sample and overturns

Labelling only reviewed cases teaches nothing about the band
nobody looks at. `result["assurance_sample"]` is a seeded random
sample of the committed band (unknown-correctness rows when
available; `assurance_basis` states which); label it and measure:

```python
from commit_or_ask import assurance_sample, track_overturns

sample = assurance_sample(rows, threshold=0.75, n=100, seed=0)
report = track_overturns(sample, outcomes, alpha=0.02)
# overturn rate + Wilson interval + within/exceeds/inconclusive
# verdict against alpha, broken down by score quartile
```

## Decision record

`threshold_decision_record(result)` (CLI `--decision-record`)
exports the governance artefact a magic constant cannot
produce: decision, incumbent vs priced threshold, prices,
evidence sizes and split, discrimination verdict, assurance
sample, caveat. It also accepts a fitted `Gate`.

## Limits

- The log may be selection-biased: correctness known only for
  reviewed cases cannot price the committed band. That is what
  the assurance sample is for; the audit says so on every report.
- Prices are stated, not measured. Change them and the priced
  threshold moves; `sensitivity_curves` / `break_even_prices`
  (assurance guide) show how much room you have.
- Queue `p_error_est` orders work; it is not a per-case
  probability guarantee.
- Offline only. Shadow the priced threshold before replacing
  the constant in production.
