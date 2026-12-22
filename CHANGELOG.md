# Changelog

## Unreleased
- Real-data fixes (2026-12-22, from BANKING77 / AG News / FEVER
  runs in `experiments/real-data-2026-12-22/`; version stays
  0.5.0 until release):
  - Performance: rank-based AUROC O(n log n) everywhere (gate,
    compare_signals bootstrap via counted resamples); threshold
    search (price/budget/ceiling, compare, escalation grid) is
    a sorted-prefix sweep instead of rescanning per candidate;
    bootstrap delta_L/ask-rate use per-unit aggregates;
    `grouped_split` swap search bisects by group size instead
    of O(G^2) pair enumeration with list scans.
  - Labels: flat shared label list accepted (broadcast) in
    triage/flag_cases/review_queue/quick_report (and
    decide_many/rank_label_next/grouped_split), per-case lists
    kept; errors name both shapes; quick_report validates flat
    labels instead of silently ignoring them.
  - case_id preservation: adapters and `read_logged_scores`
    return an `AdapterResult` (still unpacks as the 4-tuple)
    carrying `.case_ids`; CLI triage/review queues carry the
    input case_id into exports. `review_queue`/`triage`/
    `flag_cases`/`quick_report` accept per-case `contexts`
    reviewer payload, included in CSV/JSONL/markdown exports.
  - Degeneracy warnings: priced thresholds that always-ask or
    always-commit on calibration are flagged in
    `threshold_info` (`cost_ratio=N` entries) and warned at
    fit; evaluate rows and markdown call out degenerate doors.
    `EscalationGate` warns at fit that one tier is dominated
    (constant tier losses: the cheaper effective price always
    wins), exposes `dominated_tier`/`fit_rates`/effective
    prices, and documents the price-ordering consequence.
  - `markdown_report(context=...)`: a string is one block, a
    list is lines; other types raise instead of rendering a
    string character-per-line.
  - Report honesty: bootstrap unit and n_groups stated in
    markdown (with a few-clusters caveat); thresholds printed
    with adaptive precision so distinct cuts never render
    identically; per-group table states its price.
  - CLI/quick_report grouped split warns loudly that group is
    the split unit (not a reporting stratum) and names the
    groups on each side, in stderr (CLI) and the report header.
  - `check_scores` saturation also triggers on margin share
    (>=10% of margins > 0.99), not only score range > 50;
    `from_topk(complete=True)` suppresses the truncation
    warning for complete candidate lists.
  - New, admission-gated in `docs/admission-gate.md`:
    `fit_temperature`/`apply_temperature` (NLL temperature for
    saturated scores), `write_logged_scores` (writer
    round-tripping `read_logged_scores`, incl. top-k
    known-wrong encoding), `score_type="scores"` (generic
    similarities/raw scores: raw margin, no probabilities
    warning), and answer-reliability sensitivity rows in
    `evaluate`/`build_report`/markdown (default 1.0/0.9/0.8).

## 0.5.0
- External-review fixes (2026-12-21): `evaluate`/`build_report`
  default to the cost ratios the gate was fitted for; CLI
  `--version`; packaging metadata (SPDX licence, project URLs,
  Python classifiers); `CITATION.cff`; sequential results moved to
  `docs/sequential.md` with the condition map stated both ways
  (estimated loses to allocated on the bundled simulator);
  experiment scripts/protocols/reports/results committed under
  `experiments/`; persona panel labelled as written design
  personas, not user research; API reference regenerated complete.
  Re-review fixes folded in before release: hidden docstrings
  restored, sequential interval corrected, experiments rerun
  steps documented.

- Partial/low-friction use (`partial` module): no-gold `triage`,
  flag-only `flag_cases`/`Gate.flag`, `review_queue` +
  `export_review_queue` (CSV/JSONL/markdown), threshold-free
  `uncertainty_curve`, one-liner `quick_report` (full report
  with gold, triage report without -- no invented delta_L), and
  drop-in `wrap_predict` score logging. CLI gains `triage` and
  `curve` subcommands; `evaluate`/`report` on too-little-gold
  logs degrade to the triage report. Persona panel + friction
  audit in docs; 14 new tests (94 total).
- Correctness/claims pass: CLI always reports the chosen cost
  ratio and states budget/target pricing; doors combine
  consistently. Top-k truncation warning corrected -- no signal
  survives truncation unchanged (renormalisation inflates
  margin/top1); `top_k` reachable from `Gate`/`fit`/`check_scores`
  and adapters warn. Adapter gold handling: NaN/None is unknown,
  integral-float and numpy-integer gold accepted, duplicate labels
  and out-of-range gold are errors, `from_predict_proba` gold
  outside the classes is an error. Refit clears stale thresholds;
  changing gate settings after fit invalidates them. Validation
  throughout (finite positive prices/ratios, enums, gold ranges,
  length alignment, n_boot). Achieved ask rates surfaced with the
  ties caveat; oracle described as a global cap, not matched-rate;
  answer-reliability model documented and shadow prevented-count
  reported as a reliability expectation. `decide_step` defaults
  to policy="estimated". README sequential real-data disclosure:
  experiment loss model vs library model, oracle-answer asks.

## 0.4.0
- Signal comparison (`compare_signals`), shadow mode (`ShadowGate`).
- Sequential gates (`SequentialGate`): position-allocated and
  calibration-estimated (`policy="estimated"`) ask-budget allocation
  across episode steps, matched-rate evaluation, synthetic simulator.

## 0.3.0
- Adapters (top-k, JSONL, dataframe, predict_proba), CLI, markdown
  report, grouped split, partial gold, label-next ranking, cost
  worksheet, domain examples.

## 0.2.0
- Budget/target threshold modes, noisy answers, shift check,
  per-group report, clarification question, escalation gate,
  score sanity checks.

## 0.1.0
- Priced commit-or-ask gate, evaluation with random-gate control,
  risk-coverage curve, sample-size helpers.
