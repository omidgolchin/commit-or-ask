# Changelog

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
