# Interop: wrapping adjacent libraries

Wrap, don't rebuild. Mature neighbours already estimate
uncertainty, calibration, coverage, drift, explanations,
informativeness, and judge quality. This library converts an
explicitly labelled score into a priced commit-versus-ask
decision and accounts for the review queue. The adapters in
`commit_or_ask.interop` consume those libraries' **output
shapes** duck-typed and import none of them; the core stays
zero-dependency.

Semantic guardrail, everywhere below: conformal p-values,
prediction-set size, drift share, SHAP magnitude,
active-learning utility, and LLM-judge scores are **not**
probabilities that a prediction is correct. Calibrate the
gate on human-labelled data before trusting a threshold
derived from them, or use them as ask triggers, not as
P(correct).

## Inventory: who owns what, what we wrap

| Neighbour | Owns | Shape we consume | Adapter |
|---|---|---|---|
| MAPIE (BSD-3, active) | conformal sets/intervals, risk control | `predict`/`predict_set` second output, boolean (n, classes[, alphas]); intervals (lower, upper) | `from_prediction_sets`, `from_prediction_intervals` |
| crepes (BSD-3, active) | conformal p-values/sets, Mondrian | `predict_p` (n, classes); `predict_set` binary or label lists | `from_conformal_pvalues`, `from_prediction_sets` |
| scikit-learn (BSD-3) | calibration (Platt/isotonic/temperature), estimators | `predict_proba` + `classes_` | `from_predict_proba` (existing) |
| netcal (Apache-2.0) | confidence calibration, ECE | `transform(confidences)` same shape | `apply_calibrator` |
| incerto / scikit-fallback (MIT/BSD-3, young) | selective heads, reject rules | confidences + rejection mask | `from_rejection_mask` |
| Evidently (Apache-2.0, active) | drift reports/monitoring | snapshot dict (`dataset_drift`, `drift_share`), searched recursively (schema moves by version) | `drift_verdict` |
| alibi-detect (**BSL 1.1 since 0.11.5** — production use may need a commercial licence; parser only, not a recommendation) | drift/outlier detectors | `predict` dict `data.is_drift/p_val/threshold` | `drift_verdict` |
| River (BSD-3) | streaming drift (ADWIN/DDM) | stateful alarm | not wrapped: streaming runtime is host work; feed its alarm into the same recalibrate decision `drift_verdict` names |
| scikit-activeml (BSD-3, active) / modAL (MIT, stale since 2023) | acquisition strategies | query indices | `active_learning_indices`, `modal_query_strategy` (generic indices handoff) |
| SHAP (MIT) / LIME (dormant release) | attributions | per-feature values or (feature, weight) pairs | `attach_explanations` |
| Ragas (Apache-2.0) / TruLens (MIT, API churning) | LLM/RAG judge metrics, tracing | per-record score dicts | `from_evaluation_scores` |
| BoTorch/Ax/scikit-optimize | Bayesian optimisation | posteriors | screening adapters (existing) |
| nonconformist, selective-predict, uncertainty-toolbox | — | dormant/alpha/stale | skipped as named targets; generic shapes above cover their outputs |

## What each adapter does for the persona

- **Conformal user (MAPIE/crepes):** singleton set commits,
  empty/multi asks, priced against gold with empirical
  coverage reported. Filtering to singletons changes the
  conditional error rate: MAPIE's marginal coverage does
  **not** automatically apply to the auto-committed subset,
  and the summary never claims it does. Non-empty sets with
  scores also yield SetGate-ready `set_cases`.
- **Regression/forecasting:** interval wholly one side of
  the action threshold commits, straddling asks. Distance
  to the boundary is the signal, not width alone.
- **Calibration user:** netcal-calibrated confidences enter
  the gate as probabilities; shape/range violations are
  errors, not silent fixes. sklearn's
  `CalibratedClassifierCV` calibrates from features — use
  `from_predict_proba` on it. Don't calibrate and evaluate
  the gate on the same labels without an honest split.
- **Selective-prediction user:** price your existing reject
  rule against always-commit on the same cases; compare a
  coverage-constrained policy with the cost-priced gate.
- **MLOps/drift:** one normalised verdict naming the next
  step — recalibrate on recent labelled data
  (`recalibration_plan`, `age_report`), not a threshold
  tweak. Drift share is batch context, never a per-case
  correctness score.
- **Labelling team:** label-next indices rank by threshold
  information value (which label flips decisions), distinct
  from active learning's model-improvement objective; both
  values stay visible, neither is merged into the other.
- **Reviewer/auditor:** top explanation features ride on
  the review row for the human answering the ask.
  Explanations never change ranking or decisions, and can
  anchor reviewers — fidelity is the explainer's claim.
- **RAG/LLM builder:** judge scores become accept/reject
  cases with provenance carried; a faithful answer can
  faithfully reproduce wrong retrieved material, so
  calibrate on human accept/reject labels first.

## Not built, deliberately

Conformalization, calibration methods, selective-head
training, drift tests, acquisition strategies, attribution,
LLM judges, tracing/observability, streaming runtime. Each
is owned by a mature neighbour or excluded scope; building
it here would duplicate them and weaken the zero-dependency
positioning.

Validation: `tests/test_interop.py` exercises every adapter
against fake outputs in the documented shapes above.
`tests/test_live_interop.py` runs real crepes end to end when
installed (`pip install "commit-or-ask[interop]"`); verified
locally 2026-12-30 with crepes 0.9.1 / scikit-learn 1.10.0
(prediction sets singleton/empty priced, p-values recovered).
It skips when crepes is absent, and a skip is unverified, not
verified. No wrapped library is installed in CI; live-install
checks against MAPIE/netcal remain unproven and are stated
as such.
