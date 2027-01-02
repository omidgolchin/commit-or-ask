# Documentation index

Start with the [README](../README.md), then the guide you need.

## Core

- [full-guide.md](full-guide.md): every feature in one place.
- [model-check.md](model-check.md): is the model good enough to act at all?
- [for-agents.md](for-agents.md): use it from a coding agent, with JSON output.
- [decision-models.md](decision-models.md): check the cutoff on Jev, OpenAI Decisions API and similar.
- [spine.md](spine.md) — one case, one decision, one queue underneath the doors; persistence and shadow-to-live.
- [usage.md](usage.md) — first run, partial use, doors, calibration
  discipline, deployment path.
- [audit.md](audit.md) — audit the incumbent constant on a scalar
  log: priced comparison, expected-loss queue, assurance sample,
  decision record.
- [recipes.md](recipes.md) — copy-paste integration snippets
  (LangGraph, FastAPI, HF pipelines, Label Studio/Argilla, MAPIE,
  LLMRouter, Inspect approver), zero framework dependencies.
- [api.md](api.md) — API reference generated from source signatures.
- [reliability.md](reliability.md) — what each door assumes asking does: the unified reliability/loss-model table (models are not interchangeable between doors).
- [citation.md](citation.md) — paste-ready BibTeX and per-method
  citation table.

- [assurance.md](assurance.md) — certified ceilings (Learn-then-Test / CRC), recalibrator race, AURC, break-even sensitivity.

## Labs: experiments in a separate package

These need `commit-or-ask-labs` and may change at any time. See
[labs/README.md](../labs/README.md).

- [missing.md](../labs/docs/missing.md): ask because something is missing, with robot instructions as the example.
- [outer-ring.md](../labs/docs/outer-ring.md) — before/after the decision: live monitor, ask design, expert routing, congestion price, act-and-correct.
- [teams.md](../labs/docs/teams.md) — research-team pipelines: inspection
  band, materials pred+sigma, queue policy, intervention minutes,
  candidate logging, threshold translation, ask-rate metric.
- [sequential.md](../labs/docs/sequential.md) — multi-step agents, ask-budget
  allocation, damage estimation, condition map both ways.
- [scorefree.md](../labs/docs/scorefree.md) — no scores: resampling agreement.
- [interop.md](../labs/docs/interop.md) — wrapping adjacent libraries (MAPIE/crepes/netcal/Evidently/SHAP/Ragas shapes).
- [perturbation.md](../labs/docs/perturbation.md) — deterministic systems:
  calibrated input perturbation.
- [setvalued.md](../labs/docs/setvalued.md) — committing a set/shortlist/plan.
- [action.md](../labs/docs/action.md) — robotics/manufacturing action commits,
  calibration enforcement.
- [screening.md](../labs/docs/screening.md) — experiment screening, EVSI,
  Bayesian-optimisation bridge.
- [requirements.md](../labs/docs/requirements.md) — requirement types,
  stakeholder clarification, standards mapping.
- [groups.md](../labs/docs/groups.md) — per-group thresholds under a ceiling.
- [referral.md](../labs/docs/referral.md) — binary screening referral,
  sensitivity floor.
- [multisource.md](../labs/docs/multisource.md) — two sources disagree.
- [staleness.md](../labs/docs/staleness.md) — aging context, drift diagnosis.
- [cascade-regression-pacing.md](../labs/docs/cascade-regression-pacing.md) — defer-to-model cascade, selective regression, budget pacing.
- [anomaly.md](../labs/docs/anomaly.md) — **experimental**: gamed/suspicious score patterns, detection-only.

## Design records (dated snapshots, not current guides)

- [user-stories.md](user-stories.md) — who it serves; kept current
  for shipped modes.
- [persona-panel.md](persona-panel.md) — 2026-12-21 snapshot:
  written design personas, not user research.
- [friction-audit.md](friction-audit.md) — 2026-12-21 snapshot:
  raw input to first useful output, before/after partial modes.
- [admission-gate.md](admission-gate.md) — feature admission
  decisions and their evidence.
- [claim-evidence-ledger.md](claim-evidence-ledger.md) — load-bearing
  claims, sources, and how each was verified.
