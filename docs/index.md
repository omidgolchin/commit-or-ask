# Documentation index

Start with the [README](../README.md) (persona router, runnable
example, honest limits), then the guide for your shape of commit
point.

## Core

- [full-guide.md](full-guide.md): every feature in one place.
- [decision-models.md](decision-models.md): check the cutoff on Jev, OpenAI Decisions API and similar.
- [outer-ring.md](outer-ring.md) — before/after the decision: live monitor, ask design, expert routing, congestion price, act-and-correct.
- [spine.md](spine.md) — one case, one decision, one queue underneath the doors; persistence and shadow-to-live.
- [usage.md](usage.md) — first run, partial use, doors, calibration
  discipline, deployment path.
- [audit.md](audit.md) — audit the incumbent constant on a scalar
  log: priced comparison, expected-loss queue, assurance sample,
  decision record.
- [teams.md](teams.md) — research-team pipelines: inspection
  band, materials pred+sigma, queue policy, intervention minutes,
  candidate logging, threshold translation, ask-rate metric.
- [recipes.md](recipes.md) — copy-paste integration snippets
  (LangGraph, FastAPI, HF pipelines, Label Studio/Argilla, MAPIE,
  LLMRouter, Inspect approver), zero framework dependencies.
- [api.md](api.md) — API reference generated from source signatures.
- [reliability.md](reliability.md) — what each door assumes asking does: the unified reliability/loss-model table (models are not interchangeable between doors).
- [sequential.md](sequential.md) — multi-step agents, ask-budget
  allocation, damage estimation, condition map both ways.
- [citation.md](citation.md) — paste-ready BibTeX and per-method
  citation table.

## Expansion modes

- [scorefree.md](scorefree.md) — no scores: resampling agreement.
- [interop.md](interop.md) — wrapping adjacent libraries (MAPIE/crepes/netcal/Evidently/SHAP/Ragas shapes).
- [perturbation.md](perturbation.md) — deterministic systems:
  calibrated input perturbation.
- [setvalued.md](setvalued.md) — committing a set/shortlist/plan.
- [action.md](action.md) — robotics/manufacturing action commits,
  calibration enforcement.
- [screening.md](screening.md) — experiment screening, EVSI,
  Bayesian-optimisation bridge.
- [requirements.md](requirements.md) — requirement types,
  stakeholder clarification, standards mapping.
- [groups.md](groups.md) — per-group thresholds under a ceiling.
- [referral.md](referral.md) — binary screening referral,
  sensitivity floor.
- [multisource.md](multisource.md) — two sources disagree.
- [staleness.md](staleness.md) — aging context, drift diagnosis.
- [cascade-regression-pacing.md](cascade-regression-pacing.md) — defer-to-model cascade, selective regression, budget pacing.
- [assurance.md](assurance.md) — certified ceilings (Learn-then-Test / CRC), recalibrator race, AURC, break-even sensitivity.
- [anomaly.md](anomaly.md) — **experimental**: gamed/suspicious score patterns, detection-only.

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
