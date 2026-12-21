# Feature admission gate (2026-12-21)

> Internal design/process note, kept public for transparency.
> Persona references are to written hypothetical design personas
> (`persona-panel.md`), not user research.

1. **Stranger test** — helps someone who never heard of any study:
   any system ranking candidates and acting on the winner faces
   commit-or-ask. Symptom-first README; domain examples included.
2. **No-study-numbers test** — explainable/computable without any
   study dataset: inputs are candidate scores + gold; synthetic
   example is self-contained and labelled.
3. **Removal test** — if removed in a year, users lose priced
   thresholding with controls/intervals on scores they already log,
   plus sequential budget allocation. Established libraries
   (MAPIE, incerto, selective-predict) assume model ownership;
   the gap claimed is scores-only deployment packaging, not an
   empty category -- other tools cover parts of this ground, and
   no claim is made that nothing else exists.
4. **Source test** — motivation is a user problem (unpriced
   always-commit, hand-tuned cutoffs, review burden), not a study
   finding. Sequential allocation is included with its negative
   results and condition map, not as a claimed discovery.

Complexity budget: one job (commit or ask, priced). Complements
serve that job's workflow; learned gates/conformal guarantees
deliberately excluded as other libraries' ground.

Partial-use modes (triage/flag/queue/curve/quick_report/
wrap_predict, 2026-12-21) pass the same gate: stranger test --
anyone with logged scores and no labels faces "which cases do I
look at first?"; no-study-numbers -- computable from scores
alone; removal -- without them the price of entry is gold +
calibration + pipeline change, which the persona panel named as
the adoption blocker; source -- user friction, not a study
finding. They add no new claim type: rankings/flags are labelled
as suspicion/workload, never error rates, and the priced gate
remains the only delta_L surface. Complexity cost is one module
reusing gate signals/adapters/report.
