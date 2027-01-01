# Requirements gathering: commit a typed need, or ask the stakeholder

Front-end engineering design turns stakeholder needs into typed,
verifiable requirements, maps them to standards clauses, and
selects a tradespace candidate. Agricultural machinery is the
motivating shape — farmer, operator, dealer and regulator needs
("plant faster, waste less seed, don't hurt anyone") become
functional / performance / safety / legal requirements routed to
owners and tests, checked against e.g. ISO 25119 (safety-related
control systems), ISO 11783 ISOBUS (tractor–implement
interoperability) and ISO 4254 (machine safety), then a design
candidate is committed under uncertainty. Nothing in the module
is machinery-specific; types, safety types, clauses and costs
are caller-declared.

```python
from commit_or_ask_labs.requirements import (
    RequirementCase, RequirementGate, standards_mapping,
    TradespaceCandidate, select_tradespace)

gate = RequirementGate(wrong_cost=10.0, ask_cost=1.0, safety_multiplier=2.0).fit(calibration)
d = gate.decide(RequirementCase(
    scores={"safety": 0.45, "usability": 0.40, "performance": 0.15},
    text="The cab shall be comfortable and easy to use",
    stakeholder="operator"))
# ask: safety in top two + close margin + vague text;
# d["questions"] names the top-2 choice and the vague terms.

standards_mapping({"ISO25119": 0.80, "ISO11783": 0.75},
                  safety_clauses={"ISO25119"})
# ask_expert; a best clause below the floor returns no_map,
# never a forced mapping.

select_tradespace([TradespaceCandidate(10, 1, label="A", cost=0),
                   TradespaceCandidate(9.9, 3, label="B", cost=0)],
                  ask_cost=0.1)
# ask: expected regret of committing A exceeds the ask price.
```

## What is different from the plain gate

- **Safety-asymmetric routing.** A wrong committed type costs
  `safety_multiplier`× when gold or committed type is a safety
  type, and the required margin widens when a safety type is in
  the top two. Misrouting a safety need as usability loses it;
  the symmetric gate cannot express that.
- **Text-defect ask.** `vagueness_scan` is a deterministic
  lexicon scan in the tradition of the INCOSE *Guide to Writing
  Requirements* (GtWR, Version 4, 2023) and ISO/IEC/IEEE
  29148:2018 (vague terms, escape clauses, unbounded
  comparatives with no measurable bound, weak modals, compound
  statements). It is a small lintable subset of that guidance,
  not an implementation of the GtWR's 42 rules or of 29148's
  requirement characteristics, and a clean scan does not make a
  statement a well-formed requirement under either. At `vagueness_override` flags (default
  2) the door asks even when the classifier is confident: a
  confident type on defective text is still not a verifiable
  requirement. Flags are suspicion, not proof of ambiguity, and
  pragmatic ambiguity (stakeholders reading the same words
  differently) is invisible to a lexicon by construction.
  Two scan semantics to know before trusting its output:
  (1) **"will" is not binding.** In GtWR/29148 verb conventions,
  *shall* states a binding, verifiable requirement, while
  *will* states a fact or intent (what the environment or
  another party provides) and is explicitly not a requirement
  on the supplier. The scan's strong-modal list treats
  shall/must/will alike for suppressing the weak-modal flag, so
  "The system will be fast" can scan cleaner than it should;
  do not read a clean scan as "binding requirement present".
  (2) **`has_measurable` means "contains a digit", nothing
  more.** Any digit anywhere — a section number, a year, "ISO
  25119", "phase 2" — sets it and suppresses the
  unbounded-comparative flag. It does not check that the digit
  is a measurable bound (value + unit + conditions) on the
  vague term. Treat both as known lexicon limitations, stated
  here rather than hidden.
- **Clarification questions** name the top-2 types as a choice
  for a named stakeholder, plus one measurable-bound question
  per defect flag.
- **Standards mapping has three outcomes**: `commit_map`,
  `ask_expert` (close call, wider margin around safety
  clauses), `no_map` (best clause below an absolute floor —
  forcing it would invent compliance). Mapping commits a
  candidate clause for traceability, never compliance.
- **Tradespace regret pricing**: leader by expected utility
  `feasible_prob·mean − cost`; seeded Monte Carlo expected
  regret vs the field; commit iff regret ≤ ask cost.
  Independent candidates declared — shared-platform correlation
  overstates regret.

## Admission gate

Stranger: anyone routing stakeholder statements to requirement
types/owners, mapping to standards, or picking a design
candidate under uncertainty. No-study-numbers: caller scores +
declared costs; lexicon follows public INCOSE GtWR v4 (2023) /
ISO/IEC/IEEE 29148:2018 practice, as a lintable subset only.
Removal: safety-asymmetric routing, text-defect asks and
no_map collapse back into a symmetric margin gate that commits
confident types on vague text and forces weak clause mappings.
Source: user problem (requirements elicitation/classification,
ambiguity, standards mapping, tradespace selection), not a
study finding. Complexity: one module, no classifier fitted,
no new claim type beyond declared-cost pricing.

## Measured (2026-12-23, `experiments/model-domains-2026-12-23/requirements/`)

Protocol frozen pre-run. No public labelled agricultural-
machinery requirements corpus was found, so classification
validation uses software-requirements corpora — a stated
transfer gap. Costs are declared overlays; this validates
mechanics and cost sensitivity, not field efficacy.

- **PROMISE NFR** (625 requirements, 12 types, NB scores,
  stratified split, wrong=10 ask=1): gate loss **1.42** vs
  always-commit 4.65 (CI for difference excludes 0) and
  matched-random 2.47 — but **worse than always-ask (1.00)**:
  at these costs, with a classifier this weak (always-commit
  wrong 37%), asking everyone beats the fitted gate held-out.
  Ask rate 59%, committed accuracy 80%. Leave-one-project-out:
  loss 1.13 vs always-commit 6.80, ask rate 89% — the door
  mostly asks on unseen projects. Honest reading: the gate
  earns its keep against always-commit, not against a cheap
  stakeholder; price your ask honestly, and calibrate
  in-domain.
- **Vagueness override**: loss 1.418 vs 1.459 margin-only —
  small help, kept default-on per protocol. Flag count vs
  classifier error AUROC 0.57 (weak); error rate 33% at 0
  flags, 57% at 1 flag, 45% at ≥2 (n=11, non-monotone).
  Defect suspicion, not an error predictor.
- **NICE relabelled** (overlaps PROMISE text; second labelling,
  not independent): functional-vs-quality gate loss 0.90 vs
  always-commit 1.06, CI includes 0. 125/622 cases carry ≥2
  quality labels — single-label commit is structurally wrong
  there, which is itself an ask reason this door only prices,
  not solves.
- **PURE** (unlabelled, 995 `<req>` elements, 18 XML docs):
  weak-modal flags 17.5/100, vague terms 11.2/100, compound
  6.9/100. Prevalence only; no accuracy claim.
- Standards/tradespace arms are labelled synthetic mechanics
  checks (safety close call asks, below-floor no_map, regret
  monotonicity by construction); no public dataset joins
  requirement, clause and outcome.
