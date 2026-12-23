# Report — requirements-gathering door (2026-12-23)

Protocol frozen pre-run (`PROTOCOL.md`, one parser/lexicon
addendum). Full numbers: `results.json`. Data in `data/`
(gitignored, re-downloadable: Zenodo 268542 / 14590935 /
1414117).

## Workflow evidence (why this door exists)

- Requirements classification is a real, benchmarked task:
  PROMISE NFR (625 requirements, 255 functional / 370
  non-functional across 11 quality types, 15 projects) and its
  relabelled/augmented descendants (NICE multi-label) are the
  standard corpora; PURE (79 public requirements documents,
  34,268 sentences) is the standard unlabelled corpus for
  ambiguity/categorisation work.
- Ambiguity/vagueness is a named defect class with a public
  rule tradition: INCOSE Guide to Writing Requirements and
  ISO/IEC/IEEE 29148 require unambiguous, singular, verifiable
  requirements; vague terms, escape clauses, weak modals and
  unbounded comparatives are the standard flags. IBM's
  requirements-quality guidelines encode the same lists.
- Agricultural machinery: stakeholder needs (farmer, operator,
  dealer, regulator) are gathered by voice-of-customer / QFD
  and translated into measurable design requirements (field
  capacity, fuel, cost, safety, ergonomics, maintainability);
  the farmer–designer gap is documented in the QFD literature.
  Standards mapping is real and safety-loaded: ISO 25119
  (safety-related parts of control systems, AgPL set by type-C
  standard or manufacturer), ISO 11783 ISOBUS interoperability
  (AEF conformance testing exists because interpretations
  diverged), ISO 4254 machine safety, ISO 18497 autonomous
  machines. A wrong clause mapping is a compliance risk, and
  "no applicable clause" is a real outcome.
- Tradespace candidate selection under predicted utility +
  constraint-feasibility uncertainty is the standard closing
  step of that pipeline; asking/testing/stakeholder-checking
  is priced against committing the leader.

## Results vs pre-stated criteria

Primary criterion met against always-commit and matched
random on PROMISE split (loss 1.42 vs 4.65 / 2.47, bootstrap
CI [−3.94, −2.56]); **negative vs always-ask (1.00)** — at
wrong=10/ask=1 with NB always-commit wrong rate 37%, asking
everyone wins held-out. Cost grid: gate 1.04/1.42/2.30 at
wrong 3/10/30 vs always-commit 1.40/4.65/13.96; always-ask
(1.00) beats the gate at all three grid points on this split.
LOPO: 1.13 vs 6.80 always-commit, ask rate 89% — unseen
projects mostly ask; in-domain calibration needed, as
protocol required stating.

Vagueness override: 1.418 vs 1.459 margin-only, so default
stays on per protocol, but the signal is weak (AUROC 0.57 vs
error; ≥2-flag error rate non-monotone, n=11). Shipped as
defect suspicion with questions, not an error predictor.

NICE binary arm: 0.90 vs 1.06 always-commit, CI includes 0 —
inconclusive, reported as such. Multi-label prevalence
125/622 is the structural finding: single-type commit cannot
be right there.

PURE prevalence (995 req elements): weak modal 17.5, vague
term 11.2, compound 6.9, escape clause 1.9, unbounded
comparative 0.1 per 100. No gold, no accuracy claim; examples
in results.json show remaining false-positive shapes
(e.g. "minimum" in a bounded statement).

Mechanics arms pass as constructed (synthetic, labelled).

## Negatives / limits, plainly

1. Always-ask beats the gate at declared costs on both
   PROMISE arms. The door's value is conditional on ask cost
   being honestly high (stakeholder scarce) or classifier
   stronger than NB-on-625. Docs say so.
2. No agricultural-machinery labelled corpus exists publicly
   (searched); transfer from software requirements is assumed,
   not shown. Safety-type asymmetry is declared, not measured
   (SE/L are proxies).
3. Vagueness lexicon: weak signal, false positives, blind to
   pragmatic ambiguity.
4. Standards/tradespace: mechanics only, no outcome data.
5. NB margins are saturated; threshold 0.87 reflects that.
   Better-calibrated scores should ask less — untested here.
