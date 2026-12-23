# Protocol — requirements-gathering door (frozen 2026-12-23, before run)

Question: does a requirements-specific commit/ask door beat
always-commit and matched-rate random asking, on real labelled
requirements, and do its text-defect (vagueness) flags carry any
signal beyond classifier margin? Agricultural-machinery framing
(stakeholder needs -> typed, verifiable requirements -> standards
mapping -> tradespace candidate) is the motivating workflow; no
public labelled agricultural-machinery requirements corpus was
found, so classification validation uses software-requirements
corpora and says so. That transfer gap is a stated limitation,
not smoothed over.

## Sources (downloaded to data/, not redistributed; data/ gitignored)

1. PROMISE NFR (Cleland-Huang et al. 2007, Zenodo 268542,
   CC BY-SA 3.0): 625 requirements, 15 projects, single label in
   {F,A,L,LF,MN,O,PE,SC,SE,US,FT,PO}.
2. NICE relabelled augmented PROMISE (Zenodo 14590935): multi-label
   IsFunctional/IsQuality + 12 quality columns. Overlaps PROMISE
   text (augmented relabel), so it is a second labelling/task,
   NOT an independent corpus; reported as such.
3. PURE (Ferrari et al. 2017, Zenodo 1414117): 19 XML documents
   of the 79-document set, unlabelled sentences. Used only for
   vagueness-flag prevalence and face-validity examples; no
   accuracy claim is possible or made.

## Arms (pre-stated)

Classifier (experiment only, not library): multinomial Naive
Bayes over word unigrams, Laplace alpha=1, hand-rolled zero-dep.
Scores = class log-joints normalised to probabilities.

- A. PROMISE 12-class: stratified 50/50 split seed 0 (calibration
  fits RequirementGate threshold; held-out evaluates). Also
  leave-one-project-out (LOPO) as the harder generalisation arm:
  fit NB+gate on 14 projects, test on the held project, pooled.
  Declared costs: wrong type commit = 10, ask stakeholder = 1
  (sensitivity grid wrong in {3,10,30} reported).
  Comparators: always-commit, always-ask, random ask at matched
  held-out ask rate (median of 500 seeds), margin-only gate
  (vagueness override off), full door (override on).
- B. NICE multi-label: binary functional-vs-quality head derived
  from IsFunctional (cases with both/neither excluded, count
  reported), same split/costs/comparators. Plus: fraction of
  cases carrying >=2 quality labels (single-label commit is
  structurally wrong there) and gate behaviour on them.
- C. Vagueness signal: AUROC of vagueness flag count vs
  classifier error on held-out PROMISE; error rate by flag
  count 0 / 1 / >=2. Pre-stated expectation: weak; a null is a
  reportable negative and the override then ships labelled
  defect-suspicion only, with default off if it raises loss.
- D. PURE: flag prevalence per 100 sentences, top flag kinds,
  5 example sentences per kind (truncated). No gold, no claim.
- E. Standards mapping + tradespace: labelled synthetic
  mechanics checks only (no public dataset joins requirement,
  standard clause, and outcome). Verify: safety-clause close
  call asks even when margin gate would commit; below-floor
  best score returns no_map not commit; tradespace commit
  probability is monotone in utility gap and ask fires when
  wrong-commit cost makes expected regret exceed ask cost.

## Success criteria (pre-stated)

- Primary: full/margin gate held-out mean loss < always-commit
  and < matched random on PROMISE split, bootstrap 95% CI
  (2000 resamples, seed 0) for gate-minus-always-commit
  excluding 0. LOPO reported either way; if LOPO fails, docs
  say the door needs in-domain calibration.
- Vagueness override kept default-on only if it does not raise
  held-out loss vs margin-only at declared costs; otherwise
  default off, documented as negative.
- Any arm failing is reported as negative in REPORT.md and
  docs/requirements.md, not tuned away. No threshold/cost/
  lexicon changes after seeing held-out results except labelled
  post-hoc addenda.

Costs are declared overlays (no dataset joins scores, stakeholder
time, and rework outcome): this validates mechanics and cost
sensitivity, not field efficacy in agricultural machinery.

## Addendum (after first run, before reporting)
PURE XML unit is <req> elements (995 in 18 XML docs), not
sentences; prevalence is per 100 req elements. Lexicon scan
matched substrings ("enhance" in "enhancement"); fixed to word
boundaries in the library and the whole validation rerun.
No thresholds, costs or lexicon terms changed.
