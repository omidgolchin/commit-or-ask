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

## Real-data additions (2026-12-22)

Source for all four: friction found running the whole library on
real BANKING77 / AG News / FEVER scores
(`experiments/real-data-2026-12-22/`), not a study result. Each
was checked against the four tests before building; verdicts:

**A. `fit_temperature` / `apply_temperature` — admitted.**
Stranger: anyone whose check_scores warning says "divide scores
by a temperature" (saturated Naive Bayes margins on BANKING77
and FEVER) currently has no tool in the library to do it with.
No-study-numbers: NLL over candidate scores + gold, computable
on any calibration set. Removal: the warning becomes advice
users must implement (and can leak) themselves. Source: real
friction — the remedy was named by the library but absent.
Complexity: two functions, no new claim type; docs state it
changes margin scale/readability, not promised delta_L, and
that T is fitted on calibration only. Verification 2026-12-22
(`experiments/verification-2026-12-22/temperature.md`) confirmed
exactly that split on four real sources -- large held-out
NLL/ECE/legibility gains, no delta_L benefit, price door can
worsen -- so it stays admitted as a calibration tool, relabelled
with the measured numbers; the same verification added
`policy="estimated_error"` (err-only ablation for the sequential
damage term, which helped under strong synthetic contamination
and not on HotpotQA) on the same stranger/removal logic: without
it, checking whether damage earns anything required private
internals.

**B. `write_logged_scores` — admitted.**
Stranger: anyone with cases+gold+labels in memory who wants
the logged-scores file the CLI/readers consume; before, only
readers existed and the top-k `!wrong` encoding had to be
hand-written (120/3080 BANKING77 cases at k=10). No-study-
numbers: format writer, round-trips `read_logged_scores`.
Removal: hand-rolled CSVs that silently turn known-wrong into
unknown. Source: real friction. Complexity: one function
mirroring an existing format; no new format invented (CSV,
plus JSONL by suffix in the shape `from_jsonl` already reads).

**C. `score_type="scores"` — admitted.**
Stranger: anyone gating cosine similarities / retrieval scores
— legitimately in [0, 1], not probabilities, not logits.
Before, every fit warned "looks like probabilities" (9 times
in one AG News run) and softmax squashed the margin to ~0.01
thresholds nobody could read. No-study-numbers: raw top1-top2
difference in the scores' own units. Removal: warning fatigue
plus illegible thresholds for a whole score family. Source:
real false positive. Complexity: one enum value reusing the
signal machinery; entropy's softmax basis is documented as
the exception.

**D. Answer-reliability sensitivity rows in evaluate/report —
admitted.**
Stranger: anyone reading a headline delta_L priced at
reliability 1.0. On real data the assumption dominated the
headline (BANKING77 delta_L -3.56 at 1.0 vs -1.09 at 0.8;
AG News flipped sign). No-study-numbers: re-pricing the same
frozen threshold at stated reliabilities. Removal: the report
states the assumption but not its consequence. Source: real
headline fragility. Complexity: rows in an existing result/
report, point estimates labelled as such, disable-able; no
new estimand.

**E. `EscalationGate` tier capacities — admitted (2026-12-22).**
Source: verification of the dominated-tier defect
(`experiments/verification-2026-12-22/escalation.md`): uncapped,
constant tier losses make one tier unreachable at every
confidence, so the advertised third action never fires.
Alternatives considered: confidence-band reliability (rejected —
logged scores contain no ask outcomes, so band reliabilities
would be invented inputs) and deprecating the tier (rejected —
the capacity story below is a real, common constraint).
Stranger: anyone whose cheap reviewers / cheap strong model can
only take a share of cases, with an expensive fallback for the
overflow. No-study-numbers: capacity is an operational share
(reviewers per day ÷ cases per day), computable from the same
logged scores; the library already has the concept (ask_budget,
triage limit). Removal: without it, EscalationGate is a
two-action gate with a dead tier and a warning; with it, all
three actions fire exactly when the cheap tier saturates, and
held-out loss beats every capacity-respecting two-action
alternative in the verification scenarios. Source: a proved
defect in the shipped model, not a study finding. Complexity:
two optional parameters, default None (previous behaviour,
including the dominated-tier warning); exact constrained
threshold search replaces the quantile grid. A capacity on the
expensive tier alone, or one that does not bind, is warned
about rather than silently doing nothing.

**F. Score-free mode (`scorefree.py`, 2026-12-22) — admitted.**
Source: user problem stated directly -- systems whose scores are
not loggable at all (vendor API, planner emitting one action)
cannot use any existing surface. Stranger: anyone with a
label-only system and cheap repeated calls. No-study-numbers:
agreement across resamples is computable from labels alone; the
adapter reuses the existing gate, doors and reports unchanged.
Removal: score-free users have no on-ramp at all, not a worse
one. Source: adoption gap, not a study finding. Complexity: one
module; no new claim type -- vote share is labelled stability,
extra calls are priced in ask units (`net_delta_l`), unanimous
(deterministic) sampling warns, and the weak text signal is
labelled weak with its measured near-chance AUROC in the docs.
Validation: scores hidden on four real sources
(`experiments/scorefree-2026-12-22/`); degradation reported,
including budget-door tie undershoot and plurality error
inflation, which motivated `candidate="first"`.

**G. Perturbation calibration (`perturb.py`, 2026-12-22) — admitted.**
Source: the deterministic-black-box gap inside score-free mode
itself — `BlackBoxSampler(perturb=...)` shipped with no way to
choose perturbation strength, and docs/scorefree.md named
"too weak / too strong" as the failure mode with no instrument.
Stranger: anyone with a deterministic label-only system (vendor
API, planner) who must vary inputs to get an agreement signal.
No-study-numbers: seeded text perturbations + agreement/flip/
AUROC/accuracy-drop measurement on the user's own labelled
cases; criteria pre-stated, defaults documented. Removal:
strength is guessed, and both failure modes (unanimous, or
disagreement-about-the-perturbation) look like "score-free
doesn't work" or, worse, like signal. Source: adoption gap in a
shipped mode, not a study finding. Complexity: one module
reusing BlackBoxSampler/Gate/net_delta_l; no new claim type —
agreement remains labelled stability, and the routine's honest
output includes a no-signal floor verdict. Validation:
deterministic NB argmax on BANKING77 / AG News / FEVER
claim-only (`experiments/perturbation-2026-12-22/`, protocol
frozen pre-run): usable band on two sources at strengths
differing 4.5x, no-signal floor on FEVER, budget-door tie
collapse at strong rungs reported, not hidden.

**H. Set-valued commits (`setvalued.py`, 2026-12-22) — admitted.**
Source: user problem stated directly -- systems committing a
top-k shortlist, retrieved set, multi-label tag set or plan
cannot use the single-candidate gate, and the top1-top2 margin
is blind to every member after the first (measured AUROC 0.522
vs wrong HotpotQA top-2 sets). Stranger: anyone whose system
emits a set and faces commit-the-set-or-ask. No-study-numbers:
signals/losses computable from candidate scores + gold sets
alone; synthetic example self-contained. Removal: set committers
hand-tune a boundary cutoff with no priced evaluation, or gate
the top pick and ignore the rest of the set. Source: adoption
gap, not a study finding. Complexity: one module reusing the
gate's threshold/bootstrap machinery and loss model; the new
claim surface is the declared loss mode (missing / any_false /
exact / exact_ordered, binary per case, partial credit
explicitly out of scope) and signal choice by loss/scale.
Validation: protocol frozen pre-run
(`experiments/setvalued-2026-12-22/`) on HotpotQA top-2,
BANKING77 top-3, FEVER top-2. The predeclared primary signal
set_margin inverted on saturated NB probabilities (AUROC
0.152/0.451, budget door worse than random) while coverage won
the budget door on all three arms; default signal changed to
coverage and a calibration-inversion warning added, disclosed
as a post-run addendum. exact/any_false as distinct modes have
real-data evidence only from a secondary arm -- stated in docs.

**I. Conflicting evidence (`multisource.py`, 2026-12-22) — admitted.**
Stranger: anyone with two retrievers/classifiers over the same
candidates who currently hand-fuses and loses the disagreement
signal. No-study-numbers: fusion + JS disagreement from scores
alone. Removal: conflict stays invisible to the gate; measured
BANKING77 disagreeing-subset error 0.57 vs 0.06 agreeing, and
penalising it saved budget delta_L. Source: pipeline shape, not
a study. Complexity: one module emitting ordinary probability
cases; fusion/weights declared, not learned.

**J. Stale context (`staleness.py`, 2026-12-22) — admitted, diagnostic-first.**
Stranger: anyone whose logged context ages (prices, catalogues,
site state). No-study-numbers: age bins + decay from caller ages.
Removal: confident-but-stale stays invisible. Source: pipeline
shape. Complexity: one module; validation showed age weighting
can hurt badly when drift is absent (AUROC -0.185), so the
admitted surface leads with age_report and warns before weighting.

**K. Gamed-pattern flags (`anomaly.py`, 2026-12-22) — admitted, detection-only.**
Stranger: anyone suspecting copied/boosted score rows in a log.
No-study-numbers: reference quantiles + duplicate structure from
scores alone. Removal: suspicion has no ranked review queue.
Source: pipeline shape. Complexity: one module, bounded
comparisons; every output labelled suspicion, never security;
perfect-margin check measured weak on saturated scores and
stated as such.

**L. Action commits (`action.py`, 2026-12-23) -- admitted.**
Source: user problem -- robotics/manufacturing commits are not
symmetric-cost label picks: wrong actions have asymmetric
physical costs, asking has latency against a deadline, stopping
safely is a distinct door, and safety tiers must veto rather
than price. Evidence the workflow is real: uncertainty-triggered
human assistance in bin-picking (Kaipa et al., NIST/IEEE CASE
2016), RoboSAM human-on-call, alarm-management ask capacity
(EEMUA 191 / ISA-18.2: ~6 annunciated alarms/hour/operator
very likely acceptable in steady operation, ~12 maximum
manageable — alarms, not asks; see action.md qualifiers).
Stranger: anyone
whose ranker commits physical actions. No-study-numbers: declared
costs/tiers/latencies + caller scores. Removal: physical users
hand-roll expected-loss menus or misuse the symmetric gate, with
safety flattened into a large cost -- the design error this
domain does not forgive. Complexity: one module; safety floor is
caller-declared with fail-safe default (never auto-commit
safety_critical undeclared); no safety claim. Validation:
AI4I (synthetic, labelled) positive; SECOM (real) negative on
saturated probabilities, calibrated arm degenerate always-ask --
both reported in docs/action.md.

**M. Experiment screening (`screening.py`, 2026-12-23) -- admitted.**
Source: user problem -- in materials/experiment screening the
ask creates information; label-revealing pricing does not apply.
Stranger: anyone with a fixed candidate list, predictive mean/sd,
a test budget and an accept threshold. No-study-numbers: EVSI
from declared predictive distributions and payoff shape.
Removal: test budgets spent by mean/uncertainty heuristics with
no priced comparison against committing untested or asking an
expert. Boundary vs Bayesian optimisation stated everywhere: no
surrogate, no design space. Complexity: one module, deterministic
quadrature. Validation: superconductivity tau=77K replicated
pools, VoI modestly ahead of mean/UCB, clearly ahead of
random/no-test; correlated greedy negative in simulation,
documented in docs/screening.md.

**N. Group-constrained thresholds (`groups.py`, 2026-12-23) -- admitted.**
Source: user problem -- one threshold meets an overall budget
while a subgroup/site/product type carries far higher wrong
commits; group_report diagnosed but could not act. Evidence:
selective prediction magnifying subgroup disparities; clinical
triage threshold/subgroup literature. Stranger: anyone deploying
one gate across sites/groups with a per-group ceiling.
No-study-numbers: calibration cases + gold + group labels.
Removal: worst-group harm stays a report nobody can price or
fix. Complexity: one module; small/unseen groups named, get
overall threshold; governance/permissibility declared caller's,
no fairness claim. Validation: AI4I product types, worst-group
held-out wrong rate 1.15% -> 1.00%, all groups meet 1% ceiling,
ask rate ~unchanged (synthetic dataset, labelled).

**O. Screening referral (`referral.py`, 2026-12-23) -- admitted.**
Source: ranked research -- clinical screening (DR instance)
needs direction-specific costs, sensitivity floor, ungradable
channel; symmetric cost_ratio cannot express it. Stranger: any
binary screening/triage queue. No-study-numbers: calibration
probabilities + declared costs/floor. Removal: screening users
hand-pick operating points. Complexity: one small module;
not-a-medical-device framing mandatory. Validation: AI4I
held-out sensitivity 94.2% vs 95% floor -- missed, documented.

**P. Requirements gathering (`requirements.py`, 2026-12-23) -- admitted.**
Source: user problem -- agricultural-machinery (and general)
requirements work commits classifications, standards mappings
and tradespace picks from vague stakeholder needs; wrong
safety/legal requirement commits cost far more than asking the
stakeholder, and text defects (vague terms, escape clauses)
are themselves an ask signal. Stranger: anyone classifying/
mapping requirements with candidate scores. No-study-numbers:
caller scores + text + declared costs. Removal: hand-picked
thresholds, forced standards mapping with no no-map outcome.
Complexity: one module wrapping the core pricing; classifier/
NLP stack is caller's (wrap, don't rebuild). Validation:
PROMISE/NICE/PURE; gate beats always-commit and matched random,
not always-ask at tested prices; no public labelled
ag-machinery corpus found, transfer gap stated in
docs/requirements.md.

**Wrap, don't rebuild (architecture rule, 2026-12-23).** Where a
mature library owns ranking/modelling (Bayesian optimisation:
BoTorch/Ax/scikit-optimize; classifiers; retrievers), this
library wraps its outputs through duck-typed adapters and
prices only the commit/ask decision. Core stays zero-dependency;
adapters import nothing. New discipline doors must name the
wrapped layer or justify its absence.

**Q. Interop adapters (`interop.py`, 2026-12-26) -- admitted.**
Source: user problem -- personas already run MAPIE/crepes,
netcal, Evidently, SHAP, Ragas; without adapters they hand-
convert output shapes and risk treating p-values/judge scores
as P(correct). Stranger: anyone with a neighbouring library's
output and a commit decision. No-study-numbers: documented
output shapes only, duck-typed, zero imports. Removal:
hand-rolled conversions, guarantee confusion. Complexity:
one module, thin parsers; conformalization/calibration/drift
tests/acquisition/attribution/judges deliberately not built
(neighbours own them; alibi-detect parser carries its BSL
licence warning). Validation: fake documented shapes in
tests/test_interop.py; live installs unproven, stated.

**R. Defer-to-model cascade (`cascade.py`, 2026-12-26) -- admitted.**
Stranger: anyone running cheap+expensive models. No-study-numbers:
both models' logged scores + gold. Removal: hand-picked deferral
thresholds, expensive error unpriced. Source: pipeline prevalence.
Learning-to-defer training not built (neighbours own it); adapter
only. Validation: BANKING77/AG News positive, FEVER weak,
weaker-expensive arms negative (report).

**S. Selective regression (`regression.py`, 2026-12-26) -- admitted.**
Stranger: numeric prediction committing to a plan. Inputs:
prediction + interval + actuals. Removal: symmetric-loss gating
only. Interval construction wrapped, not rebuilt. Validation:
concrete positive, superconductivity harmful signal, AI4I null;
price-door degeneracy documented.

**T. Budget pacing (`pacing.py`, 2026-12-26) -- admitted.**
Stranger: fixed review budget, uneven arrivals. Offline planning
only, streaming excluded. Removal: front-loaded spending.
Validation: proportional beats front-loaded, reserve negative.
**U. Score discrimination check (`score_discrimination_check`,
2026-12-30) -- admitted.** Stranger: anyone about to price asks
from a score. No-study-numbers: labelled cases + the signal they
already gate on; AUROC >= 0.55 with >= 30 wrong/correct, else
abstain verdict, plus most-confident-quartile error rate.
Removal: thresholds fitted on scores that do not separate right
from wrong, delta_L pricing noise. Source: user problem --
scores lose discrimination on hard negatives (arXiv:2612.42876,
abstract-only, Turkish tax RAG) while aggregate accuracy looks
fine. Complexity: one function + a `check_scores` warning +
`Gate.fit_info["discrimination"]`; no new door. Validation:
BANKING77 AUROC 0.88 earned, AG News 0.82 earned, FEVER
claim-only 0.56 earned barely with 44% error in the
most-confident quartile -- the quartile number is the warning
the AUROC alone misses (`experiments/narrowing-2026-12-30/`).

**Narrowings (2026-12-30), subtraction pass.** Sequential damage
term: opt-in refusing below measured-damage prerequisite 0.25,
error-only default. Disagreement penalty: triage-only default,
penalty opt-in. Age weighting: deprecated (DeprecationWarning),
drift diagnosis/recalibration is the staleness job. Selective
regression: signal-validity prerequisite (Spearman >= 0.10) or
abstain. Reserve pacing: removed. Referral floor: insurance
price reported. Each removal/narrowing follows its measured
negative; knowing overrides kept where comparison arms need them.

**V. Certified threshold + CRC ceiling (`assurance.py`, 2026-12-30)
-- admitted.** Source: lit-review ranked improvement 1;
ceilings were point estimates with no finite-sample statement,
the library's named guarantee boundary. Stranger: anyone who
must state "wrong commits <= 1%" to a reviewer/regulator.
No-study-numbers: calibration cases + gold + alpha/delta.
Removal: certified ceilings stay neighbours-only (MAPIE/
incerto) and the point-estimate door gets over-read.
Complexity: one module shared with W/X; exact binomial
p-values, fixed-sequence/Holm; total-loss and CRC-selective
refused with reasons. Validation: coverage simulation
violation 3.2% at delta=10% (point ceiling 60.2%), CRC mean
true rate 0.0096 <= alpha=0.01; selective alpha=0.02
certified nothing on BANKING77/AG News/FEVER -- negative
kept (`experiments/assurance-2026-12-30/`).

**W. Recalibrators + AURC (`assurance.py`, 2026-12-30) --
admitted.** Source: lit-review item 7. Stranger: anyone whose
top1 probabilities feed a threshold or a report. Identity in
the race, do-no-harm CV log-loss; AURC/excess-AURC threshold-
free ranking summary. Removal: temperature-only calibration,
no citable curve summary. Validation: beta/Platt held-out
log-loss 0.91->0.29 AG News, 0.92->0.68 FEVER; BANKING77 CV
winner slightly worse held-out than identity -- documented;
isotonic never won.

**X. Break-even / sensitivity curves (`assurance.py`,
2026-12-30) -- admitted.** Source: lit-review item 12.
Stranger: anyone defending a price/reliability assumption.
Refit curves over cost ratio x reliability with interpolated
crossings; exact analytic crossing for a frozen threshold.
Removal: sensitivity rows at three reliabilities only, no
break-even statement. Validation: break-evens on three real
sources; exact crossing unit-tested against evaluate().

**Y. Scalar-log audit + incumbent comparator (`audit.py`,
2026-12-30) -- admitted.** Source: repo field study (24 public
repos, `experiments/repo-field-study-2026-12-30/`): incumbent
constants everywhere (75/60, 0.8, 0.5, 0.6), threshold-finding
occupied, priced audit of the constant unoccupied. Stranger:
anyone whose config file holds a confidence cut and whose log
holds id/score/correct. No-study-numbers: their log + stated
prices. Removal: audit-first adoption wedge disappears; entry
price returns to candidate scores + calibration discipline.
Complexity: one module reusing discrimination/AUROC machinery;
per-row costs; refusal when score cannot earn a gate.
Validation: incumbent 0.75/0.80 beaten held-out BANKING77/
AG News/FEVER at cost 20 with CIs excluding zero (priced asks
far more -- constant priced error cheaper); simulated
Kitsune/Coral logs priced; no-discrimination log abstains
(`experiments/repo-field-2026-12-30/`).

**Z. Expected-loss queue ordering + assurance overturn tracking
(2026-12-30) -- admitted.** Stranger: anyone working a review
queue ordered by recency/uncertainty while error costs differ
per case; anyone whose committed band is never labelled.
Removal: queue order ignores cost; committed band unmeasured.
Validation: ties uncertainty exactly under uniform costs
(negative kept); heterogeneous costs 12.88 vs 3.71 vs 1.61
saving/review; Wilson coverage 0.966 at true rate 0.05.

**AA. HF label/score shim + decision record + recipes
(2026-12-30) -- admitted.** Stranger: HF pipeline user facing
three incompatible output shapes and top-1 margin destruction;
anyone defending a threshold to a reviewer. Removal: hand-rolled
shape wrangling, magic constant with no governance artefact.
Recipes are docs only, zero framework dependencies; no live
framework installs tested, stated in the guide.

**AB. Research-team wedges (`teams.py`, 2026-12-30) -- admitted.**
Source: repo field study 2 (research-team pipelines): scores
in-frame, candidate sets unlogged, constants/F1/argmax cuts,
human help unpriced, ask-rate unreported. Stranger: inspection,
materials, annotation, HIL and agent-eval teams pricing a
decision they already make. No-study-numbers: their rows +
stated prices; no cost invented. Removal: priced layer around
their pipeline disappears; core gate remains. Complexity: one
module, dict rows in/out, reuses no planner/trainer/platform.
Validation: known-truth simulation (inspection 1.94 vs 15.22
symmetric incumbent, review 92% at cheap-review prices; sigma
overconfident abstains on ECE; queue heterogeneous-cost win,
uniform tie kept from audit); tau-bench accounting only, live
write gate untested; crepes live-tested locally, MAPIE/netcal
still unproven (`experiments/teams-2026-12-30/`).


**AC. Coherent spine (2026-12-31) -- admitted.** Source: full
audit (one core tool plus a catalogue; doors duplicate case
shapes, decision records, sweeps, queues, earned bars).
Stranger: anyone joining two doors (audit log -> priced gate
-> review queue -> overturn tracking) or serving a fitted
threshold. No-study-numbers: their cases and prices only.
Removal: each door keeps its island; per-case costs and
persistence stay missing from the core Gate. Complexity: one
module underneath existing APIs, doors re-pointed behind
their signatures, no door removed (fresh-context check
rejected subtraction). Validation: contract tests pin schema
adapters, Decision wrapping, sweep equivalence, queue
capacity/audit separation, persistence round-trip and
per-case Gate pricing; full suite green.
