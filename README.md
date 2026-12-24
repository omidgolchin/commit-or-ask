# commit-or-ask

[![CI](https://github.com/omidgolchin/commit-or-ask/actions/workflows/ci.yml/badge.svg)](https://github.com/omidgolchin/commit-or-ask/actions/workflows/ci.yml)

**One job: decide whether a scoring system should commit to its top
candidate or ask first — and price that trade-off.**

If your system ranks candidates and always acts on the winner — even
when the top two are nearly tied, even when accuracy is 94% and
nobody knows what the other 6% costs, even with a confidence
threshold picked because 0.8 felt right — this is for you. It works
from the scores your system already logs; you do not need to own or
retrain the model behind them.

A model ranks candidates: tools, actions, answers, allocations. Most
systems then always act on the top candidate, however close the second
one was. This library is the missing layer between the scores and the
action. It reads the candidate scores, checks how unsure the ranking
looks, and returns `commit` or `ask`. The threshold is chosen on
calibration data to minimise expected decision loss, where asking costs
1 and a wrong commit costs `cost_ratio` — so `cost_ratio=20` says one
wrong commit is as bad as twenty asks. You supply the price; the library
finds where the line should sit and measures what the gate buys.

No dependencies. Python 3.9+. Scores can be lists, tuples, or numpy
arrays.

## Install

```bash
pip install git+https://github.com/omidgolchin/commit-or-ask
```

Once the PyPI release is published this becomes
`pip install commit-or-ask`. From a clone, `pip install .` works too.
If the `commit-or-ask` command is not found afterwards (the scripts
directory is often off PATH on Windows), `python -m commit_or_ask`
runs the same CLI.

## Quickstart: logged scores to report, no code

Export logged candidate scores to CSV — one row per candidate,
header exactly `case_id,candidate,score,gold,group` (`gold` is the
correct candidate, blank if unknown, `!wrong` if the top pick is
known wrong but the correct one was not recorded; `group`
optional; the header names are the contract, column order is not)
— or JSONL, then:

```bash
commit-or-ask evaluate logged.csv --budget 0.10
commit-or-ask evaluate logged.csv --cost-ratio 20
commit-or-ask evaluate logged.csv --risk-ceiling 0.01
commit-or-ask report logged.csv --budget 0.10 --out report.md
```

Cases are split calibration/test by group when groups are present
(no leakage), otherwise by seeded shuffle. Warning: `group` is
the split unit, not a reporting stratum — a label-like group
column (topic, length bucket) holds whole subpopulations out,
so grouped runs warn loudly and name the groups on each side
in the report header (and on stderr). The threshold is fitted
on the calibration half only; the markdown report — delta_L with
interval, asks and wrong commits per 100, risk-coverage curve,
per-group table, sample-size note, honest limits — is measured on
the test half, and its header states the calibration/test sizes,
the split, the signal and score type, and the doors fitted. Try it
on the bundled synthetic log from a clone of the repository
(the file is not in the installed package, so this command needs
the clone as your working directory):
`commit-or-ask evaluate examples/logged_scores.csv --budget 0.10`.
Encodings: UTF-8 (BOM tolerated), UTF-16/32 from its BOM, and
Windows-1252 (Excel's plain CSV save) with a warning; file
extensions are case-insensitive (`.CSV`, `.JSONL` work), and
reports/queues are written as UTF-8.

Door combination rules: `--cost-ratio` always sets the price
(default 20), its row always appears in the report alongside the
reference grid 5/20/100, and budget/target rows are priced at that
chosen ratio (the report states the pricing; their thresholds come
from the budget/ceiling, not from minimising loss at that price).
`--budget`, `--risk-ceiling` and `--wrong-commit-ceiling` each add
a named threshold and may be combined with each other and with
`--cost-ratio`.

## Integration (the whole thing)

```python
from commit_or_ask import Gate

# calibration: score lists + correct candidate index, from logged runs
gate = Gate(signal="margin", cost_ratio=20)
gate.fit(calibration_cases, calibration_gold, cost_ratios=[5, 20, 100])

# live: one case at a time, wherever the commit decision already happens
decision = gate.decide(scores, labels=candidate_names)
if decision.action == "commit":
    act_on(decision.label)
else:
    ask_the_operator(scores)   # clarify, escalate, or fall back
```

The gate needs only the candidate scores your system already produces.
It does not need the model, the features, or anything upstream. Signals:
`margin` (p(top1) − p(top2), the default), `top1`, and `entropy`.
Pass `score_type="probabilities"` if your scores are already
probabilities. Pass `score_type="scores"` for generic
similarities/raw scores (cosines, retrieval scores): margin is
the raw top1−top2 difference in the scores' own units, with no
softmax squash and no "looks like probabilities" warning.
Otherwise scores are treated as logits and softmaxed. Labels
everywhere accept either a flat shared list (one per candidate,
broadcast to every case) or per-case label lists.

## Honest limits

- **The curve on your scores is unknown until you run it.** The gate is
  only as good as the signal's ranking of errors. If margin does not
  predict mistakes in your system, the honest result is a flat curve —
  check the AUROC and the random-gate control before believing ΔL.
- **Thresholds do not transfer under shift.** A threshold calibrated on
  one distribution (operators, sites, phrasings, lighting) can be wrong
  on another even when the ranking survives. Recalibrate per deployment
  context, and treat the curve plus calibration protocol as the
  transferable object, not the threshold value.
- **A priced door can degenerate to always-ask.** At a high
  price with a weak signal, asking everything is cheapest and
  ΔL then prices always-asking, not signal quality. `fit()`
  warns, `threshold_info` flags it, and the report calls it
  out; the budget door is usually the deployable version.
- **Asking resolves the case only as often as you tell it.**
  `answer_reliability` defaults to 1.0. If answers are noisy or
  sometimes ignored and you leave it there, ΔL overstates the
  saving. `evaluate()`/reports therefore include sensitivity
  rows re-pricing the primary door at reliability 1.0/0.9/0.8
  by default — read those before believing the headline.
- **The bootstrap holds the threshold fixed.** Intervals reflect test
  sampling noise, not calibration noise. Small calibration sets mean
  a noisy threshold; the sample-size helpers are there for a reason.
  At 2,000+ test cases, delta_L intervals use aggregated bootstrap
  resampling (same distribution, faster) and `compare_signals`
  AUROC intervals use the DeLong variance (`auroc_ci_method` says
  which); both switches are documented, never silent.
- One signal, one threshold (two for `EscalationGate`). Cross-layer
  disagreement, perturbation spread, and learned gates can do
  better; this is the priced baseline they should have to beat.
- Budget/target thresholds meet their constraint on calibration
  data, up to ties undershooting a budget. On a shifted deployment
  they can miss it; `shift_check` is how you find out.
- Top-k truncated candidate lists distort every signal
  (renormalisation inflates margin/top1, entropy understates
  uncertainty). Thresholds transfer only between lists truncated
  the same way; pass `top_k=` so the distortion is on record.
- Unknown-gold cases are excluded, not imputed; if unknownness
  correlates with difficulty, the measured curve is optimistic.
  Known-wrong cases fix half of that, where they exist.

## Start partial: no gold, no threshold, no pipeline change

You do not need labels, a price, or permission to change live
behaviour to get the first useful output. Each mode below is
honest about what it is: a ranking or a flag, not a priced
verdict.

```python
from commit_or_ask import (triage, flag_cases, review_queue,
                           uncertainty_curve, quick_report,
                           wrap_predict)

triage(cases, labels=labels, limit=50)      # most uncertain first, no gold
flag_cases(cases, share=0.2)                # flag least confident fifth, act on nothing
review_queue(cases, labels=labels, out="queue.csv")  # file for annotators
uncertainty_curve(cases)                    # what cut flags 5/10/20%? no threshold chosen
quick_report("logged.csv")                  # one call to a report (see below)
predict = wrap_predict(predict, sink="scores.jsonl", labels=names)
```

- **No-gold triage** ranks cases by signal confidence. It orders
  suspicion; it does not identify errors, and whether the signal
  predicts errors on your system is unknown until some ranked
  cases are labelled.
- **Flag-only** (`flag_cases`, or `gate.flag(...)` with a fitted
  gate) attaches a flag and changes nothing. A share-based flag
  is a relative workload dial — an easy batch still has a
  least-confident fifth — and every row states its basis so the
  flag cannot be misread as an error rate downstream.
- **Review queue** exports the ranked cases (CSV/JSONL/markdown)
  with case_id, top pick, runner-up, the top-two question and
  the no-gold caveat in every record, ready to label.
  `contexts=[...]` attaches the per-case payload a reviewer
  needs to judge (claim text, ticket body) into the export;
  `case_ids=[...]` keeps rows joinable to source cases.
  `review_queue(..., audit=N)` appends a random audit slice:
  labelling only uncertain cases makes calibration
  unrepresentative, so label the audit slice too before
  feeding labels back into `fit()`.
- **Threshold-free curve** gives the confidence cut for each
  flag share plus quantiles: the object for the meeting where
  the budget or price gets decided, before anyone commits to one.
- **`quick_report(source)`** takes a CSV/JSONL path, score lists,
  top-k logs, a long-format table or an adapter tuple. With
  enough gold it does the full split-fit-evaluate discipline;
  without, it reports triage and what labelling would unlock —
  it never invents a delta_L. The CLI mirrors this:
  `commit-or-ask triage logged.csv --out queue.csv` (queue
  defaults to the 50 most uncertain; `--limit`/`--share` resize),
  `commit-or-ask curve logged.csv`, and `evaluate` on a log with
  too little gold degrades to the triage report instead of
  failing.
- **`wrap_predict`** wraps an existing predict function, returns
  exactly what it returned, and logs scores/signals (plus an
  optional flag) to a list, callable, or CSV/JSONL file in the
  shapes the adapters read back. Logging failures warn and count
  instead of breaking the pipeline (`strict=True` to raise).

Partial modes are the on-ramp, not the destination: the priced
gate below is what turns "these look unsure" into "asking here
saves this much, measured held-out". Design notes behind this (written design personas, not user
interviews): `docs/persona-panel.md`, `docs/friction-audit.md`. Worked example:
`examples/partial_use.py` (synthetic).

## No scores at all? Score-free mode

If the system returns one label and exposes no scores — a vendor
API, a planner that emits one action — agreement across repeated
calls is the signal: call it n times (stochastic decoding, or
paraphrased/perturbed inputs), count how often it gives the same
answer, and gate on the vote share.

```python
from commit_or_ask import BlackBoxSampler, Gate, net_delta_l

sampler = BlackBoxSampler(predict, n_samples=5,
                          perturb=paraphrase,   # optional
                          call_cost_in_asks=0.1)
cal, _ = sampler.sample_many(cal_inputs, gold=cal_gold_labels)
gate = Gate(score_type="probabilities", cost_ratio=20)
gate.fit(cal.cases, cal.gold, ask_budget=0.10)
decision, sampled = sampler.decide(x, gate)
```

Honest limits, measured 2026-12-22 on four real sources with
scores hidden (`experiments/scorefree-2026-12-22/`): agreement
AUROC mostly survives at n=10 (BANKING77 0.861 vs 0.879 from
scores; AG News 0.791 vs 0.791), but vote share is coarse —
ties undershoot ask budgets — and every case pays n-1 extra
calls, priced by `call_cost_in_asks` and subtracted by
`net_delta_l`. A deterministic system resampled identically
agrees with itself perfectly and says nothing; the library
warns when every case is unanimous. `candidate="first"` gates
the original answer instead of the plurality when resamples
only check it. Weak output-only signals (`text_signals`:
hedging/length) measured near chance (AUROC 0.50-0.53) and are
labelled weak. Full guide: `docs/scorefree.md`; worked example:
`examples/scorefree.py` (synthetic).

Deterministic system (same input, same label)? Perturb the
input, but calibrate the strength: too weak is unanimous, too
strong measures the perturbation destroying the case.
`make_perturbation(strength, kind="mixed")` is a seeded text
ladder (surface → stopword/synonym → dropout → typos/swaps) for
`BlackBoxSampler(perturb=...)`, and
`calibrate_perturbation(predict, inputs, gold)` measures
unanimous rate, flip rate, AUROC of disagreement vs error,
accuracy drop and budget-door delta_L per strength, recommending
the weakest usable strength — or an honest no-signal floor.
Measured 2026-12-22 on deterministic Naive Bayes argmax
(`experiments/perturbation-2026-12-22/`): usable at strength
0.10 on BANKING77 (AUROC 0.705, budget delta_L -0.740) and 0.45
on AG News (AUROC 0.673, delta_L -0.416) — no universal
strength — and no signal at any strength on FEVER claim-only
(AUROC 0.53-0.56), reported as a floor. Guide:
`docs/perturbation.md`; example: `examples/perturbation.py`
(synthetic).

## Committing a set, not one candidate? Set-valued mode

Top-k shortlists, retrieved paragraph sets, multi-label tag sets
and plans are commits too, and a set can be wrong by missing a
required member, including a false one, or both. `SetGate`
gates the set as a whole, priced like the single-candidate gate,
under a loss mode you declare: `missing` (some gold member not
committed; extras free), `any_false` (some committed member not
gold; omissions free), `exact`, or `exact_ordered` for plans.

```python
from commit_or_ask import SetGate, evaluate_setvalued, from_ranked_sets

cal = from_ranked_sets(cal_scores, gold_sets=cal_gold_sets,
                       labels=labels, k=2)   # or committed_sets=[...]
gate = SetGate(signal="coverage", loss="missing", cost_ratio=20)
gate.fit(cal, ask_budget=0.10)
decision = gate.decide(scores, k=2, labels=labels,
                       threshold_name="ask_budget=0.1")
# decision.action / committed_labels / question ("Is p4 in the
# set, or should p2 replace it?")
result = evaluate_setvalued(gate, test_set_cases,
                            threshold_names=["ask_budget=0.1"])
```

Signal choice is measured, not intuitive
(`experiments/setvalued-2026-12-22/`, protocol frozen pre-run):
`coverage` (probability mass in the set) won the budget door on
HotpotQA top-2 (delta_L -1.704), BANKING77 top-3 (-0.953) and
FEVER top-2 (-0.318), beating a random gate at the matched ask
rate each time. The boundary signal `set_margin` (weakest member
minus strongest excluded) had the best AUROC on HotpotQA raw
cosines (0.715) but *inverted* on saturated NB probabilities
(AUROC 0.152 BANKING77, 0.451 FEVER — larger boundary values
mean a flatter distribution, a harder case); `fit()` warns when
the chosen signal ranks wrong sets backwards on calibration.
No-gold ranking: `triage_setvalued`. Full guide, loss-mode
degeneracies and limits: `docs/setvalued.md`; worked example:
`examples/setvalued.py` (synthetic).

## Physical actions and experiment screening

**Robotics / manufacturing.** Candidate actions with asymmetric
physical costs, irreversibility tiers, operator latency and a
safe-stop door: `ActionGate` chooses commit / ask / stop /
escalate by expected loss under hard constraints --
`safety_critical` actions are never auto-committed without a
confidence floor you declare from your own safety case (this
library supplies no such number and certifies nothing), asks
slower than the decision deadline are infeasible, and
`decide_many(ask_capacity=...)` rations operator attention.
Calibration is enforced, not assumed:
`ActionGate(calibration="require")` blocks commits until
`check_calibration` passes on labelled cases (SECOM/Steel
saturated probabilities flagged, zero commits; temperature
alone did not fix them). Guide: `docs/action.md`; example:
`examples/action_commit.py`.
Measured 2026-12-23 (`experiments/discipline-expansion-2026-12-23/`):
AI4I predictive maintenance (synthetic dataset) delta -0.903
[-1.112, -0.713] vs always-commit; SECOM real line negative --
saturated wrong probabilities asked only 1.7% (calibration is a
prerequisite, not a detail), calibrated arm asked 99.5%.
Costs/latency are a declared synthetic overlay on real labels;
no field-efficacy claim.

**Materials / experiment screening.** When "ask" creates
information instead of revealing a label: `value_of_test` prices
EVSI of a noisy test against an accept threshold,
`compare_ask_vs_test` prices expert-ask vs test side by side,
`select_batch` spends a test budget greedily by net VoI per cost
(group caps and a correlated-candidate adjustment included).
Not Bayesian optimisation: no surrogate, no design-space search.
Wrap, don't rebuild: duck-typed adapters
(`candidates_from_botorch_posterior`, `..._ax_predictions`,
`..._skopt_gp`, `..._covariance`) consume a BO library's
posterior and price test-vs-commit; exact conditional marginal
EVSI credits spillover to correlated candidates, and
`sequential_screen`/`should_stop` price when to stop testing
(stopping hurt on superconductivity at one cost -- documented).
Guide: `docs/screening.md`; example: `examples/screening.py`.

**Agricultural machinery / requirements gathering.**
`RequirementGate` prices committing a requirement
classification vs asking the stakeholder, safety-asymmetric
when safety/legal types are in play, with a vagueness
text-defect override (`vagueness_scan`), top-2 clarification
questions, `standards_mapping` with an honest no-map outcome,
and `select_tradespace` by expected regret vs ask cost.
Measured on PROMISE: beats always-commit and matched random,
not always-ask at tested prices; no public labelled
ag-machinery corpus exists yet, so transfer is stated, not
claimed. Guide: `docs/requirements.md`.

**Groups/sites with unequal consequences.**
`fit_group_thresholds` fits a per-group threshold under a
declared wrong-commit ceiling so one site/subgroup does not
carry the harm an overall budget hides; `evaluate_group_gate`
compares worst-group rates held-out (`docs/groups.md`). **Binary screening referral:**
`ScreeningGate` fits two thresholds under asymmetric FN/FP
costs and a sensitivity floor, with an ungradable mandatory-ask
channel (`docs/referral.md`; not a medical device).
Measured: superconductivity screening at tau=77K, VoI payoff
783.8 vs mean 764.3 / random 511.9 / no-test 433.3 over
replicated pools (wide intervals, modest conditional edge);
correlated greedy negative in simulation, documented.

## Conflicting sources, stale context, gamed patterns

Three more shapes of the same commit point, each an explicit door:

**Two sources disagree.** `fuse_sources([cases_a, cases_b],
fusion="mean_prob"|"geometric"|"rank"|"primary")` fuses scores
over the same candidates and returns per-case `disagreement`
(top-choice conflict + Jensen-Shannon divergence);
`apply_disagreement(cases, disagreement)` shrinks fused cases
toward uniform so the ordinary gate prices conflict, and
`disagreement_report` shows error rate by disagreement bin.
Measured 2026-12-22 on BANKING77 (Naive Bayes + TF-IDF kNN,
protocol frozen pre-run, `experiments/multisource-2026-12-22/`):
sources disagreed on 23% of test cases with fused error 0.57
there vs 0.06 where they agreed; penalising disagreement saved
budget-door delta_L -0.20 [-0.33, -0.08] at the same ask rate.
Extension to AG News / FEVER / HotpotQA (same frozen design):
**not demonstrated on any of the three** (+0.004 / -0.043 /
+0.014, intervals covering 0; on FEVER the weaker source's
dissent anti-predicted error and penalising it hurt). The
penalty pays only when dissent is informative and the fused
margin has not already priced it -- check
`disagreement_report` first. Revival (2026-12-22,
`experiments/revival-2026-12-22/multisource/`; same test sets,
guard-behaviour check, not independent confirmation):
`earned_penalty` applies the penalty only when calibration
dissent predicts error (disagreement AUROC >= 0.55, disagree
error above agree error, >= 30 known-gold cases per subset)
and abstains at strength 0 otherwise. It retained the
BANKING77 gain (-0.202 [-0.326, -0.078]), abstained on FEVER
(calibration AUROC 0.418, margin-only preserved exactly), and
stayed null on AG News (+0.004) and HotpotQA (+0.014) --
dissent predicting error does not imply the penalty beats the
fused margin. `disagreement_triage` ranks conflict for review
without deciding (top-decile enrichment beat lowest-margin
only on BANKING77; on FEVER it ranked worse than base rate,
0.68x). Reliability weights (calibration-accuracy-proportional,
declared option) were not demonstrated on any dataset.
Guide: `docs/multisource.md`.

**The context is old.** `age_report(cases, gold, ages)` shows
error, margin and overconfidence by age bin with per-bin
recalibration suggestions when gold suffices;
`age_weighted_cases(cases, ages, half_life)` discounts scores
toward uniform by age for the gate, and `stale_triage` ranks
re-verification by staleness x uncertainty. Measured honestly
(labelled drift simulation on real BANKING77 scores,
`experiments/staleness-2026-12-22/`): age weighting raised AUROC
+0.025 under drift but did not improve budget delta_L at the
pre-chosen half-life, and with no drift it cost AUROC -0.185 —
so run `age_report` first. On real time splits (Amazon
reviews, arXiv abstracts; `experiments/validation-extension-
2026-12-22/staleness/`) drift between periods was real but age
weighting within the test window hurt ranking on both
(AUROC -0.071 / -0.008): real drift was a level shift, not a
within-window age gradient. Verify with matched-ask delta_L
and an age-permutation control before weighting. Revival
(2026-12-22, `experiments/revival-2026-12-22/staleness/`, same
three real time splits, judged on the future test period):
`drift_diagnosis`/`recalibration_plan` (level-shift diagnosis
plus a learning-curve estimate of recent labels needed to
refit), `gated_age_weighted_cases` (weighting only on a
within-window age gradient with permutation-significant
matched-ask benefit), and `period_shift_alarm` (unlabelled
score-distribution alarm). Measured honestly: the diagnosis
said monitor on all three datasets at the audit window -- it
missed the recalibration that would have helped Amazon on
test (-0.080) and also avoided the one that would have hurt
arXiv (+0.135), so as frozen it is conservative; the age gate
abstained on all three, avoiding the always-weighted harm
(gated AUROC = plain 0.921/0.764/0.965 vs always-weighted
0.850/0.756/0.965; benefit captured on real data unproven,
apply path synthetic-tested only); the alarm fired on arXiv
(error up) and Reuters (error flat), and only watched on
Amazon where error rose -- the confident-but-stale miss.
Half-life is caller-chosen, age is a proxy, and
confident-but-stale is undetectable per case without gold.
Guide: `docs/staleness.md`.

**The scores look gamed.** `anomaly_flags(cases,
reference_cases=...)` flags suspiciously perfect margins
(reference-quantile, log space), exact/near-duplicate score
vectors and repeated patterns, with bounded comparisons at
100k scale; `triage_anomalies` ranks flagged cases for review.
Detection-only suspicion, never a security claim — the caveat
travels in every row and report. Measured 2026-12-22 with
injected gaming on BANKING77 scores
(`experiments/anomaly-2026-12-22/`): exact duplicates 100%,
jittered copies 89%/72.5%, clean false positives 0.8%; the
perfect-margin check was weak on saturated scores (boosted
copies 2-11%). Extension to AG News / FEVER / HotpotQA:
defaults do **not** transfer across candidate count -- clean
false positives 28.7% / 81.3% at 4 / 3 candidates, 1.4% at ~9;
exact-duplicate hash caught 100% everywhere. Revival
(2026-12-22, `experiments/revival-2026-12-22/anomaly/`, same
four sources/arms): by default (`small_candidate_policy=
"auto"`) near-duplicate/repeated-pattern checks do not run at
<= 4 candidates (disabled checks stated in the output;
exact-duplicate and perfect checks still run), and
`calibrate_anomaly_thresholds` fits thresholds on a trusted
clean sample to a caller-set near+pattern union target.
Clean false positives under `auto`: AG News 0.7% (was 28.7%),
FEVER 10.5% (was 81.3%; almost all the 10.3% exact-duplicate
floor from naturally recurring identical vectors, kept by
design), HotpotQA 1.3%, BANKING77 0.8%; exact-duplicate
detection stayed 100% on all four. The cost: jittered copies
at 3-4 candidates are not near-duplicate-flagged under `auto`.
Dense-bucket near-duplicate recall improved where the check
runs (HotpotQA jitter sigma=0.001: 97.0%, was 11.5%;
BANKING77 sigma=0.01/0.1: 100%/92.0%). Calibration met its
held-out 1% union target on 3 of 4 sources and refused on
FEVER (`meets_target=False`, policy stayed `auto`); it
controls workload, not recall -- tightening cost jitter
recall on BANKING77/AG News. Boosted-margin recall did not
revive. 5-8 candidates remain unmeasured. Guide:
`docs/anomaly.md`.

## Three doors into the threshold

Price is the principled door, but it is not how everyone thinks.
`fit()` also accepts the other two, and all three can be fitted at
once on the same calibration split:

```python
gate.fit(calibration_cases, calibration_gold,
         cost_ratios=[5, 20, 100],     # price: wrong commit = 20 asks
         ask_budget=0.10,              # budget: ask on at most 10%
         selective_risk_ceiling=0.01,  # target: errors among committed <= 1%
         wrong_commit_ceiling=0.01)    # target: wrong commits overall <= 1%

gate.decide(scores, threshold_name="ask_budget=0.1")
result = evaluate(gate, test_cases, test_gold,
                  threshold_names=["ask_budget=0.1",
                                   "selective_risk<=0.01"])
```

Budget mode asks as much as the budget allows and no more. Target
mode asks as little as possible while meeting the ceiling on
calibration (if only always-asking meets it, the threshold is
infinite, `gate.threshold_info[name]["only_always_ask"]` is true
and its achieved ask rate is 1.0 — check before deploying;
`feasible` there means the constraint was met on calibration).
Ties caveat: cases sharing the threshold confidence all commit, so
when the budget boundary falls inside a large tied group the
achieved ask rate can undershoot the budget substantially.
`threshold_info[name]` reports the achieved calibration rates and
the undershoot; read those, not the requested budget. Every
evaluation row also reports the achieved `ask_rate`,
`asks_per_100` and `wrong_commits_per_100`: the same rates in the
units a shift actually feels.

## When answers are noisy

Asking does not always resolve the case: the operator may be wrong,
busy, or ignored. `answer_reliability` prices that in:

```python
gate = Gate(cost_ratio=20, answer_reliability=0.8)
```

An ask now costs 1 + 0.2 × 20 = 5 in expectation — the question,
plus the wrong-commit cost arriving anyway one time in five. That
charge applies to every ask, including ones where the top pick was
correct: the model is that an unresolved answer leaves the case
wrong (wrong answer acted on, or ignored), not that the system
falls back to its top pick. If your system does fall back to the
top pick, this overstates the cost of asking on correct-top cases
and ΔL is conservative. The same model is used in fitting,
evaluation, signal comparison, shadow mode and the sequential
module. The fitted threshold asks less, and ΔL shrinks to what
asking honestly buys at that reliability.
`evaluate(..., answer_reliability=...)` overrides the value for
the loss model without refitting. Sensitivity rows (primary
door re-priced at reliability 1.0/0.9/0.8, threshold held fixed)
ship in every `evaluate()` result and report by default;
`reliability_sensitivity=(...)` chooses the values, `None`
disables.

## Try it offline first, on logged scores

No integration is needed to find out whether the gate helps your
system. Export logged candidate scores to CSV, one row per candidate:

```csv
case_id,candidate,score,gold,group
c1,wrench,2.4,wrench,shift-a
c1,hammer,0.3,wrench,shift-a
c2,wrench,0.4,hammer,shift-a
c2,hammer,0.5,hammer,shift-a
```

`gold` is the correct candidate; `group` is optional and used for
clustered bootstrap when cases come in related batches (paraphrases of
one instruction, frames of one trial). Then:

```python
from commit_or_ask import Gate, evaluate, read_logged_scores

result = read_logged_scores("logged_scores.csv")
cases, gold, labels, groups = result   # result.case_ids joins back
half = len(cases) // 2
gate = Gate(cost_ratio=20).fit(cases[:half], gold[:half],
                               cost_ratios=[5, 20, 100])
result = evaluate(gate, cases[half:], gold[half:],
                  cost_ratios=[5, 20, 100], groups=groups[half:])
```

Split calibration and test by case (or by group), never by candidate
row. The API helps with the discipline — `evaluate` refuses a cost
ratio the gate was not fitted for — but it cannot enforce it:
nothing stops `fit()` being called on test data. The split is your
responsibility. (Refitting does clear all previous thresholds, and
changing signal/cost/score type/reliability after fitting
invalidates them, so stale thresholds are never served silently.)

## What you get back

The primary number, per cost ratio, is

> **ΔL = expected loss with the gate − expected loss always committing,**

threshold frozen from calibration, measured on held-out cases. Negative
is good: the gate saves that many asks' worth of loss per case. Alongside
it: always-ask loss, a random gate asking at the same rate (the negative
control — if your uncertainty signal carries no information, the gate
should not beat it), ask rate, coverage, wrong-commit rate, selective
risk (errors among committed cases), a bootstrap confidence interval for
ΔL, and the signal's AUROC as an error detector. `risk_coverage()` returns
the full curve the threshold picks one point from.

## Adapters: bring your messy logs as they are

Every adapter returns `(cases, gold, labels, groups)`, the same
shape `read_logged_scores` returns, plus `.case_ids` on the
result (one per case, `None` where the source had no identity)
so queues and exports join back to source cases instead of row
order. No pandas or scikit-learn imports; those adapters are
duck-typed. `write_logged_scores(cases, gold, labels, path,
top_k=...)` writes the logged-scores format back out (CSV, or
JSONL by suffix), including the known-wrong encoding when gold
falls outside a logged top-k.

```python
from commit_or_ask import (from_topk, from_jsonl, from_dataframe,
                           from_predict_proba)

# Top-k logs: (label, score) pairs, {label: score} dicts, or
# {"label":..., "score":...} dicts per case. A gold label absent
# from the top-k becomes known-wrong partial gold. Warns about
# truncation distortion (below); complete=True when the lists
# are the full candidate set, warn_truncation=False silences.
cases, gold, labels, groups = from_topk(logs, gold=gold_labels)

# JSONL, flexible keys: candidates/topk/scores+labels per line,
# gold under gold/answer/correct, "!wrong" and null allowed.
cases, gold, labels, groups = from_jsonl("logs.jsonl")

# Long-format table, one row per candidate (pandas DataFrame,
# list of dicts, or anything duck-typed like one).
cases, gold, labels, groups = from_dataframe(df)  # case_id/candidate/score/gold/group

# scikit-learn-style estimator (probabilities: use
# Gate(score_type="probabilities")).
cases, gold, labels, groups = from_predict_proba(clf, X, gold=y)
```

**Top-k truncation distorts every signal.** Probabilities are
renormalised over the logged subset, so margin and top1 are
inflated relative to the full distribution (the missing tail's
mass is redistributed to the logged candidates) and entropy
understates uncertainty. No signal survives truncation unchanged.
`from_topk` (and `from_jsonl` on topk lines) warns about this;
pass `top_k=` to `Gate(...)`/`fit(...)`/`check_scores(...)` so the
distortion is on record, and only compare thresholds fitted and
deployed at the same k.

**Partial gold.** Gold entries may be a candidate index (integral
floats and numpy integers accepted; out-of-range indices and
label strings where an index belongs are errors), `None`/NaN
(unknown — excluded from fitting and evaluation, counted in the
result; a NaN gold cell never silently becomes "wrong"), or
`"wrong"` / `KNOWN_WRONG` (top pick known wrong, correct
candidate not recorded). Duplicate candidate labels within a case
are an adapter error, and in `from_predict_proba` — where
`classes_` is the complete label set — a gold label outside the
classes is an error, not known-wrong. Known-wrong is statistically
valid wherever only top-choice correctness matters: threshold
fitting, delta_L, AUROC, risk coverage, group and shift reports.
It cannot say which candidate should have won, and it is skipped
by the inverted-scores check. `gate.fit_info` reports the counts.

**Grouped split.** `grouped_split(cases, gold, groups, seed=0)`
splits calibration/test by whole groups — instruction families,
shifts, sites, paraphrases — so the threshold is never calibrated
on near-duplicates of test cases. The achieved share and the
groups on each side are reported. Group is the split unit, not
a reporting stratum: a label-like group column holds whole
subpopulations out (CLI/quick_report warn and name the groups).

**Which cases to label next.** `rank_label_next(gate, cases)`
ranks unlabelled cases by calibration information value: near the
fitted threshold first, where the commit/ask decision flips and a
label teaches the threshold most. A stated heuristic, not an
optimal design.

**Cost worksheet.** Prices are usually known in minutes, not
ratios: `cost_worksheet(wrong_commit_minutes=4, ask_minutes=1/3)`
gives cost_ratio 12, and with calibration data a sensitivity
table (threshold, asks and wrong commits per 100 at 0.25x-4x the
derived price), so mispricing by 2x is visible before committing.

**Report.** `build_report(gate, test_cases, test_gold, groups=...)`
renders the markdown one-pager the CLI prints: delta_L with CI,
per-100 rates, risk-coverage curve, per-group table, shift status
when a `shift_check` result is passed, sample-size note, and the
honest-limits footer. `markdown_report(result, ...)` renders an
`evaluate()` result you already have.

**Domain examples** (synthetic data, labelled as such):
`examples/tool_selection.py` (top-k logs, cost worksheet, budget
door), `examples/ticket_routing.py` (grouped split by week, full
report), `examples/answer_selection.py` (JSONL logs, noisy
answers, label-next).

## Around the gate

The functions a deployment actually needs next:

- **`clarification_question(scores, labels)`** — when the gate says
  ask, the question is the top two candidates: structured options
  with probabilities, plus `"wrench or hammer?"` ready to show.
  `gate.clarify(scores, labels)` is the same thing.
- **`group_report(gate, cases, gold, groups)`** — ask rate, wrong
  commits and ΔL per operator / shift / site. A gate that asks one
  group three times as often as another is a workload fact the
  pooled number hides.
- **`shift_check(gate, cal_cases, cal_gold, new_cases, new_gold)`**
  — has the frozen threshold gone stale? Compares ask rate and ΔL
  between the calibration batch and a new batch, with intervals,
  and alarms when they drift apart. Rankings often survive shift
  while thresholds do not; the AUROC on both batches shows which
  happened.
- **`EscalationGate`** — commit / ask / escalate, with separate
  prices (`ask_price`, `escalate_price`), reliabilities, and
  optional tier capacities (`ask_capacity`, `escalate_capacity`:
  max share of cases routed to that tier). Honest caveat: tier
  losses are constants, so uncapped, whichever tier is
  effectively cheaper (price + (1−reliability)×cost_ratio)
  dominates the other at every confidence and the gate collapses
  to two actions — `fit()` warns and `dominated_tier` names the
  dead tier. All three actions are real when the cheaper tier's
  capacity binds (cheap reviewers can take 10 cases per 100; the
  overflow escalates instead of committing): set
  `ask_capacity=0.10` and the fitted gate uses all three, with
  `capacity_binding` saying whether the cap actually bound on
  calibration. Capacities bind on calibration, like the budget
  door; `evaluate()` reports achieved rates and any excess.
- **`check_scores(cases, gold, ...)`** — sanity checks that run
  automatically in `fit()` and warn instead of staying silent:
  inverted (distance) scores where the lowest score is usually
  right, probabilities declared as logits or not summing to 1,
  saturated margins (huge per-case ranges, or ≥10% of margins
  above 0.99 — thresholds then sit at ~1 and tie), non-finite
  or negative-probability scores, and top-k truncated candidate
  lists (pass `top_k=` to `check_scores`, `Gate` or `fit`;
  truncation inflates margin/top1 and understates entropy — no
  signal is truncation-proof). For saturated scores,
  `fit_temperature(cal_cases, cal_gold)` chooses a temperature
  by NLL on calibration data and `apply_temperature(cases, T)`
  divides scores by it; refit the gate after scaling. Verified
  2026-12-22 across BANKING77 / FEVER / AG News / HotpotQA
  (`experiments/verification-2026-12-22/temperature.md`): it is a
  calibration/readability fix -- held-out NLL improved 0.17-0.90
  and ECE collapsed on every source, saturated-margin share and
  ~1.0 thresholds came down -- with no demonstrated ΔL benefit
  (budget-door ΔL neutral; the price door worsened on AG News,
  +0.049 [0.002, 0.100]). Re-check ΔL after scaling; do not
  scale by default.

Sample-size helpers, for planning a calibration set:
`n_for_selective_risk(risk=0.02, half_width=0.01, coverage=0.85)` says
estimating a 2% selective risk to ±1 point needs about 750 committed
cases (about 890 total). `n_for_wrong_commit_reduction(0.06, 0.03)` gives
the conservative unpaired size for detecting a halved wrong-commit rate;
gate on/off on the same cases is paired and usually needs fewer.

## Worked example (synthetic)

`python examples/synthetic_example.py` builds a synthetic scorer (6
candidates; the correct one stands out on clear cases, barely on
ambiguous ones), calibrates on 3,000 cases, and evaluates on 2,000
held-out cases. The scorer's error rate if it always commits is 12.2%;
the margin signal's AUROC as an error detector is 0.907.

| cost ratio | gate loss | always commit | random gate | ΔL [95% CI] | ask rate | wrong commits |
|---|---|---|---|---|---|---|
| 5 | 0.341 | 0.610 | 0.693 | −0.269 [−0.330, −0.214] | 21.3% | 2.55% |
| 20 | 0.541 | 2.440 | 1.948 | −1.898 [−2.167, −1.648] | 34.2% | 1.00% |
| 100 | 0.621 | 12.200 | 5.810 | −11.579 [−12.973, −10.181] | 57.0% | 0.05% |

Loss is in units of one ask. Read the middle row as: if a wrong commit
costs twenty asks, asking on the least certain third of cases cuts
wrong commits from 12.2% to 1.0% and saves about 1.9 asks' worth of
loss per case. These are synthetic numbers showing the measurement,
not a promise about any real system.

## Which signal? Shadow mode? Sequential episodes?

**Signal comparison.** `compare_signals(cal_cases, cal_gold,
test_cases, test_gold, custom_signals={...})` fits margin / top1 /
entropy (plus your own signal: a callable returning confidence,
larger = safer) on calibration data and compares them on held-out
data — AUROC and delta_L with intervals (bootstrap; DeLong
AUROC at 2,000+ test cases, labelled per signal). No silent
winner: a signal is recommended only when its paired delta_L
advantage over every other signal excludes zero; otherwise the
tied signals are named. Selection-bias caveat: the best signal is
picked on the same test data the intervals use, so its delta_L is
optimistic and the intervals do not account for that selection —
confirm a recommendation on fresh data.

**Shadow mode.** `ShadowGate(fitted_gate)` logs what the gate would
have done without acting. Record outcomes as they arrive
(`record_outcome(gold, case_id=...)`; `None` records the outcome
as still unknown, duplicate case_ids are an error) and
`summary()` reports would-ask rate, wrong commits it would have
prevented — as a reliability expectation,
`answer_reliability` x the raw count, which is reported alongside
— asks it would have wasted, and delta_L versus what actually
happened. The rollout step between logged-data curves and a live
gate.

**Sequential gates (research-grade).** Agents commit step after
step, and an early wrong commit can poison everything downstream.
`SequentialGate` allocates an ask budget across episode steps by
downstream weight; policies (never-ask, independent,
position-allocated, calibration-estimated, its err-only ablation
`estimated_error`, oracle cap) are compared
at approximately matched ask rate. Episodes are built with
`make_episode` (one score list and one gold index per step):

```python
from commit_or_ask import (SequentialGate, make_episode,
                           evaluate_sequential)

# calibration_episodes / test_episodes: lists of make_episode(...)
# e.g. make_episode([[2.0, 0.1], [0.2, 0.9]], golds=[0, 1])
gate = SequentialGate(cost_ratio=20).fit(calibration_episodes,
                                         ask_budget=0.15)
gate.decide_step(scores, remaining=2)   # "commit" or "ask"
result = evaluate_sequential(gate, test_episodes)
```
No policy wins everywhere:
estimated weights helped where per-step error rates differed
strongly (HotpotQA: −0.312 [−0.475, −0.147] vs independent, where
position allocation failed at +0.093; err-only weighting carried
that win), while position allocation can win where damage
compounds by position — on this library's own simulator with
the legacy next-step damage estimator, estimated lost to
allocated by +0.90 [0.61, 1.20]. Damage is now estimated by
default as difficulty-adjusted cumulative excess downstream
wrongs (`damage_estimator="adjusted_cumulative"`, summed over
lags, floored at 0, capped at steps remaining, so it can exceed
1; `"next_step"` keeps the legacy lag-1 estimator; either way it
is associational, not causal). The `(1 + damage)` factor itself,
ablated against err-only weights (2026-12-23), helped a lot
under strong synthetic contamination (−0.57/episode at
contamination 1.0 on fresh seeds, vs −0.11 for the legacy term)
but still has no demonstrated value on real data: versus
err-only it point-hurt on MuSiQue 3–4-hop retrieval
(+0.046/episode, CI includes 0) and was near zero on HotpotQA
(+0.001) — run `estimated_vs_estimated_error` on your
own episodes before trusting it.
Full results, condition map both ways, loss-model disclosure and
limits: `docs/sequential.md`; scripts/protocols/reports in
`experiments/`.

## Prior art

Asking instead of acting is established territory; this library is a
small, priced, drop-in version of the idea, not the idea itself.

- Reject option: Chow, "On optimum recognition error and reject
  tradeoff," IEEE Transactions on Information Theory, 1970.
- Selective prediction: El-Yaniv & Wiener (2010);
  Geifman & El-Yaniv, "Selective Classification for Deep Neural
  Networks," NeurIPS 2017 — risk–coverage trade-off, threshold chosen
  on held-out data.
- KnowNo (Ren et al., CoRL 2023): conformal-prediction ask-for-help for
  LLM robot planners, with task-completion guarantees.
- Ask-to-Act: Ogbadu, Lukin & Matuszek, "Ask-to-Act: Learning when
  Robots Should Clarify Ambiguous Grounded Instructions," IEEE
  RO-MAN 2026 — clarification as a cost-sensitive decision. Not to
  be confused with Ramrakhya et al., "Ask-to-Act" (arXiv:2504.00907,
  2025), which fine-tunes a policy with RL rather than thresholding
  a margin signal.

## Citation

See `CITATION.cff`, or cite: Omid Golchin, *commit-or-ask*,
version 0.5.0, 2026. https://github.com/omidgolchin/commit-or-ask

## Tests

```bash
pip install pytest
python -m pytest
```
