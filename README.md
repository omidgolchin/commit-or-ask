# commit-or-ask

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
pip install .
```

## Quickstart: logged scores to report, no code

Export logged candidate scores to CSV (one row per candidate;
`gold` is the correct candidate, blank if unknown, `!wrong` if the
top pick is known wrong but the correct one was not recorded;
`group` optional) or JSONL, then:

```bash
commit-or-ask evaluate logged.csv --budget 0.10
commit-or-ask evaluate logged.csv --cost-ratio 20
commit-or-ask evaluate logged.csv --risk-ceiling 0.01
commit-or-ask report logged.csv --budget 0.10 --out report.md
```

Cases are split calibration/test by group when groups are present
(no leakage), otherwise by seeded shuffle. The threshold is fitted
on the calibration half only; the markdown report -- delta_L with
interval, asks and wrong commits per 100, risk-coverage curve,
per-group table, sample-size note, honest limits -- is measured on
the test half, and its header states the calibration/test sizes,
the split, the signal and score type, and the doors fitted. Try it
on the bundled synthetic log:
`commit-or-ask evaluate examples/logged_scores.csv --budget 0.10`.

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
probabilities; otherwise they are treated as logits/similarities and
softmaxed.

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
  is a relative workload dial -- an easy batch still has a
  least-confident fifth -- and every row states its basis so the
  flag cannot be misread as an error rate downstream.
- **Review queue** exports the ranked cases (CSV/JSONL/markdown)
  with top pick, runner-up, the top-two question and the
  no-gold caveat in every record, ready to label.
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
  without, it reports triage and what labelling would unlock --
  it never invents a delta_L. The CLI mirrors this:
  `commit-or-ask triage logged.csv --out queue.csv`,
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
saves this much, measured held-out". Persona panel and friction
audit behind this design: `docs/persona-panel.md`,
`docs/friction-audit.md`. Worked example:
`examples/partial_use.py` (synthetic).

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
the loss model without refitting.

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

cases, gold, labels, groups = read_logged_scores("logged_scores.csv")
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
shape `read_logged_scores` returns. No pandas or scikit-learn
imports; those adapters are duck-typed.

```python
from commit_or_ask import (from_topk, from_jsonl, from_dataframe,
                           from_predict_proba)

# Top-k logs: (label, score) pairs, {label: score} dicts, or
# {"label":..., "score":...} dicts per case. A gold label absent
# from the top-k becomes known-wrong partial gold. Warns about
# truncation distortion (below); warn_truncation=False silences.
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
(unknown -- excluded from fitting and evaluation, counted in the
result; a NaN gold cell never silently becomes "wrong"), or
`"wrong"` / `KNOWN_WRONG` (top pick known wrong, correct
candidate not recorded). Duplicate candidate labels within a case
are an adapter error, and in `from_predict_proba` -- where
`classes_` is the complete label set -- a gold label outside the
classes is an error, not known-wrong. Known-wrong is statistically
valid wherever only top-choice correctness matters: threshold
fitting, delta_L, AUROC, risk coverage, group and shift reports.
It cannot say which candidate should have won, and it is skipped
by the inverted-scores check. `gate.fit_info` reports the counts.

**Grouped split.** `grouped_split(cases, gold, groups, seed=0)`
splits calibration/test by whole groups -- instruction families,
shifts, sites, paraphrases -- so the threshold is never calibrated
on near-duplicates of test cases. The achieved share is reported.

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
- **`EscalationGate`** — three actions instead of two: commit /
  ask / escalate, with separate prices (`ask_price`,
  `escalate_price`) and reliabilities. Escalation is the expensive
  resolver: supervisor, safe stop, stronger model. Thresholds are
  ordered by construction.
- **`check_scores(cases, gold, ...)`** — sanity checks that run
  automatically in `fit()` and warn instead of staying silent:
  inverted (distance) scores where the lowest score is usually
  right, probabilities declared as logits or not summing to 1,
  per-case score scales so large softmax saturates, non-finite or
  negative-probability scores, and top-k truncated candidate lists
  (pass `top_k=` to `check_scores`, `Gate` or `fit`; truncation
  inflates margin/top1 and understates entropy -- no signal is
  truncation-proof).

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

## Which signal? Shadow mode? Sequential episodes? (v0.4.0)

**Signal comparison.** `compare_signals(cal_cases, cal_gold,
test_cases, test_gold, custom_signals={...})` fits margin / top1 /
entropy (plus your own signal: a callable returning confidence,
larger = safer) on calibration data and compares them on held-out
data -- AUROC and delta_L with bootstrap intervals. No silent
winner: a signal is recommended only when its paired delta_L
advantage over every other signal excludes zero; otherwise the
tied signals are named. Selection-bias caveat: the best signal is
picked on the same test data the intervals use, so its delta_L is
optimistic and the intervals do not account for that selection --
confirm a recommendation on fresh data.

**Shadow mode.** `ShadowGate(fitted_gate)` logs what the gate would
have done without acting. Record outcomes as they arrive
(`record_outcome(gold, case_id=...)`; `None` records the outcome
as still unknown, duplicate case_ids are an error) and
`summary()` reports would-ask rate, wrong commits it would have
prevented -- as a reliability expectation,
`answer_reliability` x the raw count, which is reported alongside
-- asks it would have wasted, and delta_L versus what actually
happened. The rollout step between logged-data curves and a live
gate.

**Sequential gates (research-grade).** Agents commit step after
step, and an early wrong commit can poison everything downstream.
`SequentialGate` works on episodes (sequences of steps, each with
candidate scores and gold): wrong commits cost
`cost_ratio * (1 + propagation * steps_remaining)`, and an ask
budget is allocated across steps by downstream weight -- early steps
ask at higher raw confidence than late steps. Policies compared at
approximately matched ask rate (achieved rates reported):
never-ask, independent per-step gate, allocated
gate (weight assumed from position), estimated gate
(`policy="estimated"`, the `decide_step` default: weight per
steps-remaining bucket estimated from calibration as error rate x
(1 + measured downstream damage), where damage is the excess
probability that the next step is wrong after a wrong commit
versus a correct one), and an oracle bound. Policies are fitted to
the same calibration budget; achieved ask rates differ (ties at
the budget quantile, shift) and are reported alongside the losses.
The oracle is a global cap -- round(budget x known-gold steps)
asks spent on wrong steps first -- not a matched-rate policy: it
asks less than the budget when fewer steps are wrong.
`decide_step(scores, remaining)` returns the action string
"commit"/"ask" (unlike `Gate.decide`, which returns a `Decision`).
`evaluate_sequential` reports episode loss differences with
cluster bootstrap over episodes. A synthetic
simulator (`make_latent_episodes`, `compare_policies_simulated`)
lets early errors literally contaminate later steps, policies paired
on identical latent episodes.

On that synthetic testbed (protocol and addendum in
`experiments/`, 6,000 test episodes, ask budget 15%, contamination
0.6): allocated beat independent by 0.47 ask-units per episode
[0.23, 0.70] at near-matched achieved ask rates (0.144 vs 0.143),
with a
dose-response in contamination (0.19 / 0.25 / 0.47 / 0.80 at
contamination 0 / 0.3 / 0.6 / 1.0). The contamination-0 control in
that run was not zero (0.19) because calibration logs were always
generated at contamination 0.6; a post-hoc matched-calibration
check over five seed pairs (`experiments/PROTOCOL_ADDENDUM2`)
puts the control at 0.02 with a monotone dose-response
(0.02 / 0.26 / 0.44 / 0.63), so the advantage tracks compounding,
not the fitting procedure. At a 25% ask budget the
advantage was not demonstrated (interval includes zero). Synthetic
results demonstrate the mechanism under stated assumptions; they
estimate nothing about any real system.

On real data (two-hop retrieval question answering, HotpotQA; ask
budget 15%, episode loss difference versus the independent gate in
ask-units per episode, negative is good; achieved test ask rates
were close to but not exactly the budget -- e.g. 0.154 independent
vs 0.152 estimated in the TF-IDF arm): allocating by position
alone failed (+0.093 [-0.018, +0.206], interval includes zero) --
the second hop was where the errors were, and position weighting
asks early. Estimating the weights from calibration (error rates
0.158 and 0.515 by hop, measured downstream damage 0.084, weights
[0.171, 0.515]) worked on the same testbed: -0.312 [-0.475,
-0.147] with TF-IDF retrieval and -0.547 [-0.708, -0.381] with a
weaker MiniLM retriever (paragraph text truncated to 256
characters / 64 tokens for embedding -- text truncation, not
candidate-list truncation). On observational agent traces
(tau-bench; logged actions, no live asking, accounting only)
estimated allocation showed no advantage: +0.205 [-0.051, +0.599],
underpowered, with near-flat estimated weights.

How those real-data numbers were produced -- read before citing
them as library behaviour. They come from the experiment scripts
in `experiments/`, not from `evaluate_sequential`, and their loss
model differs from the library's sequential model. In the scripts
each episode is a live two-hop retrieval: hop 1 scores 10 candidate
paragraphs against the question (TF-IDF cosine, or MiniLM embedding
cosine; the signal is the raw cosine margin, not this library's
softmax probability margin), the committed paragraph is appended
to the query for hop 2, and asking commits the higher-scored
remaining gold paragraph (an oracle answer). A wrong hop costs a
flat cost_ratio=20 -- there is no propagation multiplier -- and an
ask costs 1, with the primary arms at answer reliability 1.0 (a
separate noisy arm used 0.85, where an unresolved ask falls back
to the top pick). The library's `evaluate_sequential`, by
contrast, scores logged steps statically: later steps do not
change when an early step asks, a wrong commit costs
cost_ratio x (1 + propagation x steps_remaining), and an ask is
charged 1 + (1 - reliability) x cost_ratio in expectation on every
ask. The tau-bench arm is accounting on logged traces with a flat
wrong-step cost of 20 and the same expected ask charge; no asking
actually happened. So the experiments support the allocation
idea under their stated conditions; they are not measurements of
this library's sequential loss model on real data.

The condition map, as far as these tests reach: allocation pays
when per-position error rates differ strongly and the weights are
estimated from calibration rather than assumed from position. The
damage term was small in one test and zero in the other, so
downstream-damage weighting itself is still unproven on real data;
what carried the result was error-rate weighting. Asking versus
never asking saved loss in the synthetic, HotpotQA (both
retrievers) and tau-bench accounting arms at cost_ratio=20, a 15%
ask budget and (except the noisy arm) perfectly reliable oracle
answers; that is evidence about those testbeds and prices, not a
general promise that asking pays. How the budget is allocated
across steps is second-order and conditional.

Sequential limits: one signal, threshold policies only (no learned
value function), ask budget fitted on calibration and only
approximately matched on test (achieved rates reported; the oracle
is a cap, not a matched rate),
propagation weight is a modelling choice the user must defend,
estimated weights inherit calibration noise (a bucket with few
calibration steps gets a noisy weight, and damage measures only
the next step, not all downstream steps), and calibration logs
recorded under always-commit are contaminated in ways the fit does
not correct for.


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
- **Asking resolves the case only as often as you tell it.**
  `answer_reliability` defaults to 1.0. If answers are noisy or
  sometimes ignored and you leave it there, ΔL overstates the
  saving. Measure answer reliability, or at least sensitivity-check
  ΔL at 0.9 / 0.8 before believing it.
- **The bootstrap holds the threshold fixed.** Intervals reflect test
  sampling noise, not calibration noise. Small calibration sets mean
  a noisy threshold; the sample-size helpers are there for a reason.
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

## Prior art

Asking instead of acting is established territory; this library is a
small, priced, drop-in version of the idea, not the idea itself.

- Selective prediction / reject option: El-Yaniv & Wiener (2010);
  Geifman & El-Yaniv, "Selective Classification for Deep Neural
  Networks," NeurIPS 2017 — risk–coverage trade-off, threshold chosen
  on held-out data.
- KnowNo (Ren et al., CoRL 2023): conformal-prediction ask-for-help for
  LLM robot planners, with task-completion guarantees.
- Ask-to-Act (Ogbadu et al., RO-MAN 2026): clarification as a
  cost-sensitive decision, margin signal, threshold selected on
  validation.

## Tests

```bash
pip install pytest
python -m pytest
```
