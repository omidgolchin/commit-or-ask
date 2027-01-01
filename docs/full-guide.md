# Full guide

Everything the front page leaves out. Start with the [README](../README.md).

[![CI](https://github.com/omidgolchin/commit-or-ask/actions/workflows/ci.yml/badge.svg)](https://github.com/omidgolchin/commit-or-ask/actions/workflows/ci.yml)

**One job: decide whether a scoring system should commit to its top candidate or ask first — and price that
trade-off.**

A model ranks candidates: tools, actions, answers, allocations. Most systems then always act on the winner,
however close the second was. This library is the layer between the scores and the action. It reads the
candidate scores, checks how unsure the ranking looks, and returns `commit` or `ask`. The threshold is
chosen on calibration data to minimise expected decision loss, where asking costs 1 and a wrong commit costs
`cost_ratio` — so `cost_ratio=20` says one wrong commit is as bad as twenty asks. You supply the price; the
library finds where the line should sit and measures what the gate buys, held-out, against always-commit and
a random gate asking at the same rate.

No dependencies. Python 3.9+. Scores can be lists, tuples, or numpy arrays. You do not need to own or
retrain the model behind the scores.

## Start here: which one are you?

No data yet, just want to see the shape? `commit-or-ask demo`
(alias `sample`) runs the full report on synthetic data — no file
needed (`--cost-ratio`, `--seed`, `--n-boot` options). It is a
demonstration, not a measurement of your system.

| Your situation | Start with | Guide |
|---|---|---|
| A constant already decides commit/review (0.75, 0.8…) | `commit-or-ask audit log.csv --incumbent 0.75 --cost-ratio 20 --answer-reliability 1` | [audit](audit.md) |
| Logged candidate scores, some gold | CLI report, then `Gate` | [usage](usage.md) |
| Logged scores, no gold yet | `triage` / `review_queue` / `quick_report` | [usage](usage.md#start-partial-no-gold--no-behaviour-change) |
| Live system, cannot change behaviour yet | `wrap_predict`, flag-only, `ShadowGate` | [usage](usage.md#deployment-path) |
| Multi-step agent, scarce questions | `SequentialGate` | [sequential](../labs/docs/sequential.md) |
| System returns one label, no scores | score-free resampling | [scorefree](../labs/docs/scorefree.md) |
| Committing a set / shortlist / plan | `SetGate` | [setvalued](../labs/docs/setvalued.md) |
| Physical actions, asymmetric costs | `ActionGate` | [action](../labs/docs/action.md) |
| Testing candidates costs money | screening / value of test | [screening](../labs/docs/screening.md) |
| Binary screening, missed positives dear | `ScreeningGate` referral | [referral](../labs/docs/referral.md) |
| Sites/groups must not carry the harm | per-group thresholds | [groups](../labs/docs/groups.md) |
| Requirement types / stakeholder needs | `RequirementGate` | [requirements](../labs/docs/requirements.md) |
| Two sources disagree / stale scores | multisource, staleness doors | [multisource](../labs/docs/multisource.md), [staleness](../labs/docs/staleness.md) |
| Cheap model, expensive model for the hard cases | `CascadeGate` defer-to-model | [cascade/regression/pacing](../labs/docs/cascade-regression-pacing.md) |
| Numeric prediction, over/under cost differently | `RegressionGate` selective regression | [cascade/regression/pacing](../labs/docs/cascade-regression-pacing.md) |
| Fixed review budget, uneven arrivals | pacing plan (offline) | [cascade/regression/pacing](../labs/docs/cascade-regression-pacing.md) |
| Need a certified ceiling, not a point estimate | assurance: `certified_threshold` / `crc_threshold` | [assurance](assurance.md) |
| Inspection / materials / annotation queue / intervention minutes | teams doors | [teams](../labs/docs/teams.md) |
| Joining doors, per-case costs, serving a fitted threshold | spine: `Case`, `Decision`, `priced_queue`, `Gate.to_json` | [spine](spine.md) |
| After deployment / what to ask / who to ask / full queue / fix later | outer ring: `LiveMonitor`, `design_ask`, `Expert`, `congestion_priced_queue`, `correct_later_decision` | [outer ring](../labs/docs/outer-ring.md) |
| Already have conformal/calibrator/drift/judge outputs | interop adapters (wrap, don't rebuild) | [interop](../labs/docs/interop.md) |
| Suspicious/gamed score patterns | anomaly flags (**experimental**, detection-only) | [anomaly](../labs/docs/anomaly.md) |

Full index of guides: [docs/index.md](index.md). API reference: [docs/api.md](api.md).
What each door assumes asking does (reliability/loss models, not
interchangeable): [docs/reliability.md](reliability.md). How to
cite: [docs/citation.md](citation.md).

## Contents

- [Install](#install)
- [Quickstart: logged scores to report, no code](#quickstart-logged-scores-to-report-no-code)
- [Runnable example](#runnable-example)
- [Three doors into the threshold](#three-doors-into-the-threshold)
- [What you get back: ΔL](#what-you-get-back-δl)
- [Worked example (synthetic)](#worked-example-synthetic)
- [Honest limits and the guarantee boundary](#honest-limits-and-the-guarantee-boundary)
- [Sequential episodes](#sequential-episodes)
- [Start partial: no gold, no threshold](#start-partial-no-gold-no-threshold-no-pipeline-change)
- [Expansion modes](#expansion-modes)
- [Around the gate](#around-the-gate)
- [API tiers: core, doors, experimental](#api-tiers-core-doors-experimental)
- [Prior art](#prior-art)
- [Citation](#citation) · [Tests](#tests)

## Install

```bash
pip install commit-or-ask
```

That installs the current release (0.10.0) from PyPI. To run the latest
development code instead — behaviour can change between installs — use
`pip install git+https://github.com/omidgolchin/commit-or-ask`, or pin the
exact commit you tested for a reproducible install:

```bash
pip install "git+https://github.com/omidgolchin/commit-or-ask@<commit-sha>"
```

From a clone, `pip install .`
works too. If the `commit-or-ask` command is not found afterwards (the scripts directory is often off PATH
on Windows), `python -m commit_or_ask` runs the same CLI.

## Quickstart: logged scores to report, no code

First, the demo (synthetic data, no file, nothing to prepare):

```bash
commit-or-ask demo                  # full report on synthetic scores
commit-or-ask demo --cost-ratio 5   # price a wrong commit at 5 asks
commit-or-ask sample --seed 1 --n-boot 200   # alias, reproducible
```

Then your own log:

Export logged candidate scores to CSV — one row per candidate, header exactly
`case_id,candidate,score,gold,group` (`gold` is the correct candidate, blank if unknown, `!wrong` if the top
pick is known wrong but the correct one was not recorded; `group` optional; the header names are the
contract, column order is not) — or JSONL, then:

```bash
commit-or-ask evaluate logged.csv --budget 0.10 --cost-ratio 20 --answer-reliability 1
commit-or-ask evaluate logged.csv --cost-ratio 20 --answer-reliability 1
commit-or-ask evaluate logged.csv --risk-ceiling 0.01 --cost-ratio 20 --answer-reliability 1
commit-or-ask report logged.csv --budget 0.10 --cost-ratio 20 --answer-reliability 1 --out report.md
# or, labelled placeholders instead of your prices:
commit-or-ask evaluate logged.csv --budget 0.10 --illustrative-prices
```

Cases are split calibration/test by group when groups are present (no leakage), otherwise by seeded shuffle.
Warning: `group` is the split unit, not a reporting stratum — a label-like group column (topic, length
bucket) holds whole subpopulations out, so grouped runs warn loudly and name the groups on each side. The
threshold is fitted on the calibration half only; the markdown report — ΔL with interval, asks and wrong
commits per 100, risk–coverage curve, per-group table, sample-size note, honest limits — is measured on the
test half. Try it on the bundled synthetic log from a clone (the file is not in the installed package):
`commit-or-ask evaluate examples/logged_scores.csv --budget 0.10 --illustrative-prices`. Encodings: UTF-8 (BOM tolerated),
UTF-16/32 from its BOM, and Windows-1252 with a warning; extensions are case-insensitive.

**No silent prices (0.9.0, breaking).** Every priced door requires its costs
explicitly — `Gate(cost_ratio=20, answer_reliability=1.0)`, `ScreeningGate(fn_cost=..., fp_cost=...,
ask_cost=...)`, CLI `--cost-ratio` + `--answer-reliability` — or
`illustrative_prices=True` / `--illustrative-prices`, which fills the old
defaults (cost ratio 20, referral 100/5/1, requirements 10/1, screening
perfect/free test, …) and labels them `illustrative_prices` /
`prices_assumed` in every verdict and report. Omitting prices without the
flag raises. The synthetic `demo` is the one exception: it defaults to
illustrative prices and says so at the top of its output.

Door combination: `--cost-ratio` sets the price, its row always appears alongside the
reference grid 5/20/100, and budget/target rows are priced at that ratio (their thresholds come from the
budget/ceiling, not from minimising loss at that price). `--budget`, `--risk-ceiling` and
`--wrong-commit-ceiling` each add a named threshold and may be combined.

## Runnable example

Self-contained; copy, paste, run. Synthetic scores: the correct candidate usually stands out, sometimes
barely.

```python
import random
from commit_or_ask import Gate, evaluate

rng = random.Random(0)

def make_cases(n):
    cases, gold = [], []
    for _ in range(n):
        g = rng.randrange(4)
        clear = rng.random() < 0.8
        scores = [rng.gauss(0, 1) for _ in range(4)]
        scores[g] += 3.0 if clear else 0.3
        cases.append(scores)
        gold.append(g)
    return cases, gold

cal_cases, cal_gold = make_cases(2000)
test_cases, test_gold = make_cases(2000)

gate = Gate(signal="margin", cost_ratio=20, answer_reliability=1.0)
gate.fit(cal_cases, cal_gold, cost_ratios=[5, 20, 100],
         ask_budget=0.10, selective_risk_ceiling=0.01)

decision = gate.decide([5.1, 0.4, -0.2, 0.1],
                       labels=["wrench", "hammer", "saw", "drill"])
print(decision.action, decision.label)   # commit wrench

result = evaluate(gate, test_cases, test_gold,
                  cost_ratios=[5, 20, 100],
                  threshold_names=["ask_budget=0.1"])
for ratio, row in result["by_cost_ratio"].items():
    print(ratio, "delta_L", round(row["delta_L"], 3),
          "ask_rate", round(row["ask_rate"], 3))
```

Signals: `margin` (p(top1) − p(top2), the default), `top1`, and `entropy`. Pass `score_type="probabilities"`
if your scores are already probabilities, `score_type="scores"` for generic similarities/raw scores
(cosines, retrieval scores: margin is the raw top1−top2 difference in the scores' own units, no softmax
squash). Otherwise scores are treated as logits and softmaxed. Labels accept a flat shared list or per-case
label lists.

## Three doors into the threshold

Price is the principled door, but it is not how everyone thinks. All three can be fitted at once on the same
calibration split (as in the example above):

- **Price** (`cost_ratios=[5, 20, 100]`): wrong commit = N asks;
  threshold minimises expected loss at that price.
- **Budget** (`ask_budget=0.10`): ask on at most 10% of calibration
  cases — asks as much as the budget allows and no more.
- **Target** (`selective_risk_ceiling=0.01`,
  `wrong_commit_ceiling=0.01`): ask as little as possible while meeting the ceiling **on calibration**
  (errors among committed ≤ 1%, or wrong commits overall ≤ 1%).

Read `gate.threshold_info[name]`, not the requested number: it reports achieved calibration rates. Ties
caveat: cases sharing the threshold confidence all commit, so a budget boundary inside a large tied group
undershoots the budget, sometimes substantially. If only always-asking meets a ceiling, the threshold is
infinite and `only_always_ask` is true — check before deploying. Every evaluation row also reports achieved
`ask_rate`, `asks_per_100` and `wrong_commits_per_100`: the units a shift actually feels.

**Noisy answers.** `Gate(cost_ratio=20, answer_reliability=0.8)` prices an ask at 1 + 0.2 × 20 = 5 in
expectation: the question, plus the wrong-commit cost arriving anyway one time in five. That charge applies
to every ask, including ones where the top pick was correct (the model is that an unresolved answer leaves
the case wrong, not that the system falls back to its top pick; if yours does fall back, ΔL is
conservative). `evaluate()` ships sensitivity rows re-pricing the primary door at reliability 1.0/0.9/0.8 by
default — read those before believing the headline.

## What you get back: ΔL

The primary number, per cost ratio, is

> **ΔL = expected loss with the gate − expected loss always committing,**

threshold frozen from calibration, measured on held-out cases. Negative is good: the gate saves that many
asks' worth of loss per case. Alongside it: always-ask loss, a random gate asking at the same rate (the
negative control — if your uncertainty signal carries no information, the gate should not beat it), ask
rate, coverage, wrong-commit rate, selective risk (errors among committed cases), a bootstrap confidence
interval for ΔL, and the signal's AUROC as an error detector. `risk_coverage()` returns the full curve the
threshold picks one point from.

## Worked example (synthetic)

`python examples/synthetic_example.py` builds a synthetic scorer (6 candidates; the correct one stands out
on clear cases, barely on ambiguous ones), calibrates on 3,000 cases, and evaluates on 2,000 held-out cases.
Always-commit error rate 12.2%; margin AUROC as an error detector 0.907.

| cost ratio | gate loss | always commit | random gate | ΔL [95% CI] | ask rate | wrong commits |
|---|---|---|---|---|---|---|
| 5 | 0.341 | 0.610 | 0.693 | −0.269 [−0.330, −0.214] | 21.3% | 2.55% |
| 20 | 0.541 | 2.440 | 1.948 | −1.898 [−2.167, −1.648] | 34.2% | 1.00% |
| 100 | 0.621 | 12.200 | 5.810 | −11.579 [−12.973, −10.181] | 57.0% | 0.05% |

Loss is in units of one ask. Middle row: if a wrong commit costs twenty asks, asking on the least certain
third of cases cuts wrong commits from 12.2% to 1.0% and saves about 1.9 asks' worth of loss per case.
Synthetic numbers showing the measurement, not a promise about any real system.

## Honest limits and the guarantee boundary

- **Ceilings and budgets are calibration point estimates, not
  guarantees.** A budget/target threshold meets its constraint on the calibration sample (up to ties
  undershooting a budget). There is **no finite-sample guarantee** that held-out selective risk,
  wrong-commit rate, or ask rate meets the ceiling/budget, even without distribution shift — the calibration
  rates are estimates with sampling error, and the bootstrap intervals hold the threshold fixed, so they
  reflect test sampling noise, not calibration noise. This is deliberately weaker than the guarantee-bearing
  neighbours: Geifman & El-Yaniv's SGR (2017) certifies selective risk ≤ target with probability ≥ 1−δ over
  the calibration draw, under i.i.d. calibration/test data; conformal risk control (Angelopoulos et al.)
  bounds the *expected* value of a monotone loss under exchangeability; Learn-then-Test controls risk with
  high probability via multiple-hypothesis testing on calibration data; KnowNo (Ren et al., 2023) inherits
  conformal coverage for its prediction sets and converts it to a task-completion statement only under its
  conditions (i.i.d. calibration scenarios from the deployment distribution, accurate human help when the
  correct option is in the set, grounded execution succeeding). If you need a certified ceiling, use those
  methods (MAPIE, incerto, and the conformal literature own that space). Since the assurance bundle,
  `certified_threshold` (Learn-then-Test style, high-probability) and `crc_threshold`
  (conformal-risk-control style, expectation) certify a named error metric -- selective risk or
  wrong-commit rate -- under stated assumptions, and refuse total priced loss / ΔL, which is
  non-monotone in the threshold and cannot be certified this way. The budget/target doors above remain
  point estimates. Guide: [docs/assurance.md](assurance.md). `shift_check` is how you find out a
  threshold has gone stale.
- **The curve on your scores is unknown until you run it.** The gate
  is only as good as the signal's ranking of errors. If margin does not predict mistakes, the honest result
  is a flat curve — check the AUROC and the random-gate control before believing ΔL.
- **Thresholds do not transfer under shift.** A threshold calibrated
  on one distribution (operators, sites, phrasings, lighting) can be wrong on another even when the ranking
  survives. Recalibrate per deployment context; the curve plus calibration protocol is the transferable
  object, not the threshold value.
- **A priced door can degenerate to always-ask.** At a high price
  with a weak signal, asking everything is cheapest and ΔL then prices always-asking, not signal quality.
  `fit()` warns, `threshold_info` flags it, the report calls it out; the budget door is usually the
  deployable version.
- **Asking resolves the case only as often as you tell it.**
  declare `answer_reliability=1.0` only for perfect answers; leave it there with noisy answers and ΔL overstates the saving
  (sensitivity rows above).
- One signal, one threshold (two for `EscalationGate`). Cross-layer
  disagreement, perturbation spread, and learned gates can do better; this is the priced baseline they
  should have to beat.
- Top-k truncated candidate lists distort every signal
  (renormalisation inflates margin/top1, entropy understates uncertainty). Thresholds transfer only between
  lists truncated the same way; pass `top_k=` so the distortion is on record.
- Unknown-gold cases are excluded, not imputed; if unknownness
  correlates with difficulty, the measured curve is optimistic. Known-wrong cases fix half of that, where
  they exist.

## Sequential episodes

Agents commit step after step, and an early wrong commit can poison everything downstream. `SequentialGate`
allocates an ask budget across episode steps by downstream weight; policies (never-ask, independent,
position-allocated, calibration-estimated, its err-only ablation `estimated_error`, oracle cap) are compared
at approximately matched ask rate.

```python
import random
from commit_or_ask_labs import (
    SequentialGate, make_episode, evaluate_sequential,
)

rng = random.Random(1)

def make_episodes(n, steps=3):
    episodes = []
    for _ in range(n):
        step_scores, golds = [], []
        for _ in range(steps):
            g = rng.randrange(3)
            scores = [rng.gauss(0, 1) for _ in range(3)]
            scores[g] += 1.5
            step_scores.append(scores)
            golds.append(g)
        episodes.append(make_episode(step_scores, golds=golds))
    return episodes

cal_episodes = make_episodes(400)
test_episodes = make_episodes(400)
gate = SequentialGate(cost_ratio=20, answer_reliability=1.0).fit(cal_episodes, ask_budget=0.15)
print(gate.decide_step([2.0, 0.1, -0.5], remaining=2))
result = evaluate_sequential(gate, test_episodes)
print(sorted(result)[:3])
```

Error-only weights are the `decide_step` default (2026-12-30); the damage term is an opt-in refusing
unless measured calibration damage clears `DAMAGE_PREREQUISITE`. Estimated weights helped where per-step error rates differed strongly (HotpotQA:
−0.312 [−0.475, −0.147] vs independent, err-only weighting carrying that win), while position allocation can
win where damage compounds by position (on this library's simulator with the legacy damage estimator,
estimated lost to allocated by +0.90 [0.61, 1.20]). Damage is now estimated by default as
difficulty-adjusted cumulative excess downstream wrongs (`damage_estimator="adjusted_cumulative"`, summed
over lags, floored at 0, capped at steps remaining, so it can exceed 1; `"next_step"` keeps the legacy lag-1
estimator; either way it is associational, not causal). The `(1 + damage)` factor itself has **no
demonstrated value on real data** versus err-only weights (MuSiQue 3–4-hop +0.046/episode and HotpotQA
+0.001, intervals including 0; it helped a lot only under strong synthetic contamination) — run
`estimated_vs_estimated_error` on your own episodes before trusting it. Full condition map both ways:
[docs/sequential.md](../labs/docs/sequential.md).

## Start partial: no gold, no threshold, no pipeline change

Each mode is honest about what it is: a ranking or a flag, not a priced verdict. `triage(cases, limit=50)`
ranks most-uncertain first; `flag_cases(cases, share=0.2)` flags the least-confident fifth and acts on
nothing (a relative workload dial — an easy batch still has a least-confident fifth — with the basis stated
on every row); `review_queue(...)` exports annotator-ready cases with the top-two question (add `audit=N`
for a random slice, or calibration from labelled-uncertain-only cases is unrepresentative);
`uncertainty_curve(cases)` gives the cut for each flag share before anyone commits to a budget;
`quick_report("logged.csv", cost_ratio=20, answer_reliability=1.0)` does the full split-fit-evaluate discipline with enough gold and reports triage
without — it never invents a ΔL; `wrap_predict` logs scores from an existing predict call and returns
exactly what it returned. CLI mirrors: `commit-or-ask triage/curve`, and `evaluate` on too little gold
degrades to the triage report. Guide: [docs/usage.md](usage.md); example: `examples/partial_use.py`.

## Expansion modes

Each is the same commit point in a different shape. Short version here; the guide carries the measured
numbers and the negatives.

**No scores at all — score-free.** Agreement across repeated calls is the signal: `BlackBoxSampler`
resamples a label-only system (stochastic decoding or perturbed inputs), gates on vote share, and prices the
extra calls in ask units (`net_delta_l`, not gross). Measured: agreement AUROC mostly survives at n=10, but
vote-share ties undershoot budgets and a deterministic system resampled identically says nothing (warned).
Perturbation strength for deterministic systems is calibrated, not guessed (`calibrate_perturbation`; no
universal strength, honest no-signal floors reported). Guides: [docs/scorefree.md](../labs/docs/scorefree.md),
[docs/perturbation.md](../labs/docs/perturbation.md); examples: `examples/scorefree.py`, `examples/perturbation.py`.

**Committing a set — set-valued.** `SetGate` gates a top-k shortlist / retrieved set / tag set / plan as a
whole under a loss mode you declare (`missing`, `any_false`, `exact`, `exact_ordered`). Measured: the
`coverage` signal (probability mass in the set) won the budget door on HotpotQA/BANKING77/FEVER; the
boundary signal `set_margin` inverted on saturated probabilities (`fit()` warns). Note the word collision:
set-valued `coverage` is a *signal* (mass inside the committed set), **not conformal coverage** — no
distribution-free guarantee that the gold is in the set at a chosen rate attaches to it. Guide:
[docs/setvalued.md](../labs/docs/setvalued.md); example: `examples/setvalued.py`.

**Physical actions — `ActionGate`.** Commit / ask / stop / escalate by expected loss under hard constraints:
`safety_critical` actions are never auto-committed without a confidence floor you declare from your own
safety case (this library supplies no such number and certifies nothing), asks slower than the deadline are
infeasible, `decide_many(ask_capacity=...)` rations operator attention over a batch. Calibration is
enforced, not assumed (`calibration="require"` blocks commits until `check_calibration` passes; saturated
probabilities on SECOM/Steel flagged, zero commits). Measured negatives kept: SECOM raw gate bought nothing.
Guide: [docs/action.md](../labs/docs/action.md); example: `examples/action_commit.py`.

```python
from commit_or_ask_labs import ActionCase, ActionGate

gate = ActionGate(safety_min_top1=0.99)  # from YOUR safety case
case = ActionCase(
    scores=[0.6, 0.4], labels=["grasp A", "grasp B"],
    tier="irreversible",
    wrong_costs=[0, 50], ask_cost=1, stop_cost=3,
    ask_latency_s=20, deadline_s=60, delay_cost_per_s=0.01,
    operator_reliability=1.0)
decision = gate.decide(case)
print(decision.action, decision.reason)
```

**Experiment screening — value of test.** When "ask" creates information instead of revealing a label:
`value_of_test` prices EVSI of a noisy test against an accept threshold, `compare_ask_vs_test` prices
expert-ask vs test side by side, `select_batch` spends a test budget greedily by net VoI per cost (exact
conditional marginal EVSI credits spillover to correlated candidates), `sequential_screen`/`should_stop`
price when to stop testing (stopping hurt on superconductivity at one cost — documented). Not Bayesian
optimisation: no surrogate, no design-space search; duck-typed adapters wrap BoTorch/Ax/ scikit-optimize
posteriors instead of rebuilding them. Guide: [docs/screening.md](../labs/docs/screening.md); example:
`examples/screening.py`.

**Requirements gathering — `RequirementGate`.** Prices committing a requirement classification vs asking the
stakeholder, safety-asymmetric when safety/legal types are in play, with a vagueness text-defect override,
top-2 clarification questions, `standards_mapping` with an honest `no_map` outcome, and `select_tradespace`
by expected regret vs ask cost. Measured on PROMISE: beats always-commit and matched random, not always-ask
at tested prices; no public labelled ag-machinery corpus exists yet, so transfer is stated, not claimed.
Guide: [docs/requirements.md](../labs/docs/requirements.md).

```python
from commit_or_ask_labs import RequirementCase, RequirementGate

calibration = [
    RequirementCase(scores={"safety": 0.9, "usability": 0.1},
                    text="The guard shall stop the blade within 1 s",
                    gold="safety"),
    RequirementCase(scores={"safety": 0.1, "usability": 0.9},
                    text="The cab shall be comfortable",
                    gold="usability"),
] * 20
gate = RequirementGate(wrong_cost=10.0, ask_cost=1.0, safety_multiplier=2.0).fit(calibration)
d = gate.decide(RequirementCase(
    scores={"safety": 0.45, "usability": 0.40, "performance": 0.15},
    text="The cab shall be comfortable and easy to use",
    stakeholder="operator"))
print(d["action"], d["questions"])
```

**Groups/sites — per-group thresholds.** `fit_group_thresholds` fits a per-group threshold under a declared
wrong-commit ceiling so one site/subgroup does not carry harm an overall budget hides; `evaluate_group_gate`
compares worst-group rates held-out. The ceiling is met on calibration point estimates (see the guarantee
boundary above); governance of group definitions is yours. Guide: [docs/groups.md](../labs/docs/groups.md).

```python
import random
from commit_or_ask_labs import evaluate_group_gate, fit_group_thresholds

rng = random.Random(2)
cases, gold, groups = [], [], []
for i in range(600):
    g = rng.randrange(3)
    scores = [rng.gauss(0, 1) for _ in range(3)]
    scores[g] += 2.0
    cases.append(scores); gold.append(g)
    groups.append("site-a" if i % 2 else "site-b")

fit = fit_group_thresholds(cases[:300], gold[:300], groups[:300],
                           ceiling=0.05, min_group=30)
out = evaluate_group_gate(fit, cases[300:], gold[300:], groups[300:],
                          cost_ratio=20)
print(sorted(out)[:3])
```

**Binary screening referral — `ScreeningGate`.** Two thresholds under asymmetric FN/FP costs and a
sensitivity floor, with an ungradable mandatory-ask channel. The floor is fitted on an exact Clopper–Pearson
lower bound, not the point estimate — a conservative fitting constraint, still not a post-selection
guarantee. The insurance price (extra ask rate/loss vs the point-estimate floor) is reported in
`fit_report["insurance_price"]` (see [docs/referral.md](../labs/docs/referral.md); not a medical device).

```python
import random
from commit_or_ask_labs import ScreeningGate

rng = random.Random(3)
probs, gold = [], []
for _ in range(800):
    g = 1 if rng.random() < 0.2 else 0
    p = min(0.99, max(0.01, rng.gauss(0.8 if g else 0.2, 0.15)))
    probs.append(p); gold.append(g)

gate = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                     sensitivity_floor=0.90)
gate.fit(probs[:400], gold[:400])
print(gate.decide(0.5))
print(gate.evaluate(probs[400:], gold[400:])["sensitivity"])
```

**Conflicting sources, stale context, gamed patterns.** Three more doors, each with a measured negative
kept: disagreement's default job is triage ranking (`earned_penalty` defaults to
`triage_only`; the gate penalty is an opt-in that must earn it on calibration;
[docs/multisource.md](../labs/docs/multisource.md)); age weighting is deprecated — diagnose
level shift and recalibrate (`drift_diagnosis`; [docs/staleness.md](../labs/docs/staleness.md)); anomaly flags are
**experimental**: detection-only suspicion, never a security claim, with candidate-count-aware defaults
([docs/anomaly.md](../labs/docs/anomaly.md)) — kept out of the main router's
prominence until they earn more than suspicion. Examples: `examples/multisource.py`, `examples/staleness.py`,
`examples/anomaly.py`.

## Around the gate

- **Audit the incumbent constant** — `commit-or-ask audit log.csv --incumbent 0.75 --cost-ratio 20 --answer-reliability 1` on the scalar log
  systems already produce (`id,score,correct[,route,error_cost,ask_cost]`, 0–1 or 0–100 verbalised
  confidence): discrimination verdict with refusal when the score cannot earn a gate, priced threshold
  vs your constant held-out with bootstrap interval, expected-loss-ordered review queue, random
  assurance sample of the committed band (`track_overturns` measures it), and a threshold decision
  record for governance. Offline, zero serving change. Measured: incumbent 0.75/0.80 beaten held-out
  on BANKING77/AG News/FEVER at cost ratio 20 (priced gate asks far more — the constant was pricing
  error cheaper than 20 asks, which is the measurement); expected-loss queue ties uncertainty order
  under uniform costs and beats it 12.9 vs 3.7 saving/review under heterogeneous costs. Guide:
  [docs/audit.md](audit.md); recipes for LangGraph/FastAPI/Label Studio/Argilla/MAPIE/LLMRouter:
  [docs/recipes.md](recipes.md); example: `examples/audit.py`.
- **Research-team pipelines** — priced PASS/REVIEW/REJECT inspection band
  (scrap vs escape vs inspector minute, per-category costs, capacity cap), materials
  pred+sigma commit/test/reject with sigma validity check, embeddable queue policy
  (expected loss per reviewer minute, audit slice separated), intervention-minute
  budgeting, per-candidate logging schema, threshold-semantics translation (a 0.75
  confidence cut silently prices a wrong commit at most 4 asks), ask-rate metric.
  Guide: [docs/teams.md](../labs/docs/teams.md); example: `examples/teams.py`.
- **Adapters** bring messy logs as they are: `from_label_scores` (Hugging Face pipeline shapes —
  label/score dicts, dataclasses, `{labels, scores}`; bare vectors need `classes=`, collapsed
  `(label, confidence)` warns that only top1 is honest), `from_proba` (class order required),
  `from_topk`,
  `from_jsonl`, `from_dataframe`, `from_predict_proba`, `read_logged_scores` / `write_logged_scores`, all
  returning `(cases, gold, labels, groups)` plus `.case_ids`. Partial gold: `None`/NaN unknown (excluded,
  counted), `"wrong"`/`KNOWN_WRONG` top-pick-known-wrong (valid wherever only top-choice correctness
  matters). `grouped_split` splits by whole groups; `rank_label_next` ranks unlabelled cases near the
  threshold; `cost_worksheet` derives a price from minutes with sensitivity. Domain examples:
  `examples/tool_selection.py`, `examples/ticket_routing.py`, `examples/answer_selection.py`.
- **Interop adapters** wrap adjacent libraries' outputs duck-typed, importing none of them:
  conformal prediction sets/intervals/p-values (MAPIE/crepes shapes), external calibrators
  (netcal `transform`), selective reject masks, drift verdicts (Evidently/alibi-detect dicts),
  active-learning label-next indices, SHAP/LIME explanation pairs on review rows, LLM-judge
  score rows (Ragas/TruLens). Guarantees stay with the producing library; a judge score or
  p-value is not P(correct) until calibrated on human labels. Guide: [docs/interop.md](../labs/docs/interop.md);
  example: `examples/interop.py`.
- **Assurance** — certified ceilings (`certified_threshold`, `crc_threshold`; named guarantee type,
  insurance ask rate over the point-estimate ceiling, refusals where no certificate exists),
  recalibrators raced against identity (`recalibrate` / `apply_recalibrator`: Platt/beta/isotonic,
  do-no-harm cross-validation), threshold-free ranking quality (`aurc_report`, excess AURC), and
  break-even sensitivity over ask cost and expert accuracy (`sensitivity_curves`,
  `break_even_prices`). Guide: [docs/assurance.md](assurance.md); example: `examples/assurance.py`.
- **Cascade / selective regression / pacing** — defer to an expensive model instead of a human
  (compute-priced, expensive error priced, learning-to-defer score adapter); numeric commits
  with asymmetric over/under loss gated on interval width; fixed review budget paced across
  uneven arrivals (offline planning). Guide: [docs/cascade-regression-pacing.md](../labs/docs/cascade-regression-pacing.md).
- **`clarification_question(scores, labels)`** — the ask is the top
  two candidates: structured options plus `"wrench or hammer?"`.
- **`group_report` / `shift_check`** — ask rate, wrong commits and
  ΔL per operator/shift/site; has the frozen threshold gone stale?
- **`EscalationGate`** — commit / ask / escalate with separate
  prices and reliabilities. Honest caveat: uncapped, the cheaper tier dominates and the gate collapses to
  two actions (`fit()` warns, `dominated_tier` names it); a capacity on the cheaper tier
  (`ask_capacity=0.10`) is what makes all three actions real.
- **`check_scores`** — sanity checks that warn instead of staying
  silent: inverted scores, probabilities declared as logits, saturated margins, non-finite scores, top-k
  truncation, and weak discrimination (signal AUROC < 0.55 on labelled cases: pricing asks from a score
  that barely separates right from wrong spends them near-randomly; `score_discrimination_check` is the
  full earned/abstain verdict, with error rate in the most-confident quartile). For saturated scores, `fit_temperature` / `apply_temperature` are a calibration/readability
  fix (held-out NLL/ECE improved on four real sources, no demonstrated ΔL benefit, price door can worsen) —
  re-check ΔL after scaling, do not scale by default. Input types and the ECE anchor are stated in
  [docs/action.md](../labs/docs/action.md#calibration-is-a-prerequisite-enforced).
- **`compare_signals`** fits margin/top1/entropy (+ yours) on
  calibration and compares held-out; a winner is named only when its paired ΔL advantage excludes zero.
  Selection-bias caveat: confirm a recommendation on fresh data.
- **`ShadowGate`** logs what the gate would have done without
  acting; `summary()` reports would-ask rate, wrong commits it would have prevented (reliability
  expectation, raw count alongside), and ΔL versus what actually happened.
- **Sample-size helpers**: `n_for_selective_risk(risk=0.02,
  half_width=0.01, coverage=0.85)` — estimating 2% selective risk to ±1 point needs about 750 committed
  cases (about 890 total). Here `coverage` is the share of cases committed (selective- prediction coverage),
  again not conformal coverage.

## API tiers: core, doors, experimental

Not every name carries the same promise. Three tiers:

- **Core** — the priced gate and its measurement: `Gate`,
  `EscalationGate`, `evaluate`, `compare_signals`, `check_scores`,
  `score_discrimination_check`, adapters (`from_label_scores`,
  `from_proba`, `from_topk`, `from_jsonl`, `from_dataframe`, …),
  partial use (`triage`, `review_queue`, `quick_report`,
  `wrap_predict`), `ShadowGate`, audit (`audit_scalar_log`,
  `expected_loss_queue`, `assurance_sample`), assurance
  (`certified_threshold`, `crc_threshold`, `recalibrate`,
  `sensitivity_curves`), and the CLI (`demo`, `evaluate`,
  `report`, `triage`, `curve`, `audit`). Start here; these are
  the surfaces the router above leads with.
- **Doors** — the same commit point in another shape, each with
  its own declared loss model ([docs/reliability.md](reliability.md)):
  sequential, set-valued, action, screening/referral,
  requirements, groups, score-free/perturbation, multisource,
  staleness, cascade, selective regression, pacing (offline
  planning, folded into the cascade/regression guide), teams,
  interop adapters. Supported and tested; pick by shape, not by
  novelty, and read the door's measured negatives in its guide.
- **Experimental** — kept, labelled, not router-prominent:
  anomaly flags (detection-only suspicion, never a security
  claim). Age weighting was removed in 0.11;
  diagnose drift and recalibrate instead. Experimental
  and deprecated surfaces may change or go in a minor release;
  core and doors change only with a changelog entry naming the
  break.

## Prior art

Asking instead of acting is established territory; this library is a small, priced, drop-in version of the
idea, not the idea itself. Per-method citation guidance: [docs/citation.md](citation.md).

- Reject option: Chow, "On optimum recognition error and reject
  tradeoff," IEEE Transactions on Information Theory, 1970.
- Selective prediction: El-Yaniv & Wiener (2010); Geifman &
  El-Yaniv, "Selective Classification for Deep Neural Networks," NeurIPS 2017 — risk–coverage trade-off, SGR
  certified thresholds.
- Learning to defer: Madras, Pitassi & Zemel, "Predict Responsibly:
  Improving Fairness and Accuracy by Learning to Defer," NeurIPS 2018; Mozannar & Sontag, "Consistent
  Estimators for Learning to Defer to an Expert," ICML 2020. Those train the deferral; this library
  thresholds scores you already log.
- Conformal prediction: Vovk, Gammerman & Shafer, *Algorithmic
  Learning in a Random World* (2005); Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction
  and Distribution-Free Uncertainty Quantification" (2023); Angelopoulos et al., "Conformal Risk Control,"
  ICLR 2024; Angelopoulos et al., "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk
  Control," Annals of Applied Statistics 2025.
- KnowNo: Ren et al., "Robots That Ask For Help: Uncertainty
  Alignment for Large Language Model Planners," CoRL 2023 — conformal ask-for-help for LLM robot planners
  (conditions above).
- Ask-to-Act (two different works, same name): Ogbadu, Lukin &
  Matuszek, "Ask-to-Act: Learning when Robots Should Clarify Ambiguous Grounded Instructions," IEEE RO-MAN
  2026 — clarification as a cost-sensitive decision. Not to be confused with Ramrakhya et al. (2025), whose
  paper is titled "Grounding Multimodal LLMs to Embodied Agents that Ask for Help with Reinforcement
  Learning" (arXiv:2504.00907); *Ask-to-Act* there is the name of their task/benchmark, not the paper title,
  and the method fine-tunes a policy with RL rather than thresholding a margin signal.
- Value of information: Raiffa & Schlaifer, *Applied Statistical
  Decision Theory* (1961); Howard, "Information Value Theory," IEEE Transactions on Systems Science and
  Cybernetics, 1966 — the EVPI/EVSI foundations the screening door prices with.
- Self-consistency: Wang et al., "Self-Consistency Improves Chain
  of Thought Reasoning in Language Models," ICLR 2023 — majority vote over sampled paths; the score-free
  door gates on that agreement instead of only voting with it.
- Calibration: Guo, Pleiss, Sun & Weinberger, "On Calibration of
  Modern Neural Networks," ICML 2017 (temperature scaling, ECE).
- Statistics used: DeLong, DeLong & Clarke-Pearson (1988) for AUROC
  variance at large n; Clopper & Pearson (1934) for exact binomial bounds in the referral floor.
- Bayesian optimisation neighbours the screening door wraps, not
  rebuilds: Balandat et al., "BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization," NeurIPS
  2020; Olson et al., "Ax: A Platform for Adaptive Experimentation," AutoML 2025.

## Citation

Paste-ready BibTeX and a per-method citation table (cite the method you used, not only this package):
[docs/citation.md](citation.md). See also `CITATION.cff`, or cite: Omid Golchin, *commit-or-ask*,
version 0.10.0, 2026. https://github.com/omidgolchin/commit-or-ask

## Tests

```bash
pip install pytest
python -m pytest
```
