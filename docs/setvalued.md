# Set-valued commits: gating a set, not one candidate

Many systems do not commit one candidate. They commit a top-k
shortlist, a retrieved paragraph set, a multi-label tag set, or
a plan (an ordered list of steps). The single-candidate gate
cannot price those: a set can be wrong by missing a required
member, by including a false one, or both, and the top1-top2
margin says nothing about the second member. Measured on
HotpotQA top-2 paragraph sets, that margin ranks wrong sets at
AUROC 0.522 — near chance, because the second paragraph is
invisible to it.

`SetGate` gates the set as a whole: commit the set, or ask,
priced in the same loss units as `Gate` (ask = 1, wrong set =
`cost_ratio`, same `answer_reliability` model).

## First declare what "wrong set" means

The loss mode is explicit and chosen by you, because pipelines
differ:

- `loss="missing"` — wrong iff some gold member is not in the
  committed set. Extra members are free. Shortlists and
  retrieval pools a downstream step filters: omissions are the
  failure.
- `loss="any_false"` — wrong iff some committed member is not
  gold. Missing gold is free. Tagging where false tags are
  acted on and omissions are tolerable.
- `loss="exact"` — wrong iff the committed set differs from
  the gold set in either direction (order ignored).
- `loss="exact_ordered"` — wrong iff the committed list differs
  from the gold list, order included. Plans where step order
  is part of correctness; gold must be an ordered list.

Loss is binary per case: missing three gold members costs the
same as missing one. Per-member partial-credit pricing is not
modelled; if each missing/false member carries its own price,
price that separately. Thresholds fitted under different loss
modes are not comparable, even on the same cases. Note the
degeneracies: a top-3 set against single-label gold is always
wrong under `exact`/`any_false` (false members guaranteed) —
only `missing` is meaningful there; a top-2 set against 2-gold
makes all three set modes coincide.

## The gate

```python
from commit_or_ask import (
    SetGate, evaluate_setvalued, from_ranked_sets)

# Ranked scores + gold sets -> gate-ready cases. Committed set
# is top-k by score, or pass committed_sets=[...] for the sets
# the system actually emitted (plans, multi-label output).
cal = from_ranked_sets(cal_scores, gold_sets=cal_gold_sets,
                       labels=labels, k=2)
test = from_ranked_sets(test_scores, gold_sets=test_gold_sets,
                        labels=labels, k=2)

gate = SetGate(signal="coverage", loss="missing",
               cost_ratio=20, score_type="scores", answer_reliability=1.0)
gate.fit(cal, ask_budget=0.10)          # price + budget doors
decision = gate.decide(test[0], threshold_name="ask_budget=0.1")
decision.action            # "commit" the set, or "ask"
decision.committed_labels  # the set, in committed order
decision.question          # "Is p4 in the set, or should p2
                           #  replace it?" -- the boundary

result = evaluate_setvalued(gate, test,
                            threshold_names=["ask_budget=0.1"])
row = result["by_threshold"]["ask_budget=0.1"]
row["delta_L"], row["delta_L_ci"]       # vs always-commit
row["delta_L_vs_random"]                # vs random, matched ask rate
row["asks_per_100"], row["wrong_sets_per_100"]
result["set_diagnostics"]  # mean missing gold / false members /
                           # exact-set rate under always-commit
```

Gold sets may be indices or labels, a single index/label,
`None` (unknown, excluded), or `KNOWN_WRONG` (set known wrong
under your loss mode, gold unrecorded — e.g. gold outside a
logged top-k). Gold members outside the candidate labels
collapse the case to known-wrong with a warning: certainly
wrong under `missing`/`exact`, conservative under `any_false`.
Top-k caps at the candidate count (a retriever returning fewer
than k commits all of them). Duplicate plan members are allowed;
set signals/losses read distinct members, `exact_ordered` reads
the list as given. Plain score lists also work throughout with
`k=`/`committed_sets=`/`gold_sets=` instead of `SetCase`s.

## Choosing a signal (measured, and not the intuitive answer)

- `coverage` (default): probability mass inside the set;
  `1 - coverage` is the probability the gold sits outside under
  a single-gold reading — the estimand itself under `missing`.
  **Name-collision warning:** this `coverage` is a signal, not
  conformal coverage. A conformal prediction set (Vovk,
  Gammerman & Shafer 2005; Angelopoulos & Bates 2023) carries a
  finite-sample guarantee that the gold is in the set with
  probability at least 1−α under exchangeability. `SetGate`
  thresholds are calibration point estimates with no such
  guarantee: a committed set with coverage signal 0.95 is not a
  95% conformal set, and the budget door's ask rate is met on
  calibration, not certified held-out. If you need the
  guarantee, build conformal sets and gate on set size (KnowNo,
  Ren et al. 2023, does this for planner options, under its
  stated conditions); if you need the priced trade-off measured
  on your scores, that is this door.
  Best budget-door signal on all three real primary arms below.
  For `score_type="scores"` the mass is softmax of raw scores
  (scale-sensitive), yet it still won on HotpotQA cosines.
- `set_margin`: weakest in-set member minus strongest excluded
  candidate — the boundary the set was cut at. Best AUROC on
  HotpotQA raw cosines (0.715) and the natural signal when
  boundary identity matters (`exact`/`any_false`, plans, a
  committed set that is not the top-k, where it can go
  negative). **But on saturated probability scales it inverts**:
  when the top candidate takes ~all the mass, weakest member
  and boundary gap are ~0, and larger values mean a flatter
  distribution — a harder case. Measured AUROC 0.152 on
  BANKING77 top-3 and 0.451 on FEVER top-2, budget door worse
  than random there. `fit()` warns when the chosen signal
  ranks wrong sets backwards on calibration (AUROC < 0.5);
  heed it and switch to `coverage`.
- `weakest`: weakest in-set member. Same saturation inversion.
- `mean_member`: mean member value. On a probability scale
  with fixed set size this is `coverage / k` exactly — the
  same ranking, not a separate signal. It only differs for raw
  scores or variable set sizes, where one strong member can
  hide a weak one.

`set_signals(scores, committed=... or k=...)` returns all of
them plus the boundary members for one case.

## No gold yet: triage

`triage_setvalued(cases, k=2, limit=50)` ranks committed sets
most-uncertain first with no gold and no threshold — each row
names the set, its weakest member, the strongest excluded
candidate and the boundary question. A ranking, not a verdict:
which loss mode the labelled cases will be judged under is
yours to declare when you label them. `gate.flag(case)` is the
flag-only mode against a fitted threshold.

## Measured validation (2026-12-22)

Protocol frozen pre-run (`experiments/setvalued-2026-12-22/`,
addenda disclosed): HotpotQA top-2 paragraph sets (TF-IDF,
2 gold, cal/test 3,702/3,703), BANKING77 top-3 (logged top-10
NB logits, 1,998/3,080), FEVER top-2 (NB logits, 1,499/1,501);
budget door `ask_budget=0.10` priced at `cost_ratio=20`,
`loss="missing"` primary arms:

| arm | wrong sets always-commit | coverage AUROC | coverage budget dL [CI] | vs random | set_margin AUROC | set_margin budget dL |
|---|---|---|---|---|---|---|
| HotpotQA top-2 | 0.664 | 0.656 | -1.704 [-1.878, -1.523] | -0.408 | 0.715 | -1.555 |
| BANKING77 top-3 | 0.098 | 0.885 | -0.953 [-1.112, -0.802] | -0.834 | 0.152 | +0.080 |
| FEVER top-2 | 0.143 | 0.626 | -0.318 [-0.464, -0.191] | -0.167 | 0.451 | -0.059 |

Read honestly: coverage saves on all three arms and beats the
random matched-rate control; the predeclared primary
`set_margin` failed on both saturated-NB arms (above) — the
default signal and the calibration-inversion warning are the
post-run design response, disclosed in the protocol addendum.
Price doors at `cost_ratio=20` ask ~everything wherever the
wrong-set rate is high (HotpotQA ask rate 0.997), pricing
always-asking rather than signal quality; the budget door is
the deployable comparison. Secondary arms: HotpotQA top-1
`any_false` (coverage dL -0.869, set_margin AUROC 0.823),
HotpotQA top-3 `missing` (coverage -1.332), BANKING77 top-5
`missing` (coverage -0.605).

## Limits

- No source here has variable-size multi-label gold, so
  `exact`/`any_false` as distinct modes get real-data evidence
  only from the HotpotQA top-1 `any_false` arm; the rest is
  unit/synthetic. HotpotQA top-2 cannot distinguish the modes
  (|committed| = |gold| = 2).
- TF-IDF is a weak retriever, NB logits are saturated, and
  BANKING77 scores are a truncated top-10 (coverage mass
  renormalised over 10 of 77 candidates, inflated). These arms
  estimate gate behaviour for these scorers, not deployed
  retrieval/tagging generally.
- Binary set loss (above); ask resolves the set at
  `answer_reliability` (headline numbers at 1.0, sensitivity
  rows ship in `evaluate_setvalued`).
- A committed member with no score cannot be signalled —
  score every plan step/tag, or the adapter errors naming it.

Worked example: `examples/setvalued.py` (synthetic).
