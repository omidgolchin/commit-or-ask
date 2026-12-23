# Set-valued validation protocol (frozen 2026-12-22, before run)

Question: when a system commits a *set* (top-k shortlist, retrieved
paragraph set, multi-label tag set, plan) instead of one candidate,
do set-level signals rank wrong sets well enough that a priced
commit-or-ask gate on the set beats always-committing and a random
gate asking at the same rate, held-out?

## Loss definitions (frozen)

A committed set is wrong under exactly one declared mode:

- `missing`: some gold member is not in the committed set
  (gold not a subset). Extra members are free.
- `any_false`: some committed member is not gold
  (committed not a subset of gold). Missing gold is free.
- `exact`: committed set != gold set (order ignored).
- `exact_ordered`: committed list != gold list, order counts
  (plans). Not run on real data below (no ordered gold); unit
  tests only.

Loss is binary per case (wrong set costs `cost_ratio` asks, ask
costs 1, `answer_reliability=1.0`), same loss model as the
single-candidate gate. Partial-credit losses (per missing/false
member) are out of scope for this run and the module.

## Sources (cached logged scores; data gitignored, $0 CPU)

1. **HotpotQA top-2** (primary multi-gold arm). Dev distractor
   validation parquet cached in `experiments/hotpotqa/data/`
   (7,405 questions, 10 paragraphs, 2 gold supporting titles).
   Scores: TF-IDF cosine of question vs each paragraph
   (title + text), idf over the question's 10 paragraphs,
   sublinear tf -- the hop-1 scoring of
   `experiments/hotpotqa/run_hotpotqa.py`, reused as-is.
   Committed = top-2 paragraphs; gold = the 2 supporting
   paragraphs. `score_type="scores"`. Seeded shuffle half/half
   split, seed 20261222.
   Degeneracy stated in advance: |committed| = |gold| = 2, so
   `missing`, `any_false` and `exact` coincide on this arm; it
   cannot distinguish loss modes. Secondary arms that do:
   k=1 `any_false` (top paragraph not gold), k=3 `missing`
   (both gold in top-3).
2. **BANKING77 top-3**. Logged top-10 pooled NB logits from
   `experiments/real-data-2026-12-22/` (cal 1,998 / test 3,080,
   order as written, same split as the score-free run).
   Committed = top-3 of the logged top-10; gold = single intent
   label; loss `missing` (gold not in top-3). Known-wrong gold
   (gold outside the logged top-10) is a known wrong set under
   `missing`. `exact`/`any_false` are degenerate here (a 3-set
   against a 1-gold always contains false members) and are not
   run. Secondary: k=5 `missing`. Truncation caveat: scores are
   a logged top-10, so probability mass (coverage signal) is
   renormalised over 10 of 77 candidates and inflated.
3. **FEVER top-2**. Logged NB logits (cal 1,499 / test 1,501,
   order as written, same split as score-free). 3 candidates;
   committed = top-2; gold single label; loss `missing` (gold
   ranked last). `exact`/`any_false` degenerate as above, not
   run.

## Signals (all four, every arm; no post-hoc winner-picking)

Confidence, larger = safer to commit the set:

- `set_margin` (predeclared primary): weakest in-set member
  minus strongest excluded candidate (raw scale for
  `score_type="scores"`, probability scale otherwise).
- `weakest`: weakest in-set member.
- `coverage`: probability mass inside the set (softmax /
  renormalised; scale-sensitive for raw scores).
- `mean_member`: mean member value (expected weakest: one
  strong member can hide a weak one).

Comparator AUROC only: the single-candidate top1-top2 margin
applied to the set outcome -- does a set signal rank wrong sets
better than the margin a single-candidate gate would have used?

## Doors and metrics

Per signal per arm: fit on calibration, evaluate on test.
Budget door `ask_budget=0.10` priced at `cost_ratio=20` is the
primary comparison (price doors at high wrong-set rates are
expected to degenerate to always-ask, as in prior runs); price
doors at cost_ratio 5 and 20 reported secondarily with ask rates
and degeneracy flags.

Metrics: signal AUROC vs wrong-set outcome; always-commit
wrong-set rate; budget-door delta_L vs always-commit with 95%
bootstrap CI (1,000 case resamples, seed 0, threshold frozen);
delta_L vs random gate at the matched achieved ask rate, with
CI (ask rate treated as fixed); achieved ask rate; wrong sets
committed per 100 cases (gate and always-commit). Test n:
HotpotQA ~3,702, BANKING77 3,080, FEVER 1,501; intervals are
reported as the bound where they include 0 -- no tuned re-run.

## Expectations stated in advance

- Boundary signals (`set_margin`, `weakest`) rank wrong sets
  better than `mean_member`; `coverage` in between, hurt on
  BANKING77 by top-10 truncation and on HotpotQA by softmax of
  small cosines.
- Budget-door delta_L negative (gate saves) on HotpotQA and
  BANKING77 for the primary signal; FEVER k=2 wrong-set rate is
  low and signals are near-transforms of each other there, so a
  small or null saving would not surprise.
- Price door at cost_ratio=20 degenerates (always-ask) wherever
  the wrong-set rate is high; that prices always-asking, not
  signal quality, and will be reported as such.

## Limits known in advance

TF-IDF is a weak retriever and NB logits are saturated; these
arms estimate gate behaviour for these scorers, not deployed
retrieval/tagging generally. No source here has variable-size
multi-label gold, so `exact`/`any_false` as distinct modes get
real-data evidence only through the HotpotQA secondary arms;
the rest is unit/synthetic. Ask is modelled as resolving the
set at reliability 1.0 (sensitivity rows ship in the module;
headline numbers are at 1.0). No tuning after seeing results;
degradation reported as found. Changes after the run go in a
dated addendum, not into this file.

Addendum (2026-12-22, before any results): the first run crashed
on the HotpotQA k=3 arm -- some questions have fewer than 3
candidate paragraphs -- before writing or printing any results.
Module semantics changed accordingly: top-k caps at the case's
candidate count (a retriever returning fewer than k commits all
of them; visible via set size / has_excluded). No arm, signal,
door or metric changed.

Addendum 2 (2026-12-22, after the run, disclosed): the
predeclared primary signal set_margin inverted on the two
saturated-NB arms (BANKING77 AUROC 0.152, FEVER 0.451) while
coverage won the budget door on all three primary arms. Module
design changed in response, after seeing results: default signal
is now coverage, fit() warns when the chosen signal ranks wrong
sets backwards on calibration (AUROC < 0.5), and the docs carry
the loss/scale signal-choice guidance. No arm, door, metric or
reported number changed; the tables above are as run.
