# Friction audit: raw messy input → first useful output

> **Snapshot, 2026-12-21 — not a current guide.** Written before
> the score-free, set-valued, temperature, and expansion doors
> shipped (2026-12-22/23); statements below about what is
> unhandled describe that date. Current state: README persona
> router and `docs/index.md`.
>
> Internal design note. Personas are written hypothetical design
> personas (see `persona-panel.md`), not interviewed users.

Method: for each persona, the shortest honest path in the library
before the partial-use modes (2026-12-21) vs after. "Lines" =
user-written lines/commands excluding install and imports,
counted from the snippets in the panel record. Prerequisites
(gold, split, pipeline change, price decision) matter more than
lines and are listed separately — a 4-line path that first
requires labelling 300 cases is not a 4-line path.

| Persona | Before: first useful output | Lines | Prerequisites | After | Lines | Prerequisites |
|---|---|---|---|---|---|---|
| Retrieval / tool-selection researcher | Priced report via adapter → split → fit → evaluate | 4 | Gold labels; calibration/test split; price or budget choice; ask/do framing accepted | `commit-or-ask triage log.jsonl --out queue.csv` | 1 | Logged scores only |
| RAG engineer | ShadowGate would-ask summary | 6 | Gold calibration set; fitted gate; observe/outcome plumbing in service | `predict = wrap_predict(predict, sink="scores.jsonl", labels=names)` | 1 | Existing predict call site |
| Multi-step agent builder | SequentialGate fit on episodes | 2 | Step-level gold; episode construction; ask inserted into loop to act | `step = wrap_predict(step, sink="steps.jsonl", labels=tools)` then triage/flag logged steps | 1 | Existing step function |
| Deployment owner | Would-ask queue: fit, decide_many, filter, join group, hand-write CSV | 2 (+ hand-written export) | Gold; fitted threshold before any queue exists | `commit-or-ask triage log.csv --share 0.10 --out queue.csv` | 1 | Logged scores with group column |
| Reviewer-facing author | Risk–coverage curve via fit + risk_coverage + hand-render | 4 | Gold; split; rendering code | `commit-or-ask curve log.csv` (threshold-free); full report unchanged when gold exists | 1 | Logged scores only |
| Scarce-gold team | rank_label_next with unfitted gate + hand-written export | 3 (+ export) | Knowing the unfitted-gate trick; export code | `review_queue(cases, labels=labels, limit=200, out="queue.csv")` | 1 | Unlabelled cases |

## What actually dropped
- **Gold prerequisite removed for first output.** Triage, flags,
  queues and curves run on scores alone; gold is needed only
  when the question becomes "does asking pay?" — which is the
  priced gate's job, unchanged.
- **Pipeline change removed for first output.** wrap_predict
  returns predict's exact return object and logs alongside;
  flag-only changes no behaviour. Live ask remains opt-in.
- **Price/threshold decision deferred.** uncertainty_curve and
  share-flags let the budget conversation happen with numbers
  in hand instead of before any output exists.
- **Dead-end removed.** CLI evaluate on a too-little-gold log
  previously errored; it now degrades to the triage report and
  says why no priced estimate is honest yet.
- **Export hand-work removed.** Queue CSV/JSONL/markdown and
  wrapper CSV/JSONL sinks are in shapes the adapters read back,
  so labelled queues and logged scores re-enter fit() directly.

## Friction that remains (not hidden)
- Score logging itself: a system that records no candidate
  scores still needs the wrapper (or equivalent) before anything
  here works. Set-valued commits (top-k chunk sets) remain
  unhandled; top-k truncation still distorts signals.
- A ranking is not evidence the signal predicts errors; first
  labels are still required to learn that, by design.
- Sequential live asking still needs pause/resume, question
  quality and answer-reliability work in the host system; the
  library prices and allocates, it does not run the conversation.
- Share-flags can be misread as risk despite basis labelling;
  the mitigation is wording on every row/report, not enforcement.
