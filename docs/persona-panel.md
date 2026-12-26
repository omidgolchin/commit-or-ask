# Persona panel: partial use and adoption friction (2026-12-21)

> **Snapshot, 2026-12-21 — not a current guide.** Written before
> the score-free, set-valued, temperature, and expansion doors
> shipped (2026-12-22/23). Current state: README persona router
> and `docs/index.md`.
>
> **Design personas, not user research.** The seven seats below are
> written hypothetical personas used as a design exercise. No users
> were interviewed; "verdicts" are design judgements, not evidence
> about real users.

Seven seats: the six personas from `user-stories.md` plus a
skeptic. Each persona states the exact job, what blocks them
today, the partial use they want first, and their adoption
trigger / deal-breaker. Verdicts and what was built are at the
end. Friction numbers: `friction-audit.md`.

## 1. Retrieval / tool-selection researcher

Job: "My retriever or tool selector ranks candidates from a
vague instruction and then always commits to the top one. I need
to show, on my own logged runs, whether stopping to ask on the
close calls would have prevented enough wrong commits to be
worth the questions — without retraining the model or rebuilding
my benchmark."

Needs: "the priced curve, not a vibe. At a 10% ask budget, how
many wrong commits per 100 do I prevent, how many asks do I
waste, what is ΔL with an interval, and does my margin signal
beat asking at random at the same rate? That random-asking
control is the part I would actually put in a paper."

Blocked: "Gold labels are my bottleneck, not code... split them
calibration/test — grouped by instruction family — which leaves
both halves small... unknown-gold cases being excluded worries
me, because the cases I could not label are exactly the
ambiguous ones." Top-k renormalisation inflates signals;
threshold transfers only at same k. "In a benchmark there is
often no human to ask... `answer_reliability=1.0` by default
quietly assumes [clarification] would [resolve it]."

Partial first: "Before I ever fit a threshold, let me do
no-gold triage: sort my logged cases by margin, flag the closest
calls, and send those to annotation first... flag-only mode and
a threshold-free risk–coverage curve... plus a one-liner on my
existing JSONL top-k logs. I do not want to write adapter code
to earn the right to see the curve."

Adopt/never: adopts if zero new labels earn the curve with
intervals and random control; never if entry price is a fresh
calibration set, harness change, or defending cost_ratio=20 as
fact rather than a swept dial.

## 2. RAG engineer

Job: "My retriever is torn between two sources and my generator
proceeds anyway, fluently, on whichever chunk won by a hair. I
need to know when to stop, retrieve more, fall back, or escalate
— and prove it in shadow mode before I change a single
user-facing answer."

Needs: "Shadow mode is the product for me... would-ask rate,
wrong commits it would have prevented, asks it would have
wasted, with no behaviour change... Per-100 beats ΔL in a
standup; ΔL beats per-100 when finance asks what it costs."

Blocked: "Production has no gold labels... thresholds do not
transfer under shift — so who owns recalibration?... `shift_check`
alarms, but it does not adapt, and an alarm without an owner
becomes dashboard noise." Scores are truncated cosine
similarities; commit decision smeared across retriever/reranker/
prompt; "'ask' is not an action my product has... retrieve-more,
answer-with-caveat, abstain, or route to a review queue. A
binary commit/ask classification forces me to map my four
actions onto your two before I get any value." Set-valued
top-k commits unhandled.

Partial first: "a wrapper that only logs: five lines around my
retriever that record scores, margin, and a would-ask flag, and
change nothing... flag-only triage of production traces with no
gold at all — 'these 8% of queries were near-ties' is already
actionable for corpus cleanup... review queue export... the
threshold-free curve first, because my ask budget will be set
by staffing, not by minimising your loss function."

Adopt/never: adopts if shadow logging drops in without touching
generation; never if it blocks answers to ask unsupported
clarifying questions or needs unstaffed gold maintenance.

## 3. Multi-step agent builder

Job: "I build an agent that makes 8–20 tool calls per task. I
can interrupt the user maybe once... spend those interruptions
where a wrong step will poison the rest of the run, not just
where the model happens to sound unsure."

Needs: per-step decision from existing scores, episode ask
budget, matched-rate proof allocation beats independent gating;
weights learned from calibration, "not assume early steps are
always the dangerous ones."

Blocked: "I have episode success/failure... I do not have a
gold label for every intermediate tool choice." Always-commit
traces contaminate calibration. "Inserting `ask` into my loop
isn't one `if`. I need pause/resume state, a question the user
can actually answer, timeout behaviour, and a fallback."
Cheap/reversible vs irreversible steps flattened by binary
ask/do; wants commit/ask/escalate/safe-stop priced separately.

Partial first: "a drop-in wrapper that only *logs* scores, step
position, and outcome — no behaviour change. Then flag-only
shadow mode: 'would have asked here.' Then threshold-free
output: rank the steps in each episode by risk... if the first
useful thing requires restructuring my agent, I'll postpone it
forever."

Adopt/never: adopts on matched-rate prevented-failure proof on
own traces; never if thousands of step-labelled episodes precede
any signal, or position-weighting is sold as the insight.

## 4. Deployment owner

Job: "I own a system already live at three sites. Someone
picked a confidence threshold last quarter because 0.8 felt
right. I need to know what that threshold costs per 100 cases,
who is absorbing the questions, and whether it still holds
after the new site, new shift pattern, and new phrasing."

Needs: asks/wrong-commits per 100, minutes pricing, staffable
ask budget, per-group report, stale-threshold alarm. "I do not
need a better model. I need a defensible operating point."

Blocked: outcomes late and complaint-biased; excluded unknown
gold flatters the curve. Site transfer/recalibration ownership.
"Anything that changes live behaviour goes through change
control... Shadow mode is the only politically possible first
step." At 2 a.m. nobody can answer; perfect answer reliability
makes ΔL fiction; escalation priced differently from quick
clarification.

Partial first: "Flag-only mode and a review-queue export: every
would-ask case, with top two candidates, scores, site, and
shift, in a file my team can work through. No-gold triage too —
even before outcomes land, tell me the would-ask rate drifted
from 9% to 17% at one site. That alone justifies the install.
And threshold-free outputs — the risk–coverage curve — so I can
take three operating points to the meeting instead of defending
one magic number."

Adopt/never: adopts after shadow logs concentrate on real
failures within staffing budget, no shift carrying 3× workload;
never silent auto-adaptation, budget breach under shift, or
pooled averages hiding per-group burden.

## 5. Reviewer-facing author

Job: "A reviewer is going to ask, 'What does your system do
when it is unsure, and what does that cost?' I need an answer
that survives review: a priced curve, calibration/test
discipline I can state in one sentence, a sample-size note, and
limits I disclose before the reviewer finds them."

Needs: the report artefact — ΔL with interval, frozen
threshold, random control, AUROC, per-group table, limits
footer. "That footer is worth more to me than another decimal
place."

Blocked: calibration split costs test size; interval excludes
threshold noise; cost_ratio must be defended/swept, grid is
sensitivity not cherry-picking; signal selection on test data
is optimistic; ask/do framing may invite grading on
clarification quality the paper never claimed; sequential
experiment-vs-library loss-model difference must be explained
or not cited.

Partial first: "use it as an appendix instrument, not a second
contribution: one command on my logged scores, threshold-free
risk–coverage curve as a figure, flag-only error analysis on
the near-tie cases... review queue of the cases where asking
would have flipped the outcome... sample-size helpers before I
design the calibration split... markdown report to drop into my
supplement... so I am not hand-copying numbers at 2 a.m."

Adopt/never: adopts if one page answers the reviewer with
control and limits intact; never if asked to claim unmeasured
improvement or conformal-style guarantees.

## 6. Scarce-gold team lead

Job: "maybe 300 labelled cases and an annotator budget that
buys me 50 more a month. I need to know whether asking pays at
all on our scores, and exactly which cases to label next to
sharpen that answer fastest."

Needs: partial gold as-is (full / known-wrong / unlabelled),
unknown never treated as wrong, honest estimability at n=300,
label-next ranking at the decision flip point.

Blocked: "~750 committed cases" for tight selective risk vs
300 total — "If the honest answer is 'you can't know yet,' say
that plainly... a wide interval is useful; false precision is
not." Thin grouped splits; threshold noise outside interval.
Messy JSONL/top-k/gold under three field names. Annotator
verdicts richer than binary ("both wrong", "not in top-k",
"unanswerable") must not be destroyed.

Partial first: "No-gold triage on day one: rank my unlabelled
cases by margin, export the most uncertain 200 as a review
queue with the top-two candidates side by side, and let my
annotators work that queue. That is value before a single
threshold is fitted. Then threshold-free outputs — the full
curve at cost ratios 5/20/100 — because I genuinely don't know
my price yet."

Adopt/never: adopts if 100 well-chosen labels visibly tighten
ΔL interval and gate beats random control held-out; never if
large clean gold precedes any output, unlabelled = errors, or
limits must be discovered. "With scarce gold, the honesty *is*
the product."

## 7. Skeptic

Thesis: "this library's only defensible claim is *priced
threshold + held-out ΔL + random-asking control + intervals, on
scores you already log*. Every proposed partial mode removes
exactly one load-bearing leg (gold, price, action, held-out
evaluation, or the threshold itself). Remove one leg and what
remains is sorting by margin, which is five lines of pandas."

> "Low friction" here mostly means deferring the friction to a
> downstream human, who inherits an unpriced queue and calls
> it rigour.

> A mode that cannot state what observation would make you turn
> it off is uncertainty theatre.

> Sorting by margin is not uncertainty quantification; it is
> `argsort` with a bibliography-shaped aura.

> A flag whose caveat does not travel with the boolean is,
> downstream, a risk score.

> A default threshold is still a threshold; it just has
> plausible deniability.

> Labelling only your suspicions teaches the gate about
> suspicion, not about the population.

> Partial use is an on-ramp only if people actually leave it;
> otherwise it is the destination, and the destination is
> theatre.

Mode attacks, condensed: no-gold triage cannot distinguish
informative uncertainty from broken/inverted/truncated scores
and AUROC is unmeasurable — kill as mode, keep only as
label-acquisition ordering. Flag-only: if nobody acts, value
zero; if somebody acts informally, it is an unpriced gate, and
unflagged gets read as "safe" while selective risk among
unflagged is never measured — ShadowGate already does this with
evidence. Review queues are a budget door in disguise plus
ticketing scope creep; review-after-commit is damage done;
selective labelling manufactures biased gold. One-liners hide
split/signal/price/reliability defaults. Predict wrapper walks
onto MAPIE/incerto turf with weaker guarantees and a permanent
compatibility surface. Threshold-free curves relocate the
threshold to an eyeballing human; without gold the curve is
"the CDF of margin, descriptive statistics wearing a lab coat."
Maintenance: partial modes multiply against signals × score
types × doors × partial gold × top-k × groups, solo-maintained;
one-in-one-out unnamed.

Skeptic verdict table: triage kill-as-mode; flag-only kill;
queues example-not-API with provenance + random audit slice;
one-liner alias only with explicit door and disclosed report;
wrapper kill; curve component-not-mode. Guardrails demanded:
provenance in output schema, caveat travelling with every
record, no default thresholds, random audit slice, exploratory
labelling for tiny gold, conversion-to-priced-decision as the
success metric.

**Disposition (dissent kept, not smoothed):** guardrails
adopted — caveat/signal/score_type on every row and export
record; no default flag share (caller states the workload);
`review_queue(audit=N)` random slice + biased-labelling
warnings in README/report; quick_report discloses doors and
labels <100 known-gold reports exploratory; wrap_predict
`keep_records=False` for long-running sinks. Modes kept
against the skeptic's kill votes — triage/flag/queue/curve/
wrapper — because five personas named them as the adoption
entry and the alternative (gold + calibration + pipeline change
before any output) is the documented blocker; the skeptic's
conversion test stands as the removal criterion: if partial
use does not convert to labelled, priced evaluation, it is
theatre and should be cut.

## Panel verdicts → what was built

Unanimous across personas: first useful output must not require
gold, a price, a threshold, or live behaviour change; the
priced gate is the destination, not the entry ticket. Built
(`src/commit_or_ask/partial.py`, CLI `triage`/`curve`):

- No-gold triage ranking + review-queue export (CSV/JSONL/md)
  — personas 1, 2, 4, 6.
- Flag-only (`flag_cases`, `Gate.flag`) with basis on every
  row — personas 2, 4, 5.
- Threshold-free uncertainty curve — personas 1, 2, 4, 5, 6.
- One-liner `quick_report` + CLI degradation instead of
  dead-end errors — personas 1, 5, 6.
- Drop-in `wrap_predict` logging, return object unchanged,
  logging failures never break the pipeline — personas 2, 3.
- Not built, panel-noted: set-valued commits, pause/resume ask
  runtime, threshold auto-adaptation (explicitly rejected by
  persona 4), answer-reliability measurement. These stay
  documented gaps, not silent promises.
