# Recipes: drop the gate into your stack

Zero framework dependencies: every recipe is a snippet you copy,
not a package you install. The library never imports LangGraph,
FastAPI, Label Studio, Argilla, MAPIE or LLMRouter; the shapes
below are the ones those systems already produce (field study
2026-12-30). Snippets are illustrative integration code — the
commit-or-ask calls in them are real and signature-checked
against the library (snippets themselves are not in the test
suite, and no live framework installs were tested); framework calls
follow each project's documented shape at writing time and are
yours to adapt.

## Audit first (any stack)

Before wiring anything live, audit the constant you run today on
the log you already have — see [audit.md](audit.md):

```bash
commit-or-ask audit log.csv --incumbent 0.75 --cost-ratio 20 --answer-reliability 1 \
    --queue-out queue.csv --decision-record record.md
```

## LangGraph conditional edge

A scalar self-reported confidence gated at a hand-set 0.6 is the
common pattern. Replace the constant with a fitted gate over
candidate scores when you have them, or audit the scalar first:

```python
from commit_or_ask import Gate

gate = Gate(signal="margin", score_type="probabilities",
            cost_ratio=20, answer_reliability=1.0)
gate.fit(calibration_cases, calibration_gold)  # logged scores+gold

def route(state):
    decision = gate.decide(state["candidate_scores"],
                           labels=state["candidates"])
    return "ask_human" if decision.action == "ask" else "commit"

graph.add_conditional_edges("classify", route,
                            {"ask_human": "human", "commit": "act"})
```

No candidate scores, only a scalar confidence? Log
`id,score,correct` and run the audit; a scalar that does not
discriminate earns a refusal, not a threshold.

## FastAPI `needs_review` flag

```python
from fastapi import FastAPI
from commit_or_ask import Gate

app = FastAPI()
gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(calibration_cases, calibration_gold)

@app.post("/classify")
def classify(payload: dict):
    decision = gate.decide(payload["scores"],
                           labels=payload["labels"])
    return {
        "label": decision.label,
        "needs_review": decision.action == "ask",
        "confidence": decision.confidence,
        "threshold": decision.threshold,
    }
```

Shadow mode first: return the flag, change nothing, log
`id,score,correct` once outcomes land, then audit.

## Hugging Face pipeline output

Top-1-only output destroys the margin. Ask for all scores, then
adapt whichever shape your pipeline returns:

```python
from commit_or_ask import Gate, from_label_scores

output = pipe(texts, top_k=None)   # full distribution survives
cases, gold, labels, groups = from_label_scores(
    output, gold=true_labels, complete=True)
gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(cases, gold)
```

`from_label_scores` also reads dataclass-like label/score
objects, `{labels, scores}` parallel arrays and `{label: score}`
dicts; bare probability vectors need `classes=[...]`
(`from_proba` refuses without the class order), and collapsed
`(label, confidence)` tuples are accepted with a loud warning
that only top1 is honest on such rows.

## Label Studio / Argilla sidecar

Uncertainty sort asks everything it reaches; manual score
filtering biases the labelled set. Export predictions with
scores, then order the review queue by expected loss and keep a
random assurance slice of the committed band:

```python
from commit_or_ask import (
    assurance_sample, expected_loss_queue, from_scalar_log)

parsed = from_scalar_log("predictions.csv")  # id,score,correct,...
queue = expected_loss_queue(
    parsed["rows"], calibration_rows=parsed["rows"],
    threshold=0.75, limit=200, cost_ratio=20,
    answer_reliability=1.0)
sample = assurance_sample(parsed["rows"], threshold=0.75,
                          n=100, seed=0)
# Import queue + sample as tasks; label; track_overturns(sample,
# outcomes) measures the band nobody was looking at.
```

## MAPIE / conformal downstream

Conformal sets answer "which labels are plausible"; the priced
gate answers "commit, or ask, at what price". Feed set outputs
through the interop adapter, then price singleton commits:

```python
from commit_or_ask_labs import from_prediction_sets

result = from_prediction_sets(prediction_sets, labels=classes,
                              gold=true_labels, cost_ratio=20,
                              answer_reliability=1.0)
# result: singleton commits, empty/multi asks, empirical
# coverage, SetGate-ready cases. Marginal conformal coverage
# does not transfer to the auto-committed subset -- the adapter
# states this and never claims it.
```

## LLMRouter-style plugin

Routers calibrate by traffic share; pricing is the missing
layer. A plugin router can defer by priced loss instead:

```python
from commit_or_ask_labs import CascadeGate, evaluate_cascade

gate = CascadeGate(cost_ratio=20, defer_cost=1, cheap_cost=0, latency_price=0, cheap_latency=0, expensive_latency=0)  # cheap commits, expensive rest
gate.fit([{"cheap_scores": c, "expensive_scores": e, "gold": g}
          for c, e, g in calibration])
decision = gate.decide({"cheap_scores": cheap_scores,
                        "expensive_scores": expensive_scores})
# decision.action: "commit" (cheap answer) or "defer"
```

Validate with `evaluate_cascade` against always-cheap /
always-expensive / random-matched before trusting the deferral
rate; the cascade correctly refuses when the expensive model is
not stronger on the deferred slice.

## What not to build

Per-framework packages, a threshold-finder pitch against
incumbent calibrators, reimplemented conformal/confident-
learning/router training, fabricated scores where a framework
returns none (a selector that returns index+reason has no score
to gate on — log one, or use score-free agreement).

## Inspect custom approver (agent evaluation)

Inspect ships human/auto approvers; a custom approver is an
extension point with no priced approval. Price it: fit a gate on
logged tool-call candidate scores (or audit a scalar confidence
log first), approve commits, escalate asks, and report the
ask-rate metric beside pass^k. Snippet follows Inspect's
documented approver shape at writing time; not live-tested
against inspect_ai.

```python
from commit_or_ask import Gate
from commit_or_ask_labs import ask_rate_report

gate = Gate(signal="margin", score_type="probabilities",
            cost_ratio=20, answer_reliability=1.0)
gate.fit(calibration_cases, calibration_gold)
decisions = []

def priced_approver(candidate_scores, labels):
    decision = gate.decide(candidate_scores, labels=labels)
    action = "ask" if decision.action == "ask" else "commit"
    decisions.append({"action": action})
    return action  # map to your approver's approve/escalate return

# After the run: asks per 100 tool calls, and with gold labels
# attached to decisions, errors avoided per 100 asks.
print(ask_rate_report(decisions))
```

Write tools are the commit point: gate irreversible writes,
never price the safety stop itself. Tau-bench trajectories carry
no per-step scores, so this needs your own candidate logging
(`candidate_log_rows`, see teams.md) before it can be priced
offline.
