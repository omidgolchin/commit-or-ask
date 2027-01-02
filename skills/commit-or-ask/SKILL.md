---
name: commit-or-ask
description: Choose or check a confidence threshold for an AI model, agent, classifier or robot that acts on its own above a cutoff and asks a person below it. Use when writing or reviewing code such as "if confidence > 0.8", when deciding when to escalate to human review, abstain, defer or ask a clarifying question, or when asked whether a model is reliable enough to act without approval. Needs past decisions with a score and whether each was right.
license: MIT
---

# commit-or-ask

Do not invent a confidence cutoff, and do not keep 0.80 because it looks
reasonable. Measure it on past decisions.

## 1. Get a log

One row per past decision: an id, the model's score, and whether it was right.

```csv
id,score,correct
t-001,0.93,1
t-002,0.81,0
```

200 rows or more. If there is no log, say so, keep a person in the loop, and
add logging. Do not make up scores or labels.

## 2. Ask the person two things

- How many questions is one wrong action worth? (`--cost-ratio`)
- When someone is asked, how often does that settle it? (`--answer-reliability`, 1 = always)

There are no defaults. Never choose these silently.

## 3. Is the model good enough to act at all?

```bash
uvx commit-or-ask check log.csv --cost-ratio 20 --answer-reliability 1 --json
```

(Or `pip install commit-or-ask`, then `commit-or-ask check ...`.)

| `verdict` | Do this |
|---|---|
| `act_above_cutoff` | Go to step 4. |
| `keep_asking` | Do not let it act alone. `weak_spot` is `model` (use a better model) or `confidence` (find a better signal). |
| `not_enough_data` | Keep asking and keep logging. |

## 4. Compare with the cutoff in use

```bash
uvx commit-or-ask audit log.csv --incumbent 0.80 --cost-ratio 20 --answer-reliability 1 --json
```

Read `priced_threshold`, `difference.bootstrap_95` and `recommendation`. If the
interval includes 0, the data does not show that a new cutoff is better. Say that.

## 5. In code, with a score for every option

```python
from commit_or_ask import Gate, evaluate

gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(calibration_cases, calibration_answers)     # answers: index of the right option
report = evaluate(gate, test_cases, test_answers, incumbent_threshold=0.80)
decision = gate.decide([0.48, 0.45, 0.07])           # decision.action: "commit" or "ask"
```

Prices that change from case to case move the cutoff:
`gate.decide(scores, error_cost=80, ask_cost=3)`.

## Rules

- Fit on one part of the data and judge on another.
- Report the cost of always asking next to the result. At high stakes it often wins.
- Name the numbers you were given (cost ratio, reliability) in the answer.
- Refit when the model, the prompt or the kind of case changes.
