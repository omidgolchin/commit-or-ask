---
name: commit-or-ask
description: Choose or check a confidence threshold for an AI model, agent, classifier or robot that acts on its own above a cutoff and asks a person below it. Use when writing or reviewing code such as "if confidence > 0.8", when deciding when to escalate to human review, abstain, defer or ask a clarifying question, or when asked whether a model is reliable enough to act without approval, or when comparing act-or-ask rules for a paper. Needs past decisions with a score and whether each was right.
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

**No score?** Chat models often return none. Ask the model to add how sure it is,
from 0 to 1, in the same call, and log that. Only if it cannot, or if that number
proves useless, ask the same question three times, log every answer, and use
`score_log_from_repeats` from `commit-or-ask-labs`. Repeats multiply the bill, so
tell the person first.

**Add two more columns while you log:** `group` (rows that belong together: same
scene, robot, part, conversation) and `setting` (robot, site, task, model
version). Without them nobody can later tell whether a cutoff still holds.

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

## 6. A new robot, site, task or model version

A cutoff from one place can fail in the next. Before reusing one, label some
cases there and run:

```bash
uvx commit-or-ask-labs recheck-cutoff log.csv --old siteA --new siteB --cost-ratio 20 --answer-reliability 1 --json
```

`keep_cutoff`, `refit`, `more_labels` (see `labels_needed`) or `keep_asking`.

After that, have a person check a random 5 to 10% of the acted cases
(`assurance_sample`). A system that learns only from the questions it asks never
sees its own mistakes.

## 7. For a paper or a report

Do not write this analysis by hand. One command compares the fitted cutoff with
always asking, always acting, a fixed 0.80, the textbook rule, a limited-risk
cutoff and a KnowNo-style set, and writes the table, chart and methods text:

```bash
uvx commit-or-ask-labs compare log.csv --cost-ratio 20 --answer-reliability 1 --fit-setting siteA --out results/ --json
```

If the person has a method of their own, log what it did (`ask` or `act`) and add
`--own-method COLUMN`. For minutes or money use `--mistake-cost 40 --question-cost
2 --unit minutes` instead of `--cost-ratio`. Ask how many questions people can
answer and pass `--max-asks-per-100`; without it, always asking looks better than
it is.

Read `warnings` first and pass them on to the person. They name what the log
lacks: groups, a second setting, a limit on questions, enough rows.

## Rules

- Fit on one part of the data and judge on another.
- Report the cost of always asking next to the result. At high stakes it often wins.
- Name the numbers you were given (cost ratio, reliability) in the answer.
- Refit when the model, the prompt or the kind of case changes.
