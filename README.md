# commit-or-ask

[![CI](https://github.com/omidgolchin/commit-or-ask/actions/workflows/ci.yml/badge.svg)](https://github.com/omidgolchin/commit-or-ask/actions/workflows/ci.yml)

**Your model acts on its own above 0.80 and asks a person below it. Is 0.80 the right number, and what is it
costing you?**

commit-or-ask answers that from your own logs. You say how bad a wrong action is compared with one question.
It finds the cutoff that costs least, tests it on cases it has not seen, and compares it with the cutoff you
use today. If your number is already fine, it says so.

No dependencies. Python 3.9+. Works with any model that gives a score or probability.

```bash
pip install commit-or-ask
```

## 1. Is the model good enough to act at all?

Save a CSV with one row per past decision: an id, the model's score, and whether it was right (1 or 0).

```csv
id,score,correct
t-001,0.93,1
t-002,0.81,0
```

```bash
commit-or-ask check log.csv --cost-ratio 20 --answer-reliability 1
```

`--cost-ratio 20` means one wrong action is as bad as 20 questions. `--answer-reliability 1` means asking
always settles the case. Both are yours to set; there are no hidden defaults.

The answer is yes, no, or not enough data. A no also says whether the model or only its confidence is the weak
spot. [How it decides, and how often it is right](docs/model-check.md).

## 2. Audit the cutoff you have

Same file:

```bash
commit-or-ask audit log.csv --incumbent 0.80 --cost-ratio 20 --answer-reliability 1
```

## 3. Use the full probabilities, if you have them

Decision models such as Jev, the OpenAI Decisions API or Gemini Decision return a probability for every
option. Those plug in directly, and the gap between first and second place is usually a better signal than the
top score alone.

```python
from commit_or_ask import Gate, evaluate, from_label_scores

cases, gold, _, _ = from_label_scores(answers, gold=correct, complete=True)
half = len(cases) // 2
gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(cases[:half], gold[:half])
result = evaluate(gate, cases[half:], gold[half:], incumbent_threshold=0.80)
```

Guide: [docs/decision-models.md](docs/decision-models.md). Runnable: `python examples/decision_model.py`.

## 4. Put it in front of the action

```python
decision = gate.decide([0.48, 0.45, 0.07], labels=["billing", "technical", "sales"])
if decision.action == "ask":
    ...  # send to a person
```

If prices change while the system runs, pass this moment's prices and the cutoff moves:
`gate.decide(scores, error_cost=80, ask_cost=3)`. Example: `python examples/changing_price.py`.

To watch it without changing behaviour first, use `ShadowGate`.

## Using a coding agent?

`uvx commit-or-ask check log.csv --cost-ratio 20 --answer-reliability 1 --json` runs without adding a
dependency. [Instructions to paste into your AGENTS.md](docs/for-agents.md), or copy the
[ready-made skill](skills/commit-or-ask/SKILL.md).

## When it will not help

- **Mistakes are cheap.** If a wrong action costs only a few questions, a round number is often as good.
- **Few labelled cases.** Aim for 200 or more with at least 20 mistakes. `fit()` warns below that.
- **The score does not track being right.** No cutoff fixes that; the audit checks and says so.

## More

- [Full guide](docs/full-guide.md): every feature, worked examples, prior art
- [All guides](docs/index.md) · [API](docs/api.md) · [Changelog](CHANGELOG.md) · [How to cite](docs/citation.md)
- Experiments (multi-step agents, answer sets, robot actions and more) live in a separate package,
  [commit-or-ask-labs](labs/README.md). You do not need it to use this one.

MIT licence.
