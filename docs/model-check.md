# Is this model good enough to act?

A fitted cutoff always gives an answer, even for a model that should not act
alone. Run this check first.

```bash
commit-or-ask check log.csv --cost-ratio 20 --answer-reliability 1
```

```python
from commit_or_ask import model_check

result = model_check(cases, gold, cost_ratio=20, answer_reliability=1.0,
                     score_type="probabilities")
print(result["verdict"], result["reason"])
```

It compares the best cutoff with the plainest alternative: asking a person
every time.

| Verdict | Meaning |
|---|---|
| `act_above_cutoff` | With a cutoff, acting is cheaper than always asking. |
| `keep_asking` | No clear saving. Keep a person in the loop. |
| `not_enough_data` | Fewer than 200 labelled cases. |

When the answer is `keep_asking`, `weak_spot` says what to fix:

- **`model`**: it is right on less than half of the cases. Use a better model.
  (Half is a rule of thumb.)
- **`confidence`**: it is often right, but its confidence does not show when.
  A bigger model may not help; a better signal might, such as agreement between
  repeated answers or a
  [missing-information check](../labs/docs/missing.md).
  `perfect_confidence_cost` shows the most you could gain this way.

## How it decides

The cutoff is fitted with a fifth of the cases held out, then charged on that
fifth, five times over. To pass, the saving over always asking must survive one
standard error **and** one more mistake than was seen. The second part stops a
handful of lucky cases from clearing a model.

## Does the check work?

Tested on 438 pairs of a model and a task: 32 models and 14 text-labelling
tasks from a
[public replication package](https://github.com/hazemibrahim97/decision-models-css).
Half of each log went to the check, the other half judged it, repeated with 20
random halves. Costs are per case; always asking costs 1.

| One mistake costs | Cleared to act | Of those, acting really was cheaper | With check | Cutoff without check | Always 0.80 |
|---|---|---|---|---|---|
| 3 questions | 46% | 95% | 0.892 | 0.887 | 1.001 |
| 5 questions | 25% | 90% | 0.952 | 0.948 | 1.343 |
| 20 questions | 5% | 86% | 0.992 | 1.008 | 3.907 |

What this says, and does not say:

- When the check clears a model, that holds up 93% of the time overall.
- When a mistake costs 20 questions, a fitted cutoff without the check was
  slightly dearer than always asking, on average. Most models had not earned
  the right to act on these tasks.
- It is a safety check, not a saving. When mistakes are cheap it costs a little
  (about 0.005 per case), because it sometimes says no too early. In 3% of
  tests it refused a model that would have saved over 10%.
- These are hard text-labelling tasks. Yours may be easier.

Script: [experiments/model-check-2026-12-31](../experiments/model-check-2026-12-31/REPORT.md).
