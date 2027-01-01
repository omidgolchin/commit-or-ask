# Decision models: check the cutoff

A decision model returns a probability for each option instead of text.
Your code still has to choose the line: above it, act; below it, ask a
person or a stronger model. Vendors suggest starting numbers and tell you
to test them on your own data. This guide is that test.

## What you need

- Saved answers with the **full** set of probabilities, not only the
  winning option. The gap between first and second place is lost otherwise.
- The correct option for each case. Aim for 200 or more cases that include
  at least 20 mistakes; `fit()` warns below that.
- Two numbers from your own work: what a wrong action costs compared with
  one question (`cost_ratio`), and how often a question settles the case
  (`answer_reliability`).

## Run it

```python
from commit_or_ask import Gate, evaluate, from_label_scores

# One dict per case, exactly as a Choice answer returns it.
answers = [{"billing": 0.92, "technical": 0.05, "sales": 0.03}, ...]
correct = ["billing", ...]

cases, gold, _, _ = from_label_scores(answers, gold=correct, complete=True)
half = len(cases) // 2
gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(cases[:half], gold[:half])
result = evaluate(gate, cases[half:], gold[half:], incumbent_threshold=0.80)
print(result["incumbent"]["by_cost_ratio"][20])
```

Runnable version with made-up answers: `python examples/decision_model.py`.

Yes/no questions return one probability `p`; pass `{"yes": p, "no": 1 - p}`.

## Read the result

- **fitted gate cheaper**: switch, after a period in shadow mode.
- **no clear difference**: keep your round number. This is common when a
  mistake costs only a few times what a question costs.
- **the gate asks on almost every case**: at this price the model is not
  ready to act alone on this task. That is a finding, not a failure.

## Limits

- A cutoff belongs to one question, one model version and one kind of
  traffic. Pin the version and refit when any of them changes.
- If the right answer may be missing from the options, add a
  "none of these" option. No cutoff repairs a missing option.
- Check your vendor's terms before you publish performance numbers.
