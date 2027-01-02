# Missing-information check

A model can be confident about "put it there" when nothing says what "it" is.
Its confidence then hides the problem. This gate adds missing-information
signals to the confidence and learns from labelled cases how much each counts.

```python
from commit_or_ask_labs import MissingInfoGate

gate = MissingInfoGate(cost_ratio=20, answer_reliability=1.0)
gate.fit(confidence, missing, was_right, groups=scene_ids)
decision = gate.decide(0.97, {"ambiguity": 0.8}, question="Which bolt?")
```

`missing` is one dictionary per case, such as `{"ambiguity": 0.8}`. Any number
that grows when information is missing will do: the model's own 0 to 1 rating,
how many readings fit the scene, or the share of empty fields.

`missing_fields` covers that last one, with a plain rule and a ready question:

```python
missing_fields(["part", "destination"], {"destination": "tray 1"},
               options={"part": ["M6x20", "M8x20"]})
# {'missing': ['part'], 'share': 0.5, 'question': 'Which part: M6x20 or M8x20?'}
```

## Does it help?

Six model set-ups (Claude Haiku 5.5, GPT-6 Luna, Gemma 4 31B, with and without
reasoning), fitted on household instructions and tested in three settings they
were not fitted on. Cost per instruction when one mistake costs 20 questions:

| | Production cell | Mobile robot | Navigation |
|---|---|---|---|
| Always act | 15.00 | 15.00 | 10.81 |
| Always ask | 1.00 | 1.00 | 1.00 |
| Fixed 0.80 cutoff | **0.77** | 0.89 | **0.67** |
| Confidence only, fitted | 0.95 | 0.92 | 0.88 |
| With missing information, fitted | 0.87 | **0.86** | 0.79 |

- **It beats confidence alone** in all three settings at this price.
- **At 5 questions per mistake it makes no real difference** (0.77 against 0.77,
  0.78 against 0.79, 0.63 against 0.64).
- **The round 0.80 cutoff did better in two of the three settings.** The fitted
  cutoffs were learned on harder household instructions and were too strict
  here. On household instructions themselves the order flips: 0.80 costs 1.52
  and the fitted gate 0.93 (cross-validated in the original analysis, not in
  this example). Fit on cases from your own setting whenever you can.
- It did not rescue a weak model. On 888 other instructions, where GPT-4o mini
  was right to act only 31% of the time, no version beat always asking at 5 or
  20 questions per mistake.

Run it: `python examples/robot_missing_info.py`. Data: Derner, CATWAY,
[arXiv:2611.31694](https://arxiv.org/abs/2611.31694), CC BY 4.0; see
[examples/data](../examples/data/README.md).

Status: on the shelf. `missing_fields` has not been tested for cost.
