# robot_instructions.csv

Model scores for robot instructions, used by `../robot_missing_info.py`.

Derived from the stored model answers of Erik Derner, "CATWAY: Cost-sensitive
agentic three-way robot decisions with calibrated language-model confidence",
[arXiv:2611.31694](https://arxiv.org/abs/2611.31694),
[code and data](https://github.com/erik-derner/catway), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Changes made:** each model's stated probabilities and graded scores were
parsed into columns; items the author marked as seen in the pilot, second-round
items and the variant navigation prompts were left out; `was_right` is 1 when
the instruction was clear. No instruction text is included.

| Column | Meaning |
|---|---|
| `model` | one of six model set-ups (Claude Haiku 5.5, GPT-6 Luna, Gemma 4 31B, with and without reasoning) |
| `setting` | household, production cell, mobile robot or navigation |
| `scene` | instructions written from the same scene or task share an id |
| `condition` | clear, ambiguous, infeasible or unsafe |
| `confidence` | the model's stated probability that the instruction is clear |
| `ambiguity`, `infeasibility`, `risk` | the model's own 0 to 1 ratings |
