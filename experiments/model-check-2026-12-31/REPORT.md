# Does model_check hold on unseen answers?

Run 2026-12-31 with `run.py` in this folder (library 0.11.0). Data:
`analysis/items.csv` from
[hazemibrahim97/decision-models-css](https://github.com/hazemibrahim97/decision-models-css)
(MIT licence), 284,370 answers from 33 models on 18 tasks. Kept: valid answers
with a score, and task and model pairs with at least 400 of them: 438 pairs, 32
models, 14 tasks. Score: stated confidence for chat models, probability of the
chosen option for decision models.

| One mistake costs | Cleared to act | Of those, really cheaper | With check | Without | Always 0.80 | Refused, lost over 10% |
|---|---|---|---|---|---|---|
| 3 questions | 46.2% | 95% | 0.892 | 0.887 | 1.001 | 2.9% |
| 5 questions | 24.6% | 90% | 0.952 | 0.948 | 1.343 | 3.5% |
| 20 questions | 5.3% | 86% | 0.992 | 1.008 | 3.907 | 3.0% |
| All | 25.4% | 93% | 0.945 | 0.948 | 2.084 | 3.1% |

"Really cheaper" means cheaper than always asking (1.0) on the other half.

## How the rule was chosen

The pass rule (one standard error and one more mistake) was picked from four
candidates on 9 of the 18 tasks and then confirmed on the other 9. An earlier
rule without the extra mistake cleared models on a handful of lucky answers:
at 20 questions it was right 41% of the time on the tuning tasks and 67% on the
confirmation tasks, against 72% and 81% for this one. Those runs used six
splits. The table above uses all tasks, so it is not a clean test of the choice
of rule.

## Limits

- The 32 models answered the same questions, so the pairs are not independent.
- Questions within a task are treated as independent.
- Asking is assumed to settle every case (`answer_reliability=1`).
