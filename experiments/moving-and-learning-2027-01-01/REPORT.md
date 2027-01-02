# What happens to a cutoff when the task changes, and what repairs it?

Public data: `analysis/items.csv` from
[decision-models-css](https://github.com/hazemibrahim97/decision-models-css) (MIT),
answers of 32 models on 14 annotation tasks, 438 model and task pairs with at
least 400 scored answers. These data were used before to tune the library's check,
so this is a development result, not a fresh test. Costs are in questions: asking
costs 1, a wrong action 5 or 20, and answers are always right.

Run: `python moving.py path/to/items.csv` (about half a minute).

## Part 1. A cutoff from one task, used on another

Each move takes a random other task of the same model as the old place (400
cases), and 200 held-out cases of the new task as the test. Six repeats per pair.

| Cost per case | Labels | Mistake = 5 | Mistake = 20 |
|---|---|---|---|
| Always ask | 0 | 1.00 | 1.00 |
| Carried over unchanged | 0 | 1.09 | 1.39 |
| New labels only | 50 | 0.98 | 1.12 |
| Old and new cases, half each | 50 | 0.97 | 1.04 |
| Bayesian update, one old task as the starting point | 50 | 0.97 | 1.05 |
| Bayesian update, all other tasks as the starting point | 50 | 0.95 | 1.00 |

- Unchanged, the cutoff cost more than always asking in 30% of moves (mistake = 5)
  and 25% (mistake = 20).
- Fifty new labels lowered the cost by 0.12 (95% interval 0.05 to 0.25) and 0.35
  (0.15 to 0.69).
- With one old task, the Bayesian update did no better than mixing old and new
  cases half and half: 0.001 (-0.008 to 0.013) and 0.014 (-0.013 to 0.044).
- With many old tasks it did better: -0.014 (-0.018 to -0.011) and -0.038 (-0.048
  to -0.029). The gain is largest with 12 or 25 labels and gone by 200.

## Part 2. Learning only from the questions asked

A stream of 800 cases changes task halfway. The first 100 are all asked. After
that the cutoff is refitted every 25 cases on the last 300.

| Cost per case after the change | Mistake = 5 | Mistake = 20 |
|---|---|---|
| Never refitted | 1.12 | 1.45 |
| Refitted from asked cases only | 1.06 | 1.38 |
| Refitted from asked cases and 5% of acted cases | 1.00 | 1.23 |
| Refitted from asked cases and 10% of acted cases | 0.99 | 1.14 |
| Refitted with every answer known | 0.97 | 1.04 |

An acted case shows no answer, so mistakes above the cutoff stay hidden. A few
random checks, each counted as a question here and as 20 or 10 cases in the refit,
bring most of the loss back. Recent work describes the same trap:
[arXiv:2610.15128](https://arxiv.org/abs/2610.15128) (deferral to a busy expert)
and [arXiv:2609.30811](https://arxiv.org/abs/2609.30811) (conformal prediction).

## Limits

- Text annotation, not robots or machines.
- At a price of 20 none of the repairs beats always asking on average.
- The Bayesian update is a two-number curve (shift and slope) with a fixed normal
  prior. Other priors could do better or worse.
- Part 2 has one run per pair and no interval.
