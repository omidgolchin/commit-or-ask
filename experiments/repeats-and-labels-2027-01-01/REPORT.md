# Repeated answers, and how many labels a cutoff needs

Run 2027-01-01. Both parts use data this library was developed on, so they
guide advice; they do not confirm it.

## Three repeats or ten? (`repeats.py`)

Data: [CATWAY](https://github.com/erik-derner/catway) (Derner, CC BY 4.0), six
model set-ups, 5,308 instructions in three settings. Every score judged on
held-out scenes, averaged over the 18 model and setting pairs. Ranking is the
chance that a right case scores above a wrong one.

| Score | Ranking | Cost, mistake = 5 | Cost, mistake = 20 |
|---|---|---|---|
| One answer | 0.943 | 0.816 | 0.933 |
| Agreement of 3 | 0.958 | 0.790 | 0.896 |
| Agreement of 5 | 0.960 | 0.781 | 0.884 |
| Agreement of 10 | 0.963 | 0.777 | 0.871 |
| Stated confidence | 0.963 | 0.775 | 0.867 |
| Stated confidence and 3 answers | 0.976 | 0.757 | 0.851 |
| Stated confidence and 10 answers | 0.977 | 0.759 | 0.862 |

- Three answers averaged with the stated confidence did as well as ten.
- The gain over stated confidence alone is about 2%. At a price of 20, ten
  repeats lowered the cost in 5 of 18 pairs and raised it in 7.
- All ten answers agreed on whether the instruction was clear in 78% to 98% of
  cases, depending on the model.

## How many labels? (`labels.py`)

Data: `analysis/items.csv` from
[decision-models-css](https://github.com/hazemibrahim97/decision-models-css)
(MIT), 438 model and task pairs. A cutoff is fitted on some labels and charged
on 200 other answers; asking every time costs 1.

| Mistake = 20 questions | 25 labels | 50 | 100 | 200 |
|---|---|---|---|---|
| Fitted cutoff, on the cases it was fitted on | 0.89 | 0.93 | 0.95 | 0.97 |
| Fitted cutoff, on new cases | 1.26 | 1.12 | 1.05 | 1.01 |
| With the model check | 1.00 | 1.00 | 1.00 | 0.99 |
| Cutoff worse than always asking | 46% | 39% | 31% | 22% |
| Saving over 5% that was not there on new cases | 36% | 25% | 13% | 7% |

- The check earns its keep when labels are few and mistakes are dear. It does so
  mostly by staying with asking: with 25 to 100 labels it cleared under 2% of
  pairs.
- At 3 questions per mistake it costs a little (0.90 against 0.89 at 200 labels).
- The library refuses to clear a model on fewer than 200 labels. This run used
  the same rule without that floor.

**A missing row hides the real result.** The fitted cutoff clearly beat 0.80 in
32%, 46% and 67% of pairs at prices 3, 5 and 20. In 34%, 55% and 72% of those, it
was no better than always asking. A paper without the "always ask" row would
report these as wins.

## Limits

The models answered the same questions, so the pairs are not independent. Asking
is assumed to settle every case.
