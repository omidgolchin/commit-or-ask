# Study: the whole comparison from one log

You have a log of decisions: a score, and whether each was right. One command
gives you what a paper needs: every usual way of deciding, charged on cases it
was not fitted on, with intervals, a corrected test, a table, a chart and a
methods paragraph.

```bash
uvx commit-or-ask-labs study log.csv --cost-ratio 20 --answer-reliability 1 --out study/
```

| File | What it is |
|---|---|
| `report.md` | The tables, the methods paragraph, and what to fix before you rely on it |
| `table.csv`, `table.tex` | The table for a spreadsheet or for LaTeX (booktabs) |
| `chart.svg` | Cost of each rule with its 95% interval |
| `result.json` | Everything, for scripts and coding agents |

## The log

| Column | Needed? | Meaning |
|---|---|---|
| `score`, `correct` | yes | Higher means surer; 1 if acting was right |
| `group` | if rows belong together | Same scene, robot, part or conversation |
| `setting` | to test a new place | Robot, site, task, or model version |
| `model` | if there are several | Each model gets its own cutoff |
| `option_scores`, `right_option` | for the KnowNo-style rule | `[0.7, 0.2, 0.1]` and the index of the right option, -1 if none; replaces `score` and `correct` |

Other names are fine: `--columns score=confidence,correct=was_right,group=scene`.

## What is compared

| Rule | In one line |
|---|---|
| Fitted cutoff | The cheapest cutoff on the fitting cases |
| Fitted cutoff, if the model check passes | The same, but asks every time unless a saving is clear ([model check](../../docs/model-check.md)) |
| Always ask, always act | The two plainest policies. Many papers leave them out |
| Fixed cutoff 0.80 | The round number people pick; `--fixed-cutoff` changes it |
| Textbook rule | Act when the chance of a mistake is below the price of asking (Chow 1970), on the raw score and on a calibrated one |
| Limited-risk cutoff | The lowest cutoff whose error rate is below that price with 90% confidence ([Learn then Test](https://arxiv.org/abs/2110.01052)) |
| KnowNo-style set | Acts when a conformal set holds one option ([KnowNo](https://arxiv.org/abs/2307.01928)). KnowNo takes an error target; here it is the one that costs least on the fitting cases |
| Best cutoff in hindsight | Looks at the answers first. A floor, not a rule |

Try it on public robot instructions: `python examples/study_from_log.py study/`.

## Testing a new robot, site or task

```bash
uvx commit-or-ask-labs study log.csv --fit-setting household ...
```

Rules are fitted on household cases and then used, unchanged, in every other
setting. Six model set-ups, one mistake costing 20 questions
([data](../examples/data/README.md): Derner, CATWAY,
[arXiv:2611.31694](https://arxiv.org/abs/2611.31694), CC BY 4.0):

| Cost per instruction | Household (fitted here) | Production cell | Mobile robot | Navigation |
|---|---|---|---|---|
| Fitted cutoff | **0.97** | 0.95 | 0.92 | 0.88 |
| Always ask | 1.00 | 1.00 | 1.00 | 1.00 |
| Fixed cutoff 0.80 | 1.52 | **0.77** | **0.89** | **0.67** |
| Textbook rule, raw score | 1.29 | 0.84 | 0.91 | 0.74 |
| Textbook rule, calibrated | 0.99 | 0.93 | 0.92 | 0.90 |
| Limited-risk cutoff | 1.00 | 1.00 | 1.00 | 1.00 |
| Best cutoff in hindsight | 0.96 | 0.76 | 0.78 | 0.65 |

A cutoff does not travel. The one fitted on household tasks is too strict
elsewhere, and 0.80, which did well elsewhere, costs half as much again as
asking every time on household tasks.

`new-place` turns that into an answer for one cutoff:

```bash
uvx commit-or-ask-labs new-place log.csv --old household --new "production cell" \
    --cutoff 0.8 --cost-ratio 20 --answer-reliability 1
```

| `verdict` | Meaning |
|---|---|
| `keep_cutoff` | The old cutoff is clearly cheaper than asking here |
| `refit` | It is not, but old and new cases together give one that is |
| `more_labels` | A saving shows, but too few cases; `labels_needed` is a rough total |
| `keep_asking` | No cutoff saves anything here |

A new version of the model, the prompt or the library behind the score is a new
place too.

## No score? Ask three times

Chat models rarely return a usable probability. Log every answer, one row each,
with `id`, `answer` and `truth`, and `stated` if the model also gave a
confidence. `study` turns them into scores.

Is ten times better than three? Average over six model set-ups and three
settings (5,308 instructions, held-out scenes). Ranking is the chance that a
right case scores above a wrong one:

| Score | Ranking | Cost, mistake = 5 | Cost, mistake = 20 |
|---|---|---|---|
| One answer | 0.943 | 0.82 | 0.93 |
| Agreement of 3 answers | 0.958 | 0.79 | 0.90 |
| Agreement of 10 answers | 0.963 | 0.78 | 0.87 |
| Stated confidence | 0.963 | 0.78 | 0.87 |
| Stated confidence and 3 answers, averaged | 0.976 | 0.76 | 0.85 |
| Stated confidence and 10 answers, averaged | 0.977 | 0.76 | 0.86 |

Three answers averaged with the stated confidence did as well as ten. The gain
over stated confidence alone is about 2%, and repeats can also hurt: at 20
questions per mistake, ten repeats lowered the cost in 5 of 18 model and setting
pairs and raised it in 7. Compare both on your own log. Script and details:
[experiments/repeats-and-labels-2027-01-01](../../experiments/repeats-and-labels-2027-01-01/REPORT.md).

## Why not write this by hand?

The mistakes are quiet: the code runs and the number looks good. On 438 public
model and task pairs, with a mistake costing 20 questions:

- **Judging a cutoff on the cases it was fitted on** showed a saving over 5% that
  was not there on new cases in 25% of runs with 50 labels, and 7% with 200.
- **Leaving out "always ask"** hid the real result. In 72% of the pairs where the
  fitted cutoff clearly beat 0.80, it was no better than asking every time.

## Limits

- Costs are as good as the prices you give. Nothing is assumed silently.
- `answer_reliability=1` means people always answer right. They do not; measure it.
- The chart leaves out bars that would run past twice the cost of asking and
  prints their value instead.
- Intervals with fewer than 20 groups are rough; the report says so.

Status: on the shelf. It has been run on the author's choice of public logs, not
yet on a log someone else brought.
