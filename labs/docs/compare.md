# Compare: the whole comparison from one log

You have a log of decisions: a score, and whether each was right. One command
gives you what a paper needs: every usual way of deciding, charged on cases it
was not fitted on, with intervals, a corrected test, a table, a chart and a
methods paragraph.

```bash
uvx commit-or-ask-labs compare log.csv --cost-ratio 20 --answer-reliability 1 --out results/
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
| any column with `ask` or `act` | to judge your own method | What your method did in this case |
| `option_scores`, `right_option` | for the KnowNo-style rule | `[0.7, 0.2, 0.1]` and the index of the right option, -1 if none; replaces `score` and `correct` |

Other names are fine: `--columns score=confidence,correct=was_right,group=scene`.

## What is compared

| Rule | In one line |
|---|---|
| Fitted cutoff | The cheapest cutoff on the fitting cases |
| Fitted cutoff, if the model check passes | The same, but asks every time unless a saving is clear ([model check](../../docs/model-check.md)) |
| Always ask, always act | The two plainest policies. Many papers leave them out. Always asking is a bar to beat, not a goal: see [the price of asking](#the-price-of-asking) |
| Fixed cutoff 0.80 | The round number people pick; `--fixed-cutoff` changes it |
| Textbook rule | Act when the chance of a mistake is below the price of asking (Chow 1970), on the raw score and on a calibrated one |
| Limited-risk cutoff | The lowest cutoff whose error rate is below that price with 90% confidence ([Learn then Test](https://arxiv.org/abs/2110.01052)) |
| KnowNo-style set | Acts when a conformal set holds one option ([KnowNo](https://arxiv.org/abs/2307.01928)). KnowNo takes an error target; here it is the one that costs least on the fitting cases |
| Best cutoff in hindsight | Looks at the answers first. A floor, not a rule |

| Your own method | `--own-method my_column`: charged as it stands, next to the others |

Try it on public robot instructions: `python examples/compare_from_log.py results/`.

You do not have to use this library's cutoff. If your method is a different one,
log what it did and let the command do the comparison.

## The price of asking

Only the ratio between a mistake and a question changes who wins, so
`--cost-ratio 20` is enough. To read the result in minutes or money, give both
costs instead:

```bash
... --mistake-cost 40 --question-cost 2 --unit minutes
```

Asking every time looks good when a question is priced as the answer alone. Two
things are easy to forget:

- **Waiting.** If the robot stands still for 3 minutes and the answer takes 1, a
  question costs 4 minutes.
- **People run out of time.** `--max-asks-per-100 50` says they can answer 50
  questions per 100 cases. A rule that wants more asks about the cases it is least
  sure of and acts on the rest. Always asking has no order, so it takes cases as
  they come.

On the household instructions below, with 50 questions per 100 cases and a mistake
costing 20, always asking costs 6.37 per case and every rule that uses the score
costs 2.85. When people are the limit, the cutoff no longer matters. What matters
is that the score puts the doubtful cases first. If your system would wait instead
of acting, leave the limit out and put the waiting into the price of a question.

## Testing a new robot, site or task

```bash
uvx commit-or-ask-labs compare log.csv --fit-setting household ...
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

`recheck-cutoff` turns that into an answer for one cutoff:

```bash
uvx commit-or-ask-labs recheck-cutoff log.csv --old household --new "production cell" \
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

Moving a cutoff to another task of the same model, on 438 public model and task
pairs (always asking costs 1):

| | Mistake = 5 | Mistake = 20 |
|---|---|---|
| Cutoff carried over unchanged | 1.09 | 1.39 |
| Refitted on old cases and 50 new labels, half each (what `refit` does) | 0.97 | 1.04 |
| Refitted on 50 new labels alone | 0.98 | 1.12 |

**Keep checking after that.** Once a system acts, nobody looks at those cases, so
a cutoff that learns only from the questions it asks never sees its own mistakes.
When the task changed halfway, such a cutoff cost 1.06 and 1.38, close to never
refitting (1.12 and 1.45). Checking a random 10% of the acted cases brought it to
0.99 and 1.14, checks included. `assurance_sample` in the main package picks those
cases. Script and details:
[experiments/moving-and-learning-2027-01-01](../../experiments/moving-and-learning-2027-01-01/REPORT.md).

## No score?

Ask the model how sure it is, from 0 to 1, in the same call. In public robot
instructions that did as well as asking ten times.

Repeats are for a model that cannot say, or whose word turns out useless. Log every
answer, one row each, with `id`, `answer` and `truth`, and `stated` if there is a
stated confidence. `compare` turns them into scores.

Average over six model set-ups and three settings (5,308 instructions, held-out
scenes). Ranking is the chance that a right case scores above a wrong one:

| Score | Calls per case | Ranking | Cost, mistake = 5 | Cost, mistake = 20 |
|---|---|---|---|---|
| One answer | 1 | 0.943 | 0.82 | 0.93 |
| **Stated confidence** | 1 | 0.963 | 0.78 | 0.87 |
| Agreement of 3 answers | 3 | 0.958 | 0.79 | 0.90 |
| Agreement of 10 answers | 10 | 0.963 | 0.78 | 0.87 |
| Stated confidence and 3 answers, averaged | 4 | 0.976 | 0.76 | 0.85 |

Three repeats on top of the stated confidence save about 2% of the cost for three
more calls on every case. That is rarely worth it. Script and details:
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
