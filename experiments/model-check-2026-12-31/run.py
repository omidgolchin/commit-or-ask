"""Does model_check's verdict hold on cases it has not seen?

Data: analysis/items.csv from
https://github.com/hazemibrahim97/decision-models-css (MIT licence).

    git clone --depth 1 https://github.com/hazemibrahim97/decision-models-css
    python run.py decision-models-css/analysis/items.csv

For every task and model with at least 400 scored answers, half the answers go
to the check and the other half judge it. This is repeated with 20 random
halves, because a single split moves the numbers by several points.
"""

import csv
import random
import sys
from collections import defaultdict

from commit_or_ask import best_threshold
from commit_or_ask.readiness import check_rows

COST_RATIOS = (3, 5, 20)
MIN_ANSWERS = 400
SPLITS = 20


def load(path):
    """(score, was_right) pairs per task and model."""
    pairs = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            # Chat models: stated confidence, from the runs that asked for it.
            # Decision models: probability of the chosen option.
            score = row["conf"] if row["kind"] == "llm" else row["p_top"]
            if row["valid"] != "1" or score == "":
                continue
            if row["kind"] == "llm" and row["conf_elicited"] != "1":
                continue
            pairs[row["task"], row["model"]].append(
                (float(score), row["correct"] == "1"))
    return {k: v for k, v in pairs.items() if len(v) >= MIN_ANSWERS}


def cost(rows, cutoff, cost_ratio):
    """Cost per answer, in questions, when asking always settles it."""
    return sum(1.0 if score < cutoff else 0.0 if right else cost_ratio
               for score, right in rows) / len(rows)


def one_split(rows, cost_ratio, seed):
    """Verdict from one half, costs on the other half."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    half = len(rows) // 2
    check_half, judge_half = rows[:half], rows[half:]
    verdict = check_rows(check_half, cost_ratio=cost_ratio,
                         answer_reliability=1.0)["verdict"]
    cutoff = best_threshold(
        [s for s, _ in check_half], [r for _, r in check_half],
        error_costs=float(cost_ratio), ask_costs=1.0,
        answer_reliability=1.0)["threshold"]
    return (verdict == "act_above_cutoff", cost(judge_half, cutoff, cost_ratio),
            cost(judge_half, 0.80, cost_ratio))


def main(path):
    pairs = load(path)
    print("%d pairs: %d tasks, %d models, %d splits"
          % (len(pairs), len({t for t, _ in pairs}),
             len({m for _, m in pairs}), SPLITS))
    print("| One mistake costs | Cleared to act | Of those, really cheaper | "
          "With check | Without | Always 0.80 | Refused, lost over 10% |")
    print("|---|---|---|---|---|---|---|")
    everything = []
    for cost_ratio in COST_RATIOS:
        results = [one_split(pairs[key], cost_ratio,
                             "%s %s %d" % (key + (split,)))
                   for key in sorted(pairs) for split in range(SPLITS)]
        everything += results
        print("| %d questions |" % cost_ratio + summary(results))
    print("| All |" + summary(everything))


def summary(results):
    n = len(results)
    cleared = [unseen for act, unseen, _ in results if act]
    return (" %.1f%% | %.0f%% | %.3f | %.3f | %.3f | %.1f%% |"
            % (100.0 * len(cleared) / n,
               100.0 * sum(c < 1.0 for c in cleared) / len(cleared),
               sum(c if act else 1.0 for act, c, _ in results) / n,
               sum(c for _, c, _ in results) / n,
               sum(f for _, _, f in results) / n,
               100.0 * sum(not act and c < 0.9 for act, c, _ in results) / n))


if __name__ == "__main__":
    main(sys.argv[1])
