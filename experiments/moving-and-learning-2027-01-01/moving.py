"""What happens to a cutoff when the task changes, and what repairs it?

Part 1 fits a cutoff on one annotation task, uses it on another task of the
same model, and repairs it with 12 to 200 labelled answers from the new task.
Part 2 plays the answers as a stream whose task changes halfway, and refits
the cutoff from all answers, from asked cases only, or from asked cases plus a
few random checks of acted cases.

Input: analysis/items.csv from
https://github.com/hazemibrahim97/decision-models-css (MIT).
Output: the tables printed on screen.
Run: python moving.py path/to/items.csv
"""

import sys

import numpy as np
import pandas as pd

PRICES = (5, 20)          # cost of one mistake, in questions
LABELS = (12, 25, 50, 100, 200)
MIN_ANSWERS = 400         # answers a model needs on a task to be used
MIN_TASKS = 3             # tasks a model needs
N_OLD, N_TEST = 400, 200
REPEATS = 6

START, REFIT_EVERY, WINDOW = 100, 25, 300   # the stream, in cases
WAYS = {"never refitted": None, "all answers known": "all",
        "asked cases only": 0.0, "asked + 5% of acted cases": 0.05,
        "asked + 10% of acted cases": 0.10}


def cheapest_cutoff(score, right, weight, price):
    """Cutoff with the lowest cost; ties go to the one that asks least."""
    if len(score) == 0:
        return np.inf            # nothing known: ask every time
    order = np.argsort(-score, kind="stable")
    score, wrong, weight = score[order], 1 - right[order], weight[order]
    acted = np.append(0, np.cumsum(wrong * weight)) * price
    asked = weight.sum() - np.append(0, np.cumsum(weight))
    cost = acted + asked
    # A cutoff cannot fall between equal scores.
    inside_tie = np.append(False, np.append(score[1:] == score[:-1], False))
    cost[inside_tie] = np.inf
    best = np.where(cost <= cost.min() + 1e-9)[0].max()
    return np.inf if best == 0 else score[best - 1]


def log_odds(score):
    score = np.clip(score, 0.01, 0.99)
    return np.log(score / (1 - score))


def fit_curve(score, right, centre, spread):
    """Bayesian calibration: most likely (shift, slope) of the curve that turns
    a score into a chance of being right, given a normal prior around centre."""
    x = np.column_stack([np.ones(len(score)), log_odds(score)])
    pull = np.diag(1 / np.square(spread))
    curve = np.array(centre, float)
    for _ in range(25):
        chance = 1 / (1 + np.exp(-x @ curve))
        slope = x.T @ (right - chance) - pull @ (curve - centre)
        bend = (x * (chance * (1 - chance))[:, None]).T @ x + pull
        curve = curve + np.clip(np.linalg.solve(bend, slope), -2, 2)
    return curve


def chance_right(curve, score):
    return 1 / (1 + np.exp(-(curve[0] + curve[1] * log_odds(score))))


def move(old, new, others, price, rng):
    """One move: cost per new case of each way, for each number of labels."""
    pick = rng.permutation(len(old[0]))[:N_OLD]
    old_score, old_right = old[0][pick], old[1][pick]
    order = rng.permutation(len(new[0]))
    test = order[200:200 + N_TEST]
    score, right = new[0][test], new[1][test]

    def cost(act):
        return np.where(act, (1 - right) * price, 1.0).mean()

    ones = np.ones(N_OLD)
    carried = cost(score >= cheapest_cutoff(old_score, old_right, ones, price))
    one_place = (fit_curve(old_score, old_right, (0, 1), (1, 0.5)), (1, 0.5))
    rows = []
    for n in LABELS:
        local_score, local_right = new[0][order[:n]], new[1][order[:n]]
        pooled = cheapest_cutoff(
            np.append(old_score, local_score), np.append(old_right, local_right),
            np.append(ones, np.full(n, N_OLD / n)), price)
        row = {"labels": n, "carried unchanged": carried,
               "new labels only": cost(score >= cheapest_cutoff(
                   local_score, local_right, np.ones(n), price)),
               "old and new, half each": cost(score >= pooled)}
        for name, prior in (("Bayesian, one old task", one_place),
                            ("Bayesian, all other tasks", others)):
            curve = fit_curve(local_score, local_right, *prior)
            row[name] = cost((1 - chance_right(curve, score)) * price < 1)
        rows.append(row)
    return rows


def stream(old, new, price, way, rng_cases, rng_checks):
    """Cost per case after the task changed."""
    first = rng_cases.permutation(len(old[0]))[:N_OLD]
    second = rng_cases.permutation(len(new[0]))[:N_OLD]
    score = np.append(old[0][first], new[0][second])
    right = np.append(old[1][first], new[1][second])
    known = np.zeros(len(score))     # how many cases each known answer stands for
    cost = np.ones(len(score))
    share = WAYS[way]
    cutoff = np.inf
    for i in range(len(score)):
        if i >= START and i % REFIT_EVERY == 0 and (share is not None
                                                     or i == START):
            recent = np.arange(max(0, i - WINDOW), i)
            recent = recent[known[recent] > 0]
            cutoff = cheapest_cutoff(score[recent], right[recent],
                                     known[recent], price)
        acts = i >= START and score[i] >= cutoff
        checked = acts and share not in (None, "all") and (
            rng_checks.random() < share)
        if acts and not checked:
            cost[i] = (1 - right[i]) * price
            known[i] = share == "all"
        else:
            known[i] = 1 / share if checked else 1
    return cost[N_OLD:].mean()


def interval(pairs, column, minus):
    """95% interval of a cost difference, resampling tasks."""
    gap = (pairs[column] - pairs[minus]).unstack("task")
    rng = np.random.default_rng(0)
    draws = [np.nanmean(gap.to_numpy()[:, rng.integers(gap.shape[1],
                                                       size=gap.shape[1])])
             for _ in range(4000)]
    return gap.stack().mean(), *np.percentile(draws, [2.5, 97.5])


def main(path):
    items = pd.read_csv(path, usecols=["task", "model", "valid", "correct",
                                       "conf"])
    items = items[(items.valid == 1) & items.conf.notna()]
    places = {key: (part.conf.to_numpy(float), part.correct.to_numpy(int))
              for key, part in items.groupby(["model", "task"])
              if len(part) >= MIN_ANSWERS}
    curves = {key: fit_curve(*place, (0, 1), (5, 5))
              for key, place in places.items()}
    moves, streams = [], []
    for number, (model, task) in enumerate(places):
        elsewhere = [key for key in places if key[0] == model and key[1] != task]
        if len(elsewhere) < MIN_TASKS - 1:
            continue
        seen = np.array([curves[key] for key in elsewhere])
        others = (seen.mean(axis=0), np.maximum(seen.std(axis=0, ddof=1), 0.1))
        new = places[model, task]
        for price in PRICES:
            label = {"price": price, "model": model, "task": task}
            for repeat in range(REPEATS):
                rng = np.random.default_rng([number, price, repeat])
                old = places[elsewhere[rng.integers(len(elsewhere))]]
                moves += [{**label, **row}
                          for row in move(old, new, others, price, rng)]
            old = places[elsewhere[np.random.default_rng(
                [number, price, 99]).integers(len(elsewhere))]]
            for way in WAYS:
                streams.append({**label, "way": way, "cost": stream(
                    old, new, price, way,
                    np.random.default_rng([number, price, 100]),
                    np.random.default_rng([number, price, 101]))})
    moves, streams = pd.DataFrame(moves), pd.DataFrame(streams)

    ways = list(moves.columns[4:])
    groups = moves.groupby(["price", "labels"])[ways]
    print("model and task pairs:", len(moves[["model", "task"]].drop_duplicates()))
    print("\nPart 1. Cost per case in the new task (always asking costs 1)")
    print(groups.mean().round(2).to_string())
    print("\nShare of moves that cost more than always asking")
    print(groups.agg(lambda c: (c > 1.0001).mean()).round(2).to_string())
    print("\nDifference at 50 labels, 95% interval over tasks")
    for price in PRICES:
        pairs = moves[(moves.price == price) & (moves.labels == 50)].groupby(
            ["model", "task"])[ways].mean()
        for column, minus in ((ways[2], ways[0]), (ways[3], ways[2]),
                              (ways[4], ways[2])):
            print("price %d, %s minus %s: %.3f (%.3f to %.3f)"
                  % (price, column, minus, *interval(pairs, column, minus)))
    print("\nPart 2. Cost per case after the task changed")
    print(streams.pivot_table(index="way", columns="price", values="cost",
                              sort=False).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
