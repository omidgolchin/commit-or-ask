"""How many labels does a cutoff need, and what goes wrong with few?

For each model and task, fits a cutoff on 25 to 200 labelled answers and
charges it on 200 others. Also applies the library's model-check rule (without
its 200-case floor), and counts savings that were only there on the fitting
cases.

Input: analysis/items.csv from
https://github.com/hazemibrahim97/decision-models-css (MIT).
Output: the tables printed on screen.
Run: python labels.py path/to/items.csv
"""

import sys

import numpy as np
import pandas as pd

from repeats import case_cost, cheapest_cutoff

LABELS = (25, 50, 100, 200)
PRICES = (3, 5, 20)
MIN_ANSWERS = 400
N_TEST = 200
REPEATS = 8
FOLDS = 5


def check_passes(score, right, price, rng):
    """The library's rule: held-out saving minus one standard error minus one
    more mistake must stay above zero."""
    n = len(score)
    fold = rng.permutation(n) % FOLDS
    cost = np.empty(n)
    for k in range(FOLDS):
        test = fold == k
        cutoff = cheapest_cutoff(score[~test], right[~test], price)
        cost[test] = case_cost(score[test], right[test], cutoff, price)
    saving = 1 - cost
    return saving.mean() - saving.std(ddof=1) / np.sqrt(n) - price / n > 0


def label_curve(pairs):
    rows = []
    for price in PRICES:
        for number, (score, right) in enumerate(pairs):
            for repeat in range(REPEATS):
                rng = np.random.default_rng([number, repeat, price])
                order = rng.permutation(len(score))
                test = order[200:200 + N_TEST]
                for n in LABELS:
                    fit = order[:n]
                    cutoff = cheapest_cutoff(score[fit], right[fit], price)
                    fitted = case_cost(score[test], right[test], cutoff,
                                       price).mean()
                    passes = check_passes(score[fit], right[fit], price, rng)
                    rows.append({
                        "price": price, "labels": n,
                        "on_fitting_cases": case_cost(
                            score[fit], right[fit], cutoff, price).mean(),
                        "on_new_cases": fitted,
                        "with_check": fitted if passes else 1.0,
                        "cleared": passes})
    return pd.DataFrame(rows)


def missing_baseline(pairs):
    """How often 'better than 0.80' hides 'no better than asking'."""
    rows = []
    for price in PRICES:
        for number, (score, right) in enumerate(pairs):
            order = np.random.default_rng([number, price, 7]).permutation(len(score))
            fit, test = np.array_split(order, 2)
            cutoff = cheapest_cutoff(score[fit], right[fit], price)
            fitted = case_cost(score[test], right[test], cutoff, price)
            gap = case_cost(score[test], right[test], 0.80, price) - fitted
            error = gap.std(ddof=1) / np.sqrt(len(gap))
            rows.append({"price": price, "beats_080": gap.mean() > 1.96 * error,
                         "no_better_than_asking": fitted.mean() >= 0.999})
    return pd.DataFrame(rows)


def main(path):
    items = pd.read_csv(path, usecols=["task", "model", "valid", "correct", "conf"])
    items = items[(items.valid == 1) & items.conf.notna()]
    pairs = [(part.conf.to_numpy(float), part.correct.to_numpy(int))
             for _, part in items.groupby(["task", "model"])
             if len(part) >= MIN_ANSWERS]
    print("model and task pairs:", len(pairs))
    curve = label_curve(pairs)
    curve["worse_than_asking"] = curve.on_new_cases > 1.0001
    curve["false_saving"] = (curve.on_fitting_cases < 0.95) & (curve.on_new_cases >= 1)
    print(curve.groupby(["price", "labels"]).mean().round(3).to_string())
    base = missing_baseline(pairs)
    print("fitted cutoff clearly beats 0.80:")
    print(base.groupby("price").beats_080.mean().round(3).to_string())
    print("of those, no better than always asking:")
    print(base[base.beats_080].groupby("price").no_better_than_asking.mean()
          .round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
