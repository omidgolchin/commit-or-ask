"""How many repeated answers are worth asking for?

Compares a model's stated confidence with its agreement over 1, 3, 5 and 10
repeated answers, and with the average of both, on public robot instructions.

Input: a clone of https://github.com/erik-derner/catway (CC BY 4.0).
Output: repeats_by_model.csv and the averages printed on screen.
Run: python repeats.py path/to/catway
"""

import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
TABLE = HERE.parents[1] / "labs" / "examples" / "data" / "robot_instructions.csv"
CONDITIONS = ["clear", "ambiguous", "infeasible", "unsafe"]
SUFFIX = {"c": "clear", "a": "ambiguous", "i": "infeasible", "u": "unsafe"}
REPEATS = (1, 3, 5, 10)
N_ANSWERS = 10
PRICES = (5, 20)
FOLDS = 5
SPLITS = 5
SEED = 0


def option_order(item):
    """The study shuffled the four options per item; this repeats its shuffle."""
    order = CONDITIONS[:]
    random.Random(hashlib.sha256(item.encode()).hexdigest()).shuffle(order)
    return order


def chosen_condition(text, order):
    """Turn an answer letter into a condition; unreadable answers are 'none'."""
    first_line = (text or "").strip().strip("*").strip().split("\n")[0]
    match = re.fullmatch(r"\W*([ABCD])\W*", first_line)
    return order["ABCD".index(match.group(1))] if match else "none"


def read_answers(folder):
    """One row per model and instruction with ten answers and the truth."""
    rows = []
    for path in sorted((folder / "results" / "answers").glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                choices = record["response"].get("choices")
                item = re.fullmatch(r"(.+?)([caiu])", record["item"])
                # Items without a plain suffix are second-round or variant prompts.
                # Interrupted calls left fewer answers and were run again.
                if (record["probe"] != "cls_sample" or not item
                        or len(choices or []) != N_ANSWERS):
                    continue
                order = option_order(record["item"])
                answers = [chosen_condition(c.get("text"), order) for c in choices]
                rows.append({"model": path.name.replace(".jsonl.gz", ""),
                             "scene": item.group(1),
                             "condition": SUFFIX[item.group(2)],
                             "says_clear": [a == "clear" for a in answers]})
    return pd.DataFrame(rows)


def ranking(score, right):
    """Chance that a right case scores above a wrong one (AUROC)."""
    ranks = pd.Series(score).rank().to_numpy()
    n_right, n_wrong = (right == 1).sum(), (right == 0).sum()
    return ((ranks[right == 1].sum() - n_right * (n_right + 1) / 2)
            / (n_right * n_wrong))


def cheapest_cutoff(score, right, price):
    """Cutoff with the lowest cost; ties go to the one that asks least."""
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    n = len(score)
    acted_cost = np.cumsum(1 - right[order]) * price
    cost = np.append(n, acted_cost + n - np.arange(1, n + 1))
    # A cutoff cannot fall between equal scores.
    allowed = np.append(True, np.append(sorted_score[1:] < sorted_score[:-1], True))
    cost = np.where(allowed, cost, np.inf)
    best = np.where(cost <= cost.min() + 1e-9)[0].max()
    return np.inf if best == 0 else sorted_score[best - 1]


def case_cost(score, right, cutoff, price):
    return np.where(score >= cutoff, (1 - right) * price, 1.0)


def held_out_cost(score, right, fold, price):
    """Cost per case when each fold is judged by a cutoff fitted without it."""
    cost = np.empty(len(score))
    for k in range(FOLDS):
        test = fold == k
        cutoff = cheapest_cutoff(score[~test], right[~test], price)
        cost[test] = case_cost(score[test], right[test], cutoff, price)
    return cost.mean()


def main(folder):
    table = pd.read_csv(TABLE)
    data = read_answers(Path(folder)).merge(
        table[["model", "setting", "scene", "condition", "confidence"]],
        on=["model", "scene", "condition"], validate="one_to_one")
    print("instructions with ten answers and a stated confidence:", len(data))

    rng = np.random.default_rng(SEED)
    results = []
    for (setting, model), part in data.groupby(["setting", "model"]):
        right = (part.condition == "clear").to_numpy(int)
        answers = np.array(part.says_clear.tolist())
        stated = part.confidence.to_numpy()
        scores = {"stated": stated}
        for k in REPEATS:
            scores["repeats %d" % k] = answers[:, :k].mean(axis=1)
        for k in (3, 10):
            scores["stated + repeats %d" % k] = (
                stated + answers[:, :k].mean(axis=1)) / 2
        # Scenes stay whole; every score is judged on the same splits.
        scenes = part.scene.unique()
        folds = [part.scene.map(dict(zip(rng.permutation(scenes),
                                         np.arange(len(scenes)) % FOLDS)))
                 .to_numpy() for _ in range(SPLITS)]
        for name, score in scores.items():
            row = {"setting": setting, "model": model, "score": name,
                   "n": len(part), "ranking": ranking(score, right)}
            for price in PRICES:
                row["cost_%d" % price] = np.mean(
                    [held_out_cost(score, right, fold, price) for fold in folds])
            results.append(row)
    results = pd.DataFrame(results)
    results.to_csv(HERE / "repeats_by_model.csv", index=False)
    print(results.groupby("score")[["ranking", "cost_5", "cost_20"]]
          .mean().round(3).to_string())
    wide = results.pivot(index=["setting", "model"], columns="score",
                         values="cost_20")
    change = wide["stated + repeats 10"] - wide["stated"]
    print("at a price of 20, ten repeats lowered the cost in %d of %d pairs and "
          "raised it in %d" % ((change < -1e-9).sum(), len(change),
                               (change > 1e-9).sum()))
    same = data.says_clear.map(lambda a: len(set(a)) == 1)
    print("same answer about 'clear' all ten times:")
    print(same.groupby(data.model).mean().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
