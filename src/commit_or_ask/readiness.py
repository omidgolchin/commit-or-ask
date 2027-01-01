"""Is this model good enough to act on its own for this task?

A fitted cutoff always gives an answer, even for a model that should not
be acting at all. This check compares the best cutoff with the plainest
alternative, asking a person every time, on cases the cutoff has not
seen. If the saving is not clearly there, the advice is to keep asking.

Ask loss model: unresolved-wrong -- ask = 1 + (1 - answer_reliability)
* cost_ratio. Unified table: docs/reliability.md.
"""

from __future__ import annotations

import math
import random

from ._core import _price_label, _resolve_prices
from .gate import (KNOWN_WRONG, SMALL_FIT_CASES, _as_list, _auroc_rows,
                   _check_aligned, _confidence_and_choice, _normalise_gold,
                   _validate_cost_ratio, _validate_reliability,
                   _validate_score_type, _validate_signal)
from .spine import best_threshold

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Iterable

MODEL_CHECK_BASIS = (
    "Cutoff refitted with part of the cases held out, then charged on "
    "the held-out part. To pass, the saving over always asking must "
    "survive one standard error and one more mistake than was seen.")


def model_check(
    cases: Iterable[Any],
    gold: Iterable[Any],
    cost_ratio: float | None = None,
    answer_reliability: float | None = None,
    signal: str = "margin",
    score_type: str = "logits",
    groups: Iterable[Any] | None = None,
    folds: int = 5,
    seed: int = 0,
    illustrative_prices: bool = False,
) -> dict[str, Any]:
    """Say whether a model should act alone on this task, and why not.

    cases, gold: candidate scores and right answers, as for Gate.fit().
    cost_ratio: how many questions one wrong action is worth.
    groups: one id per case when cases belong together (same robot, same
        conversation); a group is never split between folds.

    Returns a dict. "verdict" is one of:

    - "act_above_cutoff": with a cutoff, acting is cheaper than asking
      every time.
    - "keep_asking": no clear saving. "weak_spot" says whether the model
      itself ("model") or only its confidence ("confidence") is to blame.
    - "not_enough_data": fewer than 200 labelled cases.

    "reason" is the same in plain words. Costs are per case, in
    questions. "perfect_confidence_cost" is what this model would cost if
    its confidence always knew when it was wrong: the most a better
    signal could gain without a better model.
    """
    cases, gold = list(cases), list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    _validate_signal(signal)
    _validate_score_type(score_type)
    if groups is not None:
        groups = list(groups)
        _check_aligned(("cases", cases), ("groups", groups))
    rows, kept = [], []
    for index, (scores, answer) in enumerate(zip(cases, gold)):
        values = _as_list(scores)
        label = _normalise_gold(answer, len(values))
        if label is None:
            continue
        conf, choice = _confidence_and_choice(values, signal, score_type)
        rows.append((conf, label != KNOWN_WRONG and choice == label))
        kept.append(index)
    if groups is not None:
        groups = [groups[i] for i in kept]
    return check_rows(rows, cost_ratio, answer_reliability, groups=groups,
                      folds=folds, seed=seed,
                      illustrative_prices=illustrative_prices)


def check_rows(rows, cost_ratio=None, answer_reliability=None, groups=None,
               folds=5, seed=0, illustrative_prices=False):
    """model_check() for (confidence, was_right) pairs."""
    prices, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0),
         "answer_reliability": (answer_reliability, 1.0)},
        illustrative_prices=illustrative_prices, door="model_check")
    ratio = _validate_cost_ratio(prices["cost_ratio"])
    reliability = _validate_reliability(prices["answer_reliability"])
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("folds must be an integer of 2 or more")
    rows = [(float(conf), bool(right)) for conf, right in rows]
    n = len(rows)
    if n < 2 * folds:
        raise ValueError("model_check needs at least %d labelled cases, "
                         "got %d" % (2 * folds, n))
    units = _units(n, groups)
    if len(units) < folds:
        raise ValueError("model_check needs at least %d groups, got %d"
                         % (folds, len(units)))

    ask_loss = 1.0 + (1.0 - reliability) * ratio
    costs, asked = _held_out_costs(rows, units, ratio, reliability,
                                   ask_loss, folds, seed)
    wrong = sum(1 for _, right in rows if not right)
    acted_wrong = sum(1 for (_, right), ask in zip(rows, asked)
                      if not ask and not right)
    savings = [ask_loss - cost for cost in costs]
    saving = sum(savings) / n
    error = _standard_error(savings, units, saving)
    passes = saving - error - ratio / n > 0
    accuracy = 1.0 - wrong / n

    weak_spot = None
    if n < SMALL_FIT_CASES:
        verdict = "not_enough_data"
    elif passes:
        verdict = "act_above_cutoff"
    else:
        verdict = "keep_asking"
        weak_spot = "model" if accuracy < 0.5 else "confidence"

    result = {
        "verdict": verdict,
        "weak_spot": weak_spot,
        "n": n,
        "n_wrong": wrong,
        "accuracy": accuracy,
        "auroc": _auroc_rows(rows),
        "cost_per_case": sum(costs) / n,
        "always_ask_cost": ask_loss,
        "always_act_cost": ratio * wrong / n,
        "perfect_confidence_cost": ask_loss * wrong / n,
        "saving_per_case": saving,
        "saving_standard_error": error,
        "asks_per_100": 100.0 * sum(asked) / n,
        "mistakes_per_100": 100.0 * acted_wrong / n,
        "cost_ratio": ratio,
        "answer_reliability": reliability,
        "folds": folds,
        "basis": MODEL_CHECK_BASIS,
        **_price_label(assumed),
    }
    result["reason"] = _reason(result)
    return result


def _units(n, groups):
    """Case numbers that must stay together: one group, or one case."""
    if groups is None:
        return [[i] for i in range(n)]
    if len(groups) != n:
        raise ValueError("groups must align with cases (%d groups, %d "
                         "cases)" % (len(groups), n))
    by_group = {}
    for index, group in enumerate(groups):
        by_group.setdefault(group, []).append(index)
    return list(by_group.values())


def _held_out_costs(rows, units, ratio, reliability, ask_loss, folds, seed):
    """Cost of every case under a cutoff fitted without it."""
    shuffled = list(units)
    random.Random(seed).shuffle(shuffled)
    costs, asked = [0.0] * len(rows), [False] * len(rows)
    for fold in range(folds):
        held_out = {i for unit in shuffled[fold::folds] for i in unit}
        fit_rows = [row for i, row in enumerate(rows) if i not in held_out]
        cutoff = best_threshold(
            [conf for conf, _ in fit_rows], [right for _, right in fit_rows],
            error_costs=ratio, ask_costs=1.0,
            answer_reliability=reliability)["threshold"]
        for i in held_out:
            conf, right = rows[i]
            asked[i] = conf < cutoff
            costs[i] = ask_loss if asked[i] else (0.0 if right else ratio)
    return costs, asked


def _standard_error(savings, units, mean):
    """Standard error of the mean saving, treating a group as one draw."""
    k = len(units)
    if k < 2:
        return float("inf")
    spread = sum(sum(savings[i] - mean for i in unit) ** 2 for unit in units)
    return math.sqrt(k / (k - 1.0) * spread) / len(savings)


def _reason(r):
    right = 100.0 * r["accuracy"]
    price = "one mistake costs %g questions" % r["cost_ratio"]
    if r["verdict"] == "not_enough_data":
        return ("Only %d labelled cases; this check needs at least %d. "
                "Keep asking, and keep logging, until you have them."
                % (r["n"], SMALL_FIT_CASES))
    if r["verdict"] == "act_above_cutoff":
        return ("When %s, a cutoff costs %.2f per case against %.2f for "
                "asking every time. It asks on %.0f of 100 cases and makes "
                "%.1f mistakes per 100."
                % (price, r["cost_per_case"], r["always_ask_cost"],
                   r["asks_per_100"], r["mistakes_per_100"]))
    start = ("When %s, no cutoff is clearly cheaper than asking every time "
             "(%.2f per case against %.2f). "
             % (price, r["cost_per_case"], r["always_ask_cost"]))
    if r["weak_spot"] == "model":
        return start + ("The model is right on only %.0f%% of cases. Use a "
                        "better model for this task, or keep asking."
                        % right)
    return start + (
        "The model is right on %.0f%% of cases, but its confidence does not "
        "show which ones. A confidence that always knew would cost %.2f, so "
        "look for a better signal first: agreement between repeated "
        "answers, or a check for missing information."
        % (right, r["perfect_confidence_cost"]))


def markdown_model_check(result):
    """The check as a short report."""
    titles = {"act_above_cutoff": "Yes, above a cutoff",
              "keep_asking": "No, keep asking",
              "not_enough_data": "Not enough data to say"}
    lines = ["# Is this model good enough to act?", "",
             "**%s.** %s" % (titles[result["verdict"]], result["reason"]), "",
             "| | Cost per case, in questions |", "|---|---|",
             "| Always act | %.2f |" % result["always_act_cost"],
             "| Best cutoff, on unseen cases | %.2f |"
             % result["cost_per_case"],
             "| Always ask | %.2f |" % result["always_ask_cost"],
             "| This model with perfect confidence | %.2f |"
             % result["perfect_confidence_cost"], "",
             "%d labelled cases, %d of them wrong. %s"
             % (result["n"], result["n_wrong"], result["basis"])]
    if result.get("prices_assumed"):
        lines += ["", "Illustrative prices were assumed: %s."
                  % ", ".join("%s=%g" % item for item in
                              sorted(result["prices_assumed"].items()))]
    return "\n".join(lines) + "\n"
