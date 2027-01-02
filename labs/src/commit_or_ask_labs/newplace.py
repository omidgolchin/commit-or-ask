"""Does a cutoff from one place still hold in a new one?

A cutoff is fitted on one robot, site or task and then used on another.
A new version of the model, the prompt or the library that makes the
score counts as a new place too: the same number can mean something else.
This check charges the old cutoff on labelled cases from the new place
and compares it with asking every time. It also tries a cutoff fitted on
old and new cases together, always judged on cases it has not seen.

Ask loss model: unresolved-wrong -- ask = 1 + (1 - answer_reliability)
* cost_ratio. Unified table: docs/reliability.md in the repository.
"""

import math
import random

from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.readiness import _standard_error, _units
from commit_or_ask.spine import best_threshold

NEW_PLACE_BASIS = (
    "To pass, the saving over always asking must survive one standard "
    "error and one more mistake than was seen in the new place.")
_MOST_LABELS = 100000


def new_place_check(old_rows, new_rows, cost_ratio=None,
                    answer_reliability=None, cutoff=None, groups=None,
                    folds=5, seed=0, illustrative_prices=False):
    """Say whether an old cutoff can be kept in a new place.

    old_rows, new_rows: (score, was_right) pairs, labelled.
    cutoff: the cutoff in use. Left out, it is fitted on old_rows.
    groups: one id per new row when rows belong together (same scene,
        same shift).

    Returns a dict. "verdict" is one of:

    - "keep_cutoff": the old cutoff is clearly cheaper than asking here.
    - "refit": the old one is not, but old and new cases together give a
      cutoff that is ("new_cutoff").
    - "more_labels": a saving shows, but the cases are too few to trust
      it. "labels_needed" is a rough total.
    - "keep_asking": no saving in the new place.
    """
    prices, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0),
         "answer_reliability": (answer_reliability, 1.0)},
        illustrative_prices=illustrative_prices, door="new_place_check")
    ratio = float(prices["cost_ratio"])
    reliability = float(prices["answer_reliability"])
    old = [(float(s), bool(r)) for s, r in old_rows]
    new = [(float(s), bool(r)) for s, r in new_rows]
    if not new:
        raise ValueError("new_rows is empty: label some cases from the new "
                         "place first")
    if not old and cutoff is None:
        raise ValueError("give old_rows, or the cutoff in use")
    units = _units(len(new), groups)
    ask_loss = 1.0 + (1.0 - reliability) * ratio

    def charge(row, threshold):
        score, right = row
        return ask_loss if score < threshold else 0.0 if right else ratio

    def summary(costs):
        savings = [ask_loss - cost for cost in costs]
        saving = sum(savings) / len(savings)
        error = _standard_error(savings, units, saving)
        return {"cost_per_case": sum(costs) / len(costs),
                "saving_per_case": saving, "saving_standard_error": error,
                "passes": saving - error - ratio / len(new) > 0}

    if cutoff is None:
        cutoff = _fit(old, [], ratio, reliability)
    kept = summary([charge(row, cutoff) for row in new])

    refit, new_cutoff = None, None
    if len(units) >= folds:
        shuffled = list(units)
        random.Random(seed).shuffle(shuffled)
        costs = [0.0] * len(new)
        for fold in range(folds):
            held_out = {i for unit in shuffled[fold::folds] for i in unit}
            threshold = _fit(old, [row for i, row in enumerate(new)
                                   if i not in held_out], ratio, reliability)
            for i in held_out:
                costs[i] = charge(new[i], threshold)
        refit = summary(costs)
        new_cutoff = _fit(old, new, ratio, reliability)

    labels_needed = None
    if kept["passes"]:
        verdict = "keep_cutoff"
    elif refit and refit["passes"]:
        verdict = "refit"
    else:
        better = max((s for s in (kept, refit) if s),
                     key=lambda s: s["saving_per_case"])
        labels_needed = _labels_needed(better, len(new), ratio)
        verdict = "more_labels" if labels_needed else "keep_asking"
    result = {
        "verdict": verdict, "n_new": len(new), "n_new_groups": len(units),
        "old_cutoff": cutoff, "new_cutoff": new_cutoff,
        "old_cutoff_here": kept, "refitted_here": refit,
        "always_ask_cost": ask_loss, "labels_needed": labels_needed,
        "cost_ratio": ratio, "answer_reliability": reliability,
        "basis": NEW_PLACE_BASIS, **_price_label(assumed)}
    result["reason"] = _reason(result)
    return result


def _fit(old, new, ratio, reliability):
    """Cheapest cutoff; old and new cases count half each when both exist."""
    weights = [1.0] * len(old)
    if old and new:
        weights += [len(old) / len(new)] * len(new)
    else:
        weights += [1.0] * len(new)
    rows = old + new
    return best_threshold(
        [s for s, _ in rows], [r for _, r in rows],
        error_costs=[ratio * w for w in weights], ask_costs=weights,
        answer_reliability=reliability)["threshold"]


def _labels_needed(summary, n, ratio):
    """Labels at which the saving seen here would pass, if it is real."""
    saving = summary["saving_per_case"]
    spread = summary["saving_standard_error"] * math.sqrt(n)
    if saving <= 0 or not math.isfinite(spread):
        return None
    # saving - spread / sqrt(m) - ratio / m = 0, solved for 1 / sqrt(m)
    root = (-spread + math.sqrt(spread ** 2 + 4 * ratio * saving)) \
        / (2 * ratio)
    needed = math.ceil(1 / root ** 2)
    return needed if needed <= _MOST_LABELS else None


def _reason(r):
    here = r["old_cutoff_here"]["cost_per_case"]
    start = ("On %d labelled cases from the new place, the old cutoff costs "
             "%.2f per case against %.2f for asking every time. "
             % (r["n_new"], here, r["always_ask_cost"]))
    if r["verdict"] == "keep_cutoff":
        return start + "Keep it."
    if r["verdict"] == "refit":
        return start + ("That is not clear enough to trust. A cutoff fitted "
                        "on old and new cases together costs %.2f and passes. "
                        "Use the new cutoff."
                        % r["refitted_here"]["cost_per_case"])
    if r["verdict"] == "more_labels":
        refit = r["refitted_here"]
        again = ("" if refit is None else "Refitted with these cases, it "
                 "costs %.2f. " % refit["cost_per_case"])
        return start + again + (
            "There may be a saving, but this is too little data to trust it. "
            "Keep asking until you have about %d labels."
            % r["labels_needed"])
    return start + "No cutoff saves anything here. Keep asking."
