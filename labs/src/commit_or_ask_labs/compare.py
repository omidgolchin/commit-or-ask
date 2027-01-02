"""Compare ways to decide between acting and asking, from one log.

One log goes in: a score and whether it was right, per case. Out comes
the comparison a paper needs: each way of deciding, charged on cases it
was not fitted on, with intervals, a corrected test, a table, a chart
and a methods paragraph. Your own method can be one of them.

Ask loss model: unresolved-wrong -- ask = 1 + (1 - answer_reliability)
* cost_ratio, times question_cost when costs are in minutes or money.
Unified table: docs/reliability.md in the repository.
"""

import csv
import json
import math
import random
from pathlib import Path

from commit_or_ask import __version__ as CORE_VERSION
from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.assurance import (apply_recalibrator, certified_threshold,
                                     recalibrate)
from commit_or_ask.gate import KNOWN_WRONG
from commit_or_ask.readiness import check_rows
from commit_or_ask.spine import best_threshold

from . import __version__ as LABS_VERSION
from .repeats import level_warnings, options_from_text, score_log_from_repeats

# Chance that the limited-risk cutoff is wrong about its limit.
RISK_DELTA = 0.10
# Error targets tried for the KnowNo-style rule.
_KNOWNO_ERRORS = [i / 100 for i in range(1, 51)]
_SMALL_FIT = 200
_FEW_GROUPS = 20
_INF = float("inf")

POLICIES = {
    "fitted": "Fitted cutoff",
    "fitted_checked": "Fitted cutoff, if the model check passes",
    "always_ask": "Always ask",
    "always_act": "Always act",
    "fixed": "Fixed cutoff",
    "textbook": "Textbook rule on the raw score",
    "textbook_calibrated": "Textbook rule on a calibrated score",
    "limited_risk": "Limited-risk cutoff",
    "knowno": "KnowNo-style set",
}
HINDSIGHT = "Best cutoff in hindsight"


def compare_rules(rows, cost_ratio=None, answer_reliability=None,
                  fit_settings=None, own_methods=(), max_asks_per_100=None,
                  mistake_cost=None, question_cost=None, unit=None,
                  fixed_cutoff=0.80, folds=5, draws=2000, seed=0,
                  illustrative_prices=False):
    """Compare act-or-ask rules on one log.

    rows: dicts. "score" (higher = surer) and "correct" are required, or
        "option_scores" with "right_option" (its index, -1 when none is
        right). Optional: "group" (scene, conversation, part), "setting"
        (robot, site, task), "model".
    cost_ratio: one wrong action costs this many questions. Or give
        mistake_cost, question_cost and unit ("minutes"), and every cost
        comes back in that unit. A question costs more than the answer
        takes: count the time the machine waits as well.
    fit_settings: settings to fit on. The others then test the same rules
        in places they have not seen. Left out, every setting is fitted
        and judged on its own, on held-out groups.
    own_methods: columns that say what your own method did, "ask" or
        "act". They are charged as they stand, next to the other rules.
    max_asks_per_100: how many questions people can answer per 100 cases.
        A rule that wants more asks about the cases it is least sure of
        and acts on the rest. Always asking has no order, so it asks
        about cases as they come.
    fixed_cutoff: the round number to compare with.
    draws: resamples for the intervals and the test.

    Returns a dict with "table" (one row per setting and rule), "by_model",
    "warnings", "methods" and "limits". Costs are per case, in "unit".
    Rules that the log cannot support are named in "warnings".
    """
    cost_ratio, question_cost, unit = _units(
        cost_ratio, mistake_cost, question_cost, unit)
    prices, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0),
         "answer_reliability": (answer_reliability, 1.0)},
        illustrative_prices=illustrative_prices, door="compare_rules")
    price = _Price(prices["cost_ratio"], prices["answer_reliability"],
                   question_cost)
    if max_asks_per_100 is not None and not 0 <= max_asks_per_100 <= 100:
        raise ValueError("max_asks_per_100 must be between 0 and 100")
    own_methods = ([own_methods] if isinstance(own_methods, str)
                   else list(own_methods))
    rows = [_clean(row, number, own_methods)
            for number, row in enumerate(rows)]
    if not rows:
        raise ValueError("the log has no rows")
    settings = _in_order(row["setting"] for row in rows)
    models = _in_order(row["model"] for row in rows)
    fit_settings = _check_settings(fit_settings, settings)
    probabilities = all(0.0 <= row["score"] <= 1.0 for row in rows)
    has_options = all(row["options"] for row in rows)
    rules = [name for name in POLICIES
             if (name != "knowno" or has_options)
             and (probabilities or name not in (
                 "textbook", "textbook_calibrated", "limited_risk"))]

    for model in models:
        mine = [r for r in rows if r["model"] == model]
        for setting in fit_settings or settings:
            part = [r for r in mine if r["setting"] == setting]
            if part:
                _ask_held_out(part, rules, price, fixed_cutoff, folds, seed)
        new_places = [r for r in mine
                      if fit_settings and r["setting"] not in fit_settings]
        if new_places:
            train = [r for r in mine if r["setting"] in fit_settings]
            if not train:
                raise ValueError("model %r has no rows in the settings to "
                                 "fit on" % (model,))
            _ask(new_places, train, rules, price, fixed_cutoff, seed)
    rules += own_methods

    table, by_model = [], []
    for setting in settings:
        part = [r for r in rows if r["setting"] == setting]
        for model in models:
            mine = [r for r in part if r["model"] == model]
            for name in rules if mine else ():
                _charge(mine, name, price, max_asks_per_100)
                by_model.append({"setting": setting, "model": model,
                                 "rule": name, "n": len(mine),
                                 "cost": _mean(r["costs"][name]
                                               for r in mine)})
        table += _compare(part, setting, rules, price, max_asks_per_100,
                          draws, seed)
    _holm(table)
    for row in table:
        row["label"] = ("Fixed cutoff %.2f" % fixed_cutoff
                        if row["rule"] == "fixed" else
                        "Your method: %s" % row["rule"]
                        if row["rule"] in own_methods else row["label"])
    result = {
        "table": table, "by_model": by_model, "settings": settings,
        "models": models, "fit_settings": fit_settings,
        "own_methods": own_methods, "max_asks_per_100": max_asks_per_100,
        "n": len(rows), "unit": unit, "question_cost": price.question,
        "mistake_cost": price.mistake, "cost_ratio": price.ratio,
        "answer_reliability": price.reliability,
        "always_ask_cost": price.ask, "fixed_cutoff": fixed_cutoff,
        "folds": folds, "draws": draws, "seed": seed,
        "versions": {"commit-or-ask": CORE_VERSION,
                     "commit-or-ask-labs": LABS_VERSION},
        **_price_label(assumed)}
    result["warnings"] = _warnings(rows, result, probabilities, has_options)
    result["methods"] = _methods(result)
    result["limits"] = [w["message"] for w in result["warnings"]
                        if w["code"] != "no_transfer_test"]
    return result


def _units(cost_ratio, mistake_cost, question_cost, unit):
    """Two costs in minutes or money -> their ratio and the unit."""
    if mistake_cost is None and question_cost is None:
        if unit is not None:
            raise ValueError("unit needs mistake_cost and question_cost")
        return cost_ratio, 1.0, "questions"
    if cost_ratio is not None:
        raise ValueError("give cost_ratio, or mistake_cost and "
                         "question_cost, not both")
    if mistake_cost is None or question_cost is None:
        raise ValueError("mistake_cost and question_cost go together")
    mistake_cost, question_cost = float(mistake_cost), float(question_cost)
    if not (0 < mistake_cost < _INF and 0 < question_cost < _INF):
        raise ValueError("mistake_cost and question_cost must be above 0")
    return mistake_cost / question_cost, question_cost, unit or "cost units"


class _Price:
    """What a question and a mistake cost."""

    def __init__(self, ratio, reliability, question=1.0):
        self.ratio, self.reliability = float(ratio), float(reliability)
        self.question, self.mistake = question, self.ratio * question
        self.ask = question + (1.0 - self.reliability) * self.mistake

    @property
    def break_even_error(self):
        """Acting beats asking when the chance of a mistake is below this."""
        return self.ask / self.mistake

    def cost(self, asked, correct):
        """asked: how much of this case is asked, from 0 to 1."""
        return asked * self.ask + (0.0 if correct
                                   else (1 - asked) * self.mistake)


# --- the log -----------------------------------------------------------

def _clean(row, number, own_methods=()):
    options = options_from_text(row.get("option_scores"))
    if options:
        if row.get("right_option") in (None, ""):
            raise ValueError("row %d has option_scores but no right_option"
                             % number)
        right = int(row["right_option"])
        if not -1 <= right < len(options):
            raise ValueError("row %d: right_option %d does not exist"
                             % (number, right))
        score = max(options)
        correct = options.index(score) == right
    else:
        right = None
        for name in ("score", "correct"):
            if row.get(name) in (None, ""):
                raise ValueError("row %d has no %r" % (number, name))
        score, correct = float(row["score"]), _truth(row["correct"], number)
    if not math.isfinite(score):
        raise ValueError("row %d: score must be a finite number" % number)
    given = {name: row.get(name) not in (None, "")
             for name in ("setting", "model", "group")}
    return {"score": score, "correct": correct, "options": options,
            "right": right,
            "setting": row["setting"] if given["setting"] else "all",
            "model": row["model"] if given["model"] else "model",
            "group": row["group"] if given["group"] else "row %d" % number,
            "has_group": given["group"],
            "asked": {name: _own_choice(row, name, number)
                      for name in own_methods},
            "costs": {}}


def _own_choice(row, name, number):
    if row.get(name) in (None, ""):
        raise ValueError("row %d has no %r" % (number, name))
    text = str(row[name]).strip().lower()
    if text in ("ask", "1", "1.0", "true"):
        return 1.0
    if text in ("act", "commit", "0", "0.0", "false"):
        return 0.0
    raise ValueError('row %d: %s must be "ask" or "act" (or 1 and 0), got %r'
                     % (number, name, row[name]))


def _truth(value, number):
    text = str(value).strip().lower()
    if text in ("1", "1.0", "true", "yes"):
        return True
    if text in ("0", "0.0", "false", "no"):
        return False
    raise ValueError("row %d: correct must be 1 or 0, got %r"
                     % (number, value))


def _in_order(values):
    return list(dict.fromkeys(values))


def _check_settings(fit_settings, settings):
    if not fit_settings:
        return None
    if isinstance(fit_settings, str):
        fit_settings = [fit_settings]
    unknown = [s for s in fit_settings if s not in settings]
    if unknown:
        raise ValueError("no rows for setting %r; the log has %s"
                         % (unknown[0], ", ".join(map(repr, settings))))
    return list(fit_settings)


# --- the rules ---------------------------------------------------------

def _ask_held_out(part, rules, price, fixed_cutoff, folds, seed):
    """Fit on some groups, decide on the others, until all are decided."""
    groups = _in_order(r["group"] for r in part)
    if len(groups) < folds:
        raise ValueError(
            "setting %r, model %r has %d groups; %d folds need at least %d"
            % (part[0]["setting"], part[0]["model"], len(groups), folds,
               folds))
    random.Random(seed).shuffle(groups)
    for fold in range(folds):
        held_out = set(groups[fold::folds])
        _ask([r for r in part if r["group"] in held_out],
             [r for r in part if r["group"] not in held_out],
             rules, price, fixed_cutoff, seed)


def _ask(test, train, rules, price, fixed_cutoff, seed):
    for name in rules:
        asks = _fit_rule(name, train, price, fixed_cutoff, seed)
        for row in test:
            row["asked"][name] = float(asks(row))


def _charge(rows, name, price, max_asks_per_100):
    """Cost of one rule for one model in one setting."""
    if max_asks_per_100 is not None:
        _keep_within_limit(rows, name, len(rows) * max_asks_per_100 / 100)
    for row in rows:
        row["costs"][name] = price.cost(row["asked"][name], row["correct"])


def _keep_within_limit(rows, name, limit):
    """Keep the least sure questions; the others become actions.

    Cases that tie for the last places share them: each is asked with the
    same chance. Always asking has no order, so all its cases tie.
    """
    wanted = [r for r in rows if r["asked"][name]]
    if len(wanted) <= limit:
        return
    for tied in _by_score(wanted, in_order=name != "always_ask"):
        share = min(1.0, limit / len(tied))
        limit -= share * len(tied)
        for row in tied:
            row["asked"][name] = share


def _by_score(rows, in_order=True):
    """Groups of rows with the same score, least sure first."""
    if not in_order:
        return [rows]
    groups = {}
    for row in rows:
        groups.setdefault(row["score"], []).append(row)
    return [groups[score] for score in sorted(groups)]


def _fit_rule(name, train, price, fixed_cutoff, seed):
    """Fit one rule; return a function that says whether to ask."""
    scores = [r["score"] for r in train]
    right = [r["correct"] for r in train]
    if name == "always_ask":
        return lambda row: True
    if name == "always_act":
        return lambda row: False
    if name == "fixed":
        return lambda row: row["score"] < fixed_cutoff
    if name == "textbook":
        return lambda row: 1 - row["score"] > price.break_even_error
    if name == "textbook_calibrated":
        fold_count = min(5, sum(right), len(right) - sum(right))
        if fold_count < 2:
            return lambda row: 1 - row["score"] > price.break_even_error
        fixed = recalibrate(scores, [int(r) for r in right],
                            n_folds=fold_count, seed=seed)
        return lambda row: (1 - apply_recalibrator([row["score"]], fixed)[0]
                            > price.break_even_error)
    if name == "knowno":
        cutoff = _fit_knowno(train, price)
        return lambda row: _knowno_asks(row["options"], cutoff)
    if name == "limited_risk":
        cutoff = _limited_risk_cutoff(scores, right, price)
    else:
        cutoff = best_threshold(
            scores, right, error_costs=price.ratio, ask_costs=1.0,
            answer_reliability=price.reliability)["threshold"]
    if name == "fitted_checked":
        groups = [r["group"] for r in train]
        enough = len(set(groups)) >= 5 and len(train) >= 10
        if not enough or check_rows(
                list(zip(scores, right)), price.ratio, price.reliability,
                groups=groups, seed=seed)["verdict"] != "act_above_cutoff":
            cutoff = _INF
    return lambda row: row["score"] < cutoff


def _limited_risk_cutoff(scores, right, price):
    """Lowest cutoff whose error rate is below break-even, 90% sure."""
    limit = price.break_even_error
    if limit >= 1:
        return -_INF
    found = certified_threshold(
        [[s, 0.0] for s in scores], [0 if r else KNOWN_WRONG for r in right],
        alpha=limit, delta=RISK_DELTA, metric="selective_risk",
        score_type="scores", thresholds=[i / 100 for i in range(101)])
    return (_INF if found["chosen_threshold"] is None
            else found["chosen_threshold"])


def _fit_knowno(train, price):
    """Cheapest KnowNo-style option cutoff among the error targets.

    KnowNo keeps every option that scores above a conformal cutoff and
    acts when exactly one is left. It takes the error target as given;
    here the target is the one that costs least on the fitting cases.
    """
    misfit = sorted(1 - r["options"][r["right"]] if r["right"] >= 0 else 1.0
                    for r in train)
    n, best = len(misfit), (_INF, _INF)
    for error in _KNOWNO_ERRORS:
        rank = math.ceil((n + 1) * (1 - error))
        cutoff = -_INF if rank > n else 1 - misfit[rank - 1]
        cost = _mean(price.cost(_knowno_asks(r["options"], cutoff),
                                r["correct"]) for r in train)
        best = min(best, (cost, cutoff))
    return best[1]


def _knowno_asks(options, cutoff):
    return sum(score >= cutoff for score in options) != 1


# --- the comparison ----------------------------------------------------

def _mean(values):
    values = list(values)
    return sum(values) / len(values)


def _compare(part, setting, rules, price, max_asks_per_100, draws, seed):
    """Cost of each rule in one setting, with grouped intervals."""
    groups = _in_order(r["group"] for r in part)
    place = {group: i for i, group in enumerate(groups)}
    sizes = [0] * len(groups)
    sums = {name: [0.0] * len(groups) for name in rules}
    for row in part:
        sizes[place[row["group"]]] += 1
        for name in rules:
            sums[name][place[row["group"]]] += row["costs"][name]
    intervals, diffs = _bootstrap(sums, sizes, rules, draws, seed)
    out = []
    for name in rules:
        cost = sum(sums[name]) / len(part)
        row = {"setting": setting, "rule": name,
               "label": POLICIES.get(name, name),
               "n": len(part), "groups": len(groups), "cost": cost,
               "low": intervals[name][0], "high": intervals[name][1],
               "asks_per_100": 100 * _mean(r["asked"][name] for r in part),
               "mistakes_per_100": 100 * _mean(
                   0.0 if r["correct"] else 1 - r["asked"][name]
                   for r in part),
               "more_than_fitted": None, "more_low": None,
               "more_high": None, "p": None, "p_corrected": None}
        if name != "fitted":
            gaps = [a - b for a, b in zip(sums[name], sums["fitted"])]
            row.update(more_than_fitted=sum(gaps) / len(part),
                       more_low=diffs[name][0], more_high=diffs[name][1],
                       p=_sign_flip(gaps, draws, seed))
        out.append(row)
    best = _best_in_hindsight(part, price, max_asks_per_100)
    out.append({**dict.fromkeys(out[0]), "setting": setting,
                "rule": "hindsight", "label": HINDSIGHT, "n": len(part),
                "groups": len(groups), **best})
    return out


def _best_in_hindsight(part, price, max_asks_per_100=None):
    """A floor, not a rule: each model's cutoff is picked on the answers."""
    total = [0.0, 0.0, 0.0]
    for model in _in_order(r["model"] for r in part):
        mine = [r for r in part if r["model"] == model]
        limit = (len(mine) if max_asks_per_100 is None
                 else len(mine) * max_asks_per_100 / 100)
        asked, mistakes = 0.0, float(sum(not r["correct"] for r in mine))
        best = (mistakes * price.mistake, asked, mistakes)
        for tied in _by_score(mine):
            share = min(1.0, (limit - asked) / len(tied))
            asked += share * len(tied)
            mistakes -= share * sum(not r["correct"] for r in tied)
            best = min(best, (asked * price.ask + mistakes * price.mistake,
                              asked, mistakes))
            if share < 1:
                break
        total = [a + b for a, b in zip(total, best)]
    n = len(part)
    return {"cost": total[0] / n, "asks_per_100": 100 * total[1] / n,
            "mistakes_per_100": 100 * total[2] / n}


def _bootstrap(sums, sizes, rules, draws, seed):
    """95% intervals for each cost and its gap to the fitted cutoff."""
    rng = random.Random(seed)
    count = len(sizes)
    costs = {name: [] for name in rules}
    for _ in range(draws):
        picked = rng.choices(range(count), k=count)
        total = sum(sizes[i] for i in picked)
        for name in rules:
            values = sums[name]
            costs[name].append(sum(values[i] for i in picked) / total)
    gaps = {name: [a - b for a, b in zip(costs[name], costs["fitted"])]
            for name in rules}
    return ({name: _middle95(costs[name]) for name in rules},
            {name: _middle95(gaps[name]) for name in rules})


def _middle95(values):
    values = sorted(values)
    last = len(values) - 1
    return values[round(0.025 * last)], values[round(0.975 * last)]


def _sign_flip(gaps, draws, seed):
    """Two-sided test that a group's gap is as likely plus as minus."""
    gaps = [g for g in gaps if g]
    if not gaps:
        return 1.0
    seen = abs(sum(gaps)) - 1e-9
    rng = random.Random(seed)
    extreme = sum(
        abs(sum(g if rng.random() < 0.5 else -g for g in gaps)) >= seen
        for _ in range(draws))
    return (extreme + 1) / (draws + 1)


def _holm(table):
    """Correct every test in the table together."""
    tested = sorted((r for r in table if r["p"] is not None),
                    key=lambda r: r["p"])
    worst = 0.0
    for rank, row in enumerate(tested):
        worst = max(worst, min(1.0, row["p"] * (len(tested) - rank)))
        row["p_corrected"] = worst


# --- words -------------------------------------------------------------

def _warnings(rows, result, probabilities, has_options):
    """What a reader, or a coding agent, should know before using this."""
    out = []

    def add(code, message):
        out.append({"code": code, "message": message})

    if result["max_asks_per_100"] is None:
        add("no_limit_on_questions",
            "People are assumed to answer every question, however many. If "
            "they cannot, pass max_asks_per_100. If the machine waits for "
            "the answer, count the wait in the cost of a question.")
    if not all(r["has_group"] for r in rows):
        add("no_groups",
            "Some rows have no group, so each counts as independent. Rows "
            "from the same scene, robot or conversation need a shared "
            "group, or the intervals are too narrow.")
    if len(result["settings"]) == 1:
        add("one_setting",
            "Every row is from one setting. This says nothing about a new "
            "robot, site, task or model version. Label some cases there, "
            "add a setting column, and pass fit_settings.")
    elif not result["fit_settings"]:
        add("no_transfer_test",
            "Each setting was fitted on itself. To test whether a cutoff "
            "carries over, pass fit_settings.")
    if not probabilities:
        add("rules_left_out",
            "Scores are not all between 0 and 1, so the textbook and "
            "limited-risk rules were left out.")
    if not has_options:
        add("knowno_left_out",
            "The KnowNo-style rule needs a score for every option "
            "(option_scores and right_option), so it was left out.")
    if result["answer_reliability"] == 1:
        add("perfect_answers",
            "Answers are assumed to be always right "
            "(answer_reliability=1). Measure this with real people.")
    for model in result["models"]:
        for setting in result["fit_settings"] or result["settings"]:
            mine = [r for r in rows if r["model"] == model
                    and r["setting"] == setting]
            if 0 < len(mine) < _SMALL_FIT:
                add("small_fit",
                    "%s in %s has %d rows to fit on; %d or more is safer. "
                    "The model check never passes below that."
                    % (model, setting, len(mine), _SMALL_FIT))
            if mine:
                for found in level_warnings(r["score"] for r in mine):
                    add(found["code"], "%s in %s: %s"
                        % (model, setting, found["message"]))
    for setting in result["settings"]:
        count = len({r["group"] for r in rows if r["setting"] == setting})
        if count < _FEW_GROUPS:
            add("few_groups", "%s has only %d groups, so its intervals are "
                "rough." % (setting, count))
    return out


def _methods(result):
    """A methods paragraph that says what was really done."""
    fitted = result["fit_settings"]
    if fitted:
        design = (
            "Rules were fitted on %s and then applied unchanged to the other "
            "settings. Within %s they were judged by %d-fold cross-fitting "
            "over groups."
            % (_listed(fitted), "it" if len(fitted) == 1 else "these",
               result["folds"]))
    else:
        design = (
            "Within each setting, rules were fitted and judged by %d-fold "
            "cross-fitting over groups, so no case was judged by a rule "
            "fitted on its own group." % result["folds"])
    rules = {row["rule"] for row in result["table"]}
    extra = []
    if "textbook" in rules:
        extra.append(
            "the textbook rule (act when the chance of a mistake is below "
            "%.3g), on raw and on calibrated scores"
            % (result["always_ask_cost"] / result["mistake_cost"]))
        extra.append(
            "a limited-risk cutoff, the lowest whose error rate among acted "
            "cases is below that level with %.0f%% confidence "
            "(Learn then Test, Holm correction)" % (100 * (1 - RISK_DELTA)))
    if "knowno" in rules:
        extra.append(
            "a KnowNo-style conformal set that acts when one option is "
            "left, with the error target chosen by cost on the fitting "
            "cases")
    limited = result["max_asks_per_100"]
    limit = "" if limited is None else (
        " At most %g questions per 100 cases could be asked; a rule that "
        "wanted more asked about its least sure cases and acted on the rest, "
        "and always asking took cases in random order." % limited)
    own = "" if not result["own_methods"] else (
        " Decisions of %s were taken from the log as they stood."
        % _listed(result["own_methods"]))
    return (
        "We compared rules for acting or asking on %d decisions from %d "
        "model%s. %s A question is answered correctly with probability %g, "
        "so asking costs %.3g.%s The fitted cutoff minimises cost on the "
        "fitting cases. Rivals were always asking, always acting, a fixed "
        "cutoff of %.2f%s.%s A variant acts only if the fitted cutoff "
        "clearly beats always asking on held-out fitting cases. %s "
        "Intervals are 95%% "
        "percentile intervals from %d bootstrap resamples of groups. Gaps "
        "to the fitted cutoff were tested with a two-sided sign-flip test "
        "over groups (%d draws), Holm-corrected over all comparisons. "
        "Analysis: commit-or-ask %s and commit-or-ask-labs %s (seed %d)."
        % (result["n"], len(result["models"]),
           "" if len(result["models"]) == 1 else "s", _costs(result),
           result["answer_reliability"], result["always_ask_cost"], limit,
           result["fixed_cutoff"], "".join("; " + text for text in extra),
           own, design, result["draws"],
           result["draws"], result["versions"]["commit-or-ask"],
           result["versions"]["commit-or-ask-labs"], result["seed"]))


def _costs(result):
    """The prices in one sentence."""
    if result["unit"] == "questions":
        return ("Costs are in units of one question: a wrong action costs "
                "%g." % result["mistake_cost"])
    return ("Costs are in %s: a question costs %g and a wrong action %g, or "
            "%g questions." % (result["unit"], result["question_cost"],
                               result["mistake_cost"], result["cost_ratio"]))


def _listed(names):
    names = [str(n) for n in names]
    return names[0] if len(names) == 1 else (
        ", ".join(names[:-1]) + " and " + names[-1])


# --- files -------------------------------------------------------------

_COLUMNS = ("setting", "label", "n", "groups", "cost", "low", "high",
            "asks_per_100", "mistakes_per_100", "more_than_fitted",
            "more_low", "more_high", "p", "p_corrected")


def read_decision_log(path, columns=None, act_on=None):
    """Read a .csv or .jsonl log for compare_rules().

    columns: {"score": "confidence", ...} when the log uses other names.
    A log with "answer" and "truth" columns and several rows per id is
    turned into scores by agreement first; act_on is passed on.
    """
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as handle:
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            rows = [json.loads(line) for line in handle if line.strip()]
        else:
            rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("%s has no rows" % path)
    for name, theirs in (columns or {}).items():
        if theirs not in rows[0]:
            raise ValueError("the log has no column %r; it has %s"
                             % (theirs, ", ".join(map(str, rows[0]))))
        rows = [{**row, name: row[theirs]} for row in rows]
    if "answer" in rows[0] and "truth" in rows[0] \
            and "score" not in rows[0] and "option_scores" not in rows[0]:
        rows = score_log_from_repeats(rows, act_on)["rows"]
    return rows


def write_comparison(result, folder):
    """Write the table, chart, methods text and full result to a folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "table.csv", "w", encoding="utf-8",
              newline="") as handle:
        writer = csv.DictWriter(handle, _COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["table"])
    texts = {"report.md": markdown_comparison(result),
             "table.tex": latex_comparison(result),
             "chart.svg": chart_comparison(result),
             "result.json": json.dumps(result, indent=2)}
    for name, text in texts.items():
        (folder / name).write_text(text, encoding="utf-8")
    return sorted(["table.csv", *texts])


def _shown(row):
    """One table row as text."""
    def number(value, form="%.2f"):
        return "" if value is None else form % value

    def interval(low, high):
        return "" if low is None else "%.2f to %.2f" % (low, high)

    p = row["p_corrected"]
    return [row["label"], number(row["cost"]),
            interval(row["low"], row["high"]),
            number(row["asks_per_100"], "%.0f"),
            number(row["mistakes_per_100"], "%.1f"),
            number(row["more_than_fitted"], "%+.2f"),
            interval(row["more_low"], row["more_high"]),
            "" if p is None else "<0.001" if p < 0.001 else "%.3f" % p]


_HEADINGS = ["Rule", "Cost per case", "95% interval", "Asks per 100",
             "Mistakes per 100", "More than fitted", "95% interval", "p"]


def _sizes(result, setting):
    row = next(r for r in result["table"] if r["setting"] == setting)
    return row["n"], row["groups"]


def markdown_comparison(result):
    """The comparison as a short report."""
    lines = ["# When should it act, and when should it ask?", "",
             "Cost per case; lower is better. " + _costs(result)]
    if result["max_asks_per_100"] is not None:
        lines[-1] += (" People can answer %g questions per 100 cases."
                      % result["max_asks_per_100"])
    for setting in result["settings"]:
        n, groups = _sizes(result, setting)
        place = ("" if not result["fit_settings"]
                 else ", fitted here" if setting in result["fit_settings"]
                 else ", new place")
        lines += ["", "## %s (%d decisions, %d groups%s)"
                  % (setting, n, groups, place), "",
                  "| " + " | ".join(_HEADINGS) + " |",
                  "|" + "---|" * len(_HEADINGS)]
        lines += ["| " + " | ".join(_shown(row)) + " |"
                  for row in result["table"] if row["setting"] == setting]
    lines += ["", "p is Holm-corrected over the whole report. \"%s\" looks "
              "at the answers first: it is a floor, not a rule." % HINDSIGHT,
              "", "## Methods", "", result["methods"]]
    if result["warnings"]:
        lines += ["", "## Before you rely on this", ""]
        lines += ["- " + w["message"] for w in result["warnings"]]
    if result.get("prices_assumed"):
        lines += ["", "Illustrative prices were assumed: %s."
                  % ", ".join("%s=%g" % item for item in
                              sorted(result["prices_assumed"].items()))]
    return "\n".join(lines) + "\n"


def latex_comparison(result):
    """The table for a paper. Needs the booktabs package."""
    def safe(text):
        for mark in "\\&%$#_{}":
            text = str(text).replace(
                mark, "\\textbackslash " if mark == "\\" else "\\" + mark)
        return text.replace("<", "$<$")

    lines = ["% needs \\usepackage{booktabs}",
             "\\begin{tabular}{lrrrrrrr}", "\\toprule",
             " & ".join(safe(h) for h in _HEADINGS) + " \\\\"]
    for setting in result["settings"]:
        lines += ["\\midrule", "\\multicolumn{8}{l}{\\emph{%s ($n=%d$)}} \\\\"
                  % (safe(setting), _sizes(result, setting)[0])]
        lines += [" & ".join(safe(cell) for cell in _shown(row)) + " \\\\"
                  for row in result["table"] if row["setting"] == setting]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def chart_comparison(result):
    """Cost of each rule with its interval, one panel per setting (SVG)."""
    from html import escape

    left, width, line, top = 290, 420, 22, 34
    shown = [r for r in result["table"] if r["rule"] != "always_ask"]
    always = {r["setting"]: r["cost"] for r in result["table"]
              if r["rule"] == "always_ask"}
    ask = max(always.values())
    # Always acting can cost many times more than the rest and would
    # flatten them, so the axis stops at twice the cost of asking.
    limit = min(2 * ask, 1.05 * max([ask] + [r["high"] or r["cost"]
                                             for r in shown]))

    def x(value):
        return left + width * min(value, limit) / limit

    body, y = [], 10
    for setting in result["settings"]:
        part = [r for r in shown if r["setting"] == setting]
        bottom = y + top + line * len(part)
        body.append('<text x="10" y="%d" font-weight="bold">%s</text>'
                    % (y + 16, escape(str(setting))))
        body.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke='
                    '"#666" stroke-dasharray="4 3"/>'
                    % (x(always[setting]), y + top - 8, x(always[setting]),
                       bottom - 4))
        for i, row in enumerate(part):
            mid = y + top + line * i + 6
            body.append('<text x="%d" y="%d" text-anchor="end">%s</text>'
                        % (left - 10, mid + 4, escape(row["label"])))
            if row["cost"] > limit:
                body.append('<text x="%.1f" y="%d" text-anchor="end">%.2f '
                            '&#8594;</text>' % (x(limit), mid + 4,
                                                row["cost"]))
                continue
            if row["low"] is not None:
                body.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" '
                            'stroke="#333" stroke-width="1.5"/>'
                            % (x(row["low"]), mid, x(row["high"]), mid))
            fill = ("#111" if row["rule"] == "fitted" else
                    "#fff" if row["rule"] == "hindsight" else
                    "#06c" if row["rule"] in result["own_methods"] else
                    "#999")
            body.append('<circle cx="%.1f" cy="%d" r="4.5" fill="%s" '
                        'stroke="#111"/>' % (x(row["cost"]), mid, fill))
        y = bottom + 8
    for tick in range(5):
        value = limit * tick / 4
        body.append('<text x="%.1f" y="%d" text-anchor="middle">%.2f</text>'
                    % (x(value), y + 12, value))
    body.append('<text x="%.1f" y="%d" text-anchor="middle">Cost per case, '
                'in %s (dashed line: always ask)</text>'
                % (left + width / 2, y + 32, escape(result["unit"])))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'font-family="Helvetica, Arial, sans-serif" font-size="12">\n'
            '<rect width="100%%" height="100%%" fill="#fff"/>\n%s\n</svg>\n'
            % (left + width + 30, y + 44, "\n".join(body)))
