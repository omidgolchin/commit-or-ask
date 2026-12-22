"""Commit-or-ask gate.

A scoring system ranks candidates for each case. This layer sits between
that ranking and the decision to act on it: commit to the top candidate,
or ask (clarify / escalate / fall back) when the scores look unreliable.

The gate needs only the candidate scores. It does not need the model,
the features, or the rest of the stack that produced them.
"""

import bisect
import csv
import json
import math
import operator
import random
import warnings
from dataclasses import dataclass


SIGNALS = ("margin", "top1", "entropy")
# "scores": generic higher-is-better scores that are neither logits
# nor probabilities -- cosine similarities, retrieval scores, raw
# model scores. Margin/top1 are read on the raw scale (margin is
# the raw top1-top2 difference); see signals().
SCORE_TYPES = ("logits", "probabilities", "scores")

# Partial gold: gold entries may be a candidate index (known correct),
# None (unknown -- excluded from fitting/evaluation), or KNOWN_WRONG
# (the top candidate is known to be wrong but the correct one is not
# recorded). Known-wrong is enough wherever only top-choice
# correctness matters: threshold fitting, delta_L, AUROC, risk
# coverage, group and shift reports. It is not enough to say which
# candidate should have won, or to check for inverted scores.
KNOWN_WRONG = "wrong"


# -- validation helpers ----------------------------------------------------
#
# Prices, ratios and reliabilities must be finite numbers in range:
# a NaN cost ratio or an infinite price would otherwise sail through
# comparisons (every comparison with NaN is False) and produce a
# threshold that means nothing. Gold is normalised in one place so
# every entry point treats missing/integral/duck-typed gold the same.


def _is_missing(value):
    """None, blank string, or NaN-like (float NaN, pandas NaT/NA)."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if type(value).__name__ in ("NaTType", "NAType"):
        return True
    try:
        return bool(value != value)  # NaN is unequal to itself
    except Exception:
        return False


def _as_finite_float(value, name):
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        raise ValueError("%s must be a finite number, got %r"
                         % (name, value))
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a finite number, got %r"
                         % (name, value))
    if not math.isfinite(out):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return out


def _validate_cost_ratio(value, name="cost_ratio"):
    out = _as_finite_float(value, name)
    if out <= 0:
        raise ValueError("%s must be positive, got %r" % (name, value))
    return out


def _validate_price(value, name):
    out = _as_finite_float(value, name)
    if out < 0:
        raise ValueError("%s must be non-negative, got %r"
                         % (name, value))
    return out


def _validate_reliability(value, name="answer_reliability"):
    out = _as_finite_float(value, name)
    if not 0.0 <= out <= 1.0:
        raise ValueError("%s must be in [0, 1], got %r" % (name, value))
    return out


def _validate_signal(signal):
    if signal not in SIGNALS:
        raise ValueError("signal must be one of %s, got %r"
                         % (SIGNALS, signal))
    return signal


def _validate_score_type(score_type):
    if score_type not in SCORE_TYPES:
        raise ValueError("score_type must be one of %s, got %r"
                         % (SCORE_TYPES, score_type))
    return score_type


def _validate_n_boot(n_boot):
    """n_boot=0 means 'no bootstrap interval'; negative is an error."""
    if isinstance(n_boot, bool) or type(n_boot).__name__ == "bool_":
        raise ValueError("n_boot must be a non-negative integer")
    try:
        out = operator.index(n_boot)
    except TypeError:
        as_float = _as_finite_float(n_boot, "n_boot")
        if as_float != int(as_float):
            raise ValueError("n_boot must be a non-negative integer")
        out = int(as_float)
    if out < 0:
        raise ValueError(
            "n_boot must be >= 0 (0 means no bootstrap interval), "
            "got %r" % (n_boot,))
    return out


def _validate_top_k(top_k):
    if top_k is None:
        return None
    if isinstance(top_k, bool) or type(top_k).__name__ == "bool_":
        raise ValueError("top_k must be a positive integer or None")
    try:
        out = operator.index(top_k)
    except TypeError:
        as_float = _as_finite_float(top_k, "top_k")
        if as_float != int(as_float):
            raise ValueError("top_k must be a positive integer or None")
        out = int(as_float)
    if out < 1:
        raise ValueError("top_k must be a positive integer or None")
    return out


def _validate_unit_interval(value, name):
    out = _as_finite_float(value, name)
    if not 0.0 <= out <= 1.0:
        raise ValueError("%s must be in [0, 1], got %r" % (name, value))
    return out


def _normalise_gold(gold, n_candidates=None):
    """Gold -> candidate index, None (unknown), or KNOWN_WRONG.

    Missing values (None, blank, NaN) are unknown, never silently
    wrong. Integral floats (1.0, as pandas produces) and duck-typed
    integers (numpy int64 etc., via __index__) are accepted as
    indices. Anything else -- a label string where an index belongs,
    a non-integral float, a bool, an out-of-range index -- is an
    error, because guessing would corrupt every downstream number.
    """
    if _is_missing(gold):
        return None
    if isinstance(gold, str):
        if gold in (KNOWN_WRONG, "!wrong"):
            return KNOWN_WRONG
        raise ValueError(
            "gold must be a candidate index, None (unknown) or "
            "'wrong' (known-wrong), got %r; map labels to indices "
            "first (the adapters do this)" % (gold,))
    if isinstance(gold, bool) or type(gold).__name__ == "bool_":
        raise ValueError("gold must be a candidate index, None or "
                         "'wrong', got %r" % (gold,))
    try:
        index = operator.index(gold)
    except TypeError:
        as_float = _as_finite_float(gold, "gold")
        if as_float != int(as_float):
            raise ValueError(
                "gold index must be a whole number, got %r" % (gold,))
        index = int(as_float)
    if index < 0 or (n_candidates is not None
                     and index >= n_candidates):
        raise ValueError(
            "gold index %d out of range for %s candidates"
            % (index, n_candidates if n_candidates is not None
               else "the"))
    return index


def _is_sequence(value):
    return (hasattr(value, "__len__") and hasattr(value, "__getitem__")
            and not isinstance(value, (str, bytes)))


def _normalise_labels(labels, cases):
    """Labels -> one label list (or None) per case.

    Two shapes are accepted everywhere labels are taken, because
    both are natural and confusing them was the commonest friction
    in real-data use:

    - flat shared labels: ["a", "b", "c"] -- one label per
      candidate, broadcast to every case (fixed-label
      classification; the Gate.decide/wrap_predict shape);
    - per-case labels: [["a", "b"], ["x", "y", "z"], ...] -- one
      label list per case (top-k logs, varying candidates; the
      adapter shape). An entry may be None (no labels that case).

    A list of scalars is flat; a list of lists/None is per-case.
    Anything else, or a length that fits neither shape, is an
    error naming both shapes.
    """
    cases = list(cases)
    n = len(cases)
    if labels is None:
        return [None] * n
    if isinstance(labels, (str, bytes)):
        raise ValueError(
            "labels must be a flat shared list (one label per "
            "candidate, e.g. ['a', 'b'], broadcast to every case) "
            "or per-case labels (one label list per case, e.g. "
            "[['a', 'b'], ['a', 'b']]); got a single string %r"
            % (labels,))
    labels = list(labels.tolist()) if hasattr(labels, "tolist") \
        else list(labels)
    if not labels:
        raise ValueError(
            "labels is empty; pass a flat shared list (one label "
            "per candidate) or per-case labels (one list per "
            "case), or labels=None")
    per_case = all(entry is None or _is_sequence(entry)
                   for entry in labels)
    if per_case and (any(entry is not None for entry in labels)
                     or len(labels) == n):
        if len(labels) != n:
            raise ValueError(
                "labels must align with cases: per-case labels "
                "need one label list per case (%d lists for %d "
                "cases), or pass a flat shared list (one label "
                "per candidate, broadcast to every case)"
                % (len(labels), n))
        out = []
        for i, (entry, scores) in enumerate(zip(labels, cases)):
            if entry is None:
                out.append(None)
                continue
            entry = (list(entry.tolist())
                     if hasattr(entry, "tolist") else list(entry))
            if len(entry) != len(list(scores)):
                raise ValueError(
                    "labels for case %d must align with scores "
                    "(%d labels, %d scores); labels may also be "
                    "a flat shared list (one per candidate, "
                    "broadcast to every case)"
                    % (i, len(entry), len(list(scores))))
            out.append(entry)
        return out
    if any(_is_sequence(entry) for entry in labels):
        raise ValueError(
            "labels mixes flat labels and per-case label lists; "
            "pass either a flat shared list (one label per "
            "candidate, broadcast to every case) or per-case "
            "labels (one label list per case)")
    # Flat shared labels: must fit every case's candidate count.
    counts = sorted(set(len(list(c)) for c in cases)) if cases else []
    if counts != [len(labels)]:
        raise ValueError(
            "labels must align with cases: a flat shared label "
            "list needs one label per candidate (%d labels, but "
            "cases have %s candidates), or pass per-case labels "
            "(one label list per case, %d lists)"
            % (len(labels),
               "/".join(str(c) for c in counts) or "no", n))
    return [list(labels) for _ in range(n)]


def _format_number(value, peers=()):
    """Shortest honest rendering: distinct values stay distinct.

    Fixed 3-decimal rendering made real cuts 0.00079 and 0.00145
    both print "0.001" (and saturated thresholds 0.9995/0.9996
    both "1.000"), so a printed threshold could not be reused or
    compared. Start at 6 significant digits and add digits only
    while distinct peer values would render identically.
    """
    if value is None:
        return "n/a"
    if value == float("inf"):
        return "inf (always ask)"
    if value == float("-inf"):
        return "-inf"
    distinct = sorted(set(v for v in peers
                          if v is not None
                          and v not in (float("inf"),
                                        float("-inf"))))
    if value not in distinct:
        distinct.append(value)
    for digits in (6, 8, 10, 12, 15):
        rendered = ["%.*g" % (digits, v) for v in distinct]
        if len(set(rendered)) == len(distinct):
            return "%.*g" % (digits, value)
    return repr(value)


class AdapterResult(tuple):
    """(cases, gold, labels, groups) plus .case_ids.

    Every adapter (and read_logged_scores) returns this. It is a
    plain 4-tuple for unpacking -- ``cases, gold, labels, groups
    = read_logged_scores(path)`` keeps working -- and carries the
    case identity the source had as ``.case_ids`` (one per case,
    None where the source had none), so review queues and exports
    can be joined back to source cases instead of row order.
    ``.cases``/``.gold``/``.labels``/``.groups`` mirror the tuple.
    """

    def __new__(cls, cases, gold, labels, groups, case_ids=None):
        self = super().__new__(cls, (cases, gold, labels, groups))
        self.cases = cases
        self.gold = gold
        self.labels = labels
        self.groups = groups
        self.case_ids = (list(case_ids) if case_ids is not None
                         else [None] * len(cases))
        return self


def _check_aligned(*named_lists):
    """(name, list) pairs must be non-empty and the same length."""
    lengths = {name: len(values) for name, values in named_lists}
    if len(set(lengths.values())) != 1 or 0 in lengths.values():
        raise ValueError(
            "%s must be non-empty and aligned (lengths: %s)"
            % (" and ".join(name for name, _ in named_lists),
               ", ".join("%s=%d" % item for item in lengths.items())))


def _as_list(scores):
    # Accept lists, tuples, and numpy arrays without importing numpy.
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    values = []
    append = values.append
    isfinite = math.isfinite
    for score in scores:
        if isinstance(score, bool) or type(score).__name__ == "bool_":
            raise ValueError("scores must be numbers, got %r"
                             % (score,))
        value = float(score)
        if not isfinite(value):
            raise ValueError("scores must be finite numbers")
        append(value)
    if len(values) < 2:
        raise ValueError("need at least two candidate scores per case")
    return values


def to_probabilities(scores, score_type="logits"):
    """Turn raw candidate scores into probabilities that sum to 1.

    score_type="logits": softmax.
    score_type="probabilities": clip at zero and renormalise.
    Note the renormalisation: probabilities that sum to less than 1
    (e.g. a truncated top-k list) are scaled up, which inflates
    margin/top1 relative to the full distribution. check_scores
    warns about this; see its top_k argument.
    score_type="scores" (generic similarities/raw scores): softmax
    as a normalisation convenience only -- these are not calibrated
    probabilities. The margin/top1 signals do not use them (they
    read the raw scale; see signals()).
    """
    _validate_score_type(score_type)
    values = _as_list(scores)
    if score_type == "probabilities":
        clipped = [max(v, 0.0) for v in values]
        total = sum(clipped)
        if total <= 0:
            raise ValueError("probabilities must have a positive sum")
        return [v / total for v in clipped]
    top = max(values)
    weights = [math.exp(v - top) for v in values]
    total = sum(weights)
    return [w / total for w in weights]


def signals(scores, score_type="logits"):
    """Uncertainty signals for one case, plus the top candidate.

    margin:  p(top1) - p(top2). Large means a clear winner.
    top1:    p(top1).
    entropy: normalised entropy of the distribution, 0 to 1.
             Large means the scores are spread out (unsure).

    score_type="scores" (cosine similarities, retrieval scores,
    any higher-is-better raw score that is neither logits nor
    probabilities): margin is the raw top1-top2 difference and
    top1 the raw top score, in the scores' own units -- no
    softmax squash, so a cosine gap of 0.02 stays 0.02 and the
    fitted threshold is legible in those units. Entropy still
    needs a distribution, so it is computed from the softmax of
    the raw scores and is scale-sensitive; prefer margin/top1
    for raw scores. check_scores does not warn that [0, 1]
    similarities "look like probabilities" under this type.
    """
    _validate_score_type(score_type)
    values = _as_list(scores)
    # Top two in one pass; ties keep the earliest index as choice
    # (matching a stable descending sort).
    choice = 0
    top_value = values[0]
    second_value = float("-inf")
    for i in range(1, len(values)):
        value = values[i]
        if value > top_value:
            second_value = top_value
            top_value = value
            choice = i
        elif value > second_value:
            second_value = value
    if score_type == "probabilities":
        clipped = [v if v > 0.0 else 0.0 for v in values]
        total = sum(clipped)
        if total <= 0:
            raise ValueError("probabilities must have a positive sum")
        probs = [v / total for v in clipped]
        entropy = -sum(p * math.log(p) for p in probs if p > 0)
        entropy /= math.log(len(values))
        # Choice/runner-up by clipped probability: same top as raw
        # unless clipping ties negatives at zero.
        order = sorted(range(len(probs)), key=lambda i: probs[i],
                       reverse=True)
        return {
            "choice": order[0],
            "margin": probs[order[0]] - probs[order[1]],
            "top1": probs[order[0]],
            "entropy": entropy,
        }
    # Softmax entropy without a log per candidate:
    # H = log(total) - sum(p_i * (v_i - top)), p from weights.
    weights = [math.exp(v - top_value) for v in values]
    total = sum(weights)
    weighted_gap = sum(w * (v - top_value)
                       for w, v in zip(weights, values)) / total
    entropy = (math.log(total) - weighted_gap) \
        / math.log(len(values))
    if score_type == "scores":
        return {
            "choice": choice,
            "margin": top_value - second_value,
            "top1": top_value,
            "entropy": entropy,
        }
    top1 = 1.0 / total
    top2 = math.exp(second_value - top_value) / total
    return {
        "choice": choice,
        "margin": top1 - top2,
        "top1": top1,
        "entropy": entropy,
    }


def _confidence_from_signals(sig, signal):
    if signal == "margin":
        return sig["margin"]
    if signal == "top1":
        return sig["top1"]
    return 1.0 - sig["entropy"]  # signal validated by callers


def confidence(scores, signal="margin", score_type="logits"):
    """One number where larger always means 'safer to commit'."""
    _validate_signal(signal)
    return _confidence_from_signals(signals(scores, score_type), signal)


@dataclass
class Decision:
    """Result of Gate.decide: action, top choice, confidence, threshold."""
    action: str        # "commit" or "ask"
    choice: int        # index of the top candidate
    confidence: float  # value of the gate signal for this case
    threshold: float   # threshold it was compared against
    label: object = None  # candidate label, if labels were passed


class Gate:
    """A threshold on one uncertainty signal, priced by decision loss.

    Loss is counted in units of one ask. Asking costs 1. Committing to a
    wrong candidate costs cost_ratio. Committing correctly costs 0.
    So cost_ratio=20 says: one wrong commit is as bad as twenty asks.

    Answer-reliability model (used consistently by fit, evaluate,
    compare_signals, ShadowGate and the sequential module): with
    probability answer_reliability an ask resolves the case; with
    probability 1 - p it does not and the wrong-commit cost applies
    anyway, so every ask is charged 1 + (1 - p) * cost_ratio in
    expectation -- including asks where the top pick was correct.
    That models an unresolved answer leaving the case wrong (wrong
    answer acted on, or ignored), not a fallback to the top pick.
    If your system falls back to its top pick when an answer is
    unusable, this overstates the cost of asking on correct-top
    cases; treat the resulting delta_L as conservative.

    Fit the threshold on a calibration split, then evaluate on a test
    split the threshold never saw. The API helps with that discipline
    -- evaluate() refuses cost ratios the gate was not fitted for --
    but it cannot enforce it: nothing stops fit() being called on
    test data. The split is the caller's responsibility.

    top_k: set when candidate lists are truncated to the top k
    (only the k best candidates logged). Truncation distorts every
    signal here, because probabilities are renormalised over the
    logged subset: margin and top1 are inflated, entropy understates
    uncertainty. fit() warns when top_k is set so the distortion is
    stated, not silent; thresholds fitted on truncated lists are
    only comparable to other truncated lists at the same k.

    Changing signal, cost_ratio, score_type, answer_reliability or
    top_k after fit() invalidates the fitted thresholds (they were
    fitted under the old settings); call fit() again. Invalid values
    are rejected on assignment, not just in the constructor.
    """

    _INVALIDATING = ("signal", "cost_ratio", "score_type",
                     "answer_reliability", "top_k")

    def __init__(self, signal="margin", cost_ratio=20.0,
                 score_type="logits", answer_reliability=1.0,
                 top_k=None):
        self.thresholds = {}   # cost_ratio -> threshold, set by fit()
        self.threshold = None  # threshold for the primary cost_ratio
        # Budget/target thresholds fitted alongside the priced ones,
        # keyed by name, e.g. "ask_budget=0.1". See fit().
        self.named_thresholds = {}
        self.threshold_info = {}  # name -> what it achieved on calibration
        self.warnings = []        # score sanity warnings from fit()
        self.fit_info = {}        # gold counts from the last fit()
        self.signal = signal
        self.cost_ratio = cost_ratio
        self.score_type = score_type
        # Probability that asking actually resolves the case; see the
        # class docstring for the exact loss model.
        self.answer_reliability = answer_reliability
        self.top_k = top_k

    def __setattr__(self, name, value):
        if name in self._INVALIDATING:
            if name == "signal":
                value = _validate_signal(value)
            elif name == "cost_ratio":
                value = _validate_cost_ratio(value)
            elif name == "score_type":
                value = _validate_score_type(value)
            elif name == "answer_reliability":
                value = _validate_reliability(value)
            elif name == "top_k":
                value = _validate_top_k(value)
            sentinel = object()
            old = self.__dict__.get(name, sentinel)
            super().__setattr__(name, value)
            if old is not sentinel and old != value and self.thresholds:
                self._clear_fitted()
        else:
            super().__setattr__(name, value)

    def _clear_fitted(self):
        self.thresholds = {}
        self.threshold = None
        self.named_thresholds = {}
        self.threshold_info = {}
        self.fit_info = {}

    # -- calibration ----------------------------------------------------

    def fit(self, cases, gold, cost_ratios=None, ask_budget=None,
            selective_risk_ceiling=None, wrong_commit_ceiling=None,
            top_k=None):
        """Pick thresholds on calibration cases. Three doors in:

        price:  cost_ratios grid (primary cost_ratio always included);
                threshold minimises expected loss at that price.
        budget: ask_budget=0.10 fits the threshold that asks on at
                most 10% of calibration cases and otherwise commits
                as safely as possible within that budget.
        target: selective_risk_ceiling=0.01 (errors among committed)
                or wrong_commit_ceiling=0.01 (wrong commits among all
                cases) fits the threshold that asks as little as
                possible while meeting the ceiling on calibration.

        The doors combine freely in one fit; budget/target thresholds
        are priced (in threshold_info and evaluate) at the primary
        cost_ratio, but their threshold values come from the budget/
        ceiling, not from minimising loss at that price.

        Budget/target thresholds are stored in named_thresholds under
        names formatted with %g: "ask_budget=0.1" for ask_budget=0.10,
        "selective_risk<=0.01", "wrong_commit<=0.01". Pass the name
        to decide(threshold_name=...) or evaluate(threshold_names=
        [...]). threshold_info[name] reports what the threshold
        achieved on calibration (achieved_ask_rate,
        achieved_selective_risk, achieved_wrong_commit_rate), the
        target it was fitted to, whether the constraint was met on
        calibration (feasible), and whether only always-asking meets
        it (only_always_ask, threshold inf). Priced thresholds get
        threshold_info entries too, keyed "cost_ratio=20" etc.
        A door that degenerates on calibration -- asks on every
        case (ask_rate 1: at this price asking everything is
        cheapest, so delta_L would just price always-asking, not
        evidence the signal works) or on none -- is flagged there
        (always_ask/always_commit/degeneracy) and warned about at
        fit time; the budget door is usually the deployable one
        when the priced door always asks.

        Ties: cases sharing the threshold confidence all commit
        (ask is confidence < threshold), so a budget can be
        undershot -- sometimes by a lot when many cases tie, e.g.
        constant scores. achieved_ask_rate is the number to read,
        not the requested budget.

        cases: one score list per case. gold: correct index per case
        (integral floats and numpy integers accepted), None/NaN for
        unknown (excluded), or KNOWN_WRONG ("wrong") when only the
        top pick's wrongness is recorded. Out-of-range or label-string
        gold is an error.

        Refit replaces all thresholds: thresholds from a previous
        fit (including named ones not refitted this time) are
        cleared first, and a failed fit leaves the gate unfitted
        rather than serving stale thresholds. top_k, if passed,
        overrides the constructor value and is stored on the gate.
        """
        self._clear_fitted()
        self.warnings = []
        if top_k is not None:
            self.top_k = top_k
        cases = list(cases)
        gold = list(gold)
        _check_aligned(("cases", cases), ("gold", gold))
        ratios = {_validate_cost_ratio(r, "cost_ratios entry")
                  for r in (cost_ratios or [])}
        ratios.add(self.cost_ratio)
        if ask_budget is not None:
            ask_budget = _validate_unit_interval(ask_budget,
                                                 "ask_budget")
        if selective_risk_ceiling is not None:
            selective_risk_ceiling = _validate_unit_interval(
                selective_risk_ceiling, "selective_risk_ceiling")
        if wrong_commit_ceiling is not None:
            wrong_commit_ceiling = _validate_unit_interval(
                wrong_commit_ceiling, "wrong_commit_ceiling")
        self.warnings = check_scores(cases, gold, self.score_type,
                                     self.signal, top_k=self.top_k)
        for note in self.warnings:
            warnings.warn(note["message"], UserWarning, stacklevel=2)
        all_rows = [self._row(scores, g) for scores, g in zip(cases, gold)]
        rows = _known_rows(all_rows, "calibration cases")
        self.fit_info = {
            "n": len(cases),
            "n_known": len(rows),
            "n_unknown_excluded": len(cases) - len(rows),
            "n_known_wrong": sum(
                1 for g in gold
                if isinstance(g, str) and g in (KNOWN_WRONG, "!wrong")),
            "signal": self.signal,
            "score_type": self.score_type,
            "cost_ratio": self.cost_ratio,
            "answer_reliability": self.answer_reliability,
            "top_k": self.top_k,
        }
        error_rate = sum(1 for _, c in rows if not c) / len(rows)
        for ratio in sorted(ratios):
            threshold = self._best_threshold(rows, ratio)
            self.thresholds[ratio] = threshold
            info = _summarise(rows, threshold, ratio, error_rate,
                              self.answer_reliability)
            info.update({
                "kind": "price",
                "cost_ratio": ratio,
                "target": None,
                "only_always_ask": threshold == float("inf"),
                "achieved_ask_rate": info["ask_rate"],
                "achieved_selective_risk": info["selective_risk"],
                "achieved_wrong_commit_rate":
                    info["wrong_commit_rate"],
                "priced_at_cost_ratio": ratio,
            })
            _add_degeneracy(info, "cost ratio %g" % ratio,
                            "calibration")
            self.threshold_info["cost_ratio=%g" % ratio] = info
            if info["degeneracy"]:
                note = {
                    "level": "warning",
                    "code": ("priced_threshold_always_ask"
                             if info["always_ask"] else
                             "priced_threshold_always_commit"),
                    "message": info["degeneracy"],
                }
                self.warnings.append(note)
                warnings.warn(note["message"], UserWarning,
                              stacklevel=2)
        self.threshold = self.thresholds[self.cost_ratio]
        if ask_budget is not None:
            self._fit_named(rows, "ask_budget=%g" % ask_budget,
                            _budget_threshold(rows, ask_budget),
                            "ask_budget", ask_budget)
        if selective_risk_ceiling is not None:
            name = "selective_risk<=%g" % selective_risk_ceiling
            self._fit_named(rows, name, _ceiling_threshold(
                rows, selective_risk_ceiling, "selective_risk"),
                "selective_risk_ceiling", selective_risk_ceiling)
        if wrong_commit_ceiling is not None:
            name = "wrong_commit<=%g" % wrong_commit_ceiling
            self._fit_named(rows, name, _ceiling_threshold(
                rows, wrong_commit_ceiling, "wrong_commit_rate"),
                "wrong_commit_ceiling", wrong_commit_ceiling)
        return self

    def _fit_named(self, rows, name, threshold, kind, target):
        self.named_thresholds[name] = threshold
        error_rate = sum(1 for _, c in rows if not c) / len(rows)
        info = _summarise(rows, threshold, self.cost_ratio, error_rate,
                          self.answer_reliability)
        if kind == "ask_budget":
            feasible = info["ask_rate"] <= target + 1e-12
        elif kind == "selective_risk_ceiling":
            feasible = (info["selective_risk"] is None
                        or info["selective_risk"] <= target + 1e-12)
        else:
            feasible = info["wrong_commit_rate"] <= target + 1e-12
        info.update({
            "kind": kind,
            "target": target,
            "feasible": feasible,
            "only_always_ask": threshold == float("inf"),
            "achieved_ask_rate": info["ask_rate"],
            "achieved_selective_risk": info["selective_risk"],
            "achieved_wrong_commit_rate": info["wrong_commit_rate"],
            "priced_at_cost_ratio": self.cost_ratio,
        })
        if kind == "ask_budget":
            # Positive when ties (or a coarse confidence grid) kept
            # the achieved ask rate below the requested budget.
            info["budget_undershoot"] = target - info["ask_rate"]
        _add_degeneracy(info, name, "calibration")
        self.threshold_info[name] = info

    def _row(self, scores, gold_index):
        values = _as_list(scores)
        sig = signals(values, self.score_type)
        conf = _confidence_from_signals(sig, self.signal)
        gold = _normalise_gold(gold_index, len(values))
        return conf, _correctness(sig["choice"], gold)

    def _best_threshold(self, rows, cost_ratio):
        return _best_threshold_rows(rows, cost_ratio,
                                    self.answer_reliability)

    # -- deciding --------------------------------------------------------

    def decide(self, scores, labels=None, cost_ratio=None,
               threshold_name=None):
        """Commit or ask for one case; returns a Decision.

        By default uses the priced threshold for cost_ratio (the
        primary one if omitted). Pass threshold_name instead to use
        a budget/target threshold fitted in fit(), e.g.
        threshold_name="ask_budget=0.1" (%g formatting; see fit).
        Passing both cost_ratio and threshold_name is an error: a
        named threshold already has its value, and cost_ratio would
        only price it in evaluation, not change the decision.
        """
        if threshold_name is not None and cost_ratio is not None:
            raise ValueError(
                "pass either cost_ratio or threshold_name, not both")
        if threshold_name is not None:
            if threshold_name not in self.named_thresholds:
                raise RuntimeError(
                    "gate has no threshold named %r; fit it first with "
                    "ask_budget / selective_risk_ceiling / "
                    "wrong_commit_ceiling (names use %%g formatting, "
                    "e.g. 'ask_budget=0.1'); fitted names: %s"
                    % (threshold_name,
                       sorted(self.named_thresholds) or "none"))
            threshold = self.named_thresholds[threshold_name]
        else:
            ratio = (self.cost_ratio if cost_ratio is None
                     else _validate_cost_ratio(cost_ratio))
            if ratio not in self.thresholds:
                raise RuntimeError(
                    "gate is not fitted for cost_ratio=%s; call fit() "
                    "first (thresholds come from calibration data, not "
                    "test data); fitted ratios: %s"
                    % (ratio, sorted(self.thresholds) or "none"))
            threshold = self.thresholds[ratio]
        values = _as_list(scores)
        if labels is not None and len(labels) != len(values):
            raise ValueError("labels must align with scores "
                             "(%d labels, %d scores)"
                             % (len(labels), len(values)))
        sig = signals(values, self.score_type)
        conf = _confidence_from_signals(sig, self.signal)
        action = "commit" if conf >= threshold else "ask"
        label = labels[sig["choice"]] if labels is not None else None
        return Decision(action, sig["choice"], conf, threshold, label)

    def decide_many(self, cases, labels=None, cost_ratio=None,
                    threshold_name=None):
        """Commit or ask for each case in cases; returns Decisions.

        labels: flat shared list (one per candidate, broadcast)
        or per-case label lists; Decision.label is filled either
        way.
        """
        cases = list(cases)
        per_case = _normalise_labels(labels, cases)
        return [self.decide(scores, labels=case_labels,
                            cost_ratio=cost_ratio,
                            threshold_name=threshold_name)
                for scores, case_labels in zip(cases, per_case)]

    def clarify(self, scores, labels=None):
        """The question to ask for this case: top two candidates."""
        return clarification_question(scores, labels, self.score_type)

    def flag(self, scores, labels=None, cost_ratio=None,
             threshold_name=None):
        """Flag-only mode: would this case ask? Change nothing.

        Same fitted threshold as decide(), returned as a flag dict
        (flag, confidence, threshold, choice, label, question) for
        logging/review pipelines that must not alter behaviour --
        shadow rollout, near-tie audits, review queues. The flag
        means "below the calibrated cut", nothing more; it is not
        an error probability.
        """
        decision = self.decide(scores, labels=labels,
                               cost_ratio=cost_ratio,
                               threshold_name=threshold_name)
        return {
            "flag": decision.action == "ask",
            "confidence": decision.confidence,
            "threshold": decision.threshold,
            "choice": decision.choice,
            "label": decision.label,
            "question": self.clarify(scores, labels)["question"],
            "flag_basis": "below the fitted gate threshold "
                          "(flag only; no action taken)",
        }


def _ask_loss(cost_ratio, answer_reliability=1.0):
    # Expected ask cost under the library's reliability model (see
    # Gate docstring): 1 for the question, plus with probability
    # 1 - p the wrong-commit cost anyway. Charged on every ask,
    # whether or not the top pick was correct.
    return 1.0 + (1.0 - answer_reliability) * cost_ratio


def _correctness(choice, gold_index):
    """True/False for known gold, None for unknown gold.

    Gold is normalised first (missing/NaN -> unknown, integral
    floats and duck-typed ints -> index); range checking against
    the candidate count happens where the scores are known.
    """
    gold = _normalise_gold(gold_index)
    if gold is None:
        return None
    if gold == KNOWN_WRONG:
        return False
    return choice == gold


def _known_rows(rows, what="cases"):
    known = [(conf, correct) for conf, correct in rows
             if correct is not None]
    if not known:
        raise ValueError(
            "no %s with known gold; unknown-gold cases cannot fit "
            "or evaluate a gate (known-wrong cases can)" % what)
    return known


def _mean_loss(rows, threshold, cost_ratio, answer_reliability=1.0):
    ask = _ask_loss(cost_ratio, answer_reliability)
    total = 0.0
    for conf, correct in rows:
        if conf < threshold:
            total += ask            # asked (maybe resolved)
        elif not correct:
            total += cost_ratio     # committed and wrong
    return total / len(rows)


def _sorted_groups(rows):
    """Rows grouped by confidence, ascending: [(conf, n, n_wrong)].

    Every threshold question here (best priced cut, budget cut,
    ceiling cut) is a prefix question over confidences sorted
    once: asked = cases below the cut, wrong commits = wrong
    cases at/above it. Sweeping the groups is O(n log n) total
    (the sort); rescanning all rows per candidate threshold was
    O(n^2) and dominated fit() at a few thousand cases.
    """
    groups = []
    for conf, correct in sorted(rows, key=lambda row: row[0]):
        if groups and groups[-1][0] == conf:
            groups[-1][1] += 1
            groups[-1][2] += 0 if correct else 1
        else:
            groups.append([conf, 1, 0 if correct else 1])
    return [(conf, count, wrong) for conf, count, wrong in groups]


def _best_threshold_rows(rows, cost_ratio, answer_reliability=1.0):
    """Loss-minimising threshold, O(n log n) prefix sweep.

    Candidates are every observed confidence (ask is conf <
    threshold, so a tied group commits together), just below the
    minimum (always commit) and inf (always ask). On ties the
    lower threshold wins: fewer asks for the same loss.
    """
    ask = _ask_loss(cost_ratio, answer_reliability)
    n = len(rows)
    groups = _sorted_groups(rows)
    wrong_committed = sum(wrong for _, _, wrong in groups)
    asked = 0
    # Candidate below the minimum: nobody asks.
    best_threshold = groups[0][0] - 1e-9
    best_loss = cost_ratio * wrong_committed / n
    for conf, count, wrong in groups:
        # Candidate conf: groups below conf ask, this group commits.
        loss = (ask * asked
                + cost_ratio * wrong_committed) / n
        if loss < best_loss - 1e-12:
            best_threshold, best_loss = conf, loss
        asked += count
        wrong_committed -= wrong
    # Candidate inf: everybody asks.
    if ask < best_loss - 1e-12:
        best_threshold = float("inf")
    return best_threshold


def _budget_threshold(rows, ask_budget):
    """Highest threshold whose calibration ask rate fits the budget.

    Higher threshold = more asks = fewer wrong commits, so within
    the budget take the most asking the budget allows. Ties caveat:
    asking is confidence < threshold, so a tied confidence group is
    either all asked or all committed; when the budget boundary
    falls inside a large tied group the achieved ask rate can fall
    well below the budget. threshold_info reports the achieved rate
    and the undershoot.
    """
    ask_budget = _validate_unit_interval(ask_budget, "ask_budget")
    n = len(rows)
    groups = _sorted_groups(rows)
    best = groups[0][0] - 1e-9
    asked = 0
    for conf, count, _wrong in groups:
        if asked / n <= ask_budget:
            best = conf
        asked += count
    if ask_budget >= 1.0:
        best = float("inf")
    return best


def _ceiling_threshold(rows, ceiling, metric):
    """Lowest threshold meeting the ceiling on calibration.

    Lowest = fewest asks. metric is "selective_risk" (errors among
    committed) or "wrong_commit_rate" (wrong commits among all).
    Always-ask (threshold inf) meets any ceiling trivially; if only
    that works, inf is returned and threshold_info shows ask_rate 1.
    """
    ceiling = _validate_unit_interval(ceiling, "ceiling")
    n = len(rows)
    groups = _sorted_groups(rows)
    committed = n
    wrong = sum(w for _, _, w in groups)

    def meets(committed_count, wrong_count):
        if metric == "selective_risk":
            value = (wrong_count / committed_count
                     if committed_count else 0.0)
        else:
            value = wrong_count / n
        return value <= ceiling

    if meets(committed, wrong):
        return groups[0][0] - 1e-9
    # Candidate states in ascending threshold order: below-min,
    # each distinct confidence, inf. State for candidate conf is
    # "groups below conf asked".
    for conf, count, group_wrong in groups:
        if meets(committed, wrong):
            return conf
        committed -= count
        wrong -= group_wrong
    return float("inf")


def _auroc_rows(rows):
    """Rank-based AUROC of confidence as an error detector.

    P(wrong case has lower confidence than a correct case), ties
    counting half -- the Mann-Whitney statistic from average
    ranks, O(n log n). The pairwise double loop this replaces
    was O(n_wrong * n_right) and made bootstrap AUROC intervals
    infeasible at a few thousand cases. Returns None when there
    are no wrong or no correct cases.
    """
    n_wrong = sum(1 for _, correct in rows if not correct)
    n_right = len(rows) - n_wrong
    if not n_wrong or not n_right:
        return None
    ordered = sorted(rows, key=lambda row: row[0])
    rank_sum_wrong = 0.0
    i = 0
    while i < len(ordered):
        j = i
        wrong_in_tie = 0
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            if not ordered[j][1]:
                wrong_in_tie += 1
            j += 1
        # Average 1-based rank of positions i..j-1.
        average_rank = (i + 1 + j) / 2.0
        rank_sum_wrong += wrong_in_tie * average_rank
        i = j
    return ((n_wrong * n_right
             + n_wrong * (n_wrong + 1) / 2.0 - rank_sum_wrong)
            / (n_wrong * n_right))


def _add_degeneracy(info, label, where):
    """Flag always-ask / always-commit doors on a summary dict."""
    info["always_ask"] = info["ask_rate"] >= 1.0
    info["always_commit"] = info["ask_rate"] <= 0.0
    if info["always_ask"]:
        info["degeneracy"] = (
            "%s asks on every %s case (ask rate 1.0): at this "
            "price asking everything is cheapest, so delta_L "
            "prices always-asking, not evidence the signal "
            "works. A budget door (ask_budget=...) or a lower "
            "cost ratio is usually the deployable version."
            % (label, where))
    elif info["always_commit"]:
        info["degeneracy"] = (
            "%s asks on no %s case (ask rate 0.0): the gate "
            "never acts, so delta_L is 0 by construction. A "
            "higher cost ratio or a budget door would make it "
            "ask somewhere." % (label, where))
    else:
        info["degeneracy"] = None
    return info


# -- evaluation ----------------------------------------------------------


def evaluate(gate, cases, gold, cost_ratios=None,
             groups=None, n_boot=1000, seed=0, answer_reliability=None,
             threshold_names=None,
             reliability_sensitivity=(1.0, 0.9, 0.8)):
    """Evaluate a fitted gate on held-out test cases.

    Primary estimand, per cost ratio:
        delta_L = expected loss with the gate
                  - expected loss always committing,
    with the threshold frozen from calibration. Negative is good:
    the gate saves that many asks' worth of loss per case.

    Also reported: always-ask loss, a random gate that asks at the same
    rate (the negative control -- if the signal carries no information,
    the gate should not beat it), wrong-commit rate, ask rate, coverage,
    selective risk (errors among committed cases), and bootstrap
    confidence intervals for delta_L. Pass groups (one group id per
    case) to resample whole groups instead of single cases, e.g. when
    several cases are paraphrases of one instruction.

    The bootstrap holds the threshold fixed, so intervals reflect test
    sampling noise, not calibration noise.

    answer_reliability overrides the gate's for the loss model (the
    threshold itself was fitted under the gate's value). Pass
    cost_ratios=None (default) evaluates the ratios the gate was
    fitted for. Pass threshold_names to also evaluate budget/target thresholds fitted
    in fit(); those rows appear under "by_threshold", priced at the
    gate's primary cost_ratio (stated on each row as
    priced_at_cost_ratio, with the budget/ceiling target it was
    fitted to). Every row also reports asks_per_100 and
    wrong_commits_per_100 -- the same rates in researcher units,
    plus the achieved ask_rate (read that, not the requested
    budget: ties can undershoot a budget, and test rates drift).

    n_boot=0 disables intervals (delta_L_ci is None); negative
    n_boot is an error. If groups contains a single distinct group
    among known-gold cases, whole-group resampling is degenerate,
    so the bootstrap falls back to single cases and the result's
    "bootstrap" entry flags single_group_fallback=True -- that
    interval understates cluster uncertainty.

    Every row flags degeneracy (always_ask / always_commit /
    degeneracy): a door asking on 100/100 test cases has a
    delta_L that prices always-asking, not signal quality.

    reliability_sensitivity: answer-reliability values at which
    the primary door's delta_L is re-priced (threshold held
    fixed, point estimates only, no interval), reported under
    "reliability_sensitivity". The headline delta_L is often
    dominated by the reliability assumption -- at reliability
    0.8 a saving can flip sign -- so the sensitivity rows ship
    by default; pass () or None to disable, or your own values.
    """
    cases = list(cases)
    gold = list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    if groups is not None:
        groups = list(groups)
        if len(groups) != len(cases):
            raise ValueError("groups must align with cases "
                             "(%d groups, %d cases)"
                             % (len(groups), len(cases)))
    n_boot = _validate_n_boot(n_boot)
    if cost_ratios is None:
        # Default: the ratios this gate was actually fitted for, so a
        # gate fitted at its single primary ratio evaluates cleanly.
        cost_ratios = sorted(gate.thresholds)
    ratios = [_validate_cost_ratio(r, "cost_ratios entry")
              for r in (cost_ratios or [])]
    if not ratios and not threshold_names:
        if not gate.thresholds and not gate.named_thresholds:
            raise RuntimeError("gate is not fitted; call fit() on "
                               "calibration data first")
        raise ValueError("pass at least one cost ratio or "
                         "threshold name to evaluate")
    reliability = (gate.answer_reliability if answer_reliability is None
                   else _validate_reliability(answer_reliability))
    all_rows = [gate._row(scores, g) for scores, g in zip(cases, gold)]
    rows = _known_rows(all_rows, "test cases")
    if groups is not None:
        groups = [g for g, (_, correct) in zip(groups, all_rows)
                  if correct is not None]
    error_rate = sum(1 for _, correct in rows if not correct) / len(rows)
    n_groups = len(set(groups)) if groups is not None else None
    # One group cannot be resampled whole (degenerate interval), so
    # the bootstrap falls back to single cases; flag it in the
    # result rather than letting the interval look clustered.
    single_group_fallback = groups is not None and n_groups < 2

    results = {}
    bootstrap_jobs = []  # (summary, threshold, ratio)
    for ratio in ratios:
        if ratio not in gate.thresholds:
            raise RuntimeError(
                "gate is not fitted for cost_ratio=%s; fit it on "
                "calibration data with that ratio in the grid; "
                "fitted ratios: %s"
                % (ratio, sorted(gate.thresholds) or "none"))
        threshold = gate.thresholds[ratio]
        summary = _summarise(rows, threshold, ratio, error_rate,
                             reliability)
        _add_degeneracy(summary, "cost ratio %g" % ratio, "test")
        bootstrap_jobs.append((summary, threshold, ratio))
        results[ratio] = summary

    by_threshold = {}
    for name in threshold_names or []:
        if name not in gate.named_thresholds:
            raise RuntimeError(
                "gate has no threshold named %r; fit it first; "
                "fitted names: %s"
                % (name, sorted(gate.named_thresholds) or "none"))
        threshold = gate.named_thresholds[name]
        summary = _summarise(rows, threshold, gate.cost_ratio,
                             error_rate, reliability)
        _add_degeneracy(summary, name, "test")
        bootstrap_jobs.append((summary, threshold,
                               gate.cost_ratio))
        # Budget/target rows are priced at the primary cost ratio;
        # say so on the row, not just in this docstring.
        summary["priced_at_cost_ratio"] = gate.cost_ratio
        info = gate.threshold_info.get(name, {})
        summary["target_kind"] = info.get("kind")
        summary["target"] = info.get("target")
        by_threshold[name] = summary

    # All rows share one bootstrap draw sequence (they always
    # did: same seed per row), drawn once in blocks instead of
    # once per row -- drawing dominated evaluate() at scale.
    cis = _bootstrap_deltas(rows, bootstrap_jobs, groups, n_boot,
                            seed, reliability)
    for (summary, _threshold, _ratio), ci in zip(bootstrap_jobs,
                                                 cis):
        summary["delta_L_ci"] = ci

    sensitivity = []
    if reliability_sensitivity:
        seen = []
        for value in reliability_sensitivity:
            value = _validate_reliability(
                value, "reliability_sensitivity entry")
            if value not in seen:
                seen.append(value)
        primary_threshold = gate.thresholds.get(gate.cost_ratio)
        if primary_threshold is not None:
            for value in seen:
                row = _summarise(rows, primary_threshold,
                                 gate.cost_ratio, error_rate, value)
                sensitivity.append({
                    "answer_reliability": value,
                    "cost_ratio": gate.cost_ratio,
                    "threshold": primary_threshold,
                    "delta_L": row["delta_L"],
                    "gate_loss": row["gate_loss"],
                    "always_commit_loss":
                        row["always_commit_loss"],
                    "ask_rate": row["ask_rate"],
                    "asks_per_100": row["asks_per_100"],
                    "wrong_commits_per_100":
                        row["wrong_commits_per_100"],
                })

    return {
        "n": len(rows),
        "n_total": len(cases),
        "n_unknown_excluded": len(cases) - len(rows),
        "n_known_wrong": sum(
            1 for g in gold
            if isinstance(g, str) and g in (KNOWN_WRONG, "!wrong")),
        "error_rate_always_commit": error_rate,
        "auroc": _auroc_rows(rows),
        "answer_reliability": reliability,
        "signal": gate.signal,
        "score_type": gate.score_type,
        "primary_cost_ratio": gate.cost_ratio,
        "top_k": gate.top_k,
        "bootstrap": {
            "n_boot": n_boot,
            "unit": ("group" if groups is not None
                     and not single_group_fallback else "case"),
            "n_groups": n_groups,
            "single_group_fallback": single_group_fallback,
        },
        "by_cost_ratio": results,
        "by_threshold": by_threshold,
        "reliability_sensitivity": sensitivity,
    }

def _summarise(rows, threshold, cost_ratio, error_rate,
               answer_reliability=1.0):
    n = len(rows)
    ask_loss = _ask_loss(cost_ratio, answer_reliability)
    asked = 0
    wrong_commits = 0
    total_loss = 0.0
    for conf, correct in rows:
        if conf < threshold:
            asked += 1
            total_loss += ask_loss
        elif not correct:
            wrong_commits += 1
            total_loss += cost_ratio
    committed = n - asked
    gate_loss = total_loss / n
    always_commit = cost_ratio * error_rate
    ask_rate = asked / n
    # Random gate: asks independently at the same rate, so it dodges
    # errors only in proportion to how often it asks.
    random_gate = ask_rate * ask_loss + (1 - ask_rate) * always_commit
    return {
        "threshold": threshold,
        "gate_loss": gate_loss,
        "always_commit_loss": always_commit,
        "always_ask_loss": ask_loss,
        "random_gate_loss": random_gate,
        "delta_L": gate_loss - always_commit,
        "ask_rate": ask_rate,
        "asks_per_100": 100.0 * ask_rate,
        "coverage": committed / n,
        "wrong_commit_rate": wrong_commits / n,
        "wrong_commits_per_100": 100.0 * wrong_commits / n,
        "selective_risk": (wrong_commits / committed) if committed else None,
    }


def _bootstrap_units(rows, groups):
    # Resampling units: whole groups when there are at least two.
    # A single group resampled whole gives identical samples and a
    # degenerate interval, so fall back to single cases (the
    # interval then understates cluster uncertainty; with one
    # group there is no way to estimate it from this data).
    if groups is None:
        return [[i] for i in range(len(rows))]
    by_group = {}
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    if len(by_group) < 2:
        return [[i] for i in range(len(rows))]
    return list(by_group.values())


def _case_deltas(rows, threshold, cost_ratio, answer_reliability):
    """Per-case delta_L contribution: gate loss - always-commit."""
    ask = _ask_loss(cost_ratio, answer_reliability)
    out = []
    for conf, correct in rows:
        gate = ask if conf < threshold else (
            0.0 if correct else cost_ratio)
        always = 0.0 if correct else cost_ratio
        out.append(gate - always)
    return out


def _bootstrap_mean_ci_from_units(unit_sums, unit_counts, n_boot,
                                  seed):
    """Percentile CI for a mean, resampling whole units.

    unit_sums/unit_counts are per-unit aggregates (a unit is one
    case, or one whole group). Aggregating once makes each
    resample O(n_units) with no per-case rebuilding -- the old
    code rebuilt the resampled row list and rescanned it several
    times per resample, which dominated evaluate() at scale.
    All resamples are drawn in one choices() call and chunked:
    same random sequence as drawing per resample, far less
    per-call overhead (random.choices is the hot spot at
    n_boot=1000, n in the thousands).
    """
    rng = random.Random(seed)
    n_units = len(unit_sums)
    if all(count == 1 for count in unit_counts):
        draws = rng.choices(unit_sums, k=n_units * n_boot)
        means = [sum(draws[start:start + n_units]) / n_units
                 for start in range(0, len(draws), n_units)]
    else:
        indices = rng.choices(range(n_units),
                              k=n_units * n_boot)
        sum_of = unit_sums.__getitem__
        count_of = unit_counts.__getitem__
        means = []
        for start in range(0, len(indices), n_units):
            chunk = indices[start:start + n_units]
            means.append(sum(map(sum_of, chunk))
                         / sum(map(count_of, chunk)))
    means.sort()
    return (means[int(0.025 * n_boot)],
            means[min(n_boot - 1, int(0.975 * n_boot))])


def _unit_aggregates(values, groups):
    if groups is None:
        return list(values), [1] * len(values)
    by_group = {}
    for value, group in zip(values, groups):
        total, count = by_group.get(group, (0.0, 0))
        by_group[group] = (total + value, count + 1)
    if len(by_group) < 2:
        return list(values), [1] * len(values)
    sums = [total for total, _ in by_group.values()]
    counts = [count for _, count in by_group.values()]
    return sums, counts


def _bootstrap_delta(rows, threshold, cost_ratio, groups, n_boot, seed,
                     answer_reliability=1.0):
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0:
        return None
    deltas = _case_deltas(rows, threshold, cost_ratio,
                          answer_reliability)
    sums, counts = _unit_aggregates(deltas, groups)
    return _bootstrap_mean_ci_from_units(sums, counts, n_boot, seed)


def _bootstrap_deltas(rows, jobs, groups, n_boot, seed,
                      answer_reliability=1.0):
    """delta_L CIs for several (summary, threshold, ratio) jobs.

    One shared resample-index sequence for every job (identical
    to bootstrapping each job separately with the same seed),
    drawn in blocks so memory stays bounded. Returns a list of
    CIs aligned with jobs; [None] * len(jobs) when n_boot=0.
    """
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0 or not jobs:
        return [None] * len(jobs)
    aggregates = []
    counts = None
    for _summary, threshold, ratio in jobs:
        deltas = _case_deltas(rows, threshold, ratio,
                              answer_reliability)
        sums, job_counts = _unit_aggregates(deltas, groups)
        aggregates.append(sums)
        counts = job_counts
    n_units = len(counts)
    case_units = all(count == 1 for count in counts)
    means = [[] for _ in jobs]
    rng = random.Random(seed)
    block = max(1, 200000 // n_units)
    done = 0
    while done < n_boot:
        take = min(block, n_boot - done)
        indices = rng.choices(range(n_units), k=n_units * take)
        chunks = [indices[start:start + n_units]
                  for start in range(0, len(indices), n_units)]
        if case_units:
            denominators = [n_units] * take
        else:
            count_of = counts.__getitem__
            denominators = [sum(map(count_of, chunk))
                            for chunk in chunks]
        for job_index, sums in enumerate(aggregates):
            sum_of = sums.__getitem__
            job_means = means[job_index]
            for chunk, denominator in zip(chunks, denominators):
                job_means.append(sum(map(sum_of, chunk))
                                 / denominator)
        done += take
    cis = []
    for job_means in means:
        job_means.sort()
        cis.append((job_means[int(0.025 * n_boot)],
                    job_means[min(n_boot - 1,
                                  int(0.975 * n_boot))]))
    return cis


def risk_coverage(gate, cases, gold):
    """Selective risk at every coverage level, most confident first.

    Returns a list of dicts sorted by coverage. This is the curve the
    gate moves along; the fitted threshold picks one point on it.
    """
    cases, gold = list(cases), list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    rows = _known_rows(
        [gate._row(scores, g) for scores, g in zip(cases, gold)])
    rows.sort(key=lambda row: row[0], reverse=True)
    curve = []
    errors = 0
    for i, (_, correct) in enumerate(rows, start=1):
        if not correct:
            errors += 1
        curve.append({
            "coverage": i / len(rows),
            "selective_risk": errors / i,
            "committed": i,
            "errors": errors,
        })
    return curve


def auroc(gate, cases, gold):
    """Does low confidence predict a wrong top candidate?

    AUROC of the signal as an error detector: the probability that a
    randomly chosen wrong case has lower confidence than a randomly
    chosen correct case (ties count half). 0.5 is chance. Returns
    None when there are no errors or no correct cases to compare.
    Rank-based (Mann-Whitney), O(n log n).
    """
    cases, gold = list(cases), list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    rows = [row for row in
            (gate._row(scores, g) for scores, g in zip(cases, gold))
            if row[1] is not None]
    return _auroc_rows(rows)


# -- sample size ---------------------------------------------------------


def n_for_selective_risk(risk=0.02, half_width=0.01, coverage=0.85, z=1.96):
    """Cases needed to estimate selective risk to +/- half_width.

    Selective risk is measured on committed cases only, so the total
    number of cases is the committed number divided by coverage.
    Example: risk 2% to +/-1 point at 85% coverage needs about 750
    committed cases, about 890 cases in total.
    """
    risk = _as_finite_float(risk, "risk")
    half_width = _as_finite_float(half_width, "half_width")
    coverage = _as_finite_float(coverage, "coverage")
    z = _as_finite_float(z, "z")
    if not 0 < risk < 1:
        raise ValueError("risk must be in (0, 1), got %r" % (risk,))
    if half_width <= 0:
        raise ValueError("half_width must be positive, got %r"
                         % (half_width,))
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1], got %r"
                         % (coverage,))
    if z <= 0:
        raise ValueError("z must be positive, got %r" % (z,))
    committed = z * z * risk * (1 - risk) / (half_width * half_width)
    return {
        "committed_cases": math.ceil(committed),
        "total_cases": math.ceil(committed / coverage),
    }


def n_for_wrong_commit_reduction(p_before=0.06, p_after=0.03,
                                 alpha=0.05, power=0.8):
    """Cases per arm to detect a wrong-commit rate drop, unpaired.

    Gate on/off on the same cases is a paired design and usually needs
    fewer cases than this; how many fewer depends on how often the two
    disagree, which only pilot data can say. Treat this as the
    conservative planning number.
    """
    p_before = _as_finite_float(p_before, "p_before")
    p_after = _as_finite_float(p_after, "p_after")
    alpha = _as_finite_float(alpha, "alpha")
    power = _as_finite_float(power, "power")
    if not (0 < p_after < p_before < 1):
        raise ValueError("need 0 < p_after < p_before < 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1), got %r" % (alpha,))
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1), got %r" % (power,))
    z_alpha = _z_for(1 - alpha / 2)
    z_power = _z_for(power)
    p_bar = (p_before + p_after) / 2
    top = (z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
           + z_power * math.sqrt(p_before * (1 - p_before)
                                 + p_after * (1 - p_after)))
    per_arm = top * top / (p_before - p_after) ** 2
    return {"cases_per_arm_unpaired": math.ceil(per_arm)}


def _z_for(p):
    # Inverse normal CDF, Acklam's approximation. Plenty for planning.
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285984469534e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


# -- logged scores -------------------------------------------------------


def read_logged_scores(path):
    """Read logged candidate scores from a CSV file.

    One row per candidate:
        case_id,candidate,score,gold,group
    gold is the correct candidate name for the case (same on every row
    of the case; leave blank if unknown, then gold comes back as None
    entries; write "!wrong" when the top candidate is known wrong but
    the correct one was not recorded). A gold name absent from the
    case's logged candidates also becomes KNOWN_WRONG (truncated
    logging: the correct candidate was not logged, so the top pick
    was wrong). group is optional, for clustered bootstrap.

    UTF-8 BOMs are tolerated. Conflicting gold or group values within
    a case, duplicate candidates within a case, missing columns and
    unparseable scores are errors naming the offending row, rather
    than silent last-row-wins corruption.

    Returns (cases, gold, labels, groups): score lists, correct index
    per case, candidate names per case, group id per case. The
    result also carries .case_ids (the CSV case_id per case, in
    order) so queues/exports join back to source cases; see
    AdapterResult. write_logged_scores writes this format.
    """
    by_case = {}
    order = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [c for c in ("case_id", "candidate", "score")
                   if c not in fields]
        if missing:
            raise ValueError(
                "logged-scores CSV is missing required column(s) %s; "
                "found %s" % (missing, fields))
        for line_no, row in enumerate(reader, start=2):
            case_id = (row.get("case_id") or "").strip()
            candidate = (row.get("candidate") or "").strip()
            if not case_id or not candidate:
                raise ValueError(
                    "row %d: case_id and candidate must be non-empty"
                    % line_no)
            try:
                score = float(row.get("score"))
            except (TypeError, ValueError):
                raise ValueError(
                    "row %d: score %r is not a number"
                    % (line_no, row.get("score")))
            if not math.isfinite(score):
                raise ValueError(
                    "row %d: score must be finite, got %r"
                    % (line_no, row.get("score")))
            if case_id not in by_case:
                by_case[case_id] = {"labels": [], "scores": [],
                                    "gold": None, "group": None}
                order.append(case_id)
            entry = by_case[case_id]
            if candidate in entry["labels"]:
                raise ValueError(
                    "row %d: duplicate candidate %r in case %r"
                    % (line_no, candidate, case_id))
            entry["labels"].append(candidate)
            entry["scores"].append(score)
            for key in ("gold", "group"):
                value = (row.get(key) or "").strip()
                if not value:
                    continue
                if entry[key] is not None and entry[key] != value:
                    raise ValueError(
                        "row %d: conflicting %s for case %r: %r vs %r"
                        % (line_no, key, case_id, entry[key], value))
                entry[key] = value
    if not order:
        raise ValueError("logged-scores CSV contains no cases")

    cases, gold, labels, groups = [], [], [], []
    for case_id in order:
        entry = by_case[case_id]
        if len(entry["scores"]) < 2:
            raise ValueError("case %r has fewer than two candidates"
                             % (case_id,))
        cases.append(entry["scores"])
        labels.append(entry["labels"])
        groups.append(entry["group"])
        if entry["gold"] is None:
            gold.append(None)
        elif entry["gold"] in (KNOWN_WRONG, "!wrong"):
            gold.append(KNOWN_WRONG)
        elif entry["gold"] in entry["labels"]:
            gold.append(entry["labels"].index(entry["gold"]))
        else:
            # Correct candidate not among the logged ones: the top
            # pick is known wrong (partial gold), as in from_topk.
            gold.append(KNOWN_WRONG)
    return AdapterResult(cases, gold, labels, groups,
                         case_ids=order)


# -- logged scores writer + temperature --------------------------------


def write_logged_scores(cases, gold, labels, path, top_k=None,
                        groups=None, case_ids=None):
    """Write logged scores in the format read_logged_scores reads.

    The writer counterpart the readers always lacked: cases +
    gold + labels -> long-format CSV (case_id,candidate,score,
    gold,group), or JSONL when path ends .jsonl/.ndjson (the
    shape from_jsonl reads). Round-trips: reading the file back
    returns the same cases/gold/labels/groups/case_ids (scores at
    full float precision).

    labels: flat shared list (one per candidate, broadcast) or
    per-case label lists. gold: candidate index, a candidate
    label, None (unknown, written blank) or KNOWN_WRONG (written
    "!wrong"). groups/case_ids: one per case; case_ids default
    to case-1, case-2, ...

    top_k: log only the k highest-scoring candidates per case
    (the practical format at 77 candidates, where the full CSV
    is megabytes). If the gold candidate falls outside the
    logged top-k its name is still written in the gold column,
    so reading back yields KNOWN_WRONG -- the correct candidate
    was not logged, so the top pick was wrong. That encoding is
    the point: truncation must not silently turn known-wrong
    cases into unknown-gold ones. top_k must be >= 2 (a logged
    case needs at least two candidates to read back).

    Returns the path written.
    """
    cases = [list(c) for c in cases]
    gold = list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    per_case_labels = _normalise_labels(labels, cases)
    if any(case_labels is None for case_labels in per_case_labels):
        raise ValueError(
            "write_logged_scores needs candidate labels for every "
            "case (flat shared list or per-case lists); a logged "
            "candidate without a name cannot be joined back")
    top_k = _validate_top_k(top_k)
    if top_k is not None and top_k < 2:
        raise ValueError(
            "top_k must be >= 2 or None; a logged case needs at "
            "least two candidates to read back")
    if groups is None:
        groups = [None] * len(cases)
    else:
        groups = list(groups)
        if len(groups) != len(cases):
            raise ValueError("groups must align with cases "
                             "(%d vs %d)" % (len(groups),
                                             len(cases)))
    if case_ids is None:
        case_ids = ["case-%d" % (i + 1) for i in range(len(cases))]
    else:
        case_ids = list(case_ids)
        if len(case_ids) != len(cases):
            raise ValueError("case_ids must align with cases "
                             "(%d vs %d)" % (len(case_ids),
                                             len(cases)))
        if len(set(map(str, case_ids))) != len(case_ids):
            raise ValueError(
                "case_ids must be unique; duplicate ids would "
                "merge cases on read-back")

    prepared = []
    for i, (scores, g, case_labels) in enumerate(
            zip(cases, gold, per_case_labels)):
        values = _as_list(scores)
        if len(set(map(str, case_labels))) != len(case_labels):
            raise ValueError(
                "duplicate candidate label in case %d; gold "
                "labels would be ambiguous on read-back" % i)
        if _is_missing(g):
            gold_name = ""
        elif isinstance(g, str) and g in (KNOWN_WRONG, "!wrong"):
            gold_name = "!wrong"
        elif isinstance(g, str):
            # A gold label name, possibly outside the logged
            # candidates (truncation): written as-is, read back
            # as its index or KNOWN_WRONG respectively.
            gold_name = g
        else:
            gold_index = _normalise_gold(g, len(values))
            gold_name = ("" if gold_index is None
                         else str(case_labels[gold_index]))
        order = list(range(len(values)))
        if top_k is not None and top_k < len(values):
            order = sorted(order, key=lambda j: values[j],
                           reverse=True)[:top_k]
            # Keep candidate order stable for diffable logs.
            order.sort()
        prepared.append((
            str(case_ids[i]),
            [(str(case_labels[j]), values[j]) for j in order],
            gold_name,
            "" if groups[i] is None else str(groups[i]),
        ))

    path_text = str(path)
    if path_text.endswith((".jsonl", ".ndjson")):
        with open(path, "w", encoding="utf-8") as handle:
            for case_id, pairs, gold_name, group in prepared:
                handle.write(json.dumps({
                    "case_id": case_id,
                    "scores": [score for _, score in pairs],
                    "labels": [label for label, _ in pairs],
                    "gold": gold_name if gold_name else None,
                    "group": group if group else None,
                }) + "\n")
    else:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["case_id", "candidate", "score",
                             "gold", "group"])
            for case_id, pairs, gold_name, group in prepared:
                for label, score in pairs:
                    writer.writerow([case_id, label, repr(score),
                                     gold_name, group])
    return path


def fit_temperature(cases, gold, temperatures=None):
    """Fit a softmax temperature on calibration cases (NLL).

    check_scores tells saturated scores to "divide by a
    temperature"; this is the tool for choosing one. Scores are
    divided by T before softmax; T > 1 softens overconfident
    margins (Naive Bayes log-joints, saturated logits), T < 1
    sharpens. T is chosen to minimise mean negative
    log-likelihood of the gold candidate on the cases given --
    fit it on calibration data, apply the same T to test/live
    scores with apply_temperature, then fit the gate on the
    scaled scores. Temperature does not change any case's top
    candidate; it changes the margin scale (thresholds become
    legible, ties break differently) and can move delta_L either
    way -- it is a calibration/readability fix, not a promised
    improvement. Re-check with evaluate() after scaling.

    gold: candidate index per case; None/KNOWN_WRONG cases are
    excluded (NLL needs the correct candidate). temperatures:
    candidate grid (default geometric, 0.05..64); the best grid
    point is refined by golden-section search on log T between
    its neighbours. Cost is O(grid * cases * candidates).

    Returns {"temperature", "nll", "nll_at_1", "n", "n_excluded"}
    -- nll_at_1 is the unscaled NLL, so whether scaling helped
    calibration likelihood is stated, not assumed.
    """
    cases = list(cases)
    gold = list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    rows = []
    excluded = 0
    for scores, g in zip(cases, gold):
        values = _as_list(scores)
        gold_index = _normalise_gold(g, len(values))
        if gold_index is None or gold_index == KNOWN_WRONG:
            excluded += 1
            continue
        rows.append((values, gold_index))
    if not rows:
        raise ValueError(
            "fit_temperature needs cases with known gold index; "
            "unknown/known-wrong gold cannot give an NLL")

    def nll(temperature):
        total = 0.0
        for values, gold_index in rows:
            scaled = [v / temperature for v in values]
            top = max(scaled)
            log_sum = top + math.log(
                sum(math.exp(v - top) for v in scaled))
            total += log_sum - scaled[gold_index]
        return total / len(rows)

    if temperatures is None:
        grid = []
        value = 0.05
        while value <= 64.0:
            grid.append(value)
            value *= math.sqrt(2.0)
    else:
        grid = sorted(set(
            _validate_cost_ratio(t, "temperatures entry")
            for t in temperatures))
        if not grid:
            raise ValueError("temperatures must be non-empty")
    scored = [(nll(t), t) for t in grid]
    best_nll, best_t = min(scored)
    # Golden-section refinement on log T between grid neighbours.
    index = grid.index(best_t)
    lo = math.log(grid[index - 1]) if index > 0 else math.log(best_t)
    hi = (math.log(grid[index + 1]) if index + 1 < len(grid)
          else math.log(best_t))
    if hi > lo:
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = hi - ratio * (hi - lo)
        x2 = lo + ratio * (hi - lo)
        f1, f2 = nll(math.exp(x1)), nll(math.exp(x2))
        for _ in range(40):
            if hi - lo < 1e-6:
                break
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - ratio * (hi - lo)
                f1 = nll(math.exp(x1))
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + ratio * (hi - lo)
                f2 = nll(math.exp(x2))
        refined_t = math.exp((lo + hi) / 2.0)
        refined_nll = nll(refined_t)
        if refined_nll < best_nll:
            best_t, best_nll = refined_t, refined_nll
    return {
        "temperature": best_t,
        "nll": best_nll,
        "nll_at_1": nll(1.0),
        "n": len(rows),
        "n_excluded": excluded,
    }


def apply_temperature(cases, temperature):
    """Divide every score by temperature; returns new score lists.

    Use the temperature fitted by fit_temperature on calibration
    data, unchanged, on test/live scores -- refitting T on the
    data being evaluated leaks. Fit the gate after scaling.
    """
    temperature = _validate_cost_ratio(temperature, "temperature")
    cases = list(cases)
    if cases and _is_number_like(cases[0]):
        raise ValueError(
            "apply_temperature takes a list of score lists (one "
            "per case), not a single case's scores; wrap it: "
            "apply_temperature([scores], T)[0]")
    return [[v / temperature for v in _as_list(scores)]
            for scores in cases]


def _is_number_like(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool))



# -- clarification question ----------------------------------------------


def clarification_question(scores, labels=None, score_type="logits"):
    """The question to ask when the gate says ask: top two candidates.

    Returns structured data, not prose to parse:
        {"question": "wrench or hammer?",
         "options": [{"index": 0, "label": "wrench", "prob": 0.52},
                     {"index": 1, "label": "hammer", "prob": 0.41}],
         "margin": 0.11}
    Without labels, candidates are named by index ("candidate 0").
    """
    values = _as_list(scores)
    probs = to_probabilities(values, score_type)
    if labels is not None and len(labels) != len(probs):
        raise ValueError("labels must align with scores "
                         "(%d labels, %d scores)"
                         % (len(labels), len(probs)))
    order = sorted(range(len(values)), key=lambda i: values[i],
                   reverse=True)
    options = []
    for i in order[:2]:
        label = labels[i] if labels is not None else "candidate %d" % i
        options.append({"index": i, "label": label, "prob": probs[i]})
    return {
        "question": "%s or %s?" % (options[0]["label"],
                                   options[1]["label"]),
        "options": options,
        # Margin in the gate signal's units: raw difference for
        # score_type="scores", probability difference otherwise.
        "margin": signals(values, score_type)["margin"],
    }


# -- score sanity checks ---------------------------------------------------


def check_scores(cases, gold=None, score_type="logits", signal="margin",
                 top_k=None):
    """Look for score problems that would silently corrupt the gate.

    Returns a list of {"level", "code", "message"} dicts; empty means
    nothing suspicious found. Checks:
    - non-finite scores (NaN/inf): fitting will reject them; here
      they are reported so the bad cases can be found.
    - inverted scores: with gold labels, if picking the *lowest*
      score is much more accurate than picking the highest, these
      look like distances (lower = better), not scores. Negate them
      or the gate will commit exactly when it should ask.
    - probabilities that do not sum to 1, negative probabilities, or
      0-1 values declared as logits (probably probabilities in
      disguise; softmax will squash the margins).
    - saturated margins, where softmax saturates and every margin
      looks like certainty: huge per-case score ranges, OR a large
      share of cases with margin > 0.99 (the range test alone
      missed real Naive Bayes scores with range 35 but 22% of
      margins above 0.99). Thresholds then sit at ~1, tie-heavy
      and illegible; fit_temperature/apply_temperature is the
      remedy. (Per case, not global: softmax is shift-invariant,
      so cases on different offsets are fine.)
    - score_type="scores" (similarities/raw scores) skips the
      probabilities/saturation warnings: [0, 1] cosines are not
      probabilities, and the raw margin does not saturate. Only
      the entropy signal (softmax-based) still warns on scale.
    - top-k truncated candidate lists (pass top_k if only the top k
      candidates were logged): NO signal here survives truncation
      unchanged. Probabilities are renormalised over the logged
      subset, so margin and top1 are inflated relative to the full
      distribution (the missing tail's mass is redistributed to the
      logged candidates), and entropy understates uncertainty for
      the same reason. Thresholds fitted on truncated lists are
      comparable only to other lists truncated the same way.
    - candidate counts varying across cases under the entropy
      signal, and constant scores that carry no ranking at all.

    gold, if given, must align with cases; a length mismatch is an
    error, not a silently skipped check.
    """
    _validate_score_type(score_type)
    _validate_signal(signal)
    top_k = _validate_top_k(top_k)
    cases = [list(c) for c in cases]
    notes = []
    if not cases:
        return notes
    if gold is not None:
        gold = list(gold)
        if len(gold) != len(cases):
            raise ValueError("gold must align with cases "
                             "(%d gold, %d cases)"
                             % (len(gold), len(cases)))
    # Coerce defensively: check_scores reports problems, so it must
    # not crash on the very scores it exists to flag.
    numeric = []
    bad_rows = []
    for i, case in enumerate(cases):
        row = []
        for v in case:
            try:
                row.append(float(v))
            except (TypeError, ValueError):
                row.append(float("nan"))
        numeric.append(row)
        if any(not math.isfinite(v) for v in row):
            bad_rows.append(i)
    if bad_rows:
        notes.append({
            "level": "warning", "code": "non_finite_scores",
            "message": "%d of %d cases contain non-finite scores "
                       "(first at case %d); fitting rejects these. "
                       "Fix or drop those cases first."
                       % (len(bad_rows), len(cases), bad_rows[0]),
        })
    finite_cases = [row for i, row in enumerate(numeric)
                    if i not in set(bad_rows)]
    counts = set(len(c) for c in cases)

    if gold is not None:
        high = low = n = 0
        for scores, g in zip(numeric, gold):
            try:
                gold_index = _normalise_gold(g, len(scores))
            except ValueError:
                continue  # invalid gold errors at fit time, not here
            if gold_index is None or gold_index == KNOWN_WRONG:
                continue
            if any(not math.isfinite(v) for v in scores):
                continue
            n += 1
            if max(range(len(scores)),
                   key=lambda i: scores[i]) == gold_index:
                high += 1
            if min(range(len(scores)),
                   key=lambda i: scores[i]) == gold_index:
                low += 1
        if n and low > high and low / n > 2.0 / max(counts):
            notes.append({
                "level": "warning", "code": "inverted_scores",
                "message": "lowest score is right %.0f%% of the time, "
                           "highest only %.0f%%: these look like "
                           "distances (lower = better). Negate the "
                           "scores before fitting, or the gate will "
                           "commit exactly when it should ask."
                           % (100.0 * low / n, 100.0 * high / n),
            })

    if score_type == "probabilities" and finite_cases:
        negative = [i for i, row in enumerate(numeric)
                    if any(v < 0 for v in row
                           if math.isfinite(v))]
        if negative:
            notes.append({
                "level": "warning", "code": "negative_probabilities",
                "message": "%d cases contain negative probabilities "
                           "(first at case %d); they are clipped to "
                           "zero before renormalising, which changes "
                           "the margins. Check the score type."
                           % (len(negative), negative[0]),
            })
        over = [i for i, row in enumerate(numeric)
                if any(v > 1.0 for v in row if math.isfinite(v))]
        if over:
            notes.append({
                "level": "warning", "code": "probabilities_above_one",
                "message": "%d cases contain probabilities above 1 "
                           "(first at case %d); these do not look "
                           "like probabilities. Check the score type."
                           % (len(over), over[0]),
            })
        offending = [(i, sum(row)) for i, row in enumerate(numeric)
                     if all(math.isfinite(v) for v in row)
                     and abs(sum(row) - 1.0) > 0.05]
        if offending:
            i, total = offending[0]
            notes.append({
                "level": "warning", "code": "probabilities_not_summing",
                "message": "score_type='probabilities' but %d rows do "
                           "not sum to 1 (first at case %d, summing "
                           "to %.3f); they will be renormalised, "
                           "which inflates margin/top1 relative to "
                           "the untruncated distribution. Check the "
                           "score type, or pass top_k if these are "
                           "truncated top-k lists."
                           % (len(offending), i, total),
            })
    elif score_type == "logits" and finite_cases:
        flat = [v for row in finite_cases for v in row]
        if flat and all(0.0 <= v <= 1.0 for v in flat):
            notes.append({
                "level": "warning", "code": "looks_like_probabilities",
                "message": "all scores lie in [0, 1] but score_type is "
                           "'logits'; if these are probabilities, pass "
                           "score_type='probabilities', and if they are "
                           "similarities or other raw scores pass "
                           "score_type='scores' (raw margin, no softmax "
                           "squash); as logits, softmax will squash "
                           "every margin toward zero.",
            })
        spreads = [max(row) - min(row) for row in finite_cases if row]
        # Margin-share saturation: the range cutoff alone misses
        # models whose margins pile up at 1 without extreme
        # ranges (FEVER NB: max range 35, 22% of margins > 0.99,
        # thresholds at 0.9999999999). Either trigger, one note.
        margins = []
        for row in finite_cases:
            if len(row) >= 2:
                probs = to_probabilities(row, "logits")
                ordered = sorted(probs, reverse=True)
                margins.append(ordered[0] - ordered[1])
        saturated_share = (
            sum(1 for m in margins if m > 0.99) / len(margins)
            if margins else 0.0)
        range_saturated = bool(spreads and max(spreads) > 50.0)
        if range_saturated or saturated_share >= 0.10:
            facts = []
            if range_saturated:
                facts.append("largest per-case score range is %.0f"
                             % max(spreads))
            if saturated_share >= 0.10:
                facts.append("%.0f%% of cases have margin > 0.99"
                             % (100.0 * saturated_share))
            notes.append({
                "level": "warning", "code": "score_scale_saturated",
                "message": "; ".join(facts)
                           + "; softmax saturates at this scale "
                             "and margins look like certainty, so "
                             "thresholds sit near 1 and tie. "
                             "Divide scores by a temperature "
                             "(fit_temperature/apply_temperature) "
                             "or check the units.",
            })
    elif score_type == "scores" and signal == "entropy" \
            and finite_cases:
        spreads = [max(row) - min(row) for row in finite_cases if row]
        if spreads and max(spreads) > 50.0:
            notes.append({
                "level": "warning", "code": "score_scale_saturated",
                "message": "largest per-case score range is %.0f; "
                           "the entropy signal is softmax-based "
                           "and saturates at this scale even "
                           "though the raw margin does not. "
                           "Prefer signal='margin' for raw "
                           "scores, or divide by a temperature "
                           "(fit_temperature/apply_temperature)."
                           % max(spreads),
            })

    if top_k is not None:
        if signal == "entropy":
            code = "entropy_top_k_truncated"
            detail = ("entropy over a truncated list understates "
                      "uncertainty (the missing tail carried "
                      "probability mass), and margin/top1 are "
                      "inflated by renormalisation over the logged "
                      "subset -- no signal here is truncation-proof.")
        else:
            code = "top_k_truncated"
            detail = ("%s is computed after renormalising over the "
                      "logged subset, so it is inflated relative to "
                      "the full distribution (the missing tail's "
                      "mass is redistributed to the logged "
                      "candidates); entropy would understate "
                      "uncertainty instead. No signal here survives "
                      "truncation unchanged." % signal)
        notes.append({
            "level": "warning", "code": code,
            "message": "top-%d truncated candidate lists: %s "
                       "Thresholds fitted on these lists are "
                       "comparable only to other lists truncated "
                       "the same way." % (top_k, detail),
        })
    if signal == "entropy" and len(counts) > 1:
        notes.append({
            "level": "warning", "code": "entropy_varying_candidates",
            "message": "candidate counts vary across cases (%s); "
                       "normalised entropy is not comparable across "
                       "different candidate-set sizes." % sorted(counts),
        })
    if finite_cases and all(len(set(c)) == 1 for c in finite_cases):
        notes.append({
            "level": "warning", "code": "constant_scores",
            "message": "every case has identical candidate scores; "
                       "there is no ranking for the gate to read.",
        })
    return notes


# -- per-group report --------------------------------------------------------


def group_report(gate, cases, gold, groups, cost_ratio=None,
                 threshold_name=None, answer_reliability=None):
    """Ask rate, wrong commits and delta_L separately per group.

    Groups are whatever matters in deployment: operator, shift,
    site, instruction family. A gate that asks one group three
    times as often as another is a workload (and fairness) fact
    the pooled number hides.

    Every group appears in the report, including groups whose gold
    is entirely unknown: those get n=0, their n_total, and None
    rates (a group with no labels is itself a finding, not a row
    to drop silently). With threshold_name, rows are priced at
    cost_ratio if given, else the gate's primary cost ratio; the
    price used is stated as priced_at_cost_ratio.
    """
    cases, gold, groups = list(cases), list(gold), list(groups)
    _check_aligned(("cases", cases), ("gold", gold),
                   ("groups", groups))
    ratio = (gate.cost_ratio if cost_ratio is None
             else _validate_cost_ratio(cost_ratio))
    if threshold_name is not None:
        if threshold_name not in gate.named_thresholds:
            raise RuntimeError(
                "gate has no threshold named %r; fitted names: %s"
                % (threshold_name,
                   sorted(gate.named_thresholds) or "none"))
        threshold = gate.named_thresholds[threshold_name]
    else:
        if ratio not in gate.thresholds:
            raise RuntimeError(
                "gate is not fitted for cost_ratio=%s; fitted "
                "ratios: %s" % (ratio, sorted(gate.thresholds)
                                or "none"))
        threshold = gate.thresholds[ratio]
    reliability = (gate.answer_reliability if answer_reliability is None
                   else _validate_reliability(answer_reliability))
    rows = [gate._row(s, g) for s, g in zip(cases, gold)]
    by_group = {}
    totals = {}
    for row, group in zip(rows, groups):
        totals[group] = totals.get(group, 0) + 1
        by_group.setdefault(group, [])
        if row[1] is not None:
            by_group[group].append(row)
    report = {}
    for group, group_rows in by_group.items():
        if group_rows:
            error_rate = (sum(1 for _, c in group_rows if not c)
                          / len(group_rows))
            summary = _summarise(group_rows, threshold, ratio,
                                 error_rate, reliability)
            _add_degeneracy(summary, "group %r" % (group,), "group")
        else:
            error_rate = None
            summary = {
                "threshold": threshold,
                "gate_loss": None, "always_commit_loss": None,
                "always_ask_loss": None, "random_gate_loss": None,
                "delta_L": None, "ask_rate": None,
                "asks_per_100": None, "coverage": None,
                "wrong_commit_rate": None,
                "wrong_commits_per_100": None,
                "selective_risk": None,
                "always_ask": None, "always_commit": None,
                "degeneracy": None,
            }
        summary["n"] = len(group_rows)
        summary["n_total"] = totals[group]
        summary["n_unknown_excluded"] = totals[group] - len(group_rows)
        summary["error_rate_always_commit"] = error_rate
        summary["priced_at_cost_ratio"] = ratio
        report[group] = summary
    return report


# -- shift check -------------------------------------------------------------


def _bootstrap_rate(rows, threshold, groups, n_boot, seed):
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0:
        return None
    indicators = [1.0 if conf < threshold else 0.0
                  for conf, _ in rows]
    sums, counts = _unit_aggregates(indicators, groups)
    return _bootstrap_mean_ci_from_units(sums, counts, n_boot, seed)


def shift_check(gate, calibration_cases, calibration_gold,
                new_cases, new_gold, cost_ratio=None, n_boot=1000,
                seed=0):
    """Has the frozen threshold gone stale on a new batch?

    Compares ask rate and delta_L on the calibration batch against
    a new batch, each with bootstrap intervals. Alarm fires when
    the two ask-rate intervals do not overlap, or the two delta_L
    intervals do not overlap -- the threshold is then answering a
    different distribution than the one it was fitted on, and
    recalibration is due. Interval-vs-interval (not point-vs-
    interval) on both measures: a small new batch has a noisy ask
    rate, and alarming whenever its point estimate leaves the
    calibration interval would fire on ordinary sampling noise.
    Small batches are flagged (small_batch, caveats) because with
    few cases the intervals are wide and 'no alarm' is weak
    evidence. Rankings often survive shift while thresholds do
    not; the AUROC on both batches shows which happened.
    """
    n_boot = _validate_n_boot(n_boot)
    ratio = (gate.cost_ratio if cost_ratio is None
             else _validate_cost_ratio(cost_ratio))
    if ratio not in gate.thresholds:
        raise RuntimeError(
            "gate is not fitted for cost_ratio=%s; fitted ratios: %s"
            % (ratio, sorted(gate.thresholds) or "none"))
    threshold = gate.thresholds[ratio]
    reliability = gate.answer_reliability

    def batch(cases, gold, what):
        cases, gold = list(cases), list(gold)
        _check_aligned(("%s cases" % what, cases),
                       ("%s gold" % what, gold))
        rows = _known_rows([gate._row(s, g)
                            for s, g in zip(cases, gold)],
                           "%s cases" % what)
        error_rate = sum(1 for _, c in rows if not c) / len(rows)
        summary = _summarise(rows, threshold, ratio, error_rate,
                             reliability)
        summary["n"] = len(rows)
        summary["n_total"] = len(cases)
        summary["auroc"] = _auroc_rows(rows)
        summary["delta_L_ci"] = _bootstrap_delta(
            rows, threshold, ratio, None, n_boot, seed, reliability)
        summary["ask_rate_ci"] = _bootstrap_rate(
            rows, threshold, None, n_boot, seed)
        return summary

    cal = batch(calibration_cases, calibration_gold, "calibration")
    new = batch(new_cases, new_gold, "new")
    reasons = []
    if cal["ask_rate_ci"] and new["ask_rate_ci"] and (
            new["ask_rate_ci"][0] > cal["ask_rate_ci"][1]
            or new["ask_rate_ci"][1] < cal["ask_rate_ci"][0]):
        reasons.append(
            "ask rate drifted: %.1f per 100 on calibration "
            "(interval %.1f-%.1f), %.1f per 100 on the new batch "
            "(interval %.1f-%.1f); intervals do not overlap"
            % (cal["asks_per_100"], 100 * cal["ask_rate_ci"][0],
               100 * cal["ask_rate_ci"][1], new["asks_per_100"],
               100 * new["ask_rate_ci"][0],
               100 * new["ask_rate_ci"][1]))
    if cal["delta_L_ci"] and new["delta_L_ci"] and (
            new["delta_L_ci"][0] > cal["delta_L_ci"][1]
            or new["delta_L_ci"][1] < cal["delta_L_ci"][0]):
        # Intervals, not points: calibration delta_L is in-sample
        # (the threshold was fitted there) and optimistic, so a
        # point-vs-interval test would alarm on ordinary batches.
        reasons.append(
            "delta_L drifted: %.3f (interval %.3f to %.3f) on "
            "calibration, %.3f (interval %.3f to %.3f) on the new "
            "batch; intervals do not overlap"
            % (cal["delta_L"], cal["delta_L_ci"][0],
               cal["delta_L_ci"][1], new["delta_L"],
               new["delta_L_ci"][0], new["delta_L_ci"][1]))
    caveats = []
    small_batch = min(cal["n"], new["n"]) < 30
    if small_batch:
        caveats.append(
            "small batch (calibration n=%d, new n=%d known-gold): "
            "intervals are wide, so no alarm is weak evidence of "
            "no drift, and an alarm should be confirmed on more "
            "cases before recalibrating" % (cal["n"], new["n"]))
    if n_boot == 0:
        caveats.append(
            "n_boot=0: no intervals computed, so the alarm cannot "
            "fire; compare the point estimates manually")
    return {
        "alarm": bool(reasons),
        "reasons": reasons,
        "caveats": caveats,
        "small_batch": small_batch,
        "calibration": cal,
        "new": new,
        "cost_ratio": ratio,
        "threshold": threshold,
    }


# -- two-tier escalation -----------------------------------------------------


class EscalationGate:
    """Three actions instead of two: commit / ask / escalate.

    Confidence above the upper threshold commits. Between the
    thresholds, ask (cheap, maybe unreliable). Below the lower
    threshold, escalate (expensive, assumed to resolve -- a
    supervisor, a safe stop, a stronger model). Prices are in the
    same units: ask_price and escalate_price against cost_ratio
    for a wrong commit. Ask/escalate reliability follows the same
    model as Gate: an unresolved ask/escalation is charged the
    wrong-commit cost in expectation on every such case.
    Thresholds are ordered by construction: escalate below, ask in
    the middle, commit above.

    Price ordering, stated plainly because it decides whether
    three actions are even reachable: what matters is each
    tier's *effective* price, price + (1 - reliability) *
    cost_ratio. Ask and escalate losses are constants -- they do
    not depend on confidence -- so whichever effective price is
    lower dominates the other tier at every confidence, and the
    fitted gate collapses to two actions (commit + the cheaper
    tier). That is a property of this loss model, not a fitting
    bug: with the defaults (ask 1 reliable, escalate 5 reliable)
    escalate is dominated and its rate is 0; making escalate
    cheaper/more reliable enough flips the domination onto ask.
    fit() warns about the dominated tier, `dominated_tier`
    names it ("ask"/"escalate"), and evaluate() repeats it.
    Using all three actions for real needs something this model
    lacks -- an ask capacity/budget, confidence-dependent
    reliability, or escalate resolving a different failure
    class. Until then, read this as a two-action gate with the
    cheaper tier named, and price accordingly: escalate_price
    below ask_price only makes sense if escalate reliability
    is enough higher that its effective price still loses to
    ask on the cases you mean to escalate -- which, per above,
    the constant-loss model cannot express.

    Changing any price, reliability, signal, score_type or top_k
    after fit() invalidates the fitted thresholds; refit replaces
    them and a failed refit leaves the gate unfitted.
    """

    _INVALIDATING = ("signal", "cost_ratio", "ask_price",
                     "escalate_price", "score_type",
                     "answer_reliability", "escalate_reliability",
                     "top_k")

    def __init__(self, signal="margin", cost_ratio=20.0, ask_price=1.0,
                 escalate_price=5.0, score_type="logits",
                 answer_reliability=1.0, escalate_reliability=1.0,
                 top_k=None):
        self.ask_threshold = None       # below: ask or escalate
        self.escalate_threshold = None  # below: escalate
        self.warnings = []
        self.fit_rates = {}  # calibration action rates, set by fit()
        self.signal = signal
        self.cost_ratio = cost_ratio
        self.ask_price = ask_price
        self.escalate_price = escalate_price
        self.score_type = score_type
        self.answer_reliability = answer_reliability
        self.escalate_reliability = escalate_reliability
        self.top_k = top_k

    def __setattr__(self, name, value):
        if name in self._INVALIDATING:
            if name == "signal":
                value = _validate_signal(value)
            elif name == "cost_ratio":
                value = _validate_cost_ratio(value)
            elif name in ("ask_price", "escalate_price"):
                value = _validate_price(value, name)
            elif name == "score_type":
                value = _validate_score_type(value)
            elif name in ("answer_reliability",
                          "escalate_reliability"):
                value = _validate_reliability(value, name)
            elif name == "top_k":
                value = _validate_top_k(value)
            sentinel = object()
            old = self.__dict__.get(name, sentinel)
            super().__setattr__(name, value)
            if (old is not sentinel and old != value
                    and self.ask_threshold is not None):
                self.ask_threshold = None
                self.escalate_threshold = None
                self.fit_rates = {}
        else:
            super().__setattr__(name, value)

    def _row(self, scores, gold_index):
        values = _as_list(scores)
        sig = signals(values, self.score_type)
        conf = _confidence_from_signals(sig, self.signal)
        gold = _normalise_gold(gold_index, len(values))
        return conf, _correctness(sig["choice"], gold)

    @property
    def effective_ask_price(self):
        return self.ask_price + (1 - self.answer_reliability) \
            * self.cost_ratio

    @property
    def effective_escalate_price(self):
        return self.escalate_price \
            + (1 - self.escalate_reliability) * self.cost_ratio

    @property
    def dominated_tier(self):
        """Tier that can never be chosen under current prices.

        "escalate" when asking is effectively cheaper-or-equal,
        "ask" when escalating is effectively cheaper. See the
        class docstring: constant tier losses mean one tier is
        always dominated.
        """
        if self.effective_escalate_price < self.effective_ask_price:
            return "ask"
        return "escalate"

    def _loss(self, rows, ask_threshold, escalate_threshold):
        ask = self.effective_ask_price
        esc = self.effective_escalate_price
        total = 0.0
        for conf, correct in rows:
            if conf < escalate_threshold:
                total += esc
            elif conf < ask_threshold:
                total += ask
            elif not correct:
                total += self.cost_ratio
        return total / len(rows)

    def fit(self, cases, gold, top_k=None):
        """Fit ask/escalate thresholds on calibration cases.

        Warns when a tier is dominated (see class docstring):
        the dominated tier's calibration rate will be 0 and the
        gate is really two-action. fit_rates records the
        calibration commit/ask/escalate rates.
        """
        self.ask_threshold = None
        self.escalate_threshold = None
        self.warnings = []
        self.fit_rates = {}
        if top_k is not None:
            self.top_k = top_k
        cases, gold = list(cases), list(gold)
        _check_aligned(("cases", cases), ("gold", gold))
        self.warnings = check_scores(cases, gold, self.score_type,
                                     self.signal, top_k=self.top_k)
        for note in self.warnings:
            warnings.warn(note["message"], UserWarning, stacklevel=2)
        rows = _known_rows([self._row(s, g)
                            for s, g in zip(cases, gold)],
                           "calibration cases")
        # Search threshold pairs on a quantile grid; exact search
        # over every pair is O(n^2) in distinct confidences.
        # Band counts/wrong-counts per grid threshold come from
        # prefix sums over sorted confidences, so each pair is
        # O(1) instead of a full rescan of the rows.
        ordered = sorted(rows, key=lambda row: row[0])
        confs = [conf for conf, _ in ordered]
        wrong_prefix = [0]
        for _, correct in ordered:
            wrong_prefix.append(wrong_prefix[-1]
                                + (0 if correct else 1))
        total_wrong = wrong_prefix[-1]
        grid = sorted(set(
            confs[min(len(confs) - 1, int(q * len(confs)))]
            for q in [i / 40 for i in range(41)]))
        grid = [float("-inf")] + grid + [float("inf")]

        def below(threshold):
            """(n_below, wrong_below) for conf < threshold."""
            count = bisect.bisect_left(confs, threshold)
            return count, wrong_prefix[count]

        bands = {threshold: below(threshold) for threshold in grid}
        ask = self.effective_ask_price
        esc = self.effective_escalate_price
        best = None
        for escalate_threshold in grid:
            n_esc, _ = bands[escalate_threshold]
            for ask_threshold in grid:
                if ask_threshold < escalate_threshold:
                    continue
                n_below_ask, wrong_below_ask = bands[ask_threshold]
                loss = (esc * n_esc
                        + ask * (n_below_ask - n_esc)
                        + self.cost_ratio
                        * (total_wrong - wrong_below_ask)) / len(rows)
                if best is None or loss < best[0] - 1e-12:
                    best = (loss, ask_threshold, escalate_threshold)
        _, self.ask_threshold, self.escalate_threshold = best
        counts = {"commit": 0, "ask": 0, "escalate": 0}
        for conf, _ in rows:
            if conf < self.escalate_threshold:
                counts["escalate"] += 1
            elif conf < self.ask_threshold:
                counts["ask"] += 1
            else:
                counts["commit"] += 1
        self.fit_rates = {name: counts[name] / len(rows)
                          for name in counts}
        dominated = self.dominated_tier
        if self.fit_rates[dominated] == 0.0:
            note = {
                "level": "warning",
                "code": "escalation_tier_dominated",
                "message": (
                    "EscalationGate: the %s tier is dominated "
                    "(effective ask price %.3g vs effective "
                    "escalate price %.3g; tier losses do not "
                    "depend on confidence, so the cheaper tier "
                    "always wins) and its calibration rate is "
                    "0 -- this gate is really two-action "
                    "(commit + %s). See the EscalationGate "
                    "docstring for what using all three actions "
                    "would require."
                    % (dominated, ask, esc,
                       "ask" if dominated == "escalate"
                       else "escalate")),
            }
            self.warnings.append(note)
            warnings.warn(note["message"], UserWarning,
                          stacklevel=2)
        return self

    def decide(self, scores, labels=None):
        """Commit, ask, or escalate for one case."""
        if self.ask_threshold is None:
            raise RuntimeError("gate is not fitted; call fit() first")
        values = _as_list(scores)
        if labels is not None and len(labels) != len(values):
            raise ValueError("labels must align with scores "
                             "(%d labels, %d scores)"
                             % (len(labels), len(values)))
        sig = signals(values, self.score_type)
        conf = _confidence_from_signals(sig, self.signal)
        if conf < self.escalate_threshold:
            action, threshold = "escalate", self.escalate_threshold
        elif conf < self.ask_threshold:
            action, threshold = "ask", self.ask_threshold
        else:
            action, threshold = "commit", self.ask_threshold
        label = labels[sig["choice"]] if labels is not None else None
        return Decision(action, sig["choice"], conf, threshold, label)

    def evaluate(self, cases, gold):
        """Loss and action rates on held-out cases, per 100 too."""
        if self.ask_threshold is None:
            raise RuntimeError("gate is not fitted; call fit() first")
        cases, gold = list(cases), list(gold)
        _check_aligned(("cases", cases), ("gold", gold))
        rows = _known_rows([self._row(s, g)
                            for s, g in zip(cases, gold)],
                           "test cases")
        n = len(rows)
        error_rate = sum(1 for _, c in rows if not c) / n
        counts = {"commit": 0, "ask": 0, "escalate": 0}
        wrong = 0
        for conf, correct in rows:
            if conf < self.escalate_threshold:
                counts["escalate"] += 1
            elif conf < self.ask_threshold:
                counts["ask"] += 1
            else:
                counts["commit"] += 1
                if not correct:
                    wrong += 1
        loss = self._loss(rows, self.ask_threshold,
                          self.escalate_threshold)
        always_commit = self.cost_ratio * error_rate
        return {
            "n": n,
            "n_total": len(cases),
            "n_unknown_excluded": len(cases) - n,
            "gate_loss": loss,
            "always_commit_loss": always_commit,
            "delta_L": loss - always_commit,
            "commit_rate": counts["commit"] / n,
            "ask_rate": counts["ask"] / n,
            "escalate_rate": counts["escalate"] / n,
            "asks_per_100": 100.0 * counts["ask"] / n,
            "escalations_per_100": 100.0 * counts["escalate"] / n,
            "wrong_commit_rate": wrong / n,
            "wrong_commits_per_100": 100.0 * wrong / n,
            "ask_threshold": self.ask_threshold,
            "escalate_threshold": self.escalate_threshold,
            "dominated_tier": self.dominated_tier,
            "effective_ask_price": self.effective_ask_price,
            "effective_escalate_price":
                self.effective_escalate_price,
            "degeneracy": (
                "the %s tier is dominated at these prices "
                "(effective ask %.3g vs effective escalate "
                "%.3g) and its rate is 0; this is a two-action "
                "gate" % (self.dominated_tier,
                          self.effective_ask_price,
                          self.effective_escalate_price)
                if counts[self.dominated_tier] == 0 else None),
        }
