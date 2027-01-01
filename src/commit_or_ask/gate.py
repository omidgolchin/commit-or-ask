"""Commit-or-ask gate.

A scoring system ranks candidates for each case. This layer sits between
that ranking and the decision to act on it: commit to the top candidate,
or ask (clarify / escalate / fall back) when the scores look unreliable.

The gate needs only the candidate scores. It does not need the model,
the features, or the rest of the stack that produced them.

Ask loss model: unresolved-wrong -- ask = 1 + (1 - answer_reliability)
* cost_ratio; unresolved answers book the case wrong even if the top
pick was right. Unified table: docs/reliability.md.
"""

from __future__ import annotations

import bisect
import csv
import io
import json
import math
import operator
import random
import sys
import warnings
from dataclasses import dataclass

# Shared validation/bootstrap core; re-exported here so existing
# ``from .gate import _validate_n_boot`` imports keep working.
from .spine import Decision  # noqa: F401  (canonical, re-exported)
from .spine import best_threshold as _spine_best_threshold
from ._core import (  # noqa: F401
    _AGGREGATED_BOOTSTRAP_MIN_UNITS,
    _aggregated_bootstrap_cis,
    _as_finite_float,
    _binomial,
    _bootstrap_mean_ci,
    _bootstrap_mean_ci_from_units,
    _bootstrap_mean_cis,
    _is_missing,
    _percentile_ci,
    _price_label,
    _resolve_per_case_costs,
    _resolve_prices,
    _unit_aggregates,
    _validate_cost_ratio,
    _validate_n_boot,
    _validate_price,
    _validate_reliability,
    _validate_top_k,
    _validate_unit_interval,
)

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from os import PathLike
    from typing import Any, Iterable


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


def _dedup_warnings(notes):
    """Drop exact-duplicate warning notes, keeping first occurrence.

    fit() can surface the same message through more than one door
    (score checks, then a degeneracy note); the reader should see
    each distinct warning once, in the order it first arose."""
    seen = set()
    out = []
    for note in notes:
        key = (note.get("code"), note.get("message"))
        if key in seen:
            continue
        seen.add(key)
        out.append(note)
    return out


def _append_warning(notes, note):
    """Append + emit a warning note unless an identical one is
    already recorded. Returns True when it was new."""
    if any(n.get("code") == note.get("code")
           and n.get("message") == note.get("message")
           for n in notes):
        return False
    notes.append(note)
    warnings.warn(note["message"], UserWarning, stacklevel=3)
    return True


# -- validation helpers ----------------------------------------------------
#
# Finite/range validation lives in _core (imported above): a NaN
# cost ratio or an infinite price would otherwise sail through
# comparisons (every comparison with NaN is False) and produce a
# threshold that means nothing. Gold is normalised in one place so
# every entry point treats missing/integral/duck-typed gold the same.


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


def _normalise_gold(gold, n_candidates=None):
    """Gold -> candidate index, None (unknown), or KNOWN_WRONG.

    Missing values (None, blank, NaN) are unknown, never silently
    wrong. Integral floats (1.0, as pandas produces) and duck-typed
    integers (numpy int64 etc., via __index__) are accepted as
    indices. Anything else -- a label string where an index belongs,
    a non-integral float, a bool, an out-of-range index -- is an
    error, because guessing would corrupt every downstream number.
    """
    if type(gold) is int:
        # Fast path: already a plain index (bool excluded --
        # type(True) is bool, not int).
        if gold < 0 or (n_candidates is not None
                        and gold >= n_candidates):
            raise ValueError(
                "gold index %d out of range for %s candidates"
                % (gold, n_candidates if n_candidates is not None
                   else "the"))
        return gold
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

    cases: list[Any]
    gold: list[Any]
    labels: Any
    groups: Any
    case_ids: Any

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
        if type(score) is float:
            # Fast path: logged scores are already floats.
            if not isfinite(score):
                raise ValueError("scores must be finite numbers")
            append(score)
            continue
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


def to_probabilities(
    scores: Iterable[Any], score_type: str = "logits"
) -> list[float]:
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


def signals(
    scores: Iterable[Any], score_type: str = "logits"
) -> dict[str, Any]:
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
    return _signals_and_probs(values, score_type, need_probs=False)[0]


def _signals_and_probs(values, score_type, need_probs=True):
    """(signals dict, probabilities) for validated finite values.

    One pass over the candidates: callers that need both the
    signals and the probabilities (triage rows, clarification
    questions) used to recompute softmax three times per case.
    values must already be a list of >= 2 finite floats (the
    _as_list output); score_type must already be validated.
    """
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
        return ({
            "choice": order[0],
            "margin": probs[order[0]] - probs[order[1]],
            "top1": probs[order[0]],
            "entropy": entropy,
        }, probs if need_probs else None)
    # Softmax entropy without a log per candidate:
    # H = log(total) - sum(p_i * (v_i - top)), p from weights.
    weights = [math.exp(v - top_value) for v in values]
    total = sum(weights)
    weighted_gap = sum(w * (v - top_value)
                       for w, v in zip(weights, values)) / total
    entropy = (math.log(total) - weighted_gap) \
        / math.log(len(values))
    probs = [w / total for w in weights] if need_probs else None
    if score_type == "scores":
        return ({
            "choice": choice,
            "margin": top_value - second_value,
            "top1": top_value,
            "entropy": entropy,
        }, probs)
    top1 = 1.0 / total
    top2 = math.exp(second_value - top_value) / total
    return ({
        "choice": choice,
        "margin": top1 - top2,
        "top1": top1,
        "entropy": entropy,
    }, probs)

def _confidence_from_signals(sig, signal):
    if signal == "margin":
        return sig["margin"]
    if signal == "top1":
        return sig["top1"]
    return 1.0 - sig["entropy"]  # signal validated by callers


def _confidence_and_choice(values, signal, score_type):
    """(confidence, choice) computing only the signal asked for.

    values must be validated finite floats, signal/score_type
    already validated. signals() computes margin+top1+entropy
    (a softmax pass with a weighted-gap sum) even when the gate
    watches one signal; at 100k cases with wide candidate lists
    that dominated fit/evaluate row building. Numerics match
    signals() exactly for the returned confidence.
    """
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
    if score_type == "scores" and signal != "entropy":
        # Raw scale: no softmax at all.
        if signal == "margin":
            return top_value - second_value, choice
        return top_value, choice
    if score_type == "probabilities":
        clipped = [v if v > 0.0 else 0.0 for v in values]
        total = sum(clipped)
        if total <= 0:
            raise ValueError("probabilities must have a positive sum")
        order = sorted(range(len(clipped)),
                       key=lambda i: clipped[i], reverse=True)
        choice = order[0]
        if signal == "entropy":
            probs = [v / total for v in clipped]
            entropy = -sum(p * math.log(p) for p in probs if p > 0)
            entropy /= math.log(len(values))
            return 1.0 - entropy, choice
        top1 = clipped[order[0]] / total
        if signal == "top1":
            return top1, choice
        return top1 - clipped[order[1]] / total, choice
    weights = [math.exp(v - top_value) for v in values]
    total = sum(weights)
    if signal == "entropy":
        weighted_gap = sum(w * (v - top_value)
                           for w, v in zip(weights, values)) / total
        entropy = (math.log(total) - weighted_gap) \
            / math.log(len(values))
        return 1.0 - entropy, choice
    top1 = 1.0 / total
    if signal == "top1":
        return top1, choice
    return top1 - math.exp(second_value - top_value) / total, choice


def confidence(
    scores: Iterable[Any], signal: str = "margin", score_type: str = "logits"
) -> float:
    """One number where larger always means 'safer to commit'."""
    _validate_signal(signal)
    return _confidence_from_signals(signals(scores, score_type), signal)


# Decision lives in spine.py: the one decision record every
# door returns or wraps (action commit/ask/stop/escalate,
# reason, price, guarantee, provenance). Re-exported here so
# ``from .gate import Decision`` and positional construction
# Decision(action, choice, confidence, threshold, label)
# keep working exactly as before.


class Gate:
    """A threshold on one uncertainty signal, priced by decision loss.

    Loss is counted in units of one ask. Asking costs 1. Committing to a
    wrong candidate costs cost_ratio. Committing correctly costs 0.
    So cost_ratio=20 says: one wrong commit is as bad as twenty asks.

    No silent prices (breaking change): cost_ratio and
    answer_reliability have no defaults -- a reliability of 1.0
    (asking always resolves the case) is a price-like assumption,
    not a fact. Pass both explicitly, or pass
    illustrative_prices=True to use the labelled illustrative
    cost_ratio=20 / answer_reliability=1.0; assumed values are
    recorded on self.prices_assumed / self.illustrative_prices
    and labelled in fit_info, evaluate() results and Decision
    provenance/detail, which also echo the answer_reliability
    in force either way.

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

    def __init__(
        self,
        signal: str = "margin",
        cost_ratio: float | None = None,
        score_type: str = "logits",
        answer_reliability: float | None = None,
        top_k: int | None = None,
        illustrative_prices: bool = False,
    ) -> None:
        prices, assumed = _resolve_prices(
            {"cost_ratio": (cost_ratio, 20.0),
             "answer_reliability": (answer_reliability, 1.0)},
            illustrative_prices=illustrative_prices, door="Gate")
        self.thresholds = {}   # cost_ratio -> threshold, set by fit()
        self.threshold = None  # threshold for the primary cost_ratio
        # Budget/target thresholds fitted alongside the priced ones,
        # keyed by name, e.g. "ask_budget=0.1". See fit().
        self.named_thresholds = {}
        self.threshold_info = {}  # name -> what it achieved on calibration
        self.warnings = []        # score sanity warnings from fit()
        self.fit_info = {}        # gold counts from the last fit()
        # Cutoffs that are cheapest at some price, from fit(); this is
        # what lets threshold_for() follow a price that changes live.
        self.price_curve = []
        self.signal = signal
        self.cost_ratio = prices["cost_ratio"]
        self.score_type = score_type
        # Probability that asking actually resolves the case; see the
        # class docstring for the exact loss model.
        self.answer_reliability = prices["answer_reliability"]
        self.top_k = top_k
        self.prices_assumed = assumed
        self.illustrative_prices = bool(assumed)
        # The caller's illustrative opt-in itself, kept apart from
        # illustrative_prices (= something was actually assumed):
        # it also licenses labelled per-case cost fills in
        # fit()/evaluate()/decide() (see _resolve_per_case_costs).
        self._illustrative_opt_in = bool(illustrative_prices)
        self._per_case_prices_assumed = {}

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
            assumed = self.__dict__.get("prices_assumed")
            if assumed and name in assumed:
                # Explicit assignment declares that price; it is
                # no longer an assumed illustrative one.
                assumed = dict(assumed)
                del assumed[name]
                super().__setattr__("prices_assumed", assumed)
                super().__setattr__("illustrative_prices",
                                    bool(assumed))
        else:
            super().__setattr__(name, value)

    def _clear_fitted(self):
        self.thresholds = {}
        self.threshold = None
        self.named_thresholds = {}
        self.threshold_info = {}
        self.fit_info = {}
        self.price_curve = []
        self._per_case_prices_assumed = {}

    def threshold_for(self, cost_ratio: float) -> float:
        """The fitted cutoff when one wrong action costs this many
        questions.

        Works for any price, including ones not passed to fit(), so the
        cutoff can follow a price that changes from case to case: a
        person who was just interrupted, a part that got more valuable.
        A cost ratio of 0 never asks; float("inf") always asks.
        """
        if isinstance(cost_ratio, bool) \
                or not isinstance(cost_ratio, (int, float)) \
                or math.isnan(cost_ratio) or cost_ratio < 0:
            raise ValueError("cost_ratio must be a number >= 0, got %r"
                             % (cost_ratio,))
        if cost_ratio == 0:
            return float("-inf")
        if math.isinf(cost_ratio):
            return float("inf")
        if not self.price_curve:
            raise RuntimeError(
                "this gate has no price curve: call fit() first (gates "
                "saved before 0.11 need refitting to follow a live "
                "price)")
        ask_loss = _ask_loss(cost_ratio, self.answer_reliability)
        best = None
        for threshold, ask_rate, wrong_rate in self.price_curve:
            loss = ask_rate * ask_loss + wrong_rate * cost_ratio
            # Ties go to fewer questions, as in fit().
            if best is None or loss < best[0] - 1e-12 * ask_loss:
                best = (loss, threshold)
        return best[1]

    def _case_threshold(self, error_cost, ask_cost):
        """Cutoff for one case's own prices."""
        if error_cost == 0:
            return float("-inf")
        if ask_cost == 0:
            return float("inf") if self.answer_reliability == 1.0 \
                else self.threshold_for(1e12)
        return self.threshold_for(error_cost / ask_cost)

    def _assumed(self, extra=None):
        """All assumed prices in force: constructor fills, plus
        per-case fills from the last fit(), plus `extra` fills
        from the current call. One merged record, so no output
        labels only part of what was assumed."""
        assumed = dict(getattr(self, "prices_assumed", {}) or {})
        assumed.update(
            getattr(self, "_per_case_prices_assumed", {}) or {})
        if extra:
            assumed.update(extra)
        return assumed

    def _illustrative_allowed(self, illustrative_prices=False):
        return bool(illustrative_prices
                    or getattr(self, "_illustrative_opt_in", False)
                    or getattr(self, "illustrative_prices", False))

    # -- calibration ----------------------------------------------------

    def fit(
        self,
        cases: Iterable[Any],
        gold: Iterable[Any],
        cost_ratios: Iterable[Any] | None = None,
        ask_budget: float | None = None,
        selective_risk_ceiling: float | None = None,
        wrong_commit_ceiling: float | None = None,
        top_k: int | None = None,
        error_costs: Iterable[float] | None = None,
        ask_costs: Iterable[float] | None = None,
        illustrative_prices: bool = False,
    ) -> "Gate":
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

        error_costs/ask_costs: per-case prices aligned with cases.
        Supply both sides complete on known-gold cases, or
        neither: filling a missing side/entry with cost_ratio / 1
        would silently mix the caller's units with ask units, so
        a partial supply raises unless illustrative_prices=True
        (here, or on the Gate constructor), which fills
        error=cost_ratio / ask=1 and records the filled side in
        prices_assumed in fit_info / threshold_info (and on later
        decide()/evaluate() labels, since the threshold was
        fitted under the fill). The priced door then minimises
        mean loss in the caller's units via the shared spine
        sweep -- a confident case whose error costs 100 moves
        the threshold more than a borderline case whose error
        costs 2. Extra cost_ratios rescale error_costs by
        ratio/primary. threshold_info loss fields are in caller
        units and flagged per_case_costs=True; budget/ceiling
        doors are unchanged (rate/risk targets).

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
        per_case_costs = error_costs is not None or ask_costs is not None
        if error_costs is not None:
            error_costs = list(error_costs)
            if len(error_costs) != len(cases):
                raise ValueError("error_costs must align with cases")
        if ask_costs is not None:
            ask_costs = list(ask_costs)
            if len(ask_costs) != len(cases):
                raise ValueError("ask_costs must align with cases")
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
        self.warnings = _dedup_warnings(
            check_scores(cases, gold, self.score_type,
                         self.signal, top_k=self.top_k))
        for note in self.warnings:
            warnings.warn(note["message"], UserWarning, stacklevel=2)
        all_rows = [self._row(scores, g) for scores, g in zip(cases, gold)]
        rows = _known_rows(all_rows, "calibration cases")
        # Per-case costs: both sides complete on known-gold
        # cases, or a labelled illustrative fill -- never a
        # silent mix of caller units with ask units.
        resolved_errors, resolved_asks, per_case_assumed = \
            _resolve_per_case_costs(
                error_costs, ask_costs,
                [c is not None for _, c in all_rows],
                self.cost_ratio,
                illustrative_prices=self._illustrative_allowed(
                    illustrative_prices),
                door="Gate.fit")
        self._per_case_prices_assumed = per_case_assumed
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
            "per_case_costs": per_case_costs,
            **_price_label(self._assumed()),
        }
        error_rate = sum(1 for _, c in rows if not c) / len(rows)
        disc_auroc = _auroc_rows(rows)
        self.fit_info["discrimination"] = {
            "auroc": disc_auroc,
            "min_auroc": DISCRIMINATION_MIN_AUROC,
            "verdict": ("earned" if disc_auroc is not None
                        and disc_auroc >= DISCRIMINATION_MIN_AUROC
                        else "abstain"),
        }
        # A cut fitted on a few cases is mostly noise, and what
        # carries the information is the mistakes, not the row
        # count: 500 cases with 3 errors locate a cut poorly.
        n_wrong = sum(1 for _, ok in rows if not ok)
        self.fit_info["n_wrong_top"] = n_wrong
        self.fit_info["small_sample"] = (
            len(rows) < SMALL_FIT_CASES or n_wrong < SMALL_FIT_ERRORS)
        if self.fit_info["small_sample"]:
            note = {
                "level": "warning", "code": "small_calibration_sample",
                "message":
                    "threshold fitted on %d labelled cases containing "
                    "%d wrong top picks; below about %d cases or %d "
                    "mistakes the cut moves a lot from sample to "
                    "sample and may do worse than a round-number "
                    "cutoff. Compare it with your current cutoff "
                    "(evaluate(incumbent_threshold=...)) before "
                    "deploying." % (len(rows), n_wrong,
                                    SMALL_FIT_CASES, SMALL_FIT_ERRORS)}
            self.warnings.append(note)
            warnings.warn(note["message"], UserWarning, stacklevel=2)
        # One sorted-groups sweep shared by every door: each
        # ratio/budget/ceiling used to re-sort all rows.
        groups = _sorted_groups(rows)
        self.price_curve = _price_curve(rows)
        known_costs = None
        self._fit_known_costs = None
        if per_case_costs:
            known_idx = [i for i, (_, c) in enumerate(all_rows)
                         if c is not None]
            known_costs = (
                [resolved_errors[i] for i in known_idx],
                [resolved_asks[i] for i in known_idx])
            self._fit_known_costs = known_costs
        for ratio in sorted(ratios):
            sweep_row = None
            if per_case_costs:
                scale = ratio / self.cost_ratio
                sweep_row = _spine_best_threshold(
                    [c for c, _ in rows], [ok for _, ok in rows],
                    error_costs=[e * scale
                                 for e in known_costs[0]],
                    ask_costs=known_costs[1],
                    answer_reliability=self.answer_reliability)
                threshold = sweep_row["threshold"]
            else:
                threshold = _best_threshold_rows(
                    rows, ratio, self.answer_reliability,
                    groups=groups)
            self.thresholds[ratio] = threshold
            info = _summarise(rows, threshold, ratio, error_rate,
                              self.answer_reliability)
            if sweep_row is not None:
                always = sum(e * scale for e, (_, ok) in
                             zip(known_costs[0], rows)
                             if not ok) / len(rows)
                ask_all = sum(
                    ask + (1.0 - self.answer_reliability)
                    * e * scale
                    for e, ask in zip(known_costs[0],
                                      known_costs[1])
                    ) / len(rows)
                info.update({
                    "per_case_costs": True,
                    "gate_loss": sweep_row["loss"],
                    "always_commit_loss": always,
                    "always_ask_loss": ask_all,
                    "random_gate_loss": (
                        sweep_row["ask_rate"] * ask_all
                        + (1 - sweep_row["ask_rate"]) * always),
                    "delta_L": sweep_row["loss"] - always,
                    "loss_units": "caller units (per-case costs)",
                })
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
                "answer_reliability": self.answer_reliability,
                **_price_label(self._assumed()),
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
                _append_warning(self.warnings, note)
        self.threshold = self.thresholds[self.cost_ratio]
        if ask_budget is not None:
            self._fit_named(rows, "ask_budget=%g" % ask_budget,
                            _budget_threshold(rows, ask_budget,
                                              groups=groups),
                            "ask_budget", ask_budget)
        if selective_risk_ceiling is not None:
            name = "selective_risk<=%g" % selective_risk_ceiling
            self._fit_named(rows, name, _ceiling_threshold(
                rows, selective_risk_ceiling, "selective_risk",
                groups=groups),
                "selective_risk_ceiling", selective_risk_ceiling)
        if wrong_commit_ceiling is not None:
            name = "wrong_commit<=%g" % wrong_commit_ceiling
            self._fit_named(rows, name, _ceiling_threshold(
                rows, wrong_commit_ceiling, "wrong_commit_rate",
                groups=groups),
                "wrong_commit_ceiling", wrong_commit_ceiling)
        return self

    def _fit_named(self, rows, name, threshold, kind, target):
        self.named_thresholds[name] = threshold
        error_rate = sum(1 for _, c in rows if not c) / len(rows)
        info = _summarise(rows, threshold, self.cost_ratio, error_rate,
                          self.answer_reliability)
        known_costs = getattr(self, "_fit_known_costs", None)
        if known_costs is not None:
            gate_loss = always = ask_all = 0.0
            for (conf, correct), err, ask in zip(
                    rows, known_costs[0], known_costs[1]):
                ask_loss = ask + (1.0
                                  - self.answer_reliability) * err
                ask_all += ask_loss
                always += 0.0 if correct else err
                gate_loss += ask_loss if conf < threshold else (
                    0.0 if correct else err)
            n = len(rows)
            info.update({
                "per_case_costs": True,
                "loss_units": "caller units (per-case costs)",
                "gate_loss": gate_loss / n,
                "always_commit_loss": always / n,
                "always_ask_loss": ask_all / n,
                "delta_L": (gate_loss - always) / n,
                "random_gate_loss": (
                    info["ask_rate"] * ask_all / n
                    + (1 - info["ask_rate"]) * always / n),
            })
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
            "answer_reliability": self.answer_reliability,
            **_price_label(self._assumed()),
        })
        if kind == "ask_budget":
            # Positive when ties (or a coarse confidence grid) kept
            # the achieved ask rate below the requested budget.
            info["budget_undershoot"] = target - info["ask_rate"]
        _add_degeneracy(info, name, "calibration")
        self.threshold_info[name] = info

    def _row(self, scores, gold_index):
        values = _as_list(scores)
        conf, choice = _confidence_and_choice(
            values, self.signal, self.score_type)
        gold = _normalise_gold(gold_index, len(values))
        if gold is None:
            return conf, None
        return conf, gold != KNOWN_WRONG and choice == gold

    def _best_threshold(self, rows, cost_ratio):
        return _best_threshold_rows(rows, cost_ratio,
                                    self.answer_reliability)

    # -- deciding --------------------------------------------------------

    def decide(
        self,
        scores: Iterable[Any],
        labels: Iterable[Any] | None = None,
        cost_ratio: float | None = None,
        threshold_name: str | None = None,
        case_id: Any = None,
        error_cost: float | None = None,
        ask_cost: float | None = None,
        illustrative_prices: bool = False,
    ) -> Decision:
        """Commit or ask for one case; returns a Decision.

        By default uses the priced threshold for cost_ratio (the
        primary one if omitted). Pass threshold_name instead to use
        a budget/target threshold fitted in fit(), e.g.
        threshold_name="ask_budget=0.1" (%g formatting; see fit).
        Passing both cost_ratio and threshold_name is an error: a
        named threshold already has its value, and cost_ratio would
        only price it in evaluation, not change the decision.

        error_cost/ask_cost: this case's prices, both or neither.
        They move the cutoff for this case (see threshold_for), so a
        dearer question is asked less often and a dearer mistake more.
        With threshold_name the named cutoff stays where it is.
        Supplying only one would mix the caller's units with ask
        units for the other, so it raises unless
        illustrative_prices=True (here, or on the constructor),
        which fills error=cost_ratio / ask=1 labelled in
        prices_assumed. The Decision echoes answer_reliability
        in provenance and detail either way.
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
        conf, choice = _confidence_and_choice(
            values, self.signal, self.score_type)
        action = "commit" if conf >= threshold else "ask"
        label = labels[choice] if labels is not None else None
        per_case = error_cost is not None or ask_cost is not None
        assumed = self._assumed()
        if per_case:
            # Both sides or a labelled fill: one declared price
            # plus a silent 1 / cost_ratio would mix numeraires.
            specs = {}
            if error_cost is None:
                specs["error_cost"] = (None, float(self.cost_ratio))
            if ask_cost is None:
                specs["ask_cost"] = (None, 1.0)
            _, filled = _resolve_prices(
                specs,
                illustrative_prices=self._illustrative_allowed(
                    illustrative_prices),
                door="Gate.decide per-case costs; filling only "
                     "one side would mix numeraires")
            assumed.update(filled)
            error_cost = (_validate_price(error_cost, "error_cost")
                          if error_cost is not None
                          else filled["error_cost"])
            ask_cost = (_validate_price(ask_cost, "ask_cost")
                        if ask_cost is not None
                        else filled["ask_cost"])
            if threshold_name is None:
                if self.price_curve:
                    threshold = self._case_threshold(error_cost,
                                                     ask_cost)
                else:
                    warnings.warn(
                        "this gate was saved before 0.11 and cannot "
                        "follow a live price: using the cutoff fitted "
                        "at cost ratio %g. Refit it to fix this."
                        % self.cost_ratio, UserWarning, stacklevel=2)
            action = "commit" if conf >= threshold else "ask"
        ratio = (error_cost / ask_cost
                 if per_case and ask_cost
                 else self.cost_ratio)
        label_prices = _price_label(assumed)
        provenance = {"door": "gate", "signal": self.signal,
                      "score_type": self.score_type,
                      "cost_ratio": ratio,
                      "answer_reliability":
                          self.answer_reliability,
                      "threshold_name": threshold_name,
                      "per_case_costs": per_case,
                      **label_prices}
        detail = {**label_prices,
                  "answer_reliability": self.answer_reliability}
        if per_case:
            provenance["error_cost"] = error_cost
            provenance["ask_cost"] = ask_cost
            detail["error_cost"] = error_cost
            detail["ask_cost"] = ask_cost
        return Decision(
            action, choice, conf, threshold, label,
            reason=("confidence %g >= threshold %g"
                    % (conf, threshold) if action == "commit"
                    else "confidence %g < threshold %g"
                    % (conf, threshold)),
            price=(ask_cost if action == "ask" and per_case else
                   1.0 if action == "ask" else None),
            guarantee="point_estimate", signal=self.signal,
            provenance=provenance,
            detail=detail,
            case_id=case_id)

    def decide_many(
        self,
        cases: Iterable[Any],
        labels: Any = None,
        cost_ratio: float | None = None,
        threshold_name: str | None = None,
    ) -> list[Decision]:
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

    def fit_cases(self, cases: Iterable[Any], **kwargs) -> "Gate":
        """Fit from spine Cases: scores/gold/per-case costs in
        one schema. Explicit error_costs/ask_costs kwargs win."""
        from .spine import case_from_row
        cases = [case_from_row(c) for c in cases]
        kwargs.setdefault(
            "error_costs",
            [c.error_cost for c in cases]
            if any(c.error_cost is not None for c in cases)
            else None)
        kwargs.setdefault(
            "ask_costs",
            [c.ask_cost for c in cases]
            if any(c.ask_cost is not None for c in cases)
            else None)
        return self.fit([list(c.scores) for c in cases],
                        [c.gold for c in cases], **kwargs)

    def decide_case(self, case: Any, **kwargs) -> Decision:
        """Decide one spine Case; decision carries its id and
        per-case prices."""
        from .spine import case_from_row
        case = case_from_row(case)
        kwargs.setdefault("case_id", case.id)
        kwargs.setdefault("error_cost", case.error_cost)
        kwargs.setdefault("ask_cost", case.ask_cost)
        labels = list(case.candidates) or None
        return self.decide(list(case.scores), labels=labels,
                           **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialise fitted gate (see spine.gate_to_dict)."""
        from .spine import gate_to_dict
        return gate_to_dict(self)

    def to_json(self, **kwargs) -> str:
        from .spine import gate_to_json
        return gate_to_json(self, **kwargs)

    @classmethod
    def from_dict(cls, data: Any) -> "Gate":
        """Load a gate saved by to_dict/to_json."""
        from .spine import gate_from_dict
        return gate_from_dict(data)

    @classmethod
    def from_json(cls, text: str | bytes) -> "Gate":
        from .spine import gate_from_json
        return gate_from_json(text)

    def clarify(
        self, scores: Iterable[Any], labels: Iterable[Any] | None = None
    ) -> dict[str, Any]:
        """The question to ask for this case: top two candidates."""
        return clarification_question(scores, labels, self.score_type)

    def flag(
        self,
        scores: Iterable[Any],
        labels: Iterable[Any] | None = None,
        cost_ratio: float | None = None,
        threshold_name: str | None = None,
    ) -> dict[str, Any]:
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
            "answer_reliability": self.answer_reliability,
            **_price_label(self._assumed()),
        }


def _ask_loss(cost_ratio, answer_reliability):
    # Expected ask cost under the library's reliability model (see
    # Gate docstring): 1 for the question, plus with probability
    # 1 - p the wrong-commit cost anyway. Charged on every ask,
    # whether or not the top pick was correct.
    return 1.0 + (1.0 - answer_reliability) * cost_ratio


def _price_curve(rows):
    """Cutoffs that are cheapest at some positive price.

    Each entry is (threshold, ask_rate, wrong_commit_rate) on the
    calibration rows, ordered from fewest questions to most. Loss at
    any price is a weighted sum of the two rates, so only the corners
    of their lower-left boundary can ever be cheapest.
    """
    n = len(rows)
    ordered = sorted(rows)
    wrong_left = sum(1 for _, correct in ordered if not correct)
    points = []
    i = 0
    while i < n:
        points.append((ordered[i][0], i / n, wrong_left / n))
        value = ordered[i][0]
        while i < n and ordered[i][0] == value:
            wrong_left -= not ordered[i][1]
            i += 1
    points.append((float("inf"), 1.0, 0.0))
    hull = []
    for point in points:
        while len(hull) >= 2:
            (_, a1, w1), (_, a2, w2) = hull[-2], hull[-1]
            _, a3, w3 = point
            # Drop the middle corner when it lies on or above the line.
            if (w2 - w1) * (a3 - a1) >= (w3 - w1) * (a2 - a1) - 1e-15:
                hull.pop()
            else:
                break
        hull.append(point)
    return hull


def _cuts(threshold, n):
    """One cutoff per row, from a single cutoff or a list of them."""
    return threshold if isinstance(threshold, list) else [threshold] * n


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


def _mean_loss(rows, threshold, cost_ratio, answer_reliability):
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
    for conf, correct in sorted(rows):
        if groups and groups[-1][0] == conf:
            groups[-1][1] += 1
            groups[-1][2] += 0 if correct else 1
        else:
            groups.append([conf, 1, 0 if correct else 1])
    return [(conf, count, wrong) for conf, count, wrong in groups]


def _best_threshold_rows(rows, cost_ratio, answer_reliability,
                         groups=None):
    """Loss-minimising threshold via the one spine sweep.

    Uniform prices are the per-case sweep's special case
    (error_cost=cost_ratio, ask_cost=1); candidates and tie
    rule (lower threshold / fewer asks) are the spine's.
    ``groups`` accepted for call-site compatibility; the
    sweep sorts once itself.
    """
    return _spine_best_threshold(
        [conf for conf, _ in rows],
        [correct for _, correct in rows],
        error_costs=cost_ratio, ask_costs=1.0,
        answer_reliability=answer_reliability)["threshold"]


def _budget_threshold(rows, ask_budget, groups=None):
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
    if groups is None:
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


def _ceiling_threshold(rows, ceiling, metric, groups=None):
    """Lowest threshold meeting the ceiling on calibration.

    Lowest = fewest asks. metric is "selective_risk" (errors among
    committed) or "wrong_commit_rate" (wrong commits among all).
    Always-ask (threshold inf) meets any ceiling trivially; if only
    that works, inf is returned and threshold_info shows ask_rate 1.
    """
    ceiling = _validate_unit_interval(ceiling, "ceiling")
    n = len(rows)
    if groups is None:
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
    ordered = sorted(rows)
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


def evaluate(
    gate: Gate,
    cases: Iterable[Any],
    gold: Iterable[Any],
    cost_ratios: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    answer_reliability: float | None = None,
    threshold_names: Iterable[Any] | None = None,
    reliability_sensitivity: Iterable[Any] | None = (1.0, 0.9, 0.8),
    error_costs: Iterable[float] | None = None,
    ask_costs: Iterable[float] | None = None,
    illustrative_prices: bool = False,
    incumbent_threshold: float | None = None,
) -> dict[str, Any]:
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
    threshold itself was fitted under the gate's value); an
    explicit override is caller-declared, so it removes
    answer_reliability from prices_assumed in the result and
    every row (other assumed prices stay labelled). Pass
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
    The reliability in force is echoed at top level and on
    every row.

    error_costs/ask_costs: per-case prices, both sides complete
    on known-gold cases or neither -- a partial supply raises
    rather than mixing caller units with ask units, unless
    illustrative_prices=True (here, or on the Gate constructor)
    fills error=cost_ratio / ask=1, recorded in prices_assumed
    at top level and on every row (merged with any constructor
    / fit-time assumed prices).

    incumbent_threshold: the cutoff you run today, e.g. 0.80,
    applied to the top candidate's score on the gate's score_type
    scale (act when top score >= cutoff). Adds "incumbent" to the
    result: per cost ratio, the loss, ask rate and wrong commits of
    your cutoff on the same test cases, and gate_minus_incumbent
    with a paired bootstrap interval. Negative means the fitted
    gate is cheaper; an interval spanning 0 means this test set
    does not show a difference.
    """
    cases = list(cases)
    gold = list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    per_case_costs = error_costs is not None or ask_costs is not None
    if error_costs is not None:
        error_costs = list(error_costs)
        if len(error_costs) != len(cases):
            raise ValueError("error_costs must align with cases")
    if ask_costs is not None:
        ask_costs = list(ask_costs)
        if len(ask_costs) != len(cases):
            raise ValueError("ask_costs must align with cases")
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
    # Per-case costs: both sides complete on known-gold cases,
    # or a labelled illustrative fill -- never silent mixing of
    # caller units with ask units. The merged assumed record
    # (constructor + fit-time + this call) labels every row.
    illustrative_allowed = (
        gate._illustrative_allowed(illustrative_prices)
        if hasattr(gate, "_illustrative_allowed")
        else bool(illustrative_prices
                  or getattr(gate, "illustrative_prices", False)))
    resolved_errors, resolved_asks, per_case_assumed = \
        _resolve_per_case_costs(
            error_costs, ask_costs,
            [c is not None for _, c in all_rows],
            gate.cost_ratio,
            illustrative_prices=illustrative_allowed,
            door="evaluate")
    assumed = (gate._assumed(per_case_assumed)
               if hasattr(gate, "_assumed")
               else {**dict(getattr(gate, "prices_assumed", {})
                            or {}), **per_case_assumed})
    if answer_reliability is not None:
        # Explicit override: the reliability pricing this
        # evaluation is caller-declared, not assumed.
        assumed.pop("answer_reliability", None)
    known_costs = None
    if per_case_costs:
        known_idx = [i for i, (_, c) in enumerate(all_rows)
                     if c is not None]
        known_costs = (
            [resolved_errors[i] for i in known_idx],
            [resolved_asks[i] for i in known_idx])
    error_rate = sum(1 for _, correct in rows if not correct) / len(rows)
    n_groups = len(set(groups)) if groups is not None else None
    # One group cannot be resampled whole (degenerate interval), so
    # the bootstrap falls back to single cases; flag it in the
    # result rather than letting the interval look clustered.
    single_group_fallback = groups is not None and n_groups < 2

    def _per_case_summary(summary, threshold, ratio):
        if not per_case_costs:
            return summary
        scale = ratio / gate.cost_ratio
        gate_loss = always = ask_all = 0.0
        for (conf, correct), err, ask, cut in zip(
                rows, known_costs[0], known_costs[1],
                _cuts(threshold, len(rows))):
            err = err * scale
            ask_loss = ask + (1.0 - reliability) * err
            ask_all += ask_loss
            always += 0.0 if correct else err
            gate_loss += ask_loss if conf < cut else (
                0.0 if correct else err)
        n = len(rows)
        summary.update({
            "per_case_costs": True,
            "loss_units": "caller units (per-case costs)",
            "gate_loss": gate_loss / n,
            "always_commit_loss": always / n,
            "always_ask_loss": ask_all / n,
            "delta_L": (gate_loss - always) / n,
            "random_gate_loss": (
                summary["ask_rate"] * ask_all / n
                + (1 - summary["ask_rate"]) * always / n),
        })
        return summary

    def _live_cuts(ratio):
        """The cutoff decide() would use for each case's own prices."""
        if not per_case_costs or not getattr(gate, "price_curve", None):
            return gate.thresholds[ratio]
        scale = ratio / gate.cost_ratio
        cached = {}
        cuts = []
        for err, ask in zip(known_costs[0], known_costs[1]):
            key = (err * scale, ask)
            if key not in cached:
                cached[key] = gate._case_threshold(*key)
            cuts.append(cached[key])
        return cuts

    results = {}
    bootstrap_jobs = []  # (summary, threshold, ratio)
    for ratio in ratios:
        if ratio not in gate.thresholds:
            raise RuntimeError(
                "gate is not fitted for cost_ratio=%s; fit it on "
                "calibration data with that ratio in the grid; "
                "fitted ratios: %s"
                % (ratio, sorted(gate.thresholds) or "none"))
        threshold = _live_cuts(ratio)
        summary = _per_case_summary(
            _summarise(rows, threshold, ratio, error_rate,
                       reliability), threshold, ratio)
        if isinstance(threshold, list):
            # Each case has its own cutoff; report the one fitted at
            # this ratio, and say that it moves.
            summary["threshold"] = gate.thresholds[ratio]
            summary["threshold_moves_with_price"] = True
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
        summary = _per_case_summary(
            _summarise(rows, threshold, gate.cost_ratio,
                       error_rate, reliability),
            threshold, gate.cost_ratio)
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
                            seed, reliability,
                            known_costs=known_costs,
                            primary_ratio=gate.cost_ratio)
    for (summary, _threshold, _ratio), ci in zip(bootstrap_jobs,
                                                 cis):
        summary["delta_L_ci"] = ci
        summary["answer_reliability"] = reliability
        summary.update(_price_label(assumed))

    incumbent = None
    if incumbent_threshold is not None:
        incumbent = _compare_incumbent(
            gate, cases, gold, rows, ratios, incumbent_threshold,
            reliability, groups, n_boot, seed, known_costs,
            {ratio: _live_cuts(ratio) for ratio in ratios})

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
            fitted_threshold = primary_threshold
            primary_threshold = _live_cuts(gate.cost_ratio)
            for value in seen:
                row = _summarise(rows, primary_threshold,
                                 gate.cost_ratio, error_rate, value)
                if per_case_costs:
                    gate_loss = always = 0.0
                    for (conf, correct), err, ask, cut in zip(
                            rows, known_costs[0], known_costs[1],
                            _cuts(primary_threshold, len(rows))):
                        ask_loss = ask + (1.0 - value) * err
                        always += 0.0 if correct else err
                        gate_loss += ask_loss if conf < cut else (
                            0.0 if correct else err)
                    row = dict(row,
                               gate_loss=gate_loss / len(rows),
                               always_commit_loss=always
                               / len(rows),
                               delta_L=(gate_loss - always)
                               / len(rows),
                               per_case_costs=True)
                sensitivity.append({
                    "answer_reliability": value,
                    "cost_ratio": gate.cost_ratio,
                    "threshold": fitted_threshold,
                    "delta_L": row["delta_L"],
                    "gate_loss": row["gate_loss"],
                    "always_commit_loss":
                        row["always_commit_loss"],
                    "ask_rate": row["ask_rate"],
                    "asks_per_100": row["asks_per_100"],
                    "wrong_commits_per_100":
                        row["wrong_commits_per_100"],
                    "per_case_costs": per_case_costs,
                    **_price_label(assumed),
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
        "incumbent": incumbent,
        "reliability_sensitivity": sensitivity,
        "per_case_costs": per_case_costs,
        **_price_label(assumed),
    }


def _compare_incumbent(gate, cases, gold, rows, ratios, cutoff,
                       reliability, groups, n_boot, seed, known_costs,
                       gate_cuts):
    """Price the cutoff already in production on the same test cases.

    rows are the gate's (confidence, correct) rows for known-gold
    cases, in case order; the incumbent reads the top score of those
    same cases, so the difference is paired case by case.
    """
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) \
            or not math.isfinite(cutoff):
        raise ValueError("incumbent_threshold must be a finite number")
    top_rows = []
    for scores, g in zip(cases, gold):
        values = _as_list(scores)
        label = _normalise_gold(g, len(values))
        if label is None:
            continue
        top, choice = _confidence_and_choice(
            values, "top1", gate.score_type)
        top_rows.append((top, label != KNOWN_WRONG and choice == label))
    n = len(rows)
    asked = sum(1 for top, _ in top_rows if top < cutoff)
    wrong = sum(1 for top, ok in top_rows if top >= cutoff and not ok)
    by_ratio = {}
    for ratio in ratios:
        # Both are "minus always-commit", so their difference is
        # gate minus incumbent, case by case.
        gate_d, inc_d = [
            _case_deltas(r, cut, ratio, reliability,
                         known_costs=known_costs,
                         primary_ratio=gate.cost_ratio)
            for r, cut in ((rows, gate_cuts[ratio]),
                           (top_rows, cutoff))]
        diff = [a - b for a, b in zip(gate_d, inc_d)]
        ci = None
        if n_boot:
            sums, counts = _unit_aggregates(diff, groups)
            ci = _bootstrap_mean_ci_from_units(sums, counts, n_boot,
                                               seed)
        if known_costs is None:
            always = [0.0 if ok else ratio for _, ok in rows]
        else:
            always = [0.0 if ok else err * ratio / gate.cost_ratio
                      for (_, ok), err in zip(rows, known_costs[0])]
        by_ratio[ratio] = {
            "incumbent_loss": (sum(always) + sum(inc_d)) / n,
            "gate_loss": (sum(always) + sum(gate_d)) / n,
            "gate_minus_incumbent": sum(diff) / n,
            "gate_minus_incumbent_ci": ci,
            "verdict": (
                "point estimate only" if ci is None
                else "fitted gate cheaper" if ci[1] < 0
                else "current cutoff cheaper" if ci[0] > 0
                else "no clear difference")}
    return {"threshold": cutoff, "signal": "top1",
            "asks_per_100": 100.0 * asked / n,
            "wrong_commits_per_100": 100.0 * wrong / n,
            "by_cost_ratio": by_ratio}

def _summarise(rows, threshold, cost_ratio, error_rate,
               answer_reliability):
    n = len(rows)
    ask_loss = _ask_loss(cost_ratio, answer_reliability)
    asked = 0
    wrong_commits = 0
    total_loss = 0.0
    for (conf, correct), cut in zip(rows, _cuts(threshold, n)):
        if conf < cut:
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


def _case_deltas(rows, threshold, cost_ratio, answer_reliability,
                 known_costs=None, primary_ratio=None):
    """Per-case delta_L contribution: gate loss - always-commit."""
    out = []
    if known_costs is not None:
        scale = cost_ratio / (primary_ratio or cost_ratio)
        for (conf, correct), err, ask, cut in zip(
                rows, known_costs[0], known_costs[1],
                _cuts(threshold, len(rows))):
            err = err * scale
            ask_loss = ask + (1.0 - answer_reliability) * err
            gate = ask_loss if conf < cut else (
                0.0 if correct else err)
            always = 0.0 if correct else err
            out.append(gate - always)
        return out
    ask = _ask_loss(cost_ratio, answer_reliability)
    for conf, correct in rows:
        gate = ask if conf < threshold else (
            0.0 if correct else cost_ratio)
        always = 0.0 if correct else cost_ratio
        out.append(gate - always)
    return out


def _bootstrap_delta(rows, threshold, cost_ratio, groups, n_boot, seed,
                     answer_reliability):
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0:
        return None
    deltas = _case_deltas(rows, threshold, cost_ratio,
                          answer_reliability)
    sums, counts = _unit_aggregates(deltas, groups)
    return _bootstrap_mean_ci_from_units(sums, counts, n_boot, seed)


def _bootstrap_deltas(rows, jobs, groups, n_boot, seed,
                      answer_reliability, known_costs=None,
                      primary_ratio=None):
    """delta_L CIs for several (summary, threshold, ratio) jobs.

    One shared resample sequence for every job, drawn in
    blocks so memory stays bounded. At large unit counts the
    resamples come from aggregated type counts (same bootstrap
    distribution, different random stream -- see
    _aggregated_bootstrap_cis). Returns a list of CIs aligned
    with jobs; [None] * len(jobs) when n_boot=0.
    """
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0 or not jobs:
        return [None] * len(jobs)
    aggregates = []
    counts = None
    for _summary, threshold, ratio in jobs:
        deltas = _case_deltas(rows, threshold, ratio,
                              answer_reliability,
                              known_costs=known_costs,
                              primary_ratio=primary_ratio)
        sums, job_counts = _unit_aggregates(deltas, groups)
        aggregates.append(sums)
        counts = job_counts
    n_units = len(counts)
    if n_units >= _AGGREGATED_BOOTSTRAP_MIN_UNITS:
        cis = _aggregated_bootstrap_cis(aggregates, counts,
                                        n_boot, seed)
        if cis is not None:
            return cis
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


def risk_coverage(
    gate: "Gate", cases: Iterable[Any], gold: Iterable[Any]
) -> list[dict[str, Any]]:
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


def auroc(
    gate: "Gate", cases: Iterable[Any], gold: Iterable[Any]
) -> float | None:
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


DISCRIMINATION_MIN_AUROC = 0.55

# Below either of these, fit() warns that the cut is unstable. Rules
# of thumb, not theorems: they are where resampled fits on recorded
# decision-model logs stopped losing often to a fixed 0.80 cutoff at
# cost ratio 20. At low cost ratios no sample size makes the gap large.
SMALL_FIT_CASES = 200
SMALL_FIT_ERRORS = 20


def score_discrimination_check(
    cases: Iterable[Any],
    gold: Iterable[Any],
    signal: str = "margin",
    score_type: str = "logits",
    min_auroc: float | None = DISCRIMINATION_MIN_AUROC,
    min_each: Any = 30,
) -> dict[str, Any]:
    """Does the score separate right from wrong at all? Check
    before pricing asks from it.

    Earned-or-abstain, same pattern as the disagreement and
    regression signal checks: verdict "earned" only if the
    signal's AUROC as an error detector on labelled cases is
    at least min_auroc (default 0.55; 0.5 is chance) with at
    least min_each wrong and correct known-gold cases.
    Otherwise "abstain": a threshold on this score spends asks
    near-randomly, and delta_L would price noise.

    Why this exists (2026-12-30, routed paper arXiv:2612.42876,
    abstract-only): in Turkish tax-ruling RAG, retrieval
    similarity stopped separating answerable questions from
    unanswerable hard negatives, so a score-based abstention
    gate broke exactly on the hard slice while a decision-level
    commitment did not. A score can lose discrimination where
    it matters while looking fine in aggregate -- so this also
    reports error rate in the most-confident quartile: if the
    confident slice is still error-heavy, no threshold on this
    score makes committing safe, whatever the AUROC says.
    Gate.fit runs the AUROC part via check_scores and warns
    (code "weak_discrimination"); call this directly for the
    full verdict before pricing.
    """
    _validate_signal(signal)
    _validate_score_type(score_type)
    min_auroc = _validate_unit_interval(min_auroc, "min_auroc")
    cases, gold = list(cases), list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    rows = []
    for scores, g in zip(cases, gold):
        values = _as_list(scores)
        conf, choice = _confidence_and_choice(values, signal,
                                              score_type)
        gold_index = _normalise_gold(g, len(values))
        if gold_index is None:
            continue
        rows.append((conf, gold_index != KNOWN_WRONG
                     and choice == gold_index))
    n_wrong = sum(1 for _, c in rows if not c)
    n_right = len(rows) - n_wrong
    value = _auroc_rows(rows)
    reasons = []
    if n_wrong < min_each or n_right < min_each:
        reasons.append(
            "too few labelled cases to judge discrimination: "
            "%d wrong, %d correct, need at least %d each"
            % (n_wrong, n_right, min_each))
    if value is None:
        reasons.append("AUROC undefined (single-class gold)")
    elif value < min_auroc:
        reasons.append(
            "signal AUROC %.3f below prerequisite %.2f (0.5 is "
            "chance): this score does not separate right from "
            "wrong well enough to price asks from it"
            % (value, min_auroc))
    earned = not reasons
    confident_error = None
    if rows:
        ordered = sorted(rows, reverse=True)
        k = max(1, len(ordered) // 4)
        confident_error = (sum(1 for _, c in ordered[:k] if not c)
                           / k)
    from .spine import EarnedBar
    return {
        "verdict": "earned" if earned else "abstain",
        "bar": EarnedBar("auroc", min_auroc, min_each).verdict(
            value, n_correct=n_right, n_wrong=n_wrong)["bar"],
        "auroc": value,
        "min_auroc": min_auroc,
        "n_known": len(rows),
        "n_wrong": n_wrong,
        "n_correct": n_right,
        "error_rate": (n_wrong / len(rows)) if rows else None,
        "error_rate_most_confident_quartile": confident_error,
        "reasons": reasons,
        "basis": ("AUROC of the gate signal as error detector "
                  "on labelled cases, checked before pricing; "
                  "a score can lose discrimination on hard "
                  "negatives while aggregate accuracy looks "
                  "fine (arXiv:2612.42876, abstract-only)"),
    }


# -- sample size ---------------------------------------------------------


def n_for_selective_risk(
    risk: float = 0.02,
    half_width: float = 0.01,
    coverage: float = 0.85,
    z: float = 1.96,
) -> dict[str, Any]:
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


def n_for_wrong_commit_reduction(
    p_before: float = 0.06,
    p_after: float = 0.03,
    alpha: float | None = 0.05,
    power: float = 0.8,
) -> dict[str, Any]:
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


def _decode_log_bytes(data, what="log file"):
    """Decode logged-scores bytes from whatever exported them.

    UTF-8 (BOM tolerated) is the documented format. UTF-16/32
    with a BOM (Excel "Unicode text") is decoded as labelled.
    Anything else that is not valid UTF-8 is assumed to be
    Windows-1252 -- what Excel's plain "CSV" save writes on
    Windows -- and decoded with a warning naming the assumption,
    instead of dying with a raw UnicodeDecodeError on the first
    accented candidate label. The warning matters: cp1252 is a
    guess, and re-saving as CSV UTF-8 removes it.
    """
    for bom, encoding in ((b"\xff\xfe\x00\x00", "utf-32"),
                          (b"\x00\x00\xfe\xff", "utf-32"),
                          (b"\xff\xfe", "utf-16"),
                          (b"\xfe\xff", "utf-16")):
        if data.startswith(bom):
            return data.decode(encoding)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        warnings.warn(
            "%s is not valid UTF-8; assuming Windows-1252 "
            "(Excel's plain CSV encoding) -- re-save as CSV "
            "UTF-8 to remove the guess" % what,
            UserWarning, stacklevel=3)
        return data.decode("cp1252", errors="replace")


def read_logged_scores(path: str | PathLike[str]) -> AdapterResult:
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

    UTF-8 BOMs are tolerated; UTF-16/32 (Excel "Unicode text")
    is decoded from its BOM, and non-UTF-8 bytes fall back to
    Windows-1252 (Excel's plain CSV encoding) with a warning.
    Conflicting gold or group values within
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
    with open(path, "rb") as handle:
        text = _decode_log_bytes(handle.read(),
                                 "logged-scores CSV")
    with io.StringIO(text, newline="") as handle:
        # csv.reader + column indices, not DictReader: a dict
        # per candidate row dominated CLI load time at 100k
        # cases (~700k rows). Same validation and errors.
        reader = csv.reader(handle)
        fields = next(reader, None) or []
        column = {}
        for index, name in enumerate(fields):
            column[name] = index  # duplicate names: last wins
        missing = [c for c in ("case_id", "candidate", "score")
                   if c not in column]
        if missing:
            raise ValueError(
                "logged-scores CSV is missing required column(s) %s; "
                "found %s" % (missing, fields))
        i_case = column["case_id"]
        i_candidate = column["candidate"]
        i_score = column["score"]
        i_gold = column.get("gold")
        i_group = column.get("group")
        width = len(fields)
        isfinite = math.isfinite
        # Candidate rows for one case are usually consecutive;
        # caching the last entry avoids a dict lookup per row.
        # Interleaved cases still work via by_case.
        last_case_id = None
        last_entry = None
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue  # blank line, as DictReader skipped
            if len(row) < width:
                row = row + [""] * (width - len(row))
            case_id = row[i_case].strip()
            # Candidate/gold/group names repeat across cases;
            # interning keeps one copy instead of one string
            # object per candidate row (~700k at 100k cases).
            candidate = sys.intern(row[i_candidate].strip())
            if not case_id or not candidate:
                raise ValueError(
                    "row %d: case_id and candidate must be non-empty"
                    % line_no)
            raw_score = row[i_score]
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                raise ValueError(
                    "row %d: score %r is not a number"
                    % (line_no, raw_score))
            if not isfinite(score):
                raise ValueError(
                    "row %d: score must be finite, got %r"
                    % (line_no, raw_score))
            if case_id == last_case_id:
                entry = last_entry
            else:
                entry = by_case.get(case_id)
                if entry is None:
                    # [labels, scores, gold, group]
                    entry = by_case[case_id] = [[], [], None, None]
                    order.append(case_id)
                last_case_id, last_entry = case_id, entry
            if candidate in entry[0]:
                raise ValueError(
                    "row %d: duplicate candidate %r in case %r"
                    % (line_no, candidate, case_id))
            entry[0].append(candidate)
            entry[1].append(score)
            if i_gold is not None:
                value = sys.intern(row[i_gold].strip())
                if value:
                    if entry[2] is not None and entry[2] != value:
                        raise ValueError(
                            "row %d: conflicting gold for case %r: "
                            "%r vs %r"
                            % (line_no, case_id, entry[2], value))
                    entry[2] = value
            if i_group is not None:
                value = sys.intern(row[i_group].strip())
                if value:
                    if entry[3] is not None and entry[3] != value:
                        raise ValueError(
                            "row %d: conflicting group for case %r: "
                            "%r vs %r"
                            % (line_no, case_id, entry[3], value))
                    entry[3] = value
    if not order:
        raise ValueError("logged-scores CSV contains no cases")

    cases, gold, labels, groups = [], [], [], []
    for case_id in order:
        entry_labels, entry_scores, entry_gold, entry_group = \
            by_case[case_id]
        if len(entry_scores) < 2:
            raise ValueError("case %r has fewer than two candidates"
                             % (case_id,))
        cases.append(entry_scores)
        labels.append(entry_labels)
        groups.append(entry_group)
        if entry_gold is None:
            gold.append(None)
        elif entry_gold in (KNOWN_WRONG, "!wrong"):
            gold.append(KNOWN_WRONG)
        elif entry_gold in entry_labels:
            gold.append(entry_labels.index(entry_gold))
        else:
            # Correct candidate not among the logged ones: the top
            # pick is known wrong (partial gold), as in from_topk.
            gold.append(KNOWN_WRONG)
    return AdapterResult(cases, gold, labels, groups,
                         case_ids=order)


# -- logged scores writer + temperature --------------------------------


def write_logged_scores(
    cases: Iterable[Any],
    gold: Iterable[Any],
    labels: Iterable[Any] | None,
    path: str | PathLike[str],
    top_k: int | None = None,
    groups: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
) -> Any:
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

    path_text = str(path).lower()
    if path_text.endswith((".jsonl", ".ndjson")):
        with open(path, "w", encoding="utf-8",
                  newline="\n") as handle:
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


def fit_temperature(
    cases: Iterable[Any],
    gold: Iterable[Any],
    temperatures: Iterable[Any] | None = None,
) -> dict[str, Any]:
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
    improvement. Verified 2026-12-22 on BANKING77 / FEVER /
    AG News / HotpotQA held-out halves: NLL improved 0.17-0.90
    and ECE collapsed on every source, budget-door delta_L was
    neutral, and the price door worsened on AG News -- re-check
    with evaluate() after scaling, especially the price door,
    and do not scale by default.

    gold: candidate index per case; None/KNOWN_WRONG cases are
    excluded (NLL needs the correct candidate). temperatures:
    candidate grid (default geometric, 0.05..64, extended past
    either end while the optimum sits on the boundary -- small
    similarity scores can need T << 0.05, extreme saturation
    T >> 64; a user-supplied grid is respected as given); the
    best grid point is refined by golden-section search on log T
    between its neighbours. Cost is O(grid * cases * candidates).

    Returns {"temperature", "nll", "nll_at_1", "n", "n_excluded",
    "at_grid_boundary"} -- nll_at_1 is the unscaled NLL, so
    whether scaling helped calibration likelihood is stated, not
    assumed; at_grid_boundary is True when the optimum is still
    on the grid edge (user grid, or the extension limit), in
    which case a warning is issued and T is a bound, not an
    optimum.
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
    if temperatures is None:
        # Extend past a boundary optimum instead of silently
        # returning the grid edge as if it were the optimum.
        for _ in range(40):
            if best_t == grid[0] and grid[0] > 1e-4:
                new_t = grid[0] / math.sqrt(2.0)
                grid.insert(0, new_t)
            elif best_t == grid[-1] and grid[-1] < 1e4:
                new_t = grid[-1] * math.sqrt(2.0)
                grid.append(new_t)
            else:
                break
            scored.append((nll(new_t), new_t))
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
    at_boundary = best_t in (grid[0], grid[-1])
    if at_boundary:
        warnings.warn(
            "fit_temperature optimum is at the grid boundary "
            "(T=%g); treat it as a bound, not an optimum, and "
            "consider a wider temperatures grid" % best_t,
            UserWarning, stacklevel=2)
    return {
        "temperature": best_t,
        "nll": best_nll,
        "nll_at_1": nll(1.0),
        "n": len(rows),
        "n_excluded": excluded,
        "at_grid_boundary": at_boundary,
    }


def apply_temperature(cases: Iterable[Any], temperature: float) -> Any:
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


def clarification_question(
    scores: Iterable[Any],
    labels: Iterable[Any] | None = None,
    score_type: str = "logits",
) -> dict[str, Any]:
    """The question to ask when the gate says ask: top two candidates.

    Returns structured data, not prose to parse:
        {"question": "wrench or hammer?",
         "options": [{"index": 0, "label": "wrench", "prob": 0.52},
                     {"index": 1, "label": "hammer", "prob": 0.41}],
         "margin": 0.11}
    Without labels, candidates are named by index ("candidate 0").
    """
    _validate_score_type(score_type)
    values = _as_list(scores)
    sig, probs = _signals_and_probs(values, score_type)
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
        "margin": sig["margin"],
    }


# -- score sanity checks ---------------------------------------------------


def check_scores(
    cases: Iterable[Any],
    gold: Iterable[Any] | None = None,
    score_type: str = "logits",
    signal: str = "margin",
    top_k: int | None = None,
) -> list[dict[str, Any]]:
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
    # not crash on the very scores it exists to flag. One pass
    # collecting everything later checks need: at 100k cases the
    # old version rescanned every score half a dozen times (and
    # rebuilt set(bad_rows) per case -- quadratic in bad rows).
    numeric = []
    bad_rows = []
    isfinite = math.isfinite
    all_constant = True
    for i, case in enumerate(cases):
        try:
            row = list(map(float, case))
        except (TypeError, ValueError):
            row = []
            for v in case:
                try:
                    row.append(float(v))
                except (TypeError, ValueError):
                    row.append(float("nan"))
        numeric.append(row)
        if not all(map(isfinite, row)):
            bad_rows.append(i)
        elif not row or min(row) != max(row):
            all_constant = False
    if bad_rows:
        notes.append({
            "level": "warning", "code": "non_finite_scores",
            "message": "%d of %d cases contain non-finite scores "
                       "(first at case %d); fitting rejects these. "
                       "Fix or drop those cases first."
                       % (len(bad_rows), len(cases), bad_rows[0]),
        })
    bad_set = set(bad_rows)
    finite_cases = [row for i, row in enumerate(numeric)
                    if i not in bad_set]
    counts = set(len(c) for c in cases)

    if gold is not None:
        high = low = n = 0
        for i, (scores, g) in enumerate(zip(numeric, gold)):
            if i in bad_set or not scores:
                continue
            try:
                gold_index = _normalise_gold(g, len(scores))
            except ValueError:
                continue  # invalid gold errors at fit time, not here
            if gold_index is None or gold_index == KNOWN_WRONG:
                continue
            n += 1
            if scores.index(max(scores)) == gold_index:
                high += 1
            if scores.index(min(scores)) == gold_index:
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
        negative = []
        over = []
        offending = []
        for i, row in enumerate(numeric):
            if any(v < 0 for v in row if math.isfinite(v)):
                negative.append(i)
            if any(v > 1.0 for v in row if math.isfinite(v)):
                over.append(i)
            if i not in bad_set:
                total = sum(row)
                if abs(total - 1.0) > 0.05:
                    offending.append((i, total))
        if negative:
            notes.append({
                "level": "warning", "code": "negative_probabilities",
                "message": "%d cases contain negative probabilities "
                           "(first at case %d); they are clipped to "
                           "zero before renormalising, which changes "
                           "the margins. Check the score type."
                           % (len(negative), negative[0]),
            })
        if over:
            notes.append({
                "level": "warning", "code": "probabilities_above_one",
                "message": "%d cases contain probabilities above 1 "
                           "(first at case %d); these do not look "
                           "like probabilities. Check the score type."
                           % (len(over), over[0]),
            })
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
        # One pass: unit-interval check, largest spread, and the
        # margin-share saturation share. Margin-share: the range
        # cutoff alone misses models whose margins pile up at 1
        # without extreme ranges (FEVER NB: max range 35, 22% of
        # margins > 0.99, thresholds at 0.9999999999). Either
        # trigger, one note. Margin from top two raw scores:
        # (1 - exp(second-top)) / sum(exp(v-top)), no full
        # probability list per case.
        seen_value = False
        all_unit = True
        max_spread = None
        n_margins = 0
        n_saturated = 0
        exp = math.exp
        for row in finite_cases:
            if not row:
                continue
            seen_value = True
            lo, hi = min(row), max(row)
            if all_unit and (lo < 0.0 or hi > 1.0):
                all_unit = False
            spread = hi - lo
            if max_spread is None or spread > max_spread:
                max_spread = spread
            if len(row) >= 2:
                ordered = sorted(row)
                top, second = ordered[-1], ordered[-2]
                total = sum(exp(v - top) for v in row)
                margin = (1.0 - exp(second - top)) / total
                n_margins += 1
                if margin > 0.99:
                    n_saturated += 1
        if seen_value and all_unit:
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
        saturated_share = (n_saturated / n_margins
                           if n_margins else 0.0)
        range_saturated = bool(max_spread is not None
                               and max_spread > 50.0)
        if range_saturated or saturated_share >= 0.10:
            facts = []
            if range_saturated:
                facts.append("largest per-case score range is %.0f"
                             % max_spread)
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
        max_spread = max((max(row) - min(row)
                          for row in finite_cases if row),
                         default=None)
        if max_spread is not None and max_spread > 50.0:
            notes.append({
                "level": "warning", "code": "score_scale_saturated",
                "message": "largest per-case score range is %.0f; "
                           "the entropy signal is softmax-based "
                           "and saturates at this scale even "
                           "though the raw margin does not. "
                           "Prefer signal='margin' for raw "
                           "scores, or divide by a temperature "
                           "(fit_temperature/apply_temperature)."
                           % max_spread,
            })

    if gold is not None and finite_cases:
        # Discrimination check before pricing (2026-12-30):
        # warn when the signal barely separates right from
        # wrong on labelled cases. Only with enough of both
        # classes to judge; score_discrimination_check is the
        # full verdict.
        rows = []
        for i, (scores, g) in enumerate(zip(numeric, gold)):
            if i in bad_set or not scores:
                continue
            try:
                gold_index = _normalise_gold(g, len(scores))
            except ValueError:
                continue
            if gold_index is None:
                continue
            try:
                conf, choice = _confidence_and_choice(
                    scores, signal, score_type)
            except ValueError:
                continue
            rows.append((conf, gold_index != KNOWN_WRONG
                         and choice == gold_index))
        n_wrong = sum(1 for _, c in rows if not c)
        if n_wrong >= 30 and len(rows) - n_wrong >= 30:
            value = _auroc_rows(rows)
            if value is not None and \
                    value < DISCRIMINATION_MIN_AUROC:
                notes.append({
                    "level": "warning",
                    "code": "weak_discrimination",
                    "message": "signal %r barely separates right "
                               "from wrong on labelled cases "
                               "(AUROC %.3f, 0.5 is chance): "
                               "pricing asks from this score "
                               "spends them near-randomly, and "
                               "scores can lose discrimination "
                               "exactly on hard negatives. Run "
                               "score_discrimination_check, try "
                               "another signal, or use a "
                               "decision-level commitment instead "
                               "of a score threshold."
                               % (signal, value),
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
    if finite_cases and all_constant:
        notes.append({
            "level": "warning", "code": "constant_scores",
            "message": "every case has identical candidate scores; "
                       "there is no ranking for the gate to read.",
        })
    return notes


# -- per-group report --------------------------------------------------------


def group_report(
    gate: "Gate",
    cases: Iterable[Any],
    gold: Iterable[Any],
    groups: Iterable[Any],
    cost_ratio: float | None = None,
    threshold_name: str | None = None,
    answer_reliability: float | None = None,
) -> dict[str, Any]:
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
        summary["answer_reliability"] = reliability
        summary.update(_price_label(
            gate._assumed() if hasattr(gate, "_assumed")
            else getattr(gate, "prices_assumed", {})))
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


def shift_check(
    gate: "Gate",
    calibration_cases: Iterable[Any],
    calibration_gold: Iterable[Any],
    new_cases: Iterable[Any],
    new_gold: Iterable[Any],
    cost_ratio: float | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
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
        summary["answer_reliability"] = reliability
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
        "answer_reliability": reliability,
        "threshold": threshold,
        **_price_label(
            gate._assumed() if hasattr(gate, "_assumed")
            else getattr(gate, "prices_assumed", {})),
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
    not depend on confidence -- so, uncapped, whichever effective
    price is lower dominates the other tier at every confidence
    and the fitted gate collapses to two actions (commit + the
    cheaper tier). That is a property of constant tier losses,
    not a fitting bug: with illustrative prices (ask 1 reliable,
    escalate 5 reliable, via illustrative_prices=True) escalate is
    dominated and its rate is
    0; making escalate cheaper/more reliable enough flips the
    domination onto ask. fit() warns about the dominated tier,
    `dominated_tier` names it ("ask"/"escalate"), and evaluate()
    repeats it.

    What makes all three actions real is a capacity on the
    cheaper tier -- the usual operational fact that the cheap
    reviewers (or the cheap strong model) can only take so many
    cases. ask_capacity / escalate_capacity cap the share of
    calibration cases routed to that tier (e.g. ask_capacity=
    0.10: reviewers can take 10 cases per 100). When the cheap
    tier's capacity binds, the overflow non-commits go to the
    expensive tier instead of committing, and the marginal ask
    effectively costs the escalate price -- the tier loss stops
    being constant exactly where the capacity binds. The
    lowest-confidence cases escalate and the next band asks:
    under constant tier losses which non-commits ask versus
    escalate does not change expected loss (only the counts
    do), so the ordering is loss-neutral and puts the hardest
    cases with the expensive tier. A capacity on the expensive
    tier alone rescues nothing (the cheap tier still takes
    everything); a capacity that does not bind on calibration
    leaves the expensive tier unused there, and fit() says so.
    Capacities bind on calibration, like Gate's ask_budget:
    on shifted data the achieved rates can exceed them, and
    evaluate() reports the rates and any excess rather than
    pretending the cap travels with the thresholds.

    Confidence-dependent reliability (ask resolves easy cases
    but not hard ones) would also break the domination, but it
    is deliberately not modelled: logged scores contain no ask
    outcomes, so band reliabilities would be numbers the user
    invents. Capacity is a number operations already knows.

    Changing any price, reliability, capacity, signal,
    score_type or top_k after fit() invalidates the fitted
    thresholds; refit replaces them and a failed refit leaves
    the gate unfitted.

    No silent prices (breaking change): cost_ratio, ask_price,
    escalate_price, answer_reliability and escalate_reliability
    have no defaults -- a reliability of 1.0 (the tier always
    resolves the case) is a price-like assumption, not a fact.
    Pass them explicitly, or pass illustrative_prices=True to
    use the labelled illustrative cost_ratio=20, ask_price=1,
    escalate_price=5, answer_reliability=1.0,
    escalate_reliability=1.0; assumed values are recorded on
    self.prices_assumed / self.illustrative_prices and labelled
    in fit_info, evaluate() results and Decision
    provenance/detail, which also echo both reliabilities in
    force either way.
    """

    _INVALIDATING = ("signal", "cost_ratio", "ask_price",
                     "escalate_price", "score_type",
                     "answer_reliability", "escalate_reliability",
                     "top_k", "ask_capacity", "escalate_capacity")

    def __init__(
        self,
        signal: str = "margin",
        cost_ratio: float | None = None,
        ask_price: float | None = None,
        escalate_price: float | None = None,
        score_type: str = "logits",
        answer_reliability: float | None = None,
        escalate_reliability: float | None = None,
        top_k: int | None = None,
        ask_capacity: float | None = None,
        escalate_capacity: float | None = None,
        illustrative_prices: bool = False,
    ) -> None:
        prices, assumed = _resolve_prices(
            {"cost_ratio": (cost_ratio, 20.0),
             "ask_price": (ask_price, 1.0),
             "escalate_price": (escalate_price, 5.0),
             "answer_reliability": (answer_reliability, 1.0),
             "escalate_reliability": (escalate_reliability, 1.0)},
            illustrative_prices=illustrative_prices,
            door="EscalationGate")
        self.ask_threshold = None       # below: ask or escalate
        self.escalate_threshold = None  # below: escalate
        self.warnings = []
        self.fit_rates = {}  # calibration action rates, set by fit()
        # tier -> capacity bound (within one case) on calibration
        self.capacity_binding = {}
        self.fit_info = {}
        self.signal = signal
        self.cost_ratio = prices["cost_ratio"]
        self.ask_price = prices["ask_price"]
        self.escalate_price = prices["escalate_price"]
        self.score_type = score_type
        self.answer_reliability = prices["answer_reliability"]
        self.escalate_reliability = prices["escalate_reliability"]
        self.top_k = top_k
        self.ask_capacity = ask_capacity
        self.escalate_capacity = escalate_capacity
        self.prices_assumed = assumed
        self.illustrative_prices = bool(assumed)
        self._illustrative_opt_in = bool(illustrative_prices)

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
            elif name in ("ask_capacity", "escalate_capacity"):
                value = (None if value is None else
                         _validate_unit_interval(value, name))
            sentinel = object()
            old = self.__dict__.get(name, sentinel)
            super().__setattr__(name, value)
            if (old is not sentinel and old != value
                    and self.ask_threshold is not None):
                self.ask_threshold = None
                self.escalate_threshold = None
                self.fit_rates = {}
                self.capacity_binding = {}
                self.fit_info = {}
            assumed = self.__dict__.get("prices_assumed")
            if assumed and name in assumed:
                # Explicit assignment declares that price; it is
                # no longer an assumed illustrative one.
                assumed = dict(assumed)
                del assumed[name]
                super().__setattr__("prices_assumed", assumed)
                super().__setattr__("illustrative_prices",
                                    bool(assumed))
        else:
            super().__setattr__(name, value)

    def _row(self, scores, gold_index):
        values = _as_list(scores)
        conf, choice = _confidence_and_choice(
            values, self.signal, self.score_type)
        gold = _normalise_gold(gold_index, len(values))
        if gold is None:
            return conf, None
        return conf, gold != KNOWN_WRONG and choice == gold

    @property
    def effective_ask_price(self):
        return self.ask_price + (1 - self.answer_reliability) \
            * self.cost_ratio

    @property
    def effective_escalate_price(self):
        return self.escalate_price \
            + (1 - self.escalate_reliability) * self.cost_ratio

    @property
    def _cheaper_tier(self):
        if self.effective_escalate_price < self.effective_ask_price:
            return "escalate"
        return "ask"  # ties go to ask

    @property
    def dominated_tier(self):
        """Tier that can never be chosen at current prices/caps.

        "escalate" when asking is effectively cheaper-or-equal
        and uncapped, "ask" when escalating is effectively
        cheaper and uncapped. None when the cheaper tier has a
        capacity below 1: then the expensive tier is reachable
        whenever that capacity binds (whether it binds on a
        given calibration set is in fit_rates / the fit
        warnings). See the class docstring.
        """
        cheaper = self._cheaper_tier
        capacity = (self.ask_capacity if cheaper == "ask"
                    else self.escalate_capacity)
        if capacity is not None and capacity < 1.0:
            return None
        return "escalate" if cheaper == "ask" else "ask"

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

    def _search(self, groups, n, ask_capacity, escalate_capacity):
        """Exact constrained threshold pair, O(n log n).

        States are confidence prefixes: state j routes the
        lowest-confidence a_j cases away from commit (threshold
        = next distinct confidence, or inf), of which the
        lowest e escalate and a_j - e ask. Loss separates:
          ask*a_j + (esc-ask)*e + cost_ratio*wrong_above(a_j)
        so for each a_j the best feasible e is an endpoint of
        the capacity-feasible interval -- smallest when
        escalate is the expensive tier, largest when it is the
        cheap one. One sweep over a_j with bisect for e, instead
        of O(n^2) over pairs (or a quantile grid, which could
        miss a capacity by a whole grid step). Ties in loss keep
        the smaller a_j: fewer non-commits for the same loss.
        Returns (ask_threshold, escalate_threshold, counts).
        """
        total_wrong = sum(wrong for _, _, wrong in groups)
        prefix_counts = [0]
        wrong_below = [0]
        for _, count, wrong in groups:
            prefix_counts.append(prefix_counts[-1] + count)
            wrong_below.append(wrong_below[-1] + wrong)
        thresholds = [groups[0][0] - 1e-9] + [
            groups[j][0] for j in range(1, len(groups))] + [
            float("inf")]
        ask = self.effective_ask_price
        esc = self.effective_escalate_price
        ask_cap = (None if ask_capacity is None
                   else ask_capacity * n)
        esc_cap = (None if escalate_capacity is None
                   else escalate_capacity * n)
        best = None
        for j, a in enumerate(prefix_counts):
            lo = 0.0 if ask_cap is None else max(0.0, a - ask_cap)
            hi = float(a) if esc_cap is None else min(a, esc_cap)
            if lo > hi + 1e-9:
                continue
            if esc >= ask:
                e_index = bisect.bisect_left(
                    prefix_counts, lo - 1e-9)
            else:
                e_index = bisect.bisect_right(
                    prefix_counts, hi + 1e-9) - 1
            if e_index < 0 or e_index > j:
                continue
            e = prefix_counts[e_index]
            if e < lo - 1e-9 or e > hi + 1e-9:
                continue  # tied group straddles the capacity
            loss = (esc * e + ask * (a - e)
                    + self.cost_ratio
                    * (total_wrong - wrong_below[j])) / n
            if best is None or loss < best[0] - 1e-12:
                best = (loss, thresholds[j], thresholds[e_index],
                        a, e)
        # a = e = 0 is always feasible, so best is never None.
        _, ask_threshold, escalate_threshold, a, e = best
        # Canonicalise empty bands to +-inf: a dominated tier
        # must not fire on out-of-calibration-range confidences
        # just because its threshold sat at the calibration
        # minimum (exact search) instead of -inf (the old grid).
        if e == 0:
            escalate_threshold = float("-inf")
        if a == e:
            ask_threshold = escalate_threshold
        counts = {"commit": n - a, "ask": a - e, "escalate": e}
        return ask_threshold, escalate_threshold, counts

    def fit(
        self,
        cases: Iterable[Any],
        gold: Iterable[Any],
        top_k: int | None = None,
    ) -> "EscalationGate":
        """Fit ask/escalate thresholds on calibration cases.

        Exact loss-minimising threshold pair (over observed
        confidences, tied groups together) subject to the tier
        capacities. Warns when a tier is dominated, or when a
        capacity meant to rescue the expensive tier does not
        bind on calibration so that tier is still unused there
        (see class docstring). fit_rates records the calibration
        commit/ask/escalate rates; capacity_binding says, per
        capped tier, whether removing that cap would route more
        than the capacity to it.
        """
        self.ask_threshold = None
        self.escalate_threshold = None
        self.warnings = []
        self.fit_rates = {}
        self.capacity_binding = {}
        self.fit_info = {}
        if top_k is not None:
            self.top_k = top_k
        cases, gold = list(cases), list(gold)
        _check_aligned(("cases", cases), ("gold", gold))
        self.warnings = _dedup_warnings(
            check_scores(cases, gold, self.score_type,
                         self.signal, top_k=self.top_k))
        for note in self.warnings:
            warnings.warn(note["message"], UserWarning, stacklevel=2)
        rows = _known_rows([self._row(s, g)
                            for s, g in zip(cases, gold)],
                           "calibration cases")
        groups = _sorted_groups(rows)
        n = len(rows)
        ask = self.effective_ask_price
        esc = self.effective_escalate_price
        (self.ask_threshold, self.escalate_threshold,
         counts) = self._search(groups, n, self.ask_capacity,
                                self.escalate_capacity)
        self.fit_rates = {name: counts[name] / n for name in counts}
        # A capacity binds if removing it (keeping the other)
        # would route more than the capacity to that tier. The
        # fitted rate alone cannot say this under ties: a tied
        # group straddling the cap undershoots it while the cap
        # still changes the optimum.
        for tier, capacity in (("ask", self.ask_capacity),
                               ("escalate",
                                self.escalate_capacity)):
            if capacity is None:
                continue
            _, _, uncapped = self._search(
                groups, n,
                None if tier == "ask" else self.ask_capacity,
                None if tier == "escalate"
                else self.escalate_capacity)
            self.capacity_binding[tier] = (
                uncapped[tier] / n > capacity + 1e-12)
        dominated = self.dominated_tier
        cheaper = self._cheaper_tier
        expensive = "escalate" if cheaper == "ask" else "ask"
        note = None
        if dominated is not None and self.fit_rates[dominated] == 0.0:
            note = {
                "level": "warning",
                "code": "escalation_tier_dominated",
                "message": (
                    "EscalationGate: the %s tier is dominated "
                    "(effective ask price %.3g vs effective "
                    "escalate price %.3g; tier losses do not "
                    "depend on confidence and the cheaper tier "
                    "is uncapped, so it always wins) and its "
                    "calibration rate is 0 -- this gate is "
                    "really two-action (commit + %s). Cap the "
                    "%s tier (ask_capacity/escalate_capacity) "
                    "if its throughput really is limited; see "
                    "the EscalationGate docstring."
                    % (dominated, ask, esc, cheaper, cheaper)),
            }
        elif (dominated is None
                and self.fit_rates[expensive] == 0.0):
            if self.fit_rates[cheaper] == 0.0:
                message = (
                    "EscalationGate: neither tier is used on "
                    "calibration (commit everywhere is cheapest "
                    "at these prices/capacities); the %s tier "
                    "is reachable only if prices or capacities "
                    "change." % expensive)
                code = "escalation_tiers_unused"
            else:
                message = (
                    "EscalationGate: the %s capacity (%.3g) "
                    "does not bind on calibration (%s rate "
                    "%.3g), so the %s tier is unused there "
                    "and this gate is two-action on this data; "
                    "it fires only if the %s share rises past "
                    "the capacity. Lower the capacity or "
                    "accept two actions."
                    % (cheaper,
                       self.ask_capacity if cheaper == "ask"
                       else self.escalate_capacity,
                       cheaper, self.fit_rates[cheaper],
                       expensive, cheaper))
                code = "escalation_capacity_not_binding"
            note = {"level": "warning", "code": code,
                    "message": message}
        if note is not None:
            _append_warning(self.warnings, note)
        self.fit_info = {
            "n": n,
            "cost_ratio": self.cost_ratio,
            "ask_price": self.ask_price,
            "escalate_price": self.escalate_price,
            "answer_reliability": self.answer_reliability,
            "escalate_reliability": self.escalate_reliability,
            "fit_rates": dict(self.fit_rates),
            **_price_label(getattr(self, "prices_assumed", {})),
        }
        return self

    def decide(
        self, scores: Iterable[Any], labels: Iterable[Any] | None = None
    ) -> Decision:
        """Commit, ask, or escalate for one case."""
        if self.ask_threshold is None:
            raise RuntimeError("gate is not fitted; call fit() first")
        values = _as_list(scores)
        if labels is not None and len(labels) != len(values):
            raise ValueError("labels must align with scores "
                             "(%d labels, %d scores)"
                             % (len(labels), len(values)))
        conf, choice = _confidence_and_choice(
            values, self.signal, self.score_type)
        if conf < self.escalate_threshold:
            action, threshold = "escalate", self.escalate_threshold
        elif conf < self.ask_threshold:
            action, threshold = "ask", self.ask_threshold
        else:
            action, threshold = "commit", self.ask_threshold
        label = labels[choice] if labels is not None else None
        price_label = _price_label(
            getattr(self, "prices_assumed", {}))
        return Decision(
            action, choice, conf, threshold, label,
            price=(self.ask_price if action == "ask" else
                   self.escalate_price if action == "escalate"
                   else None),
            guarantee="point_estimate", signal=self.signal,
            provenance={"door": "escalation",
                        "signal": self.signal,
                        "score_type": self.score_type,
                        "cost_ratio": self.cost_ratio,
                        "ask_price": self.ask_price,
                        "escalate_price": self.escalate_price,
                        "answer_reliability":
                            self.answer_reliability,
                        "escalate_reliability":
                            self.escalate_reliability,
                        **price_label},
            detail={**price_label,
                    "answer_reliability":
                        self.answer_reliability,
                    "escalate_reliability":
                        self.escalate_reliability})

    def evaluate(
        self, cases: Iterable[Any], gold: Iterable[Any]
    ) -> dict[str, Any]:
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
        dominated = self.dominated_tier
        cheaper = self._cheaper_tier
        expensive = "escalate" if cheaper == "ask" else "ask"
        if dominated is not None and counts[dominated] == 0:
            degeneracy = (
                "the %s tier is dominated at these prices "
                "(effective ask %.3g vs effective escalate "
                "%.3g, cheaper tier uncapped) and its rate "
                "is 0; this is a two-action gate"
                % (dominated, self.effective_ask_price,
                   self.effective_escalate_price))
        elif dominated is None and counts[expensive] == 0:
            degeneracy = (
                "the %s tier is unused on these cases (rate "
                "0); it is reachable only when the %s "
                "capacity binds, which it did not here"
                % (expensive, cheaper))
        else:
            degeneracy = None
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
            "dominated_tier": dominated,
            "effective_ask_price": self.effective_ask_price,
            "effective_escalate_price":
                self.effective_escalate_price,
            "ask_capacity": self.ask_capacity,
            "escalate_capacity": self.escalate_capacity,
            "answer_reliability": self.answer_reliability,
            "escalate_reliability": self.escalate_reliability,
            # Capacities bind on calibration; shifted data can
            # exceed them. Report the excess, do not hide it.
            "capacity_exceeded": {
                tier: (capacity is not None
                       and counts[tier] / n > capacity + 1e-12)
                for tier, capacity in
                (("ask", self.ask_capacity),
                 ("escalate", self.escalate_capacity))},
            "degeneracy": degeneracy,
            **_price_label(getattr(self, "prices_assumed", {})),
        }
