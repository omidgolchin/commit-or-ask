"""Ask because something is missing, not only because the model is unsure.

A model can be confident about "put it there" when nothing says what "it"
is. Its confidence then hides the problem. This gate adds one or more
missing-information signals to the confidence and learns, from labelled
cases, how much each one should count. It then picks the cheapest cutoff
on the combined score.

A signal is any number that grows when information is missing: a model's
own 0-1 rating of how ambiguous an instruction is, how many readings fit
the scene, or the share of required fields left empty (missing_fields).

Ask loss model: unresolved-wrong -- ask = 1 + (1 - answer_reliability)
* cost_ratio. Unified table: docs/reliability.md in the repository.
"""

import math
import random

from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.assurance import _fit_logistic, _sigmoid
from commit_or_ask.spine import as_decision, best_threshold

MISSING_CAVEAT = (
    "Fitted on labelled cases like yours. In a new setting the cutoff can "
    "be too strict or too loose, so check it there before relying on it.")
# Keeps the weights finite when a signal separates the cases perfectly.
_RIDGE = 0.01


def missing_fields(required, given, options=None):
    """Which required details are absent or have several readings?

    required: field names the action cannot run without.
    given: {field: value}; None, "" or an absent field counts as missing.
    options: {field: [values that fit the scene]}; a field with no value
        and exactly one option is not missing, it is that option.

    Returns {"missing": [...], "share": 0-1, "question": str or None}.
    A plain rule, not a model: it finds empty fields, not subtle doubt.
    """
    required = list(required)
    if not required:
        raise ValueError("required must name at least one field")
    options = options or {}
    missing = [field for field in required
               if given.get(field) in (None, "")
               and len(options.get(field) or ()) != 1]
    question = None
    if missing:
        first = missing[0]
        choices = [str(c) for c in options.get(first) or ()]
        question = "Which %s?" % first
        if choices:
            listed = (choices[0] if len(choices) == 1 else
                      ", ".join(choices[:-1]) + " or " + choices[-1])
            question = "Which %s: %s?" % (first, listed)
    return {"missing": missing, "share": len(missing) / len(required),
            "question": question}


class MissingInfoGate:
    """Act or ask from confidence plus missing-information signals.

    cost_ratio: how many questions one wrong action is worth.
    answer_reliability: chance that asking settles the case.
    """

    def __init__(self, cost_ratio=None, answer_reliability=None,
                 illustrative_prices=False):
        prices, self.prices_assumed = _resolve_prices(
            {"cost_ratio": (cost_ratio, 20.0),
             "answer_reliability": (answer_reliability, 1.0)},
            illustrative_prices=illustrative_prices, door="MissingInfoGate")
        self.cost_ratio = float(prices["cost_ratio"])
        self.answer_reliability = float(prices["answer_reliability"])
        if not (math.isfinite(self.cost_ratio) and self.cost_ratio > 0):
            raise ValueError("cost_ratio must be positive")
        if not 0.0 <= self.answer_reliability <= 1.0:
            raise ValueError("answer_reliability must be in [0, 1]")
        self.signals = None
        self.weights = None
        self.threshold = None
        self.confidence_threshold = None

    def fit(self, confidence, missing, was_right, groups=None, folds=5,
            seed=0):
        """Learn the weights and the cutoff from labelled cases.

        confidence: the model's 0-1 confidence in its top choice.
        missing: one {signal: number} per case, same signals throughout.
        was_right: whether acting on the top choice was right.
        groups: one id per case when cases belong together.
        """
        confidence, missing, right = _aligned(confidence, missing, was_right)
        if len(set(right)) < 2:
            raise ValueError("fit() needs both right and wrong cases")
        self.signals = sorted(missing[0])
        rows = [self._features(c, m) for c, m in zip(confidence, missing)]
        self.weights = _fit_logistic(rows, right, ridge=_RIDGE)
        # The cutoff is chosen on scores from weights that did not see the
        # case; scores from the full fit would look better than they are.
        scores = [0.0] * len(rows)
        for held_out in _folds(len(rows), groups, folds, seed):
            fit_rows = [r for i, r in enumerate(rows) if i not in held_out]
            fit_right = [r for i, r in enumerate(right) if i not in held_out]
            weights = (_fit_logistic(fit_rows, fit_right, ridge=_RIDGE)
                       if len(set(fit_right)) > 1 else self.weights)
            for i in held_out:
                scores[i] = _score(weights, rows[i])
        self.threshold = self._cheapest(scores, right)
        self.confidence_threshold = self._cheapest(confidence, right)
        return self

    def _cheapest(self, scores, right):
        return best_threshold(
            scores, [bool(r) for r in right], error_costs=self.cost_ratio,
            ask_costs=1.0,
            answer_reliability=self.answer_reliability)["threshold"]

    def _features(self, confidence, missing):
        if sorted(missing) != self.signals:
            raise ValueError("expected the signals %s, got %s"
                             % (self.signals, sorted(missing)))
        clipped = min(max(float(confidence), 0.005), 0.995)
        return ([1.0, math.log(clipped / (1.0 - clipped))]
                + [float(missing[name]) for name in self.signals])

    def probability_right(self, confidence, missing):
        """Estimated chance that acting is right."""
        if self.weights is None:
            raise RuntimeError("call fit() first")
        return _score(self.weights, self._features(confidence, missing))

    def decide(self, confidence, missing, question=None, case_id=None):
        """Commit or ask for one case; returns a Decision."""
        score = self.probability_right(confidence, missing)
        ask = score < self.threshold
        return as_decision(
            "ask" if ask else "commit", confidence=score,
            threshold=self.threshold, door="missing_info",
            guarantee="point_estimate", case_id=case_id,
            question=question if ask else None, caveat=MISSING_CAVEAT,
            reason="estimated chance of being right %.2f %s cutoff %.2f"
                   % (score, "<" if ask else ">=", self.threshold),
            detail={"missing": dict(missing),
                    **_price_label(self.prices_assumed)})

    def evaluate(self, confidence, missing, was_right, groups=None,
                 n_boot=2000, seed=0):
        """Cost per case on new cases, against simpler policies."""
        if self.weights is None:
            raise RuntimeError("call fit() first")
        confidence, missing, right = _aligned(confidence, missing, was_right)
        scores = [self.probability_right(c, m)
                  for c, m in zip(confidence, missing)]
        ask_loss = 1.0 + (1.0 - self.answer_reliability) * self.cost_ratio

        def losses(values, cutoff):
            return [ask_loss if value < cutoff else
                    (0.0 if ok else self.cost_ratio)
                    for value, ok in zip(values, right)]

        policies = {
            "always_act": losses(confidence, float("-inf")),
            "always_ask": losses(confidence, float("inf")),
            "confidence_only": losses(confidence, self.confidence_threshold),
            "with_missing_info": losses(scores, self.threshold)}
        ours = policies["with_missing_info"]
        n = len(right)
        return {
            "n": n,
            "cost_per_case": {k: sum(v) / n for k, v in policies.items()},
            "minus_confidence_only": _difference(
                ours, policies["confidence_only"], groups, n_boot, seed),
            "minus_always_ask": _difference(
                ours, policies["always_ask"], groups, n_boot, seed),
            "cost_ratio": self.cost_ratio,
            "answer_reliability": self.answer_reliability,
            "caveat": MISSING_CAVEAT,
            **_price_label(self.prices_assumed),
        }


def _score(weights, row):
    return _sigmoid(sum(w * x for w, x in zip(weights, row)))


def _aligned(confidence, missing, was_right):
    confidence = [float(c) for c in confidence]
    missing, right = list(missing), [int(bool(r)) for r in was_right]
    if not len(confidence) == len(missing) == len(right):
        raise ValueError("confidence, missing and was_right must align "
                         "(%d, %d, %d)" % (len(confidence), len(missing),
                                           len(right)))
    if not confidence:
        raise ValueError("need at least one case")
    if any(not 0.0 <= c <= 1.0 for c in confidence):
        raise ValueError("confidence must be between 0 and 1")
    return confidence, missing, right


def _folds(n, groups, folds, seed):
    by_group = {}
    for i in range(n):
        by_group.setdefault(i if groups is None else groups[i], []).append(i)
    units = list(by_group.values())
    random.Random(seed).shuffle(units)
    return [{i for unit in units[k::folds] for i in unit}
            for k in range(min(folds, len(units)))]


def _difference(ours, other, groups, n_boot, seed):
    """Mean difference with a 95% interval, resampling whole groups."""
    totals = {}
    for i, (a, b) in enumerate(zip(ours, other)):
        key = i if groups is None else groups[i]
        total, count = totals.get(key, (0.0, 0))
        totals[key] = (total + a - b, count + 1)
    units = list(totals.values())
    mean = sum(t for t, _ in units) / len(ours)
    if not n_boot or len(units) < 2:
        return {"mean": mean, "interval": None}
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        sample = rng.choices(units, k=len(units))
        draws.append(sum(t for t, _ in sample) / sum(c for _, c in sample))
    draws.sort()
    return {"mean": mean, "interval": (draws[int(0.025 * n_boot)],
                                       draws[int(0.975 * n_boot) - 1])}
