"""Selective regression: numeric commit, asymmetric loss, priced ask.

The system predicts a number and a plan commits to it (order
quantity, dose, remaining-life maintenance date). Over- and
under-prediction rarely cost the same. This module gates the
numeric commit: commit the prediction, or ask (human/expert/test
reveals a better value, priced at ask_cost in loss units).
Uncertainty signal from the prediction interval the caller
already has (conformal/quantile wrappers own interval
construction; see interop.from_prediction_intervals for the
threshold-crossing shape). Interval width is not P(correct);
it is ranked against realised asymmetric loss on calibration.
"""
import math
import random
from dataclasses import dataclass

from .cascade import _boot_ci

REGRESSION_CAVEAT = ("Interval width ranks realised loss on "
                     "calibration; it is not a probability the "
                     "prediction is right, and conformal coverage "
                     "of the interval does not transfer to the "
                     "auto-committed subset.")
REGRESSION_SIGNALS = ("width", "relative_width", "tail_risk")


@dataclass
class RegressionCase:
    prediction: float
    lower: float = None
    upper: float = None
    actual: float = None
    case_id: object = None
    group: object = None


@dataclass
class RegressionDecision:
    action: str  # "commit" or "ask"
    prediction: float
    uncertainty: float
    threshold: float
    caveat: str = REGRESSION_CAVEAT


def _as_case(c):
    if isinstance(c, RegressionCase):
        return c
    if isinstance(c, dict):
        return RegressionCase(**{k: v for k, v in c.items()
                                 if k in RegressionCase.__dataclass_fields__})
    raise TypeError("cases must be RegressionCase or dict")


class RegressionGate:
    """Commit a numeric prediction or ask, priced asymmetrically.

    Commit loss = over_cost*max(pred-actual,0)
                + under_cost*max(actual-pred,0), in caller units.
    Ask loss = ask_cost in the same units (declare it; e.g. set
    ask_cost = cost of expert review converted to loss units).
    signal: width = upper-lower; relative_width divides by
    |prediction|+eps; tail_risk = expected asymmetric loss if
    actual were uniform on [lower,upper] (a ranking device, not
    a distributional claim).
    """

    def __init__(self, ask_cost=1.0, over_cost=1.0, under_cost=1.0,
                 signal="width"):
        if ask_cost < 0 or over_cost < 0 or under_cost < 0:
            raise ValueError("costs must be non-negative")
        if signal not in REGRESSION_SIGNALS:
            raise ValueError("signal must be one of %r"
                             % (REGRESSION_SIGNALS,))
        self.ask_cost = float(ask_cost)
        self.over_cost, self.under_cost = float(over_cost), float(under_cost)
        self.signal = signal
        self.threshold = None
        self.warnings = []

    def uncertainty(self, case):
        case = _as_case(case)
        if case.lower is None or case.upper is None:
            raise ValueError("regression cases need lower/upper interval; "
                             "wrap your interval library's output")
        lo, hi, p = float(case.lower), float(case.upper), float(case.prediction)
        if hi < lo:
            raise ValueError("upper < lower interval")
        if self.signal == "width":
            return hi - lo
        if self.signal == "relative_width":
            return (hi - lo) / (abs(p) + 1e-9)
        # tail_risk: E asym loss, actual ~ Uniform[lo,hi]
        if hi == lo:
            return self._loss(p, lo)
        over = self.over_cost * max(p - lo, 0.0) ** 2 / (2 * (hi - lo)) \
            if p > lo else 0.0
        under = self.under_cost * max(hi - p, 0.0) ** 2 / (2 * (hi - lo)) \
            if p < hi else 0.0
        return over + under

    def _loss(self, pred, actual):
        return (self.over_cost * max(pred - actual, 0.0)
                + self.under_cost * max(actual - pred, 0.0))

    def fit(self, cases, actual=None, ask_budget=None):
        """Price door by default; ask_budget=fraction fits the
        budget door (ask the most uncertain fraction)."""
        cases = [_as_case(c) for c in cases]
        actuals = actual if actual is not None else [c.actual for c in cases]
        rows = [(self.uncertainty(c), self._loss(c.prediction, a))
                for c, a in zip(cases, actuals) if a is not None]
        if not rows:
            raise ValueError("no calibration cases with actuals")
        if ask_budget is not None:
            if not 0.0 <= ask_budget <= 1.0:
                raise ValueError("ask_budget is a fraction in [0,1]")
            unc = sorted(r[0] for r in rows)
            k = int(round(ask_budget * len(unc)))
            if k == 0:
                self.threshold = math.inf
            elif k >= len(unc):
                self.threshold = -math.inf
            else:  # midpoint so ties at the cut still ask ~budget
                self.threshold = (unc[-k - 1] + unc[-k]) / 2
            return self
        cand = sorted(set(r[0] for r in rows)) + [math.inf]
        best, best_loss = None, math.inf
        for thr in cand:
            loss = sum(l if u <= thr else self.ask_cost
                       for u, l in rows) / len(rows)
            if loss < best_loss - 1e-12:
                best, best_loss = thr, loss
        self.threshold = best
        return self

    def decide(self, case):
        if self.threshold is None:
            raise RuntimeError("gate is not fitted; call fit() first")
        case = _as_case(case)
        u = self.uncertainty(case)
        return RegressionDecision(
            "commit" if u <= self.threshold else "ask",
            float(case.prediction), u, self.threshold)

    def decide_many(self, cases):
        return [self.decide(c) for c in cases]


def evaluate_regression(gate, cases, actual=None, n_boot=1000, seed=0):
    cases = [_as_case(c) for c in cases]
    actuals = actual if actual is not None else [c.actual for c in cases]
    rows = []
    for c, a in zip(cases, actuals):
        if a is None:
            continue
        u = gate.uncertainty(c)
        loss = gate._loss(c.prediction, a)
        ask = u > gate.threshold
        rows.append((loss, gate.ask_cost if ask else loss, ask,
                     abs(c.prediction - a)))
    if not rows:
        raise ValueError("no test cases with actuals")
    n = len(rows)
    ask_rate = sum(r[2] for r in rows) / n
    rand = sum((1 - ask_rate) * r[0] + ask_rate * gate.ask_cost
               for r in rows) / n
    d = [r[1] - r[0] for r in rows]
    committed = [r for r in rows if not r[2]]
    return {
        "n": n, "threshold": gate.threshold, "ask_rate": ask_rate,
        "loss_gate": sum(r[1] for r in rows) / n,
        "loss_always_commit": sum(r[0] for r in rows) / n,
        "loss_always_ask": gate.ask_cost,
        "loss_random_matched": rand,
        "delta_vs_commit": sum(d) / n,
        "delta_vs_commit_ci": _boot_ci(d, n_boot, seed),
        "selective_mae": (sum(r[3] for r in committed) / len(committed)
                          if committed else None),
        "mae_always_commit": sum(r[3] for r in rows) / n,
        "caveat": REGRESSION_CAVEAT,
    }
