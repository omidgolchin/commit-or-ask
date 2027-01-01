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
import warnings
from dataclasses import dataclass, field

from commit_or_ask._core import (_bootstrap_mean_ci, _price_label,
                    _resolve_prices)

# Echoed as ``ask_loss_model`` on every decision and in
# evaluate_regression output: asking is modelled as
# resolving the case perfectly at a flat ask_cost, with no
# reliability parameter. A noisy expert/test is not priced
# here -- inflate ask_cost, or use screening.
ASK_LOSS_MODEL = (
    "perfect resolution, flat ask_cost: asking resolves the "
    "case at the declared flat ask price, with no "
    "reliability parameter")

REGRESSION_CAVEAT = ("Interval width ranks realised loss on "
                     "calibration; it is not a probability the "
                     "prediction is right, and conformal coverage "
                     "of the interval does not transfer to the "
                     "auto-committed subset.")
REGRESSION_SIGNALS = ("width", "relative_width", "tail_risk")

# Signal-validity prerequisite (narrowed 2026-12-30): on
# calibration, Spearman rank correlation between the
# uncertainty signal and realised asymmetric loss must reach
# this, else the gate abstains -- threshold=inf, asks
# nothing, delta_L 0 by construction, verdict in
# signal_validity -- instead of spending asks on a signal
# that does not rank loss. Width
# anti-ranked loss on superconductivity (delta +0.03
# harmful) and was null on AI4I; it paid on concrete
# strength. require_valid_signal=False is the knowing
# override for comparison arms.
REGRESSION_MIN_SPEARMAN = 0.10


def _no_silent_prices(specs, illustrative_prices, door):
    """Resolve price params with no silent defaults.

    specs: {name: (value_or_None, illustrative_value)}. A missing
    (None) value raises unless illustrative_prices=True, in
    which case the illustrative value is used and reported in
    the returned assumed dict {name: illustrative_value} so
    every output can label it as assumed, not the caller's.
    Returns (values dict, assumed dict).
    """
    values, assumed = _resolve_prices(specs, illustrative_prices,
                                      door)
    if not isinstance(values, dict):
        values = dict(zip(specs, values))
    if isinstance(assumed, dict):
        assumed = dict(assumed)
    elif assumed is True:
        assumed = {k: spec[1] for k, spec in specs.items()
                   if spec[0] is None}
    elif assumed:
        assumed = {k: specs[k][1] for k in assumed}
    else:
        assumed = {}
    return values, assumed


def _assumed_label(assumed):
    """Human label for assumed illustrative prices, or None."""
    if not assumed:
        return None
    # _core._price_label(assumed) is the dict form spread into
    # result dicts ({"illustrative_prices": bool,
    # "prices_assumed": {...}}); this is its human-string form
    # for reasons / CLI headers.
    prices = _price_label(assumed)["prices_assumed"]
    return ("illustrative prices assumed (not your prices): "
            + ", ".join("%s=%g" % kv
                        for kv in prices.items()))



def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and \
                values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs, ys):
    if len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx = sum(rx) / len(rx); my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else None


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
    # "commit" / "ask" normally. When the signal-validity
    # prerequisite abstains (see RegressionGate), action is
    # "abstain_commit" -- NOT "commit": the gate asks nothing
    # and the prediction stands (always-commit baseline), but a
    # caller branching on action == "commit" must not silently
    # auto-commit on a signal that did not earn the gate.
    # Check ``abstained`` / ``auto_commit`` before acting.
    action: str
    prediction: float
    uncertainty: float
    threshold: float
    caveat: str = REGRESSION_CAVEAT
    abstained: bool = False
    # False exactly when abstained: committing is the caller's
    # explicit choice then, never this gate's recommendation.
    auto_commit: bool = True
    signal_verdict: str = None  # "earned" / "abstain" / None
    reason: str = None
    # Illustrative prices the gate assumed because the caller
    # omitted them under illustrative_prices=True, e.g.
    # {"ask_cost": 1.0}. Empty when every price was declared.
    prices_assumed: dict = field(default_factory=dict)
    ask_loss_model: str = ASK_LOSS_MODEL

    @property
    def illustrative_prices(self):
        return bool(self.prices_assumed)

    def as_decision(self):
        """Spine Decision. abstain_commit maps to stop: the
        gate recommends nothing and auto_commit stays False;
        native action preserved in provenance."""
        from commit_or_ask.spine import as_decision
        action = ("stop" if self.action == "abstain_commit"
                  else self.action)
        return as_decision(
            action, choice=self.prediction,
            confidence=self.uncertainty,
            threshold=self.threshold, reason=self.reason,
            guarantee="point_estimate", door="regression",
            signal="uncertainty (larger is worse)",
            native_action=self.action,
            abstained=self.abstained,
            auto_commit=(self.auto_commit
                         and action == "commit"),
            signal_verdict=self.signal_verdict,
            prices_assumed=dict(self.prices_assumed),
            illustrative_prices=self.illustrative_prices,
            ask_loss_model=self.ask_loss_model)

    @property
    def decision(self):
        return self.as_decision()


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
    Ask loss model: ask_cost flat, ask assumed to resolve the
    case (no reliability parameter -- if your expert/test is
    noisy, inflate ask_cost or use screening; see
    docs/reliability.md). If the uncertainty signal does not
    rank realised loss on calibration, the gate abstains:
    decide() returns action="abstain_commit", abstained=True,
    auto_commit=False (prediction stands, nothing asked) so
    no caller auto-commits silently on an unearned signal.
    signal: width = upper-lower; relative_width divides by
    |prediction|+eps; tail_risk = expected asymmetric loss if
    actual were uniform on [lower,upper] (a ranking device, not
    a distributional claim).

    Prices have no silent defaults (breaking change):
    ask_cost / over_cost / under_cost default to None and
    omitting any of them raises, unless
    illustrative_prices=True, which fills the old defaults
    (1.0 each) as explicitly illustrative prices -- recorded
    in ``prices_assumed`` and labelled on every decision and
    in evaluate_regression output. Symmetric 1/1/1 pricing is
    a placeholder, not a claim that over- and under-prediction
    cost the same in your units.
    """

    def __init__(self, ask_cost=None, over_cost=None,
                 under_cost=None,
                 signal="width", require_valid_signal=True,
                 min_spearman=REGRESSION_MIN_SPEARMAN,
                 illustrative_prices=False):
        prices, self.prices_assumed = _no_silent_prices(
            {"ask_cost": (ask_cost, 1.0),
             "over_cost": (over_cost, 1.0),
             "under_cost": (under_cost, 1.0)},
            illustrative_prices, "regression RegressionGate")
        ask_cost = prices["ask_cost"]
        over_cost = prices["over_cost"]
        under_cost = prices["under_cost"]
        self.illustrative_prices = bool(self.prices_assumed)
        if any(not math.isfinite(float(v)) or float(v) < 0
               for v in (ask_cost, over_cost, under_cost)):
            raise ValueError("costs must be finite and non-negative")
        if signal not in REGRESSION_SIGNALS:
            raise ValueError("signal must be one of %r"
                             % (REGRESSION_SIGNALS,))
        self.ask_cost = float(ask_cost)
        self.over_cost, self.under_cost = float(over_cost), float(under_cost)
        self.signal = signal
        self.require_valid_signal = require_valid_signal
        self.min_spearman = float(min_spearman)
        self.threshold = None
        self.ask_loss_model = ASK_LOSS_MODEL
        self.signal_validity = None
        self.abstained = False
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
        self.abstained = False
        rows = [(self.uncertainty(c), self._loss(c.prediction, a))
                for c, a in zip(cases, actuals) if a is not None]
        if not rows:
            raise ValueError("no calibration cases with actuals")
        rho = _spearman([r[0] for r in rows], [r[1] for r in rows])
        from commit_or_ask.spine import EarnedBar
        bar = EarnedBar("spearman", self.min_spearman, min_each=0)
        earned = bar.verdict(rho)["verdict"] == "earned"
        self.signal_validity = {
            "bar": bar.verdict(rho)["bar"],
            "spearman_signal_loss": rho,
            "min_spearman": self.min_spearman,
            "n_calibration": len(rows),
            "verdict": "earned" if earned else "abstain",
            "ask_loss_model": ASK_LOSS_MODEL,
            "basis": ("rank correlation of uncertainty signal "
                      "with realised asymmetric loss on "
                      "calibration; width anti-ranked loss on "
                      "superconductivity and was null on AI4I "
                      "(2026-12-26), so an unranked signal "
                      "abstains instead of asking at random"),
        }
        if not earned and self.require_valid_signal:
            self.abstained = True
            self.threshold = math.inf
            note = ("regression signal %r does not rank realised "
                    "loss on calibration (Spearman %s vs "
                    "prerequisite %.2f): gate abstains, asks "
                    "nothing (always-commit baseline). Fix the "
                    "interval/signal, or "
                    "pass require_valid_signal=False to run the "
                    "arm knowingly."
                    % (self.signal,
                       "%.3f" % rho if rho is not None else "undefined",
                       self.min_spearman))
            self.warnings.append(note)
            warnings.warn(note, UserWarning, stacklevel=2)
            return self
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
        verdict = (self.signal_validity or {}).get("verdict")
        assumed = dict(getattr(self, "prices_assumed", {}) or {})
        label = _assumed_label(assumed)
        if getattr(self, "abstained", False):
            reason = ("signal did not earn the gate on "
                      "calibration; gate abstains (asks "
                      "nothing, prediction stands) -- do not "
                      "auto-commit on this decision")
            if label:
                reason += "; " + label
            return RegressionDecision(
                "abstain_commit", float(case.prediction), u,
                self.threshold, abstained=True,
                auto_commit=False, signal_verdict=verdict,
                reason=reason, prices_assumed=assumed)
        return RegressionDecision(
            "commit" if u <= self.threshold else "ask",
            float(case.prediction), u, self.threshold,
            signal_verdict=verdict, reason=label,
            prices_assumed=assumed)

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
        "delta_vs_commit_ci": (_bootstrap_mean_ci(d, n_boot, seed)
                               or (None, None)),
        "selective_mae": (sum(r[3] for r in committed) / len(committed)
                          if committed else None),
        "mae_always_commit": sum(r[3] for r in rows) / n,
        "signal_validity": getattr(gate, "signal_validity", None),
        "abstained": bool(getattr(gate, "abstained", False)),
        "prices_assumed": dict(
            getattr(gate, "prices_assumed", {}) or {}),
        "illustrative_prices": bool(
            getattr(gate, "prices_assumed", {}) or {}),
        "price_label": _assumed_label(
            getattr(gate, "prices_assumed", {}) or {}),
        "ask_loss_model": ASK_LOSS_MODEL,
        "caveat": REGRESSION_CAVEAT,
    }
