"""Defer-to-model cascade: cheap commits when sure, expensive takes rest.

Same priced decision as commit-or-ask, with "ask" replaced by
"defer to a more expensive model": deferral costs compute (and
latency), not human time, and the expensive model can still be
wrong -- its error rate is priced, not assumed away. Threshold
fitted on calibration cases carrying both models' scores;
evaluated held-out against always-cheap, always-expensive and
random deferral at the matched rate.

Ask loss model: measured-error deferral -- defer = cheap + defer_cost
+ latency price + cost_ratio if the expensive pick is wrong (no human).
Cases without expensive outputs would price deferral as
perfect/always-correct -- an assumption, not a measurement -- so
fit()/decide()/evaluate_cascade() raise on absent expensive outputs
unless illustrative_prices=True (on the gate or the call) opts in,
in which case prices_assumed labels
expensive_outputs='perfect (assumed)' wherever it is in force.
Unified table: docs/reliability.md.

Learning-to-defer adapter: models trained to defer (Madras et al.;
Mozannar & Sontag) emit a deferral score; ``from_deferral_scores``
turns that score into cascade cases (confidence = 1 - deferral
score). Training such a model is their ground; pricing its
deferral threshold is ours. Adapter tested on documented shapes,
not live installs.
"""
import math
from dataclasses import dataclass, field

from commit_or_ask._core import (
    _bootstrap_mean_ci,
    _price_label,
    _resolve_prices,
    _validate_cost_ratio,
    _validate_price,
)
from commit_or_ask.gate import confidence as _confidence

CASCADE_CAVEAT = ("Deferral is priced compute, not a human answer: "
                  "the expensive model can still be wrong, and its "
                  "measured error is in the loss only where "
                  "expensive outputs were supplied. Where they are "
                  "absent, deferral is priced perfect/always-correct "
                  "only under an explicit illustrative_prices=True "
                  "opt-in, labelled prices_assumed "
                  "expensive_outputs='perfect (assumed)' -- never "
                  "measured. Thresholds are calibration point "
                  "estimates, no finite-sample guarantee.")


@dataclass
class CascadeCase:
    cheap_scores: object = None
    expensive_scores: object = None
    gold: object = None
    case_id: object = None
    group: object = None
    confidence: float = None  # override, e.g. learning-to-defer
    cheap_choice: object = None
    expensive_choice: object = None


@dataclass
class CascadeDecision:
    action: str  # "commit" (cheap) or "defer" (expensive)
    choice: object
    confidence: float
    threshold: float
    caveat: str = CASCADE_CAVEAT
    illustrative_prices: bool = False
    prices_assumed: dict = field(default_factory=dict)
    cheap_latency: float = None
    expensive_latency: float = None

    def as_decision(self):
        """Spine Decision: defer maps to escalate (to the
        expensive model), stated in provenance."""
        from commit_or_ask.spine import as_decision
        return as_decision(
            "escalate" if self.action == "defer" else self.action,
            choice=self.choice, confidence=self.confidence,
            threshold=self.threshold,
            reason=("defer to expensive model" if
                    self.action == "defer" else
                    "cheap model commits"),
            guarantee="point_estimate", door="cascade",
            caveat=self.caveat,
            native_action=self.action,
            cheap_latency=self.cheap_latency,
            expensive_latency=self.expensive_latency,
            illustrative_prices=self.illustrative_prices,
            prices_assumed=dict(self.prices_assumed))

    @property
    def decision(self):
        return self.as_decision()


def _choice(scores):
    vals = list(scores)
    return max(range(len(vals)), key=lambda i: vals[i])


def _conf(case, signal, score_type):
    if case.confidence is not None:
        return float(case.confidence)
    return _confidence(case.cheap_scores, signal=signal,
                       score_type=score_type)


def _as_case(c):
    if isinstance(c, CascadeCase):
        return c
    if isinstance(c, dict):
        return CascadeCase(**{k: v for k, v in c.items()
                              if k in CascadeCase.__dataclass_fields__})
    raise TypeError("cases must be CascadeCase or dict, got %r" % type(c))


def _lacks_expensive(case):
    return (case.expensive_scores is None
            and case.expensive_choice is None)


def _perfect_deferral_warning(n_missing, n, where):
    """Label for cases with no expensive-model output: their
    deferral loss is priced as if the expensive model were
    always right -- a perfect-deferral assumption that flatters
    the cascade, stated wherever it is in force."""
    return ("%d of %d %s cases lack expensive-model outputs "
            "(no expensive_scores/expensive_choice): deferral "
            "for those cases is priced as perfect/always-correct "
            "(perfect-deferral assumption, labelled prices_assumed "
            "expensive_outputs='perfect (assumed)'), which flatters "
            "the cascade; supply expensive outputs to price the "
            "expensive model's real error"
            % (n_missing, n, where))


def _require_expensive_outputs(n_missing, n, where, allowed):
    """Absent expensive outputs price deferral as perfect: that
    assumption needs an explicit illustrative_prices=True opt-in
    (gate constructor, fit, or the call itself), never a warning
    alone."""
    if n_missing and not allowed:
        raise ValueError(
            "%d of %d %s cases lack expensive-model outputs "
            "(no expensive_scores/expensive_choice): pricing "
            "deferral for them would assume the expensive model "
            "is perfect/always-correct. Supply expensive outputs "
            "to price its real error, or pass "
            "illustrative_prices=True to opt in to that labelled "
            "assumption (prices_assumed "
            "expensive_outputs='perfect (assumed)')"
            % (n_missing, n, where))


def _assumed_with_expensive(assumed, missing):
    assumed = dict(assumed or {})
    if missing:
        assumed["expensive_outputs"] = "perfect (assumed)"
    return assumed


class CascadeGate:
    """Priced deferral threshold between a cheap and expensive model.

    Loss per case (ask units): commit = cheap_cost + wrong*cost_ratio;
    defer = cheap_cost + defer_cost + expensive_wrong*cost_ratio
    + latency_price * extra_latency. defer_cost is the extra compute
    of the expensive model in the same units as one ask (declare it;
    no price is invented -- see illustrative_prices below).
    latency_budget: if set and cheap+expensive latency exceeds it,
    deferral is unavailable and the gate commits (declared, warned
    in evaluate via n_latency_blocked).

    No silent prices (breaking change): cost_ratio, defer_cost,
    cheap_cost, latency_price, cheap_latency and
    expensive_latency have no defaults -- a latency of 0 (the
    expensive model answers instantly) is a price-like
    assumption, not a fact, and mean_latency / latency_budget
    arithmetic built on it would be silently wrong. Pass them
    explicitly, or pass illustrative_prices=True to use the
    labelled illustrative cost_ratio=20, defer_cost=1,
    cheap_cost=0, latency_price=0, cheap_latency=0,
    expensive_latency=0; assumed values are recorded on
    self.prices_assumed / self.illustrative_prices and labelled
    in fit_info, evaluate_cascade() results and CascadeDecision
    / Decision provenance, which also echo both latencies in
    force either way.

    Absent expensive outputs are the same kind of assumption:
    fit(), a deferring decide() and evaluate_cascade() raise
    when a case carries no expensive_scores/expensive_choice,
    because pricing its deferral would assume the expensive
    model is perfect/always-correct. Pass
    illustrative_prices=True (here, or on fit/decide/
    evaluate_cascade) to opt in; the assumption is then
    labelled prices_assumed
    expensive_outputs='perfect (assumed)' in fit_info, the
    CascadeDecision (whose defer choice is None -- no expensive
    output was supplied to choose from) and the evaluation.
    """

    def __init__(self, signal="margin", cost_ratio=None, defer_cost=None,
                 cheap_cost=None, score_type="probabilities",
                 cheap_latency=None, expensive_latency=None,
                 latency_price=None, latency_budget=None,
                 illustrative_prices=False):
        prices, assumed = _resolve_prices(
            {"cost_ratio": (cost_ratio, 20.0),
             "defer_cost": (defer_cost, 1.0),
             "cheap_cost": (cheap_cost, 0.0),
             "latency_price": (latency_price, 0.0),
             "cheap_latency": (cheap_latency, 0.0),
             "expensive_latency": (expensive_latency, 0.0)},
            illustrative_prices=illustrative_prices,
            door="CascadeGate")
        self.signal = signal
        self.cost_ratio = _validate_cost_ratio(prices["cost_ratio"])
        self.defer_cost = _validate_price(prices["defer_cost"],
                                          "defer_cost")
        self.cheap_cost = _validate_price(prices["cheap_cost"],
                                          "cheap_cost")
        self.score_type = score_type
        self.cheap_latency = _validate_price(
            prices["cheap_latency"], "cheap_latency")
        self.expensive_latency = _validate_price(
            prices["expensive_latency"], "expensive_latency")
        self.latency_price = _validate_price(prices["latency_price"],
                                             "latency_price")
        self.latency_budget = latency_budget
        self.threshold = None
        self.warnings = []
        self.fit_info = {}
        self.prices_assumed = assumed
        self.illustrative_prices = bool(assumed)
        self._illustrative_opt_in = bool(illustrative_prices)

    def __setattr__(self, name, value):
        if name in ("cheap_latency", "expensive_latency"):
            value = _validate_price(value, name)
        super().__setattr__(name, value)
        if name in ("cost_ratio", "defer_cost", "cheap_cost",
                    "latency_price", "cheap_latency",
                    "expensive_latency"):
            assumed = self.__dict__.get("prices_assumed")
            if assumed and name in assumed:
                # Explicit assignment declares that price; it is
                # no longer an assumed illustrative one.
                assumed = dict(assumed)
                del assumed[name]
                super().__setattr__("prices_assumed", assumed)
                super().__setattr__("illustrative_prices",
                                    bool(assumed))

    def _illustrative_allowed(self, illustrative_prices=False):
        return bool(illustrative_prices
                    or getattr(self, "_illustrative_opt_in", False)
                    or "expensive_outputs" in
                    (getattr(self, "prices_assumed", None) or {}))

    def _latency_blocked(self):
        return (self.latency_budget is not None and
                self.cheap_latency + self.expensive_latency
                > self.latency_budget)

    def _losses(self, case, gold):
        cheap_choice = (case.cheap_choice if case.cheap_choice is not None
                        else _choice(case.cheap_scores))
        commit = self.cheap_cost + (self.cost_ratio
                                    if cheap_choice != gold else 0.0)
        if case.expensive_scores is not None:
            exp_choice = _choice(case.expensive_scores)
        elif case.expensive_choice is not None:
            exp_choice = case.expensive_choice
        else:
            exp_choice = gold  # caller supplied no expensive output:
            # deferral priced perfect/always-correct for this
            # case; fit()/evaluate_cascade() raise on this
            # unless illustrative_prices=True opted in, and then
            # label it prices_assumed
            # expensive_outputs='perfect (assumed)'.
        defer = (self.cheap_cost + self.defer_cost
                 + self.latency_price * self.expensive_latency
                 + (self.cost_ratio if exp_choice != gold else 0.0))
        return commit, defer

    def fit(self, cases, gold=None, illustrative_prices=False):
        cases = [_as_case(c) for c in cases]
        golds = gold if gold is not None else [c.gold for c in cases]
        rows = []
        n_missing_expensive = 0
        for c, g in zip(cases, golds):
            if g is None:
                continue
            n_missing_expensive += _lacks_expensive(c)
            rows.append((_conf(c, self.signal, self.score_type),
                         self._losses(c, g)))
        if not rows:
            raise ValueError("no calibration cases with gold labels")
        _require_expensive_outputs(
            n_missing_expensive, len(rows), "calibration",
            self._illustrative_allowed(illustrative_prices))
        if illustrative_prices:
            self._illustrative_opt_in = True
        # The perfect-deferral label tracks this fit: recorded
        # on the gate (so decide/evaluate inherit it) when the
        # calibration lacked expensive outputs, cleared by a
        # refit that supplies them.
        assumed = dict(getattr(self, "prices_assumed", {}) or {})
        assumed.pop("expensive_outputs", None)
        self.prices_assumed = _assumed_with_expensive(
            assumed, n_missing_expensive)
        self.illustrative_prices = bool(self.prices_assumed)
        self.warnings = []
        if n_missing_expensive:
            self.warnings.append(_perfect_deferral_warning(
                n_missing_expensive, len(rows), "calibration"))
        if self._latency_blocked():
            self.threshold = -math.inf
            self.warnings.append("latency budget blocks every deferral; "
                                 "gate always commits cheap")
            self.fit_info = {
                "n": len(rows), "threshold": self.threshold,
                "cost_ratio": self.cost_ratio,
                "defer_cost": self.defer_cost,
                "cheap_cost": self.cheap_cost,
                "latency_price": self.latency_price,
                "cheap_latency": self.cheap_latency,
                "expensive_latency": self.expensive_latency,
                "latency_budget": self.latency_budget,
                "n_missing_expensive_outputs":
                    n_missing_expensive,
                **_price_label(getattr(self, "prices_assumed", {})),
            }
            return self
        cand = sorted(set(r[0] for r in rows)) + [math.inf]
        best, best_loss = None, math.inf
        for thr in cand:
            loss = sum(commit if conf >= thr else defer
                       for conf, (commit, defer) in rows) / len(rows)
            if loss < best_loss - 1e-12:
                best, best_loss = thr, loss
        self.threshold = best
        self.calibration_loss_ = best_loss
        self.fit_info = {
            "n": len(rows), "threshold": self.threshold,
            "calibration_loss": best_loss,
            "cost_ratio": self.cost_ratio,
            "defer_cost": self.defer_cost,
            "cheap_cost": self.cheap_cost,
            "latency_price": self.latency_price,
            "cheap_latency": self.cheap_latency,
            "expensive_latency": self.expensive_latency,
            "latency_budget": self.latency_budget,
            "n_missing_expensive_outputs": n_missing_expensive,
            **_price_label(getattr(self, "prices_assumed", {})),
        }
        return self

    def decide(self, case, illustrative_prices=False):
        if self.threshold is None:
            raise RuntimeError("gate is not fitted; call fit() first")
        case = _as_case(case)
        conf = _conf(case, self.signal, self.score_type)
        cheap_choice = (case.cheap_choice if case.cheap_choice is not None
                        else _choice(case.cheap_scores))
        label = _price_label(getattr(self, "prices_assumed", {}))
        latencies = {"cheap_latency": self.cheap_latency,
                     "expensive_latency": self.expensive_latency}
        if conf >= self.threshold or self._latency_blocked():
            return CascadeDecision("commit", cheap_choice, conf,
                                   self.threshold, **label,
                                   **latencies)
        if _lacks_expensive(case):
            # Deferring with no expensive output: choice is None
            # and any loss pricing of this deferral assumes the
            # expensive model perfect -- opt-in or raise, and
            # label it on the decision either way it is allowed.
            _require_expensive_outputs(
                1, 1, "decision",
                self._illustrative_allowed(illustrative_prices))
            label = _price_label(_assumed_with_expensive(
                getattr(self, "prices_assumed", {}), True))
            return CascadeDecision(
                "defer", None, conf, self.threshold,
                caveat=CASCADE_CAVEAT + " This decision defers "
                "with choice=None: no expensive output was "
                "supplied, so the expensive model's pick is "
                "unknown and deferral is priced "
                "perfect/always-correct under the labelled "
                "expensive_outputs='perfect (assumed)' "
                "assumption, not measured.",
                **label, **latencies)
        exp_choice = (_choice(case.expensive_scores)
                      if case.expensive_scores is not None
                      else case.expensive_choice)
        return CascadeDecision("defer", exp_choice, conf,
                               self.threshold, **label,
                               **latencies)

    def decide_many(self, cases, illustrative_prices=False):
        return [self.decide(c,
                            illustrative_prices=illustrative_prices)
                for c in cases]


def _boot_ci(diffs, n_boot, seed):
    """Paired bootstrap CI via the shared core (aggregated at
    large n; seeded endpoints may move within Monte Carlo error
    vs the old per-draw loop, point estimates never do)."""
    ci = _bootstrap_mean_ci(diffs, n_boot, seed)
    return ci if ci is not None else (None, None)


def evaluate_cascade(gate, cases, gold=None, n_boot=1000, seed=0,
                     illustrative_prices=False):
    """Held-out cascade loss vs always-cheap / always-expensive /
    random deferral at the matched rate. Negative delta is good.

    Test cases without expensive-model outputs would price
    deferral (and always-expensive) as perfect/always-correct
    for those cases: that raises unless illustrative_prices=True
    (here, or on the gate/fit) opts in, in which case the
    perfect-deferral assumption is labelled prices_assumed
    expensive_outputs='perfect (assumed)' and in the warnings
    (with the count) and caveat, never silent. The latencies in
    force are echoed alongside mean_latency.
    """
    cases = [_as_case(c) for c in cases]
    golds = gold if gold is not None else [c.gold for c in cases]
    rows, warnings = [], list(gate.warnings)
    n_blocked = 0
    n_missing_expensive = 0
    for c, g in zip(cases, golds):
        if g is None:
            continue
        n_missing_expensive += _lacks_expensive(c)
        conf = _conf(c, gate.signal, gate.score_type)
        commit, defer = gate._losses(c, g)
        blocked = gate._latency_blocked()
        n_blocked += blocked
        action_defer = conf < gate.threshold and not blocked
        rows.append((commit, defer, defer if action_defer else commit,
                      action_defer))
    if not rows:
        raise ValueError("no test cases with gold labels")
    allowed = (gate._illustrative_allowed(illustrative_prices)
               if hasattr(gate, "_illustrative_allowed")
               else bool(illustrative_prices
                         or getattr(gate, "_illustrative_opt_in",
                                    False)))
    _require_expensive_outputs(n_missing_expensive, len(rows),
                               "test", allowed)
    assumed = _assumed_with_expensive(
        getattr(gate, "prices_assumed", {}), n_missing_expensive)
    if n_missing_expensive:
        warnings.append(_perfect_deferral_warning(
            n_missing_expensive, len(rows), "test"))
    n = len(rows)
    defer_rate = sum(r[3] for r in rows) / n
    mean = lambda i: sum(r[i] for r in rows) / n
    # random deferral at matched rate: analytic expectation per case
    rand = sum((1 - defer_rate) * r[0] + defer_rate * r[1]
               for r in rows) / n
    d_cheap = [r[2] - r[0] for r in rows]
    d_rand = [(r[2] - ((1 - defer_rate) * r[0] + defer_rate * r[1]))
              for r in rows]
    return {
        "n": n, "threshold": gate.threshold, "defer_rate": defer_rate,
        "loss_cascade": mean(2), "loss_always_cheap": mean(0),
        "loss_always_expensive": mean(1), "loss_random_matched": rand,
        "delta_vs_cheap": sum(d_cheap) / n,
        "delta_vs_cheap_ci": _boot_ci(d_cheap, n_boot, seed),
        "delta_vs_random": sum(d_rand) / n,
        "delta_vs_random_ci": _boot_ci(d_rand, n_boot, seed + 1),
        "mean_latency": gate.cheap_latency
        + defer_rate * gate.expensive_latency,
        "cheap_latency": gate.cheap_latency,
        "expensive_latency": gate.expensive_latency,
        "latency_price": gate.latency_price,
        "latency_budget": gate.latency_budget,
        "n_missing_expensive_outputs": n_missing_expensive,
        "n_latency_blocked": n_blocked, "warnings": warnings,
        "caveat": CASCADE_CAVEAT + (
            " %d of %d test cases lack expensive outputs, so "
            "their deferral/always-expensive loss is priced "
            "perfect/always-correct under the labelled "
            "expensive_outputs='perfect (assumed)' assumption, "
            "not measured." % (n_missing_expensive, n)
            if n_missing_expensive else ""),
        **_price_label(assumed),
    }


def from_deferral_scores(defer_scores, cheap_scores=None,
                         expensive_scores=None, gold=None,
                         case_ids=None):
    """Learning-to-defer adapter: deferral score in [0,1] (higher =
    defer) becomes cascade confidence 1 - score. Scores outside
    [0,1] are an error, never silently clipped."""
    cases = []
    for i, s in enumerate(defer_scores):
        s = float(s)
        if not 0.0 <= s <= 1.0:
            raise ValueError("deferral score %r outside [0,1]; "
                             "calibrate or normalise first" % s)
        cases.append(CascadeCase(
            cheap_scores=None if cheap_scores is None else cheap_scores[i],
            expensive_scores=(None if expensive_scores is None
                              else expensive_scores[i]),
            gold=None if gold is None else gold[i],
            case_id=None if case_ids is None else case_ids[i],
            confidence=1.0 - s))
    return cases
