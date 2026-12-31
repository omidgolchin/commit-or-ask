"""Defer-to-model cascade: cheap commits when sure, expensive takes rest.

Same priced decision as commit-or-ask, with "ask" replaced by
"defer to a more expensive model": deferral costs compute (and
latency), not human time, and the expensive model can still be
wrong -- its error rate is priced, not assumed away. Threshold
fitted on calibration cases carrying both models' scores;
evaluated held-out against always-cheap, always-expensive and
random deferral at the matched rate.

Ask loss model: measured-error deferral -- defer = cheap + defer_cost
+ latency price + cost_ratio if the expensive pick is wrong (no human;
supply expensive outputs or deferral is priced always-correct, warned).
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

from ._core import _bootstrap_mean_ci
from .gate import confidence as _confidence

CASCADE_CAVEAT = ("Deferral is priced compute, not a human answer: "
                  "the expensive model can still be wrong and its "
                  "measured error is in the loss. Thresholds are "
                  "calibration point estimates, no finite-sample "
                  "guarantee.")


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

    def as_decision(self):
        """Spine Decision: defer maps to escalate (to the
        expensive model), stated in provenance."""
        from .spine import as_decision
        return as_decision(
            "escalate" if self.action == "defer" else self.action,
            choice=self.choice, confidence=self.confidence,
            threshold=self.threshold,
            reason=("defer to expensive model" if
                    self.action == "defer" else
                    "cheap model commits"),
            guarantee="point_estimate", door="cascade",
            native_action=self.action)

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


class CascadeGate:
    """Priced deferral threshold between a cheap and expensive model.

    Loss per case (ask units): commit = cheap_cost + wrong*cost_ratio;
    defer = cheap_cost + defer_cost + expensive_wrong*cost_ratio
    + latency_price * extra_latency. defer_cost is the extra compute
    of the expensive model in the same units as one ask (declare it;
    no default price is invented beyond 1.0 = one ask).
    latency_budget: if set and cheap+expensive latency exceeds it,
    deferral is unavailable and the gate commits (declared, warned
    in evaluate via n_latency_blocked).
    """

    def __init__(self, signal="margin", cost_ratio=20.0, defer_cost=1.0,
                 cheap_cost=0.0, score_type="probabilities",
                 cheap_latency=0.0, expensive_latency=0.0,
                 latency_price=0.0, latency_budget=None):
        if cost_ratio <= 0 or defer_cost < 0 or cheap_cost < 0:
            raise ValueError("costs must be non-negative, cost_ratio > 0")
        self.signal, self.cost_ratio = signal, float(cost_ratio)
        self.defer_cost, self.cheap_cost = float(defer_cost), float(cheap_cost)
        self.score_type = score_type
        self.cheap_latency = float(cheap_latency)
        self.expensive_latency = float(expensive_latency)
        self.latency_price = float(latency_price)
        self.latency_budget = latency_budget
        self.threshold = None
        self.warnings = []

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
            # deferral assumed correct only when explicitly absent;
            # evaluate() warns. Prefer supplying expensive scores.
        defer = (self.cheap_cost + self.defer_cost
                 + self.latency_price * self.expensive_latency
                 + (self.cost_ratio if exp_choice != gold else 0.0))
        return commit, defer

    def fit(self, cases, gold=None):
        cases = [_as_case(c) for c in cases]
        golds = gold if gold is not None else [c.gold for c in cases]
        rows = []
        for c, g in zip(cases, golds):
            if g is None:
                continue
            rows.append((_conf(c, self.signal, self.score_type),
                         self._losses(c, g)))
        if not rows:
            raise ValueError("no calibration cases with gold labels")
        if all(c.expensive_scores is None and c.expensive_choice is None
               for c in cases):
            self.warnings.append(
                "no expensive-model outputs in calibration: deferral "
                "priced as always-correct; supply expensive_scores "
                "to price its real error")
        if self._latency_blocked():
            self.threshold = -math.inf
            self.warnings.append("latency budget blocks every deferral; "
                                 "gate always commits cheap")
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
        return self

    def decide(self, case):
        if self.threshold is None:
            raise RuntimeError("gate is not fitted; call fit() first")
        case = _as_case(case)
        conf = _conf(case, self.signal, self.score_type)
        cheap_choice = (case.cheap_choice if case.cheap_choice is not None
                        else _choice(case.cheap_scores))
        if conf >= self.threshold or self._latency_blocked():
            return CascadeDecision("commit", cheap_choice, conf,
                                   self.threshold)
        exp_choice = (_choice(case.expensive_scores)
                      if case.expensive_scores is not None
                      else case.expensive_choice)
        return CascadeDecision("defer", exp_choice, conf, self.threshold)

    def decide_many(self, cases):
        return [self.decide(c) for c in cases]


def _boot_ci(diffs, n_boot, seed):
    """Paired bootstrap CI via the shared core (aggregated at
    large n; seeded endpoints may move within Monte Carlo error
    vs the old per-draw loop, point estimates never do)."""
    ci = _bootstrap_mean_ci(diffs, n_boot, seed)
    return ci if ci is not None else (None, None)


def evaluate_cascade(gate, cases, gold=None, n_boot=1000, seed=0):
    """Held-out cascade loss vs always-cheap / always-expensive /
    random deferral at the matched rate. Negative delta is good."""
    cases = [_as_case(c) for c in cases]
    golds = gold if gold is not None else [c.gold for c in cases]
    rows, warnings = [], list(gate.warnings)
    n_blocked = 0
    for c, g in zip(cases, golds):
        if g is None:
            continue
        conf = _conf(c, gate.signal, gate.score_type)
        commit, defer = gate._losses(c, g)
        blocked = gate._latency_blocked()
        n_blocked += blocked
        action_defer = conf < gate.threshold and not blocked
        rows.append((commit, defer, defer if action_defer else commit,
                      action_defer))
    if not rows:
        raise ValueError("no test cases with gold labels")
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
        "n_latency_blocked": n_blocked, "warnings": warnings,
        "caveat": CASCADE_CAVEAT,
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
