"""Binary screening referral: asymmetric costs, sensitivity floor.

Screening/triage classifiers (diabetic retinopathy referral is
the evidenced instance: autonomous systems commit refer vs
retest at a locked operating point, human pathways are tiered
grading with arbitration and a separate ungradable route) do
not fit one symmetric cost ratio:

- committing "negative" on a true positive (missed disease) and
  committing "positive" on a true negative (unnecessary referral)
  are different errors with different prices;
- the operating point is fitted subject to a sensitivity floor
  and/or referral-capacity ceiling, not priced freely;
- ungradable/low-quality inputs route to a human regardless of
  the disease score.

`ScreeningGate` fits two thresholds on calibration probabilities:
commit-negative below `low`, commit-positive above `high`, ask
(grader/clinician review) between, mandatory ask when
`quality < quality_threshold`. Thresholds minimise declared
loss (fn_cost x missed positives + fp_cost x false referrals +
ask_cost x asks, per case) subject to declared constraints;
infeasibility is reported, never silently relaxed.

The floor is fitted on a lower confidence bound, not the point
estimate. Measured 2026-12-23: a 95% floor fitted on the
calibration point estimate (95.6%) came in at 94.2% held-out --
ordinary binomial sampling error in the number of calibration
positives, not bad luck. So by default (`floor_mode=
"lower_bound"`) thresholds must satisfy: exact one-sided
Clopper-Pearson lower bound on sensitivity, at
`sensitivity_confidence` (default 95%), >= the floor. That makes
the floor a statement about the population sensitivity the
calibration data support -- a fitting constraint, not
certification: the bound is computed after threshold selection
on the same data, so it does not carry its nominal coverage
for the selected thresholds. It makes infeasibility
honest: certifying 95% at 95% confidence needs at least 59
calibration positives even with zero misses
(`min_positives_to_certify`); with fewer, no thresholds can
certify the floor and fit() says so instead of quietly fitting
the point estimate. `floor_mode="point"` restores the old
behaviour for callers who declare that choice. The price of
that insurance is reported, not hidden: fit_report carries
`insurance_price` -- extra ask rate and extra declared loss
per case versus the point-estimate floor fitted on the same
calibration data (None when no floor is declared or point
mode was chosen). Exact bounds fixed the held-out miss; the
remaining cost is asks, and now it is a number.

Probabilities must mean what they say before thresholds priced
in costs mean anything: `fit_platt`/`apply_platt` (Platt 1999)
recalibrate a binary score on held-out cases; isotonic needs
roughly 1000+ calibration cases (scikit-learn guidance).

This prices thresholds on logged scores. It is not a medical
device, clears nothing, and must not be used for clinical
deployment decisions without the caller's own validation and
governance.

Ask loss model: perfect resolution, flat ask_cost (asked cases resolved; no reliability parameter -- inflate ask_cost for a noisy grader). Unified table: docs/reliability.md.
"""

import bisect
import math
import warnings

from commit_or_ask._core import (_apply_platt_ab, _logit_clipped, _price_label,
                    _resolve_prices, _sigmoid)

# Echoed as ``ask_loss_model`` in fit_report / decide /
# evaluate outputs: asking is modelled as resolving the case
# perfectly at a flat ask_cost, with no reliability
# parameter. A noisy grader is not priced here -- inflate
# ask_cost, or use a door with a declared reliability.
ASK_LOSS_MODEL = (
    "perfect resolution, flat ask_cost: asking resolves the "
    "case at the declared flat ask price, with no "
    "reliability parameter")

REFERRAL_CAVEAT = (
    "Threshold pricing on logged scores only; not a medical "
    "device and not cleared for clinical deployment. Sensitivity "
    "floor and costs are caller-declared."
)

FLOOR_MODES = ("lower_bound", "point")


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



# -- exact binomial lower bound (Clopper-Pearson, one-sided) ----
def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _regularised_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def binomial_lower_bound(successes, n, confidence=0.95):
    """Exact one-sided Clopper-Pearson lower bound for a rate.

    The smallest population rate p such that seeing at least
    `successes` of `n` is not a (1-confidence) tail event:
    P(X >= successes | p) = 1 - confidence, solved by bisection
    on the regularised incomplete beta. Conservative by
    construction (coverage at least nominal), which is the right
    direction for a sensitivity floor. successes=0 gives 0;
    successes=n gives (1-confidence)**(1/n).
    """
    successes, n = int(successes), int(n)
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n, n >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if successes == 0:
        return 0.0
    alpha = 1.0 - confidence
    lo, hi = 0.0, successes / n
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        # P(X >= successes | mid) = I_mid(successes, n-successes+1)
        if _regularised_beta(mid, successes, n - successes + 1) \
                < alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def min_positives_to_certify(floor, confidence=0.95):
    """Calibration positives needed for the CP bound to reach a floor.

    Arithmetic only: post-selection use on the same data does
    not certify the selected thresholds (see module docstring).

    Even with zero misses, the exact lower bound from m positives
    is (1-confidence)**(1/m); certifying `floor` needs that to
    reach the floor. 95% at 95% confidence: 59 positives. A floor
    of 1.0 can never be certified from finite data (None).
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if floor <= 0.0:
        return 0
    if floor >= 1.0:
        return None
    alpha = 1.0 - confidence
    m = max(1, math.ceil(math.log(alpha) / math.log(floor)))
    while alpha ** (1.0 / m) < floor:
        m += 1
    while m > 1 and alpha ** (1.0 / (m - 1)) >= floor:
        m -= 1
    return m


# -- Platt scaling ------------------------------------------------
def _validate_probs_gold(probs, gold):
    probs, gold = list(probs), list(gold)
    if len(probs) != len(gold):
        raise ValueError("probs and gold must align")
    if not probs:
        raise ValueError("probs must be non-empty")
    for p in probs:
        if not math.isfinite(float(p)) or not 0.0 <= float(p) <= 1.0:
            raise ValueError(
                "probabilities must be finite and in [0, 1], "
                "got %r" % (p,))
    if any(g not in (0, 1) for g in gold):
        raise ValueError("gold must be 0/1")
    return [float(p) for p in probs], [int(g) for g in gold]


def fit_platt(probs, gold):
    """Fit Platt scaling on held-out binary probabilities.

    p_cal = sigmoid(a * logit(p) + b), fitted by Newton steps on
    log-loss with Platt's smoothed targets ((npos+1)/(npos+2) for
    positives, 1/(nneg+2) for negatives) so separable/saturated
    scores do not drive a to infinity. Fit on calibration cases
    the base model did not train on; apply unchanged to live/test
    scores with apply_platt. Returns {a, b, n, positives, nll,
    nll_raw} -- nll_raw is the uncalibrated log-loss on the same
    cases, so whether scaling helped is stated, not assumed
    (both in-sample for the calibrator).
    """
    probs, gold = _validate_probs_gold(probs, gold)
    npos = sum(gold)
    nneg = len(gold) - npos
    if npos == 0 or nneg == 0:
        raise ValueError("fit_platt needs both classes present")
    eps = 1e-6
    xs = [_logit_clipped(p, eps) for p in probs]
    t_pos = (npos + 1.0) / (npos + 2.0)
    t_neg = 1.0 / (nneg + 2.0)
    targets = [t_pos if g else t_neg for g in gold]

    def loss(a, b):
        total = 0.0
        for x, t in zip(xs, targets):
            z = a * x + b
            # log-loss of sigmoid(z) against target t, stable form
            total += (max(z, 0.0) - z * t
                      + math.log1p(math.exp(-abs(z))))
        return total

    a, b = 1.0, 0.0
    for _ in range(100):
        ga = gb = haa = hab = hbb = 0.0
        for x, t in zip(xs, targets):
            z = a * x + b
            p = _sigmoid(z)
            r = p - t
            w = max(p * (1.0 - p), 1e-12)
            ga += r * x
            gb += r
            haa += w * x * x
            hab += w * x
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-18:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        step = 1.0
        current = loss(a, b)
        while step > 1e-10 and loss(a - step * da,
                                    b - step * db) > current:
            step *= 0.5
        a -= step * da
        b -= step * db
        if step * max(abs(da), abs(db)) < 1e-12:
            break

    def nll_of(values):
        return -sum(math.log(max(p, 1e-15)) if g
                    else math.log(max(1.0 - p, 1e-15))
                    for p, g in zip(values, gold)) / len(gold)

    return {"a": a, "b": b, "n": len(gold), "positives": npos,
            "nll": nll_of(apply_platt(probs, {"a": a, "b": b})),
            "nll_raw": nll_of(probs)}


def apply_platt(probs, platt):
    """Apply a fit_platt result (dict with a/b) to probabilities.

    Shared apply transform with assurance recalibrate's Platt
    (``_core._apply_platt_ab``); the fits differ on purpose
    (smoothed targets here, ridge + monotone clamp there).
    """
    a, b = float(platt["a"]), float(platt["b"])
    probs = list(probs)
    for p in probs:
        p = float(p)
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(
                "probabilities must be finite and in [0, 1], "
                "got %r" % (p,))
    return _apply_platt_ab(probs, a, b)


class ScreeningGate:
    """Two-threshold referral gate; see module docstring.

    Prices have no silent defaults (breaking change):
    fn_cost / fp_cost / ask_cost default to None and omitting
    any of them raises, unless illustrative_prices=True, which
    fills the old defaults (fn_cost=100, fp_cost=5, ask_cost=1)
    as explicitly illustrative prices -- recorded in
    ``prices_assumed`` and labelled in fit_report / decide /
    evaluate outputs. They are not your costs; a missed
    positive priced at 100 asks is a placeholder, not a
    clinical or operational claim.

    sensitivity_confidence / floor_mode: the floor constraint is
    the exact one-sided lower bound at this confidence by
    default; floor_mode="point" fits the point estimate (the
    behaviour that missed held-out, kept only as a declared
    choice).
    """

    def __init__(self, fn_cost=None, fp_cost=None, ask_cost=None,
                 sensitivity_floor=None, ask_capacity=None,
                 quality_threshold=None,
                 sensitivity_confidence=0.95,
                 floor_mode="lower_bound",
                 illustrative_prices=False):
        prices, self.prices_assumed = _no_silent_prices(
            {"fn_cost": (fn_cost, 100.0),
             "fp_cost": (fp_cost, 5.0),
             "ask_cost": (ask_cost, 1.0)},
            illustrative_prices, "referral ScreeningGate")
        fn_cost = prices["fn_cost"]
        fp_cost = prices["fp_cost"]
        ask_cost = prices["ask_cost"]
        self.illustrative_prices = bool(self.prices_assumed)
        for name, v in (("fn_cost", fn_cost), ("fp_cost", fp_cost),
                        ("ask_cost", ask_cost)):
            if not math.isfinite(float(v)) or float(v) < 0:
                raise ValueError("%s must be finite and >= 0" % name)
        if sensitivity_floor is not None and \
                not 0.0 <= sensitivity_floor <= 1.0:
            raise ValueError("sensitivity_floor must be in [0, 1]")
        if ask_capacity is not None and not 0.0 <= ask_capacity <= 1.0:
            raise ValueError("ask_capacity must be in [0, 1]")
        if not 0.0 < sensitivity_confidence < 1.0:
            raise ValueError(
                "sensitivity_confidence must be in (0, 1)")
        if floor_mode not in FLOOR_MODES:
            raise ValueError("floor_mode must be one of %r, got %r"
                             % (FLOOR_MODES, floor_mode))
        self.fn_cost, self.fp_cost, self.ask_cost = \
            float(fn_cost), float(fp_cost), float(ask_cost)
        self.sensitivity_floor = sensitivity_floor
        self.ask_capacity = ask_capacity
        self.quality_threshold = quality_threshold
        self.sensitivity_confidence = float(sensitivity_confidence)
        self.floor_mode = floor_mode
        self.ask_loss_model = ASK_LOSS_MODEL
        self.low = self.high = None
        self.fit_report = None

    def _ungradable(self, q):
        return (q is not None and self.quality_threshold is not None
                and q < self.quality_threshold)

    def _loss(self, probs, gold, quality, low, high):
        n = len(probs)
        fn = fp = asks = pos = 0
        for p, g, q in zip(probs, gold, quality):
            if g == 1:
                pos += 1
            if q is not None and self.quality_threshold is not None \
                    and q < self.quality_threshold:
                asks += 1
            elif p < low:
                if g == 1:
                    fn += 1
            elif p > high:
                if g == 0:
                    fp += 1
            else:
                asks += 1
        loss = (self.fn_cost * fn + self.fp_cost * fp
                + self.ask_cost * asks) / n
        sensitivity = 1.0 - fn / pos if pos else 1.0
        return {"loss": loss, "fn": fn, "fp": fp, "asks": asks,
                "ask_rate": asks / n, "sensitivity": sensitivity,
                "n": n, "positives": pos}

    def _max_fn(self, positives):
        """Largest missed-positive count the floor allows, or -1.

        Lower-bound mode: largest fn whose exact lower bound on
        sensitivity still clears the floor. -1 means even zero
        misses cannot certify the floor at this many positives.
        """
        if self.sensitivity_floor is None:
            return positives
        if positives == 0:
            return -1
        if self.floor_mode == "point":
            return int(math.floor(
                (1.0 - self.sensitivity_floor) * positives + 1e-12))
        if binomial_lower_bound(positives, positives,
                                self.sensitivity_confidence) \
                < self.sensitivity_floor:
            return -1
        lo, hi = 0, positives  # fn=lo feasible, fn=hi maybe not
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if binomial_lower_bound(positives - mid, positives,
                                    self.sensitivity_confidence) \
                    >= self.sensitivity_floor:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _floor_fields(self, r):
        pos, fn = r["positives"], r["fn"]
        bound = (binomial_lower_bound(pos - fn, pos,
                                      self.sensitivity_confidence)
                 if pos else None)
        return {
            "sensitivity_lower_bound": bound,
            "sensitivity_confidence": self.sensitivity_confidence,
            "floor_mode": self.floor_mode,
            "meets_floor_lower_bound": (
                None if self.sensitivity_floor is None or bound is None
                else bound >= self.sensitivity_floor),
            "min_positives_to_certify": (
                None if self.sensitivity_floor is None
                else min_positives_to_certify(
                    self.sensitivity_floor,
                    self.sensitivity_confidence)),
        }

    def fit(self, probs, gold, quality=None):
        probs, gold = _validate_probs_gold(probs, gold)
        quality = list(quality) if quality is not None \
            else [None] * len(probs)
        if len(quality) != len(probs):
            raise ValueError("probs, gold, quality must align")
        positives = sum(gold)
        max_fn = self._max_fn(positives)
        grid = sorted(set([0.0, 1.0] + [round(p, 4) for p in probs]))
        # Coarsen large grids deterministically.
        if len(grid) > 120:
            step = len(grid) / 120.0
            grid = [grid[int(i * step)] for i in range(120)] + [1.0]
        best = None
        if max_fn >= 0:
            # Cumulative counts over the grid instead of rescanning
            # every case per threshold pair (grid^2 x n): FN and
            # commits below depend only on low, FP and commits
            # above only on high, asks are the remainder.
            # Ungradable cases always ask and enter neither side.
            pos_probs = sorted(
                p for p, g, q in zip(probs, gold, quality)
                if g == 1 and not self._ungradable(q))
            neg_probs = sorted(
                p for p, g, q in zip(probs, gold, quality)
                if g == 0 and not self._ungradable(q))
            all_probs = sorted(
                p for p, q in zip(probs, quality)
                if not self._ungradable(q))
            n = len(probs)
            for low in grid:
                fn = bisect.bisect_left(pos_probs, low)
                if fn > max_fn:
                    continue
                below = bisect.bisect_left(all_probs, low)
                for high in grid:
                    if high < low:
                        continue
                    fp = len(neg_probs) - bisect.bisect_right(
                        neg_probs, high)
                    above = len(all_probs) - bisect.bisect_right(
                        all_probs, high)
                    asks = n - below - above
                    if self.ask_capacity is not None and \
                            asks / n > self.ask_capacity:
                        continue
                    loss = (self.fn_cost * fn + self.fp_cost * fp
                            + self.ask_cost * asks) / n
                    # Tie-break toward fewer misses, then fewer
                    # asks: equal declared loss, safer floor margin.
                    key = (loss, fn, asks)
                    if best is None or key < best[0]:
                        best = (key, low, high)
            if best is not None:
                # Report from the exact per-case loss, not the
                # cumulative shortcut.
                _, low, high = best
                best = (best[0],
                        self._loss(probs, gold, quality, low, high),
                        low, high)
        if best is None:
            # Infeasible: ask everything (safest), say so loudly,
            # and say *why* -- uncertifiable floor at this many
            # positives is a different problem from capacity.
            self.low, self.high = 0.0, 1.0
            r = self._loss(probs, gold, quality, self.low, self.high)
            if max_fn < 0 and self.sensitivity_floor is not None:
                need = min_positives_to_certify(
                    self.sensitivity_floor,
                    self.sensitivity_confidence)
                best_bound = (binomial_lower_bound(
                    positives, positives,
                    self.sensitivity_confidence) if positives
                    else 0.0)
                reason = (
                    "sensitivity floor %.4g cannot be certified at "
                    "%.0f%% confidence from %d calibration "
                    "positives (best possible lower bound %.4f "
                    "even with zero misses; need at least %s "
                    "positives with zero misses, more with any "
                    "miss); fitted ask-all, floor not relaxed"
                    % (self.sensitivity_floor,
                       100 * self.sensitivity_confidence, positives,
                       best_bound,
                       need if need is not None else "infinitely many"))
            else:
                reason = ("no thresholds meet the declared "
                          "floor/capacity; fitted ask-all, floor "
                          "not relaxed")
            self.fit_report = {"feasible": False, "reason": reason,
                               **r, **self._floor_fields(r),
                               "insurance_price": None,
                               "prices_assumed":
                                   dict(self.prices_assumed),
                               "illustrative_prices": bool(
                                   self.prices_assumed),
                               "price_label": _assumed_label(
                                   self.prices_assumed),
                               "ask_loss_model":
                                   ASK_LOSS_MODEL,
                               "caveat": REFERRAL_CAVEAT}
            warnings.warn(reason)
            return self
        _, r, self.low, self.high = best
        self.fit_report = {"feasible": True, "low": self.low,
                           "high": self.high, **r,
                           **self._floor_fields(r),
                           "max_fn_allowed": max_fn,
                           "insurance_price": self._insurance_price(
                               probs, gold, quality, r),
                           "prices_assumed":
                               dict(self.prices_assumed),
                           "illustrative_prices": bool(
                               self.prices_assumed),
                           "price_label": _assumed_label(
                               self.prices_assumed),
                           "ask_loss_model": ASK_LOSS_MODEL,
                           "caveat": REFERRAL_CAVEAT}
        return self

    def _insurance_price(self, probs, gold, quality, r):
        """Extra asks/loss the exact-bound floor costs vs point.

        Fits a clone with floor_mode="point" on the same
        calibration data and diffs ask rate and declared loss.
        None when no floor declared or point mode chosen (no
        insurance bought). Negative values are reported as-is:
        on some calibration sets the bound binds nothing.
        """
        if self.sensitivity_floor is None \
                or self.floor_mode == "point":
            return None
        clone = ScreeningGate(
            fn_cost=self.fn_cost, fp_cost=self.fp_cost,
            ask_cost=self.ask_cost,
            sensitivity_floor=self.sensitivity_floor,
            ask_capacity=self.ask_capacity,
            quality_threshold=self.quality_threshold,
            sensitivity_confidence=self.sensitivity_confidence,
            floor_mode="point")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clone.fit(probs, gold, quality)
        point = clone.fit_report
        return {
            "extra_ask_rate": r["ask_rate"] - point["ask_rate"],
            "extra_loss_per_case": r["loss"] - point["loss"],
            "point_floor_ask_rate": point["ask_rate"],
            "point_floor_loss": point["loss"],
            "basis": ("exact Clopper-Pearson lower-bound floor "
                      "versus point-estimate floor, same "
                      "calibration data and declared costs; the "
                      "insurance premium for the held-out "
                      "sensitivity miss measured 2026-12-23"),
        }

    def decide(self, prob, quality=None):
        if self.low is None:
            raise ValueError("fit first")
        if not math.isfinite(float(prob)) \
                or not 0.0 <= float(prob) <= 1.0:
            raise ValueError(
                "prob must be finite and in [0, 1], got %r" % (prob,))
        assumed = {"prices_assumed": dict(self.prices_assumed),
                   "illustrative_prices": bool(
                       self.prices_assumed),
                   "price_label": _assumed_label(
                       self.prices_assumed),
                   "ask_loss_model": ASK_LOSS_MODEL}
        if quality is not None and self.quality_threshold is not None \
                and quality < self.quality_threshold:
            return {"action": "ask", "reason": "ungradable: quality "
                    "below declared threshold", "prob": prob,
                    **assumed}
        if prob < self.low:
            return {"action": "commit_negative", "prob": prob,
                    "reason": "below low threshold %.4g" % self.low,
                    **assumed}
        if prob > self.high:
            return {"action": "commit_positive", "prob": prob,
                    "reason": "above high threshold %.4g" % self.high,
                    **assumed}
        return {"action": "ask", "prob": prob,
                "reason": "between thresholds", **assumed}

    def evaluate(self, probs, gold, quality=None):
        if self.low is None:
            raise ValueError("fit first")
        probs, gold = _validate_probs_gold(probs, gold)
        quality = list(quality) if quality is not None \
            else [None] * len(probs)
        if len(quality) != len(probs):
            raise ValueError("probs, gold, quality must align")
        r = self._loss(probs, gold, quality, self.low, self.high)
        r["low"], r["high"] = self.low, self.high
        r["meets_sensitivity_floor"] = (
            None if self.sensitivity_floor is None
            else r["sensitivity"] >= self.sensitivity_floor)
        r.update(self._floor_fields(r))
        r["prices_assumed"] = dict(self.prices_assumed)
        r["illustrative_prices"] = bool(self.prices_assumed)
        r["price_label"] = _assumed_label(self.prices_assumed)
        r["ask_loss_model"] = ASK_LOSS_MODEL
        r["caveat"] = REFERRAL_CAVEAT
        return r
