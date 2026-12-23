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

This prices thresholds on logged scores. It is not a medical
device, clears nothing, and must not be used for clinical
deployment decisions without the caller's own validation and
governance.
"""

import warnings

REFERRAL_CAVEAT = (
    "Threshold pricing on logged scores only; not a medical "
    "device and not cleared for clinical deployment. Sensitivity "
    "floor and costs are caller-declared."
)


class ScreeningGate:
    def __init__(self, fn_cost=100.0, fp_cost=5.0, ask_cost=1.0,
                 sensitivity_floor=None, ask_capacity=None,
                 quality_threshold=None):
        for name, v in (("fn_cost", fn_cost), ("fp_cost", fp_cost),
                        ("ask_cost", ask_cost)):
            if v < 0:
                raise ValueError("%s must be >= 0" % name)
        if sensitivity_floor is not None and \
                not 0.0 <= sensitivity_floor <= 1.0:
            raise ValueError("sensitivity_floor must be in [0, 1]")
        if ask_capacity is not None and not 0.0 <= ask_capacity <= 1.0:
            raise ValueError("ask_capacity must be in [0, 1]")
        self.fn_cost, self.fp_cost, self.ask_cost = \
            float(fn_cost), float(fp_cost), float(ask_cost)
        self.sensitivity_floor = sensitivity_floor
        self.ask_capacity = ask_capacity
        self.quality_threshold = quality_threshold
        self.low = self.high = None
        self.fit_report = None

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

    def fit(self, probs, gold, quality=None):
        probs, gold = list(probs), list(gold)
        quality = list(quality) if quality is not None \
            else [None] * len(probs)
        if not (len(probs) == len(gold) == len(quality)):
            raise ValueError("probs, gold, quality must align")
        if any(g not in (0, 1) for g in gold):
            raise ValueError("gold must be 0/1")
        grid = sorted(set([0.0, 1.0] + [round(p, 4) for p in probs]))
        # Coarsen large grids deterministically.
        if len(grid) > 120:
            step = len(grid) / 120.0
            grid = [grid[int(i * step)] for i in range(120)] + [1.0]
        best = None
        for low in grid:
            for high in grid:
                if high < low:
                    continue
                r = self._loss(probs, gold, quality, low, high)
                if self.sensitivity_floor is not None and \
                        r["sensitivity"] < self.sensitivity_floor:
                    continue
                if self.ask_capacity is not None and \
                        r["ask_rate"] > self.ask_capacity:
                    continue
                if best is None or r["loss"] < best[0]["loss"]:
                    best = (r, low, high)
        if best is None:
            # Infeasible: ask everything (safest), say so loudly.
            self.low, self.high = 0.0, 1.0
            self.fit_report = {"feasible": False,
                               "reason": "no thresholds meet the "
                                         "declared floor/capacity; "
                                         "fitted ask-all",
                               "caveat": REFERRAL_CAVEAT}
            warnings.warn(self.fit_report["reason"])
            return self
        r, self.low, self.high = best
        self.fit_report = {"feasible": True, "low": self.low,
                           "high": self.high, **r,
                           "caveat": REFERRAL_CAVEAT}
        return self

    def decide(self, prob, quality=None):
        if self.low is None:
            raise ValueError("fit first")
        if quality is not None and self.quality_threshold is not None \
                and quality < self.quality_threshold:
            return {"action": "ask", "reason": "ungradable: quality "
                    "below declared threshold", "prob": prob}
        if prob < self.low:
            return {"action": "commit_negative", "prob": prob,
                    "reason": "below low threshold %.4g" % self.low}
        if prob > self.high:
            return {"action": "commit_positive", "prob": prob,
                    "reason": "above high threshold %.4g" % self.high}
        return {"action": "ask", "prob": prob,
                "reason": "between thresholds"}

    def evaluate(self, probs, gold, quality=None):
        if self.low is None:
            raise ValueError("fit first")
        probs, gold = list(probs), list(gold)
        quality = list(quality) if quality is not None \
            else [None] * len(probs)
        r = self._loss(probs, gold, quality, self.low, self.high)
        r["low"], r["high"] = self.low, self.high
        r["meets_sensitivity_floor"] = (
            None if self.sensitivity_floor is None
            else r["sensitivity"] >= self.sensitivity_floor)
        r["caveat"] = REFERRAL_CAVEAT
        return r
