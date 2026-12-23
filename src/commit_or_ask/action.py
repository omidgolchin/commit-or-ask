"""Action commits: robotics / manufacturing decisions with physical costs.

The single-candidate gate prices one trade: ask (cost 1) versus a
wrong commit (cost_ratio). Physical pipelines face a wider menu and
harder constraints, and this module prices that menu explicitly:

- **commit** the top candidate action (grasp this object, pass this
  part, shut this line down);
- **ask** an operator, who may be slow, may be wrong, and may not
  answer before the decision deadline;
- **stop** safely (halt, hold position, quarantine the part): no
  wrong action, but progress is lost;
- **escalate** to a slower, more reliable authority (supervisor,
  remote expert, second inspection station).

Three things distinguish this from the priced gate, and each is a
declared input, never inferred:

1. **Asymmetric physical costs.** A wrong commit is not one number:
   scrapping a good part and passing a defective one cost different
   amounts, and grasping the wrong object differs by which object it
   was. ``wrong_costs`` is per true candidate (or a full
   choice-by-truth ``cost_matrix`` on the gate), in whatever unit
   the caller prices in (money, minutes, parts). Expected commit
   loss is sum over candidates of p(true) x cost(commit top | true).
2. **Irreversibility / safety tiers.** ``tier`` is one of
   "reversible", "costly", "irreversible", "safety_critical".
   Safety is not priced here: a safety-critical action is never
   auto-committed unless the caller declares ``safety_min_top1``
   (from their own safety case -- this library supplies no such
   number) and the top probability meets it. With no declared
   floor, safety-critical cases always route to ask/escalate/stop.
   That is a fail-safe default, not a safety claim: this module
   does not certify anything and is not a safety-rated component.
3. **Latency budget for asking.** Asking takes time and the world
   may not wait: ``ask_latency_s`` against ``deadline_s`` makes ask
   (or escalate) infeasible, and ``delay_cost_per_s`` prices the
   wait itself (line idle, robot holding a pose, part cooling).
   When asking is infeasible and committing is unsafe, stop is
   the remaining door -- which is why stop exists as an action
   rather than a large ask cost.

Operator/escalation reliability below 1 leaves a residual expected
loss, modelled as (1 - reliability) x expected commit loss: the
human sometimes confirms the wrong action. That is an approximation
declared in every result, not a model of human error.

Probabilities come from the caller's scores via the usual
``score_type`` handling; they are only as calibrated as the caller
made them. That is a prerequisite, not a footnote: measured
2026-12-23, saturated mostly-wrong Naive Bayes probabilities on
SECOM looked safe to commit and the gate bought nothing. So the
gate carries its own diagnostic -- ``check_calibration(cases)``
(top-label ECE, mean top1 vs accuracy, saturation share; Guo et
al. 2017) -- and an enforcement policy: ``calibration="warn"``
(default) attaches the warning to every decision,
``calibration="require"`` refuses to commit until a calibration
check on labelled cases passes, ``"off"`` restores the old
behaviour. ``fit_calibration(cases)`` fits a temperature on
labelled calibration cases and applies it thereafter (temperature
scaling, Guo et al. 2017; for a single binary score, Platt scaling
in referral.py). Calibration fitted and checked on the same cases
is in-sample and optimistic -- check on held-out cases.
"""

import math
import random
import warnings
from dataclasses import dataclass, field

from dataclasses import replace as _dc_replace

from .gate import (KNOWN_WRONG, fit_temperature, to_probabilities,
                   _validate_score_type)

ACTION_TIERS = ("reversible", "costly", "irreversible", "safety_critical")
ACTIONS = ("commit", "ask", "stop", "escalate")
CALIBRATION_POLICIES = ("warn", "require", "off")

ACTION_CAVEAT = (
    "Expected losses price the caller's declared costs and score "
    "probabilities; they are not a safety certification. "
    "Safety-critical commits require a caller-declared confidence "
    "floor from their own safety case."
)


def _finite(name, value, minimum=None):
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("%s must be finite, got %r" % (name, value))
    if minimum is not None and v < minimum:
        raise ValueError("%s must be >= %s, got %r" % (name, minimum, value))
    return v


@dataclass
class ActionCase:
    """One physical commit decision.

    scores: candidate scores (see score_type on ActionGate).
    labels: candidate names (default: indices).
    gold: true candidate index/label, KNOWN_WRONG, or None (live).
    tier: irreversibility tier (ACTION_TIERS).
    wrong_costs: scalar, or per-true-candidate list: cost of
        committing the top candidate when that candidate is true.
        The entry for the top candidate itself is normally 0 and
        is ignored if the top candidate is true.
    ask_cost / stop_cost / escalate_cost: price of each door in
        the same unit as wrong_costs. stop/escalate None = door
        unavailable (except fail-safe stop, see ActionGate).
    ask_latency_s / escalate_latency_s: seconds until the answer.
    deadline_s: seconds until the decision must be made; a door
        slower than the deadline is infeasible. None = no deadline.
    delay_cost_per_s: price of waiting, per second, added to
        ask/escalate.
    operator_reliability / escalate_reliability: probability the
        human/authority resolves to the true candidate.
    """

    scores: list
    labels: list = None
    gold: object = None
    tier: str = "reversible"
    wrong_costs: object = None
    ask_cost: float = 1.0
    stop_cost: float = None
    escalate_cost: float = None
    ask_latency_s: float = 0.0
    escalate_latency_s: float = 0.0
    deadline_s: float = None
    delay_cost_per_s: float = 0.0
    operator_reliability: float = 1.0
    escalate_reliability: float = 1.0
    case_id: object = None
    context: object = None

    def __post_init__(self):
        if self.tier not in ACTION_TIERS:
            raise ValueError("tier must be one of %r, got %r"
                             % (ACTION_TIERS, self.tier))
        if not self.scores or len(self.scores) < 2:
            raise ValueError("scores needs at least 2 candidates")
        for name in ("ask_cost", "stop_cost", "escalate_cost",
                     "ask_latency_s", "escalate_latency_s",
                     "deadline_s", "delay_cost_per_s"):
            _finite(name, getattr(self, name), minimum=0.0)
        for name in ("operator_reliability", "escalate_reliability"):
            v = _finite(name, getattr(self, name))
            if not 0.0 <= v <= 1.0:
                raise ValueError("%s must be in [0, 1]" % name)
        if isinstance(self.wrong_costs, (list, tuple)):
            if len(self.wrong_costs) != len(self.scores):
                raise ValueError(
                    "wrong_costs list must align with scores "
                    "(%d entries)" % len(self.scores))
            for v in self.wrong_costs:
                _finite("wrong_costs entry", v, minimum=0.0)
        elif self.wrong_costs is not None:
            _finite("wrong_costs", self.wrong_costs, minimum=0.0)


@dataclass
class ActionDecision:
    action: str
    choice: int
    choice_label: object
    top1: float
    tier: str
    expected_losses: dict
    feasible: dict
    reason: str
    safety_blocked: bool = False
    calibration_blocked: bool = False
    calibration_warning: object = None
    caveat: str = ACTION_CAVEAT
    case_id: object = None
    context: object = None


class ActionGate:
    """Choose commit / ask / stop / escalate by expected loss,
    under hard safety and latency constraints.

    score_type: as in Gate ("logits" / "probabilities" / "scores";
        for "scores" the softmax is a normalisation convenience --
        expected losses then price uncalibrated beliefs, warned).
    safety_min_top1: declared floor for auto-committing
        safety_critical cases. None (default) = never auto-commit
        them. No default number is supplied on purpose.
    tier_min_top1: optional dict tier -> floor for other tiers
        (e.g. {"irreversible": 0.9}); same hard-constraint logic.
    cost_matrix: optional choice-by-truth matrix used when a case
        has no wrong_costs: cost_matrix[choice][true].
    default_wrong_cost: scalar used when neither case nor matrix
        supplies costs. Required in that situation; no silent 1.
    calibration: "warn" (default: a failed/absent calibration
        check is attached to each decision as
        calibration_warning), "require" (commit is blocked until
        check_calibration() on labelled cases passes -- the
        SECOM lesson enforced), or "off".
    max_ece: declared pass threshold for top-label ECE and for
        |mean top1 - accuracy| in check_calibration. 0.05 is a
        heuristic anchor (Guo et al. 2017 report 4-10% ECE for
        miscalibrated modern nets), not a universal standard;
        declare your own for high-stakes use.
    min_calibration_n: labelled cases below which a calibration
        check is "insufficient_data", never a pass.
    """

    def __init__(self, score_type="probabilities", safety_min_top1=None,
                 tier_min_top1=None, cost_matrix=None,
                 default_wrong_cost=None, calibration="warn",
                 max_ece=0.05, min_calibration_n=30):
        _validate_score_type(score_type)
        self.score_type = score_type
        if safety_min_top1 is not None:
            v = _finite("safety_min_top1", safety_min_top1)
            if not 0.0 < v <= 1.0:
                raise ValueError("safety_min_top1 must be in (0, 1]")
        self.safety_min_top1 = safety_min_top1
        self.tier_min_top1 = dict(tier_min_top1 or {})
        for tier, v in self.tier_min_top1.items():
            if tier not in ACTION_TIERS:
                raise ValueError("unknown tier %r" % (tier,))
            if not 0.0 < float(v) <= 1.0:
                raise ValueError("tier floor must be in (0, 1]")
        self.cost_matrix = cost_matrix
        self.default_wrong_cost = default_wrong_cost
        if calibration not in CALIBRATION_POLICIES:
            raise ValueError("calibration must be one of %r, got %r"
                             % (CALIBRATION_POLICIES, calibration))
        self.calibration = calibration
        if not 0.0 < float(max_ece) <= 1.0:
            raise ValueError("max_ece must be in (0, 1]")
        self.max_ece = float(max_ece)
        if int(min_calibration_n) < 1:
            raise ValueError("min_calibration_n must be >= 1")
        self.min_calibration_n = int(min_calibration_n)
        self.temperature = 1.0
        self.calibration_report_ = None
        if score_type == "scores":
            warnings.warn(
                "score_type='scores': probabilities are a softmax "
                "normalisation, not calibrated; expected losses "
                "price uncalibrated beliefs. Calibrate first "
                "(fit_temperature) or use probabilities.")

    # -- calibration prerequisite --------------------------------
    def _probs(self, case):
        """Case probabilities, temperature applied if fitted."""
        if self.temperature == 1.0:
            return to_probabilities(case.scores, self.score_type)
        if self.score_type in ("logits", "scores"):
            return to_probabilities(
                [float(s) / self.temperature for s in case.scores],
                self.score_type)
        base = to_probabilities(case.scores, "probabilities")
        weights = [max(p, 1e-300) ** (1.0 / self.temperature)
                   for p in base]
        total = sum(weights)
        return [w / total for w in weights]

    @property
    def calibration_ok(self):
        report = self.calibration_report_
        return bool(report and report["verdict"] == "ok")

    def _calibration_state(self, top1):
        """(blocked, warning) for one decision at this top1."""
        if self.calibration == "off":
            return False, None
        report = self.calibration_report_
        if report is None:
            warning = ("no calibration check on record: expected "
                       "losses price unverified probabilities; run "
                       "check_calibration() on labelled cases")
            if top1 < 0.999 and self.calibration == "warn":
                # A single unsaturated case is not evidence of
                # miscalibration; only saturation or a failed
                # check warns per-decision in warn mode.
                warning = None
            return self.calibration == "require", warning
        if report["verdict"] == "ok":
            return False, None
        warning = (
            "calibration check %s (n=%d, ECE=%.3f, mean top1=%.3f "
            "vs accuracy=%.3f, saturated share=%.2f): %s"
            % (report["verdict"], report["n"], report["ece"],
               report["mean_top1"], report["accuracy"],
               report["saturation_share"], report["recommendation"]))
        return self.calibration == "require", warning

    def check_calibration(self, cases, n_bins=10, store=True,
                          _warn=True):
        """Diagnose probability calibration on labelled cases.

        Top-label ECE (equal-width confidence bins, Guo et al.
        2017), mean top1 vs accuracy, saturation share
        (top1 >= 0.99), multiclass Brier and NLL. Verdict "ok",
        "miscalibrated" (ECE or |mean top1 - accuracy| above the
        declared max_ece), or "insufficient_data" (fewer than
        min_calibration_n labelled cases -- never a pass).
        Saturated-and-wrong (the SECOM pattern: Naive Bayes pushes
        probabilities toward 0/1, Niculescu-Mizil & Caruana 2005)
        is named in the report. With store=True (default) the
        report becomes the gate's calibration state, which
        calibration="require" enforces. Check on cases the
        temperature/thresholds were not fitted on, or the verdict
        is in-sample optimistic.
        """
        if int(n_bins) < 2:
            raise ValueError("n_bins must be >= 2")
        n_bins = int(n_bins)
        cases = list(cases)
        rows = []
        excluded = 0
        for case in cases:
            gold = _gold_index(case)
            if not isinstance(gold, int):
                excluded += 1
                continue
            rows.append((self._probs(case), gold))
        n = len(rows)
        if n == 0:
            raise ValueError(
                "check_calibration needs gold-labelled cases")
        bins = [[0, 0.0, 0] for _ in range(n_bins)]  # n, top1, correct
        correct = saturated = 0
        top1_sum = brier = nll = 0.0
        for probs, gold in rows:
            choice = max(range(len(probs)), key=lambda i: probs[i])
            top1 = probs[choice]
            hit = 1 if choice == gold else 0
            correct += hit
            top1_sum += top1
            saturated += 1 if top1 >= 0.99 else 0
            brier += sum((p - (1.0 if i == gold else 0.0)) ** 2
                         for i, p in enumerate(probs))
            nll += -math.log(max(probs[gold], 1e-15))
            b = bins[min(int(top1 * n_bins), n_bins - 1)]
            b[0] += 1
            b[1] += top1
            b[2] += hit
        ece = mce = 0.0
        bin_rows = []
        for i, (bn, btop, bhit) in enumerate(bins):
            if not bn:
                continue
            gap = abs(bhit / bn - btop / bn)
            ece += bn / n * gap
            mce = max(mce, gap)
            bin_rows.append({"bin": [i / n_bins, (i + 1) / n_bins],
                             "n": bn, "mean_top1": btop / bn,
                             "accuracy": bhit / bn})
        accuracy = correct / n
        mean_top1 = top1_sum / n
        saturation_share = saturated / n
        if n < self.min_calibration_n:
            verdict = "insufficient_data"
            recommendation = (
                "collect at least %d labelled cases before "
                "trusting these probabilities (ECE on n=%d is "
                "mostly bin noise)" % (self.min_calibration_n, n))
        elif ece > self.max_ece or abs(mean_top1 - accuracy) \
                > self.max_ece:
            verdict = "miscalibrated"
            recommendation = (
                "do not commit on raw probabilities: fit a "
                "temperature on a separate calibration split "
                "(fit_calibration), Platt scaling for a single "
                "binary score (referral.fit_platt), isotonic only "
                "with roughly 1000+ calibration cases; then "
                "re-check on held-out cases. Calibration cannot "
                "manufacture signal: if accuracy is near chance, "
                "fix the model, the gate will correctly ask "
                "almost everything.")
        else:
            verdict = "ok"
            recommendation = (
                "calibration within declared max_ece=%.3f on "
                "these cases; re-check after any model, sensor "
                "or population change" % self.max_ece)
        report = {
            "verdict": verdict, "n": n,
            "n_excluded_no_gold": excluded,
            "accuracy": accuracy, "mean_top1": mean_top1,
            "overconfidence_gap": mean_top1 - accuracy,
            "ece": ece, "mce": mce, "n_bins": n_bins,
            "bins": bin_rows, "brier": brier / n, "nll": nll / n,
            "saturation_share": saturation_share,
            "saturated": saturation_share >= 0.10,
            "max_ece": self.max_ece,
            "temperature_applied": self.temperature,
            "recommendation": recommendation,
            "caveat": ACTION_CAVEAT,
        }
        if verdict == "miscalibrated":
            # In-sample suggestion only; fitting belongs on a
            # calibration split, checking on held-out cases.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = fit_temperature(
                        [self._temperature_scores(c) for c in cases
                         if isinstance(_gold_index(c), int)],
                        [_gold_index(c) for c in cases
                         if isinstance(_gold_index(c), int)])
                report["suggested_temperature_in_sample"] = \
                    fit["temperature"]
            except ValueError:
                report["suggested_temperature_in_sample"] = None
        if store:
            self.calibration_report_ = report
        if _warn and verdict != "ok":
            warnings.warn(
                "calibration check %s: ECE=%.3f, mean top1=%.3f "
                "vs accuracy=%.3f, saturated share=%.2f (n=%d). %s"
                % (verdict, ece, mean_top1, accuracy,
                   saturation_share, n, recommendation))
        return report

    def _temperature_scores(self, case):
        if self.score_type in ("logits", "scores"):
            return [float(s) for s in case.scores]
        base = to_probabilities(case.scores, "probabilities")
        return [math.log(max(p, 1e-300)) for p in base]

    def fit_calibration(self, cases, method="temperature"):
        """Fit temperature on labelled calibration cases; apply it.

        One parameter dividing logits (or log-probabilities) by T
        before softmax, chosen by NLL (Guo et al. 2017). The top
        candidate never changes; confidence does. Returns the fit
        plus before/after calibration reports on the same cases --
        after is in-sample, so verify with check_calibration() on
        held-out cases before calibration="require" trusts it.
        For a single binary score use referral.fit_platt (Platt
        scaling adds an intercept temperature cannot).
        """
        if method != "temperature":
            raise ValueError(
                "method must be 'temperature' (binary Platt "
                "scaling lives in referral.fit_platt), got %r"
                % (method,))
        cases = list(cases)
        labelled = [c for c in cases
                    if isinstance(_gold_index(c), int)]
        if not labelled:
            raise ValueError(
                "fit_calibration needs gold-labelled cases")
        before = self.check_calibration(cases, store=False,
                                        _warn=False)
        fit = fit_temperature(
            [self._temperature_scores(c) for c in labelled],
            [_gold_index(c) for c in labelled])
        self.temperature = float(fit["temperature"])
        after = self.check_calibration(cases, store=True,
                                       _warn=False)
        if after["verdict"] != "ok":
            warnings.warn(
                "temperature %.4g fitted but in-sample check "
                "still %s (ECE=%.3f); probabilities remain "
                "untrusted" % (self.temperature, after["verdict"],
                               after["ece"]))
        return {"method": method, "temperature": self.temperature,
                "n": fit["n"], "nll": fit["nll"],
                "nll_at_1": fit["nll_at_1"],
                "report_before": before, "report_after": after,
                "in_sample": True,
                "caveat": "report_after is in-sample; verify on "
                          "held-out cases with check_calibration()"}

    def _wrong_costs(self, case, choice):
        n = len(case.scores)
        if isinstance(case.wrong_costs, (list, tuple)):
            return [float(v) for v in case.wrong_costs]
        if case.wrong_costs is not None:
            return [0.0 if i == choice else float(case.wrong_costs)
                    for i in range(n)]
        if self.cost_matrix is not None:
            row = self.cost_matrix[choice]
            if len(row) != n:
                raise ValueError("cost_matrix row must align with scores")
            return [float(v) for v in row]
        if self.default_wrong_cost is not None:
            return [0.0 if i == choice else float(self.default_wrong_cost)
                    for i in range(n)]
        raise ValueError(
            "no wrong-commit costs: set case.wrong_costs, "
            "ActionGate(cost_matrix=...), or default_wrong_cost. "
            "Physical costs are declared, never assumed.")

    def expected_losses(self, case):
        """(choice, top1, losses dict, feasible dict, safety_blocked).

        feasible["commit"] is also False when calibration=
        "require" and no passing calibration check is on record;
        decide() reports that as calibration_blocked.
        """
        probs = self._probs(case)
        choice = max(range(len(probs)), key=lambda i: probs[i])
        top1 = probs[choice]
        costs = self._wrong_costs(case, choice)
        commit = sum(p * c for i, (p, c) in enumerate(zip(probs, costs))
                     if i != choice)
        ask = (float(case.ask_cost)
               + case.delay_cost_per_s * case.ask_latency_s
               + (1.0 - case.operator_reliability) * commit)
        losses = {"commit": commit, "ask": ask,
                  "stop": (None if case.stop_cost is None
                           else float(case.stop_cost)),
                  "escalate": None}
        if case.escalate_cost is not None:
            losses["escalate"] = (
                float(case.escalate_cost)
                + case.delay_cost_per_s * case.escalate_latency_s
                + (1.0 - case.escalate_reliability) * commit)
        feasible = {"commit": True, "ask": True,
                    "stop": case.stop_cost is not None,
                    "escalate": case.escalate_cost is not None}
        if case.deadline_s is not None:
            if case.ask_latency_s > case.deadline_s:
                feasible["ask"] = False
            if case.escalate_latency_s > case.deadline_s:
                feasible["escalate"] = False
        safety_blocked = False
        floor = self.tier_min_top1.get(case.tier)
        if case.tier == "safety_critical":
            floor = self.safety_min_top1
            if floor is None or top1 < floor:
                feasible["commit"] = False
                safety_blocked = True
        elif floor is not None and top1 < floor:
            feasible["commit"] = False
            safety_blocked = True
        cal_blocked, _ = self._calibration_state(top1)
        if cal_blocked:
            feasible["commit"] = False
        return choice, top1, losses, feasible, safety_blocked

    def decide(self, case):
        choice, top1, losses, feasible, blocked = \
            self.expected_losses(case)
        cal_blocked, cal_warning = self._calibration_state(top1)
        labels = case.labels or list(range(len(case.scores)))
        options = [(losses[a], a) for a in ACTIONS
                   if feasible[a] and losses[a] is not None]
        if not options:
            # Fail-safe: nothing priced/feasible and commit blocked
            # (or no door declared). Stop rather than commit.
            return ActionDecision(
                action="stop", choice=choice,
                choice_label=labels[choice], top1=top1, tier=case.tier,
                expected_losses=losses, feasible=feasible,
                reason=("fail-safe stop: commit blocked and no "
                        "feasible priced alternative"
                        if blocked or cal_blocked else
                        "fail-safe stop: no feasible priced door"),
                safety_blocked=blocked,
                calibration_blocked=cal_blocked,
                calibration_warning=cal_warning,
                case_id=case.case_id, context=case.context)
        options.sort()
        action = options[0][1]
        if (blocked or cal_blocked) and action != "commit":
            blocks = []
            if blocked:
                blocks.append("%s tier floor" % case.tier)
            if cal_blocked:
                blocks.append("calibration prerequisite "
                              "(no passing check on record)")
            reason = ("commit blocked by %s (top1=%.3f); "
                      "cheapest feasible door is %s"
                      % (" and ".join(blocks), top1, action))
        elif action == "commit":
            reason = ("expected commit loss %.4g is cheapest "
                      "(top1=%.3f)" % (losses["commit"], top1))
        else:
            reason = ("%s expected loss %.4g beats commit %.4g"
                      % (action, losses[action], losses["commit"]))
            if not feasible["ask"] and action != "ask":
                reason += "; ask infeasible within deadline"
        return ActionDecision(
            action=action, choice=choice, choice_label=labels[choice],
            top1=top1, tier=case.tier, expected_losses=losses,
            feasible=feasible, reason=reason, safety_blocked=blocked,
            calibration_blocked=cal_blocked,
            calibration_warning=cal_warning,
            case_id=case.case_id, context=case.context)

    def decide_many(self, cases, ask_capacity=None):
        """Decide a batch, optionally rationing operator asks.

        ask_capacity: maximum number of "ask" decisions in the
        batch (operator attention is a capacity, not only a price:
        alarm-management practice targets roughly 6 operator
        actions per hour per operator, EEMUA 191 / ISA-18.2 --
        a cited anchor, not a default). When unconstrained asks
        exceed capacity, asks are kept where the expected saving
        over the next-best door is largest; rationed cases fall
        back to their next-best feasible door (escalate/stop/
        commit, safety floors still hard). Rationed decisions say
        so in their reason.
        """
        decisions = [self.decide(c) for c in cases]
        if ask_capacity is None:
            return decisions
        ask_idx = [i for i, d in enumerate(decisions)
                   if d.action == "ask"]
        if len(ask_idx) <= ask_capacity:
            return decisions

        def saving(i):
            d = decisions[i]
            others = [d.expected_losses[a] for a in ACTIONS
                      if a != "ask" and d.feasible[a]
                      and d.expected_losses[a] is not None]
            return (min(others) - d.expected_losses["ask"]
                    if others else float("inf"))

        keep = set(sorted(ask_idx, key=saving, reverse=True)
                   [:ask_capacity])
        for i in ask_idx:
            if i in keep:
                continue
            case, d = cases[i], decisions[i]
            options = sorted(
                (d.expected_losses[a], a) for a in ACTIONS
                if a != "ask" and d.feasible[a]
                and d.expected_losses[a] is not None)
            if options:
                action = options[0][1]
                reason = ("ask rationed by operator capacity "
                          "(%d); fell back to %s"
                          % (ask_capacity, action))
            else:
                action = "stop"
                reason = ("ask rationed by operator capacity and "
                          "no other feasible door; fail-safe stop")
            decisions[i] = _dc_replace(d, action=action,
                                       reason=reason)
        return decisions


def _gold_index(case):
    if case.gold is None or case.gold == KNOWN_WRONG:
        return case.gold
    if isinstance(case.gold, int):
        return case.gold
    labels = case.labels or list(range(len(case.scores)))
    if case.gold in labels:
        return labels.index(case.gold)
    raise ValueError("gold %r not in labels" % (case.gold,))


def _realised_loss(case, gate, action, choice):
    """Realised loss of an action on a gold-labelled case.

    Ask/escalate residual uses the declared reliability as an
    expected residual (labelled as such), since logged data rarely
    records what the operator actually answered.
    """
    gold = _gold_index(case)
    costs = gate._wrong_costs(case, choice)
    wrong = 0.0 if gold == choice else costs[gold] \
        if isinstance(gold, int) else max(costs)
    if action == "commit":
        return wrong
    if action == "ask":
        return (float(case.ask_cost)
                + case.delay_cost_per_s * case.ask_latency_s
                + (1.0 - case.operator_reliability) * wrong)
    if action == "escalate":
        base = float(case.escalate_cost) if case.escalate_cost \
            is not None else float(case.ask_cost)
        return (base + case.delay_cost_per_s * case.escalate_latency_s
                + (1.0 - case.escalate_reliability) * wrong)
    if action == "stop":
        return float(case.stop_cost) if case.stop_cost is not None \
            else float(case.ask_cost)
    raise ValueError(action)


def evaluate_action(cases, gate, n_boot=2000, seed=0):
    """Held-out evaluation on gold-labelled action cases.

    Policies: the gate, always-commit, always-ask (where ask is
    latency-feasible, else stop if priced else commit -- counted),
    and a random gate intervening (ask/stop/escalate as the gate
    chose, on random cases) at the gate's intervention rate.
    Returns mean realised loss per policy, delta vs always-commit
    with bootstrap CI, action rates, wrong commits per 100, and a
    per-tier breakdown. Cases without gold are excluded and counted.
    """
    labelled = [c for c in cases if c.gold is not None]
    if not labelled:
        raise ValueError("evaluate_action needs gold-labelled cases")
    rows = []
    for case in labelled:
        d = gate.decide(case)
        gold = _gold_index(case)
        intervene = d.action != "commit"
        always_ask_action = "ask" if d.feasible["ask"] else (
            "stop" if d.feasible["stop"] else "commit")
        rows.append({
            "case": case, "decision": d, "gold": gold,
            "gate": _realised_loss(case, gate, d.action, d.choice),
            "always_commit": _realised_loss(case, gate, "commit",
                                            d.choice),
            "always_ask": _realised_loss(case, gate,
                                         always_ask_action, d.choice),
            "intervene": intervene,
            "wrong_commit": bool(d.action == "commit"
                                 and gold != d.choice),
        })
    n = len(rows)
    rng = random.Random(seed)
    # Random matched-intervention: intervene on random cases at the
    # gate's rate, using the gate's chosen non-commit action mix
    # simplified to ask where feasible else stop/commit.
    rate = sum(r["intervene"] for r in rows) / n
    for r in rows:
        d = r["decision"]
        alt = d.action if r["intervene"] else (
            "ask" if d.feasible["ask"] else
            "stop" if d.feasible["stop"] else "commit")
        r["random_alt"] = _realised_loss(r["case"], gate, alt, d.choice)
    rand_losses = []
    for _ in range(max(200, n_boot // 4)):
        chosen = set(rng.sample(range(n), int(round(rate * n)))) \
            if rate > 0 else set()
        rand_losses.append(sum(
            rows[i]["random_alt"] if i in chosen
            else rows[i]["always_commit"] for i in range(n)) / n)
    rand_losses.sort()

    def mean(key):
        return sum(r[key] for r in rows) / n

    deltas = [r["gate"] - r["always_commit"] for r in rows]
    boot = []
    for _ in range(n_boot):
        boot.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    ci = (boot[int(0.025 * n_boot)], boot[int(0.975 * n_boot) - 1])
    tiers = {}
    for tier in ACTION_TIERS:
        sub = [r for r in rows if r["case"].tier == tier]
        if sub:
            tiers[tier] = {
                "n": len(sub),
                "gate_loss": sum(r["gate"] for r in sub) / len(sub),
                "always_commit_loss":
                    sum(r["always_commit"] for r in sub) / len(sub),
                "actions": {a: sum(1 for r in sub
                                    if r["decision"].action == a)
                            for a in ACTIONS},
                "wrong_commits": sum(r["wrong_commit"] for r in sub),
            }
    return {
        "n": n,
        "n_excluded_no_gold": len(cases) - n,
        "gate_loss": mean("gate"),
        "always_commit_loss": mean("always_commit"),
        "always_ask_loss": mean("always_ask"),
        "random_matched_loss": rand_losses[len(rand_losses) // 2],
        "delta_vs_always_commit": mean("gate") - mean("always_commit"),
        "delta_ci95": ci,
        "intervention_rate": rate,
        "action_rates": {a: sum(1 for r in rows
                                if r["decision"].action == a) / n
                         for a in ACTIONS},
        "wrong_commits_per_100":
            100.0 * sum(r["wrong_commit"] for r in rows) / n,
        "always_commit_wrong_per_100": 100.0 * sum(
            1 for r in rows if r["gold"] != r["decision"].choice) / n,
        "safety_blocked": sum(1 for r in rows
                              if r["decision"].safety_blocked),
        "calibration_blocked": sum(
            1 for r in rows if r["decision"].calibration_blocked),
        # Diagnostic on the evaluated cases themselves (does not
        # change the gate's stored calibration state): a gate
        # result on miscalibrated probabilities must say so in
        # the same report, not in a separate check nobody ran.
        "calibration": gate.check_calibration(
            labelled, store=False, _warn=False),
        "ask_infeasible": sum(1 for r in rows
                              if not r["decision"].feasible["ask"]),
        "per_tier": tiers,
        "caveat": ACTION_CAVEAT + " Ask/escalate residual loss is "
                  "an expected value under declared reliability.",
    }


def calibration_report(cases, score_type="probabilities",
                       max_ece=0.05, min_calibration_n=30,
                       n_bins=10):
    """Standalone calibration diagnostic for labelled ActionCases.

    Same report as ActionGate.check_calibration, without a gate:
    verdict, ECE, mean top1 vs accuracy, saturation share, Brier,
    NLL, bins, recommendation. Use it before wiring a gate at all.
    """
    gate = ActionGate(score_type=score_type, max_ece=max_ece,
                      min_calibration_n=min_calibration_n,
                      calibration="off")
    return gate.check_calibration(cases, n_bins=n_bins,
                                  store=False, _warn=False)


def from_action_logs(rows):
    """Adapter: list of dicts -> ActionCases.

    Keys mirror ActionCase fields; scores under scores/probs/
    probabilities, labels under labels/candidates/actions, gold
    under gold/true_action/outcome. Unknown keys are kept in
    context rather than dropped silently.
    """
    known = set(ActionCase.__dataclass_fields__)
    cases = []
    for row in rows:
        row = dict(row)
        scores = None
        for key in ("scores", "probs", "probabilities"):
            if key in row:
                scores = row.pop(key)
                break
        if scores is None:
            raise ValueError("action log row has no scores: %r" % (row,))
        kwargs = {"scores": list(scores)}
        for key in ("labels", "candidates", "actions"):
            if key in row:
                kwargs["labels"] = list(row.pop(key))
                break
        for key in ("gold", "true_action", "outcome"):
            if key in row:
                kwargs["gold"] = row.pop(key)
                break
        for key in list(row):
            if key in known and key not in kwargs:
                kwargs[key] = row.pop(key)
        if row:
            kwargs["context"] = row
        cases.append(ActionCase(**kwargs))
    return cases
