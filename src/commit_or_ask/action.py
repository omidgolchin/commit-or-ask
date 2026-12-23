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
made them (see fit_temperature / check_scores). Expected-loss
arithmetic on uncalibrated scores prices the caller's beliefs, not
the world -- evaluate_action() on logged cases with gold is how
that gap gets measured.
"""

import math
import random
import warnings
from dataclasses import dataclass, field

from .gate import KNOWN_WRONG, to_probabilities, _validate_score_type

ACTION_TIERS = ("reversible", "costly", "irreversible", "safety_critical")
ACTIONS = ("commit", "ask", "stop", "escalate")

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
    """

    def __init__(self, score_type="probabilities", safety_min_top1=None,
                 tier_min_top1=None, cost_matrix=None,
                 default_wrong_cost=None):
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
        if score_type == "scores":
            warnings.warn(
                "score_type='scores': probabilities are a softmax "
                "normalisation, not calibrated; expected losses "
                "price uncalibrated beliefs. Calibrate first "
                "(fit_temperature) or use probabilities.")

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
        """(choice, top1, losses dict, feasible dict, safety_blocked)."""
        probs = to_probabilities(case.scores, self.score_type)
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
        return choice, top1, losses, feasible, safety_blocked

    def decide(self, case):
        choice, top1, losses, feasible, blocked = \
            self.expected_losses(case)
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
                        if blocked else
                        "fail-safe stop: no feasible priced door"),
                safety_blocked=blocked, case_id=case.case_id,
                context=case.context)
        options.sort()
        action = options[0][1]
        if blocked and action != "commit":
            reason = ("commit blocked by %s tier floor (top1=%.3f); "
                      "cheapest feasible door is %s"
                      % (case.tier, top1, action))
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
            decisions[i] = ActionDecision(
                action=action, choice=d.choice,
                choice_label=d.choice_label, top1=d.top1,
                tier=d.tier, expected_losses=d.expected_losses,
                feasible=d.feasible, reason=reason,
                safety_blocked=d.safety_blocked,
                case_id=d.case_id, context=d.context)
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
        "ask_infeasible": sum(1 for r in rows
                              if not r["decision"].feasible["ask"]),
        "per_tier": tiers,
        "caveat": ACTION_CAVEAT + " Ask/escalate residual loss is "
                  "an expected value under declared reliability.",
    }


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
