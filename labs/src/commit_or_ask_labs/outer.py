"""The outer ring: before and after the decision moment.

The core gate answers "act or ask, at what price, proven how".
Five moments around that decision used to be left to the caller
to improvise; this module prices each of them on the same spine
(:class:`~commit_or_ask.spine.Case` in,
:class:`~commit_or_ask.spine.Decision` out, no silent prices):

- :class:`LiveMonitor` -- after deployment. Watches ask rate,
  committed-band error rate (on labelled/audit cases), the
  confidence distribution (KS vs the calibration baseline) and
  a CUSUM on committed errors; alarms watch/alarm/recalibrate
  instead of decaying silently. ``recalibrate()`` refits the
  threshold on recent labelled cases, or abstains and says how
  many labels are missing.
- :func:`design_ask` -- when the gate says ask, *what* to ask.
  Question shapes (confirm the top pick yes/no, choose between
  the top two, choose among top-k, choose among all) partition
  the candidate set; the answerer names the correct partition
  with declared reliability, else a uniform wrong partition,
  and the best candidate in the named partition is committed.
  Expected loss is exact over the posterior, so the cheapest
  resolving question is chosen by price, not habit.
- :class:`Expert` / :func:`route_to_expert` /
  :func:`assign_experts` -- *who* to ask. An expert is anyone
  or anything that can resolve a case: a human operator, a
  senior reviewer, a bigger model, a lab test. Each carries
  declared reliability (overall or per group), price per ask,
  latency, and capacity. Routing picks the lowest expected
  total loss (price + latency priced per minute + residual
  error), including "commit, ask nobody" as an option.
  :func:`estimate_expert_reliability` fits reliability from
  resolved-case history with a Wilson interval, so declared
  numbers can be replaced by measured ones.
- :func:`congestion_price` / :func:`congestion_priced_queue`
  -- asking costs more when the queue is full. The ask price
  rises with utilisation; the queue admits by expected loss
  avoided per minute and reports the shadow price of capacity
  (the marginal admitted case), so a full queue raises the bar
  instead of silently overflowing.
- :func:`correct_later_decision` /
  :func:`evaluate_correct_later` -- act now, flag, fix if
  wrong. A third option beside commit and ask, priced by flag
  cost, correction cost, correction success probability and
  residual harm. Where correction is cheap and reliable it
  beats asking; where it is not, the maths says so.

No silent prices: every cost, reliability, latency price and
congestion slope must be declared, or ``illustrative_prices=
True`` fills labelled defaults recorded in ``prices_assumed``
on every output. Statistical parameters (alarm alpha, minimum
batch sizes) are named parameters with stated defaults -- they
are not prices, but they are never hidden either.
"""

import math
from dataclasses import dataclass, field

from commit_or_ask._core import _as_finite_float, _bootstrap_mean_ci, _price_label
from commit_or_ask._core import _resolve_prices, _validate_price
from commit_or_ask._core import _validate_reliability
from commit_or_ask.spine import Case, Decision, best_threshold, cases_from_rows

OUTER_CAVEAT = (
    "Outer-ring expected losses are exact only under the stated "
    "models: posterior = normalised candidate scores (uncalibrated "
    "scores give uncalibrated posteriors); an answerer/expert "
    "resolves with the declared reliability, independently of "
    "case difficulty unless per-group reliability is declared; "
    "correction succeeds with the declared probability. Monitor "
    "alarms compare against the calibration baseline at the "
    "declared alpha -- an alarm says the distribution moved, "
    "not why. Greedy expert assignment is not a proven optimum."
)


# ------------------------------------------------------------ posterior

def _posterior(scores, score_type="probabilities"):
    values = [_as_finite_float(s, "score") for s in scores]
    if not values:
        raise ValueError("scores must be non-empty")
    if score_type == "logits":
        top = max(values)
        weights = [math.exp(v - top) for v in values]
    elif score_type in ("probabilities", "scores"):
        if any(v < 0 for v in values):
            raise ValueError(
                "negative %s cannot be a posterior weight; pass "
                "score_type='logits' for signed scores" % score_type)
        weights = values
    else:
        raise ValueError("score_type must be probabilities, "
                         "logits or scores, got %r" % (score_type,))
    total = sum(weights)
    if total <= 0:
        raise ValueError("scores carry no positive weight")
    return [w / total for w in weights]


def _case_posterior(case):
    if isinstance(case, Case):
        if not case.scores:
            raise ValueError("case %r carries no scores" % (case.id,))
        return _posterior(case.scores,
                          case.score_type or "probabilities"), case
    if isinstance(case, dict):
        rows = cases_from_rows([case])
        return _case_posterior(rows[0])
    raise ValueError("case must be a Case or a row dict")


def _resolve_error_cost(error_cost, case, illustrative_prices, door):
    if error_cost is None and isinstance(case, Case) \
            and case.error_cost is not None:
        return case.error_cost, {}
    values, assumed = _resolve_prices(
        {"error_cost": (error_cost, 20.0)},
        illustrative_prices=illustrative_prices, door=door)
    return _validate_price(values["error_cost"], "error_cost"), assumed


# ------------------------------------------------------------ ask design

_QUESTION_SHAPES = ("confirm_top", "choose_top2", "choose_topk",
                    "choose_all")


def _partition(posterior, shape, k):
    order = sorted(range(len(posterior)),
                   key=lambda i: posterior[i], reverse=True)
    if shape == "confirm_top":
        groups = [[order[0]], order[1:]]
    elif shape == "choose_top2":
        groups = [[order[0]], [order[1]], order[2:]]
    elif shape == "choose_topk":
        groups = [[i] for i in order[:k]] + [order[k:]]
    elif shape == "choose_all":
        groups = [[i] for i in order]
    else:
        raise ValueError("unknown question shape %r" % (shape,))
    return [g for g in groups if g]


def _question_expected_correct(posterior, groups, reliability):
    """Exact P(final commit correct) under the partition model.

    The answerer names the group containing the truth with
    probability ``reliability``, else a uniform other group;
    the best-posterior candidate in the named group is then
    committed. With one group the question resolves nothing.
    """
    if len(groups) == 1:
        return max(posterior)
    best_in_group = [max(posterior[i] for i in g) for g in groups]
    group_mass = [sum(posterior[i] for i in g) for g in groups]
    correct = 0.0
    for gi, group in enumerate(groups):
        # Truth in this group, answerer names it: commit best.
        correct += reliability * best_in_group[gi]
        # Truth elsewhere, answerer wrongly names this group:
        # commit is correct only if truth is this group's best,
        # which it is not (truth is elsewhere) -- contributes 0.
        # Truth in this group but not its best, answerer names
        # another group: also 0. So only the first term counts,
        # except reliability=1 reduces to sum of group bests.
    return correct


def design_ask(case, question_costs=None, reliabilities=None,
               error_cost=None, shapes=_QUESTION_SHAPES, k=3,
               illustrative_prices=False):
    """Cheapest resolving question for one case, priced exactly.

    ``question_costs`` / ``reliabilities`` map shape ->
    declared price / answerer reliability for that shape
    (a yes/no confirm is usually cheaper and more reliable
    than an open choice). Missing entries raise unless
    ``illustrative_prices=True``. Also prices committing
    without asking, so "ask nothing" can win.

    Returns dict: ``decision`` (spine Decision, action ask or
    commit, question text and options attached), ``options``
    (every shape with expected loss, expected correctness,
    price), ``best_shape``, price labels.
    """
    posterior, case = _case_posterior(case)
    if len(posterior) < 2:
        raise ValueError("ask design needs at least 2 candidates")
    shapes = tuple(dict.fromkeys(shapes))
    if not shapes:
        raise ValueError("shapes must be non-empty")
    if isinstance(k, bool) or int(k) != k or k < 1:
        raise ValueError("k must be a positive integer")
    k = int(k)
    for mapping, what in ((question_costs, "question_costs"),
                          (reliabilities, "reliabilities")):
        unknown = set(mapping or {}) - set(_QUESTION_SHAPES)
        if unknown:
            raise ValueError("%s has unknown shapes %r"
                             % (what, sorted(unknown)))
    error_cost, assumed = _resolve_error_cost(
        error_cost, case, illustrative_prices, "design_ask")
    question_costs = dict(question_costs or {})
    reliabilities = dict(reliabilities or {})
    defaults_cost = {"confirm_top": 0.5, "choose_top2": 1.0,
                     "choose_topk": 1.5, "choose_all": 2.0}
    defaults_rel = {"confirm_top": 0.98, "choose_top2": 0.95,
                    "choose_topk": 0.92, "choose_all": 0.90}
    specs = {}
    for shape in shapes:
        if shape not in _QUESTION_SHAPES:
            raise ValueError("unknown question shape %r" % (shape,))
        specs["question_cost[%s]" % shape] = (
            question_costs.get(shape), defaults_cost[shape])
        specs["reliability[%s]" % shape] = (
            reliabilities.get(shape), defaults_rel[shape])
    values, assumed_q = _resolve_prices(
        specs, illustrative_prices=illustrative_prices,
        door="design_ask")
    assumed.update(assumed_q)

    labels = list(case.candidates) or \
        ["candidate %d" % i for i in range(len(posterior))]
    order = sorted(range(len(posterior)),
                   key=lambda i: posterior[i], reverse=True)
    options = []
    commit_loss = (1.0 - posterior[order[0]]) * error_cost
    options.append({"shape": "commit", "price": 0.0,
                    "expected_correct": posterior[order[0]],
                    "expected_loss": commit_loss})
    for shape in shapes:
        groups = _partition(posterior, shape, k)
        if len(groups) == 1:
            continue
        rel = _validate_reliability(
            values["reliability[%s]" % shape],
            "reliability[%s]" % shape)
        price = _validate_price(
            values["question_cost[%s]" % shape],
            "question_cost[%s]" % shape)
        p_correct = _question_expected_correct(
            posterior, groups, rel)
        options.append({
            "shape": shape, "price": price, "reliability": rel,
            "n_options": len(groups),
            "expected_correct": p_correct,
            "expected_loss": price + (1.0 - p_correct) * error_cost,
            "groups": [[labels[i] for i in g] for g in groups],
        })
    options.sort(key=lambda o: o["expected_loss"])
    best = options[0]
    if best["shape"] == "commit":
        decision = Decision(
            action="commit", choice=order[0],
            label=labels[order[0]],
            confidence=posterior[order[0]],
            reason="cheapest expected loss is committing "
                   "(%.4g) -- no question pays" % commit_loss,
            price=commit_loss, case_id=case.id,
            provenance={"door": "design_ask"},
            expected_losses={o["shape"]: o["expected_loss"]
                             for o in options},
            detail=_price_label(assumed))
    else:
        groups = _partition(posterior, best["shape"], k)
        named = [labels[g[0]] if len(g) == 1 else "something else"
                 for g in groups]
        question = " or ".join(named) + "?"
        if best["shape"] == "confirm_top":
            question = "%s?" % named[0]
        decision = Decision(
            action="ask", choice=order[0],
            label=labels[order[0]],
            confidence=posterior[order[0]],
            reason="cheapest resolving question: %s "
                   "(expected loss %.4g vs commit %.4g)"
                   % (best["shape"], best["expected_loss"],
                      commit_loss),
            price=best["price"], case_id=case.id,
            question=question,
            provenance={"door": "design_ask",
                        "shape": best["shape"]},
            expected_losses={o["shape"]: o["expected_loss"]
                             for o in options},
            detail=dict(_price_label(assumed),
                        question_options=named))
    return {"decision": decision, "options": options,
            "best_shape": best["shape"],
            "posterior": posterior, "error_cost": error_cost,
            "caveat": OUTER_CAVEAT, **_price_label(assumed)}


# ------------------------------------------------------------ experts

@dataclass
class Expert:
    """Who can resolve a case: human, model, test, service.

    reliability: probability the expert's answer is correct --
    a float, or {group: reliability} when strength varies by
    case group (missing groups raise at routing time unless
    ``default_reliability`` is declared). price: cost per ask
    in caller units. latency_minutes: typical wait.
    capacity: max cases per period (None = unbounded).
    kind: "human" / "model" / "test" / free text, for reports.
    """

    name: str
    reliability: object = None
    price: object = None
    latency_minutes: float = 0.0
    capacity: object = None
    kind: str = "human"
    default_reliability: object = None

    def reliability_for(self, group=None):
        if isinstance(self.reliability, dict):
            if group in self.reliability:
                return _validate_reliability(
                    self.reliability[group],
                    "reliability[%s][%r]" % (self.name, group))
            if self.default_reliability is not None:
                return _validate_reliability(
                    self.default_reliability,
                    "default_reliability[%s]" % self.name)
            raise ValueError(
                "expert %r has no declared reliability for group "
                "%r and no default_reliability -- no silent "
                "reliability" % (self.name, group))
        if self.reliability is None:
            raise ValueError(
                "expert %r declares no reliability -- pass "
                "reliability= or estimate it from history with "
                "estimate_expert_reliability" % self.name)
        return _validate_reliability(
            self.reliability, "reliability[%s]" % self.name)


def _check_experts(experts):
    names = [e.name for e in experts]
    if len(set(names)) != len(names):
        raise ValueError("expert names must be unique, got %r "
                         "-- duplicate names would silently "
                         "collapse prices and capacity" % (names,))
    for e in experts:
        if e.capacity is not None:
            if isinstance(e.capacity, bool) or \
                    int(e.capacity) != e.capacity or e.capacity < 0:
                raise ValueError(
                    "expert %r capacity must be a non-negative "
                    "integer or None" % e.name)


def _expert_options(case, posterior, experts, error_cost,
                    latency_price_per_minute, illustrative_prices):
    _check_experts(experts)
    specs = {}
    if any((e.latency_minutes or 0) > 0 for e in experts):
        specs["latency_price_per_minute"] = (
            latency_price_per_minute, 0.1)
    for e in experts:
        specs["price[%s]" % e.name] = (e.price, 1.0)
    values, assumed = _resolve_prices(
        specs, illustrative_prices=illustrative_prices,
        door="route_to_expert")
    latency_price = values.get("latency_price_per_minute", 0.0)
    if latency_price:
        latency_price = _validate_price(
            latency_price, "latency_price_per_minute")
    options = []
    for e in experts:
        try:
            rel = e.reliability_for(case.group)
        except ValueError:
            if not illustrative_prices:
                raise
            rel = 0.95
            assumed["reliability[%s]" % e.name] = rel
        price = _validate_price(values["price[%s]" % e.name],
                                "price[%s]" % e.name)
        latency_cost = _validate_price(e.latency_minutes or 0.0,
                                       "latency_minutes") \
            * latency_price
        options.append({
            "expert": e.name, "kind": e.kind,
            "reliability": rel, "price": price,
            "latency_minutes": e.latency_minutes or 0.0,
            "latency_cost": latency_cost,
            "expected_loss": price + latency_cost
            + (1.0 - rel) * error_cost,
        })
    return options, assumed


def route_to_expert(case, experts, error_cost=None,
                    latency_price_per_minute=None,
                    illustrative_prices=False):
    """Route one case to the expert with lowest expected loss.

    "Commit, ask nobody" competes on the same price scale, so
    routing can refuse every expert. Latency is priced only
    through declared ``latency_price_per_minute``.
    """
    posterior, case = _case_posterior(case)
    experts = list(experts)
    if not experts:
        raise ValueError("experts must be non-empty")
    error_cost, assumed = _resolve_error_cost(
        error_cost, case, illustrative_prices, "route_to_expert")
    options, assumed_e = _expert_options(
        case, posterior, experts, error_cost,
        latency_price_per_minute, illustrative_prices)
    assumed.update(assumed_e)
    commit_loss = (1.0 - max(posterior)) * error_cost
    options_sorted = sorted(options,
                            key=lambda o: o["expected_loss"])
    best = options_sorted[0]
    labels = list(case.candidates)
    top = max(range(len(posterior)), key=lambda i: posterior[i])
    if commit_loss <= best["expected_loss"]:
        decision = Decision(
            action="commit", choice=top,
            label=labels[top] if labels else None,
            confidence=posterior[top],
            reason="committing (expected loss %.4g) beats every "
                   "expert (best %s at %.4g)"
                   % (commit_loss, best["expert"],
                      best["expected_loss"]),
            price=commit_loss, case_id=case.id, group=case.group,
            provenance={"door": "route_to_expert"},
            expected_losses=dict(
                {o["expert"]: o["expected_loss"] for o in options},
                commit=commit_loss),
            detail=_price_label(assumed))
        chosen = None
    else:
        decision = Decision(
            action="ask", choice=top,
            label=labels[top] if labels else None,
            confidence=posterior[top],
            reason="route to %s (%s): reliability %.3g, price "
                   "%.4g, latency %.4g min -- expected loss %.4g "
                   "vs commit %.4g"
                   % (best["expert"], best["kind"],
                      best["reliability"], best["price"],
                      best["latency_minutes"],
                      best["expected_loss"], commit_loss),
            price=best["price"] + best["latency_cost"],
            case_id=case.id, group=case.group,
            route=best["expert"],
            provenance={"door": "route_to_expert",
                        "expert": best["expert"],
                        "kind": best["kind"]},
            expected_losses=dict(
                {o["expert"]: o["expected_loss"] for o in options},
                commit=commit_loss),
            detail=_price_label(assumed))
        chosen = best["expert"]
    return {"decision": decision, "chosen_expert": chosen,
            "options": options_sorted,
            "commit_expected_loss": commit_loss,
            "error_cost": error_cost, "caveat": OUTER_CAVEAT,
            **_price_label(assumed)}


def assign_experts(cases, experts, error_cost=None,
                   latency_price_per_minute=None,
                   illustrative_prices=False):
    """Assign a batch to capacity-limited experts, greedily.

    Each case's gain from an expert is commit expected loss
    minus expert expected loss. Assignments are taken in
    descending gain order respecting each expert's capacity;
    cases with no positive-gain expert with capacity left are
    committed. Greedy, labelled as such -- not a proven
    optimum, but every assignment's gain is reported so the
    cost of greed is visible against the uncapped routing.
    """
    cases = [c if isinstance(c, Case) else cases_from_rows([c])[0]
             for c in cases]
    experts = list(experts)
    _check_experts(experts)
    remaining = {e.name: (None if e.capacity is None
                          else int(e.capacity)) for e in experts}
    per_case = []
    assumed_all = {}
    for case in cases:
        routed = route_to_expert(
            case, experts, error_cost=error_cost,
            latency_price_per_minute=latency_price_per_minute,
            illustrative_prices=illustrative_prices)
        assumed_all.update(routed["prices_assumed"])
        per_case.append((case, routed))
    offers = []
    for idx, (case, routed) in enumerate(per_case):
        for opt in routed["options"]:
            gain = routed["commit_expected_loss"] \
                - opt["expected_loss"]
            if gain > 0:
                offers.append((gain, idx, opt["expert"]))
    offers.sort(key=lambda o: (-o[0], o[1]))
    assignment = {}
    for gain, idx, name in offers:
        if idx in assignment:
            continue
        if remaining[name] is not None and remaining[name] <= 0:
            continue
        if remaining[name] is not None:
            remaining[name] -= 1
        assignment[idx] = (name, gain)
    rows = []
    total_loss = 0.0
    total_commit = 0.0
    for idx, (case, routed) in enumerate(per_case):
        total_commit += routed["commit_expected_loss"]
        if idx in assignment:
            name, gain = assignment[idx]
            loss = routed["commit_expected_loss"] - gain
            rows.append({"case_id": case.id, "expert": name,
                         "gain": gain, "expected_loss": loss,
                         "action": "ask"})
        else:
            loss = routed["commit_expected_loss"]
            rows.append({"case_id": case.id, "expert": None,
                         "gain": 0.0, "expected_loss": loss,
                         "action": "commit"})
        total_loss += loss
    return {"assignments": rows,
            "total_expected_loss": total_loss,
            "total_commit_expected_loss": total_commit,
            "expected_saving": total_commit - total_loss,
            "capacity_remaining": remaining,
            "method": "greedy by gain (not a proven optimum)",
            "caveat": OUTER_CAVEAT, **_price_label(assumed_all)}


def estimate_expert_reliability(history, z=1.96):
    """Measured reliability from resolved-case history.

    history: rows {expert, correct} (bool) or {expert,
    n_correct, n_total}, optionally with group. Returns
    {expert: {reliability, ci_low, ci_high, n, by_group}} with
    Wilson intervals -- feed ``reliability`` into
    :class:`Expert`, or build the per-group dict as
    ``{g: v["reliability"] for g, v in by_group.items()}``.
    Small n gives wide intervals; that width is the honest
    answer, not a defect.
    """
    if z <= 0:
        raise ValueError("z must be > 0")
    tally = {}
    for row in history:
        name = row.get("expert")
        if name is None:
            raise ValueError("history rows need an expert name")
        group = row.get("group")
        if "n_total" in row or "n_correct" in row:
            if "n_total" not in row or "n_correct" not in row:
                raise ValueError("history rows need both "
                                 "n_correct and n_total")
            n, k = row["n_total"], row["n_correct"]
            if isinstance(n, bool) or isinstance(k, bool) or \
                    int(n) != n or int(k) != k or n < 0 or k < 0 \
                    or k > n:
                raise ValueError(
                    "n_correct/n_total must be integers with "
                    "0 <= n_correct <= n_total")
            n, k = int(n), int(k)
        elif "correct" in row:
            if not isinstance(row["correct"], bool):
                raise ValueError("correct must be a bool, got %r"
                                 % (row["correct"],))
            n = 1
            k = 1 if row["correct"] else 0
        else:
            raise ValueError("history rows need correct, or "
                             "n_correct + n_total")
        keys = [(name, None)]
        if group is not None:
            keys.append((name, group))
        for key in keys:
            slot = tally.setdefault(key, [0, 0])
            slot[0] += k
            slot[1] += n

    def wilson(k, n):
        if n == 0:
            return None, None, None
        p = k / n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * math.sqrt(p * (1 - p) / n
                             + z * z / (4 * n * n)) / denom
        return p, max(0.0, centre - half), min(1.0, centre + half)

    out = {}
    for (name, group), (k, n) in sorted(
            tally.items(), key=lambda kv: (str(kv[0][0]),
                                           str(kv[0][1]))):
        p, lo, hi = wilson(k, n)
        entry = out.setdefault(name, {"by_group": {}})
        if group is None:
            entry.update({"reliability": p, "ci_low": lo,
                          "ci_high": hi, "n": n, "n_correct": k})
        else:
            entry["by_group"][group] = {
                "reliability": p, "ci_low": lo, "ci_high": hi,
                "n": n, "n_correct": k}
    return out


# ------------------------------------------------------------ congestion

def congestion_price(base_ask_cost, utilisation, slope=None,
                     power=None, illustrative_prices=False):
    """Ask price at a given queue utilisation (0..1+).

    price = base * (1 + slope * utilisation**power). Slope and
    power are prices of congestion: declare them from how
    overtime/annoyance/idle-time actually grows, or take the
    labelled illustrative slope=1, power=2 (price doubles at a
    full queue, quadruples the surcharge beyond it).
    """
    base = _validate_price(base_ask_cost, "base_ask_cost")
    u = _as_finite_float(utilisation, "utilisation")
    if u < 0:
        raise ValueError("utilisation must be >= 0")
    values, assumed = _resolve_prices(
        {"congestion_slope": (slope, 1.0),
         "congestion_power": (power, 2.0)},
        illustrative_prices=illustrative_prices,
        door="congestion_price")
    slope = _validate_price(values["congestion_slope"],
                            "congestion_slope")
    power = _as_finite_float(values["congestion_power"],
                             "congestion_power")
    if power <= 0:
        raise ValueError("congestion_power must be > 0")
    price = base * (1.0 + slope * u ** power)
    return {"price": price, "base_ask_cost": base,
            "utilisation": u, "surcharge": price - base,
            "slope": slope, "power": power,
            **_price_label(assumed)}


def congestion_priced_queue(rows, capacity_minutes,
                            base_ask_cost=None, slope=None,
                            power=None, illustrative_prices=False):
    """Admit queue rows under a congestion-priced ask cost.

    rows: dicts with expected_loss_avoided (gross, before ask
    price), review_minutes, id. Rows are admitted in expected
    loss avoided per minute order while capacity lasts and
    gross gain exceeds the congestion price at the utilisation
    the row would create. The shadow price of capacity -- net
    gain per minute of the marginal admitted row -- is
    reported: it is what one more reviewer-minute is worth,
    and the bar a new case must clear to enter a full queue.
    """
    capacity = _validate_price(capacity_minutes,
                               "capacity_minutes")
    if capacity <= 0:
        raise ValueError("capacity_minutes must be > 0")
    values, assumed = _resolve_prices(
        {"base_ask_cost": (base_ask_cost, 1.0),
         "congestion_slope": (slope, 1.0),
         "congestion_power": (power, 2.0)},
        illustrative_prices=illustrative_prices,
        door="congestion_priced_queue")
    base = _validate_price(values["base_ask_cost"],
                           "base_ask_cost")
    slope = _validate_price(values["congestion_slope"],
                            "congestion_slope")
    power = _as_finite_float(values["congestion_power"],
                             "congestion_power")
    if power <= 0:
        raise ValueError("congestion_power must be > 0")
    prepared = []
    for i, row in enumerate(rows):
        gross = row.get("expected_loss_avoided")
        if gross is None:
            raise ValueError(
                "rows[%d] needs expected_loss_avoided" % i)
        gross = _validate_price(gross, "expected_loss_avoided")
        minutes = row.get("review_minutes", row.get("minutes"))
        if minutes is None:
            raise ValueError("rows[%d] needs review_minutes" % i)
        minutes = _as_finite_float(minutes, "review_minutes")
        if minutes <= 0:
            raise ValueError("review_minutes must be > 0")
        prepared.append({"id": row.get("id", row.get("case_id", i)),
                         "gross_gain": gross, "minutes": minutes,
                         "gain_per_minute": gross / minutes,
                         "row": row})
    prepared.sort(key=lambda r: r["gain_per_minute"],
                  reverse=True)

    def admit(cap):
        admitted, rejected, used = [], [], 0.0
        for entry in prepared:
            utilisation = (used + entry["minutes"]) / cap
            price = base * (1.0 + slope * utilisation ** power)
            net = entry["gross_gain"] - price
            record = dict(entry, utilisation=utilisation,
                          ask_price=price, net_gain=net,
                          net_per_minute=net / entry["minutes"])
            record.pop("row")
            if used + entry["minutes"] <= cap and net > 0:
                admitted.append(record)
                used += entry["minutes"]
            else:
                record["rejected_because"] = (
                    "capacity" if used + entry["minutes"] > cap
                    else "congestion price exceeds gain")
                rejected.append(record)
        return admitted, rejected, used

    admitted, rejected, used = admit(capacity)
    # Shadow price by finite difference: net gain of one more
    # reviewer-minute under the same greedy admission. Zero
    # when capacity does not bind; never the marginal row's
    # net/minute, which overstates it.
    wider, _, _ = admit(capacity + 1.0)
    shadow = sum(r["net_gain"] for r in wider) \
        - sum(r["net_gain"] for r in admitted)
    return {"queue": admitted, "rejected": rejected,
            "minutes_used": used, "capacity_minutes": capacity,
            "utilisation": used / capacity,
            "shadow_price_per_minute": shadow,
            "marginal_admitted_net_per_minute":
                admitted[-1]["net_per_minute"] if admitted else None,
            "method": "greedy by gain/minute (knapsack "
                      "approximation, not a proven optimum)",
            "total_net_gain": sum(r["net_gain"] for r in admitted),
            "base_ask_cost": base, "slope": slope,
            "power": power, "caveat": OUTER_CAVEAT,
            **_price_label(assumed)}


# ------------------------------------------------------------ correct later

def correct_later_decision(case, error_cost=None, ask_cost=None,
                           answer_reliability=None,
                           flag_cost=None, correction_cost=None,
                           correction_success=None,
                           residual_harm=None,
                           illustrative_prices=False):
    """Commit vs ask vs act-and-correct, priced per case.

    act-and-correct: pay ``flag_cost`` always (monitoring,
    provisional label, reversible setup); with probability
    p_error the act was wrong and ``correction_cost`` is paid;
    correction succeeds with ``correction_success``, else
    ``residual_harm`` (defaulting, if declared illustrative,
    to the full error cost) is suffered anyway. All prices
    declared or labelled illustrative.
    """
    posterior, case = _case_posterior(case)
    error_cost, assumed = _resolve_error_cost(
        error_cost, case, illustrative_prices,
        "correct_later_decision")
    values, assumed_c = _resolve_prices(
        {"ask_cost": (ask_cost, 1.0),
         "answer_reliability": (answer_reliability, 1.0),
         "flag_cost": (flag_cost, 0.1),
         "correction_cost": (correction_cost, 2.0),
         "correction_success": (correction_success, 0.9),
         "residual_harm": (residual_harm, error_cost)},
        illustrative_prices=illustrative_prices,
        door="correct_later_decision")
    assumed.update(assumed_c)
    ask_cost = _validate_price(values["ask_cost"], "ask_cost")
    rel = _validate_reliability(values["answer_reliability"],
                                "answer_reliability")
    flag = _validate_price(values["flag_cost"], "flag_cost")
    corr = _validate_price(values["correction_cost"],
                           "correction_cost")
    success = _validate_reliability(values["correction_success"],
                                    "correction_success")
    harm = _validate_price(values["residual_harm"],
                           "residual_harm")
    p_error = 1.0 - max(posterior)
    losses = {
        "commit": p_error * error_cost,
        "ask": ask_cost + (1.0 - rel) * error_cost,
        "act_and_correct": flag + p_error * (
            corr + (1.0 - success) * harm),
    }
    best = min(losses, key=losses.get)
    top = max(range(len(posterior)), key=lambda i: posterior[i])
    labels = list(case.candidates)
    action = "ask" if best == "ask" else "commit"
    decision = Decision(
        action=action, choice=top,
        label=labels[top] if labels else None,
        confidence=posterior[top],
        reason="%s has lowest expected loss %.4g "
               "(commit %.4g, ask %.4g, act-and-correct %.4g; "
               "p_error %.3g)"
               % (best, losses[best], losses["commit"],
                  losses["ask"], losses["act_and_correct"],
                  p_error),
        price=(ask_cost if best == "ask" else losses[best]),
        case_id=case.id, group=case.group,
        route="commit_correct_later" if best == "act_and_correct"
        else None,
        provenance={"door": "correct_later_decision",
                    "policy": best},
        expected_losses=losses,
        detail=dict(_price_label(assumed), policy=best,
                    p_error=p_error))
    return {"decision": decision, "policy": best,
            "expected_losses": losses, "p_error": p_error,
            "error_cost": error_cost,
            "prices": {"ask_cost": ask_cost,
                       "answer_reliability": rel,
                       "flag_cost": flag,
                       "correction_cost": corr,
                       "correction_success": success,
                       "residual_harm": harm},
            "caveat": OUTER_CAVEAT, **_price_label(assumed)}


def evaluate_correct_later(cases, n_boot=1000, seed=0, **prices):
    """Realised loss of commit/ask/act-and-correct on labelled
    cases, with bootstrap intervals for the priced policy
    against always-commit and always-ask. Ask/correction
    outcomes are taken at their declared reliabilities in
    expectation per case (stated, not simulated coin flips);
    commit loss is realised from gold.
    """
    cases = [c if isinstance(c, Case) else cases_from_rows([c])[0]
             for c in cases]
    labelled = [c for c in cases if c.correct is not None]
    if not labelled:
        raise ValueError("evaluate_correct_later needs labelled "
                         "cases (gold known)")
    losses = {"commit": [], "ask": [], "act_and_correct": [],
              "priced_policy": []}
    assumed = {}
    for case in labelled:
        result = correct_later_decision(case, **prices)
        assumed.update(result["prices_assumed"])
        exp = result["expected_losses"]
        realised_commit = 0.0 if case.correct \
            else result["error_cost"]
        losses["commit"].append(realised_commit)
        losses["ask"].append(exp["ask"])
        # Correction branch realised on gold, success in
        # expectation: flag + wrong*(corr + (1-s)*harm) is
        # already flag + p_error*(...) with p_error replaced
        # by the realised wrong indicator.
        resolved = result["prices"]
        losses["act_and_correct"].append(
            resolved["flag_cost"] if case.correct else
            resolved["flag_cost"] + resolved["correction_cost"]
            + (1.0 - resolved["correction_success"])
            * resolved["residual_harm"])
        basis = "realised on gold, correction success in " \
                "expectation; ask arm at declared reliability " \
                "in expectation"
        losses["priced_policy"].append(
            realised_commit if result["policy"] == "commit"
            else losses[result["policy"]][-1])
    n = len(labelled)
    means = {k: sum(v) / n for k, v in losses.items()}
    diffs = {}
    for rival in ("commit", "ask"):
        delta = [a - b for a, b in zip(losses["priced_policy"],
                                       losses[rival])]
        if n_boot and n_boot > 0:
            lo, hi = _bootstrap_mean_ci(delta, n_boot, seed)
        else:
            lo = hi = None
        diffs["priced_minus_" + rival] = {
            "mean": sum(delta) / n, "ci_low": lo, "ci_high": hi}
    return {"n": n, "mean_loss": means, "differences": diffs,
            "basis": basis, "caveat": OUTER_CAVEAT,
            **_price_label(assumed)}


def _auroc(confidences, correct):
    """P(random correct case outranks random wrong case)."""
    pos = [c for c, ok in zip(confidences, correct) if ok]
    neg = [c for c, ok in zip(confidences, correct) if not ok]
    if not pos or not neg:
        return None
    neg_sorted = sorted(neg)
    import bisect
    score = 0.0
    for c in pos:
        lo = bisect.bisect_left(neg_sorted, c)
        hi = bisect.bisect_right(neg_sorted, c)
        score += lo + 0.5 * (hi - lo)
    return score / (len(pos) * len(neg))


# ------------------------------------------------------------ live monitor

def _wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n
                         + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _two_proportion_z(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return 0.0
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0
    return (p2 - p1) / se


def _ks_statistic(sorted_a, sorted_b):
    if not sorted_a or not sorted_b:
        return 0.0
    i = j = 0
    d = 0.0
    values = sorted(set(sorted_a) | set(sorted_b))
    for v in values:
        while i < len(sorted_a) and sorted_a[i] <= v:
            i += 1
        while j < len(sorted_b) and sorted_b[j] <= v:
            j += 1
        d = max(d, abs(i / len(sorted_a) - j / len(sorted_b)))
    return d


class LiveMonitor:
    """Watch a deployed gate against its calibration baseline.

    Build from calibration cases (labelled) and the confidence
    threshold in force (commit when top posterior >=
    threshold). ``observe(batch)`` accepts Case/row batches,
    gold where known (audit slice); unlabelled cases still
    count toward ask rate and confidence drift. Alarms:

    - ask-rate shift (two-proportion z at declared alpha),
    - committed-band error shift (labelled committed cases),
    - confidence-distribution KS vs baseline,
    - one-sided CUSUM on committed errors toward
      baseline + ``cusum_delta``.

    Status: ``insufficient_data`` below ``min_batch`` (never
    reported as healthy), ``ok``, ``watch`` (one signal past
    its watch level), ``alarm``, ``recalibrate`` (error-rate
    alarm or CUSUM trip -- the gate is committing more errors
    than calibration promised). ``recalibrate(recent)`` refits
    the threshold by the spine priced sweep, or abstains with
    the label count still needed.
    """

    def __init__(self, calibration_cases, threshold,
                 alpha=0.01, min_batch=50, window=500,
                 cusum_delta=0.05, cusum_threshold=5.0):
        self.threshold = _as_finite_float(threshold, "threshold")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold is a top-posterior "
                             "cut in [0, 1]")
        self.alpha = _as_finite_float(alpha, "alpha")
        if not 0.0 < self.alpha < 0.5:
            raise ValueError("alpha must be in (0, 0.5)")
        if int(min_batch) != min_batch or min_batch < 1:
            raise ValueError("min_batch must be a positive integer")
        if int(window) != window or window < 1:
            raise ValueError("window must be a positive integer")
        if window < min_batch:
            raise ValueError("window < min_batch: status could "
                             "never leave insufficient_data")
        self.min_batch = int(min_batch)
        self.window = int(window)
        self.cusum_delta = _as_finite_float(cusum_delta,
                                            "cusum_delta")
        if self.cusum_delta <= 0:
            raise ValueError("cusum_delta must be > 0")
        self.cusum_threshold = _as_finite_float(
            cusum_threshold, "cusum_threshold")
        if self.cusum_threshold <= 0:
            raise ValueError("cusum_threshold must be > 0")
        base = [self._summarise(c) for c in calibration_cases]
        if len(base) < 30:
            raise ValueError(
                "calibration baseline needs at least 30 cases "
                "(got %d); alarm rates against a tiny baseline "
                "are noise" % len(base))
        self.baseline = self._aggregate(base)
        self._baseline_conf = sorted(s["confidence"]
                                     for s in base)
        self._history = []
        self._cusum = 0.0
        self._set_cusum_rates()

    def _set_cusum_rates(self):
        p0 = self.baseline["committed_error_rate"]
        if p0 is None:
            # No labelled committed baseline: CUSUM disabled,
            # stated in signals -- never an invented p0.
            self._cusum_p0 = None
            self._cusum_p1 = None
        else:
            self._cusum_p0 = min(max(p0, 0.001), 0.99)
            self._cusum_p1 = min(self._cusum_p0 + self.cusum_delta,
                                 0.999)

    def _summarise(self, case):
        posterior, case = _case_posterior(case)
        confidence = max(posterior)
        committed = confidence >= self.threshold
        correct = case.correct
        return {"confidence": confidence, "committed": committed,
                "correct": correct, "case": case}

    @staticmethod
    def _aggregate(summaries):
        n = len(summaries)
        asks = sum(1 for s in summaries if not s["committed"])
        committed_labelled = [s for s in summaries
                              if s["committed"]
                              and s["correct"] is not None]
        errors = sum(1 for s in committed_labelled
                     if not s["correct"])
        return {
            "n": n, "asks": asks, "ask_rate": asks / n if n else None,
            "committed_labelled": len(committed_labelled),
            "committed_errors": errors,
            "committed_error_rate": (errors / len(committed_labelled)
                                     if committed_labelled
                                     else None),
            "mean_confidence": (sum(s["confidence"]
                                    for s in summaries) / n
                                if n else None),
        }

    def observe(self, batch):
        summaries = [self._summarise(c) for c in batch]
        if not summaries:
            raise ValueError("batch must be non-empty")
        # CUSUM over committed labelled cases, in arrival order.
        if self._cusum_p0 is not None:
            log_hit = math.log(self._cusum_p1 / self._cusum_p0)
            log_miss = math.log((1 - self._cusum_p1)
                                / (1 - self._cusum_p0))
            for s in summaries:
                if s["committed"] and s["correct"] is not None:
                    step = log_miss if s["correct"] else log_hit
                    self._cusum = max(0.0, self._cusum + step)
        self._history.extend(summaries)
        window = self._history[-self.window:]
        current = self._aggregate(window)
        z_crit = {0.05: 1.96, 0.01: 2.576, 0.001: 3.291}.get(
            round(self.alpha, 3))
        if z_crit is None:
            # Rational approximation is overkill; interpolate on
            # the standard normal via erfc inverse bisection.
            lo, hi = 0.0, 6.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if math.erfc(mid / math.sqrt(2)) > self.alpha:
                    lo = mid
                else:
                    hi = mid
            z_crit = (lo + hi) / 2
        signals = {}
        base = self.baseline
        z_ask = _two_proportion_z(base["asks"], base["n"],
                                  current["asks"], current["n"])
        signals["ask_rate"] = {
            "baseline": base["ask_rate"],
            "current": current["ask_rate"], "z": z_ask,
            "alarm": abs(z_ask) > z_crit}
        z_err = _two_proportion_z(
            base["committed_errors"], base["committed_labelled"],
            current["committed_errors"],
            current["committed_labelled"])
        err_ci = _wilson(current["committed_errors"],
                         current["committed_labelled"])
        signals["committed_error_rate"] = {
            "baseline": base["committed_error_rate"],
            "current": current["committed_error_rate"],
            "ci_low": err_ci[0], "ci_high": err_ci[1],
            "n_labelled_committed":
                current["committed_labelled"],
            "z": z_err,
            "alarm": z_err > z_crit}  # only worsening alarms
        ks = _ks_statistic(
            self._baseline_conf,
            sorted(s["confidence"] for s in window))
        ks_crit = math.sqrt(-0.5 * math.log(self.alpha / 2)) \
            * math.sqrt(1 / base["n"] + 1 / current["n"])
        signals["confidence_ks"] = {
            "statistic": ks, "critical": ks_crit,
            "alarm": ks > ks_crit}
        signals["cusum"] = {
            "value": self._cusum if self._cusum_p0 is not None
            else None,
            "threshold": self.cusum_threshold,
            "p0": self._cusum_p0, "p1": self._cusum_p1,
            "enabled": self._cusum_p0 is not None,
            "alarm": self._cusum_p0 is not None
            and self._cusum >= self.cusum_threshold}
        if current["n"] < self.min_batch:
            status = "insufficient_data"
            recommendation = ("collect at least %d cases before "
                              "reading health into silence"
                              % self.min_batch)
        elif signals["committed_error_rate"]["alarm"] \
                or signals["cusum"]["alarm"]:
            status = "recalibrate"
            recommendation = ("committed errors exceed the "
                              "calibration promise -- label a "
                              "recent audit slice and recalibrate "
                              "before trusting commits")
        elif signals["ask_rate"]["alarm"] \
                or signals["confidence_ks"]["alarm"]:
            status = "alarm"
            recommendation = ("distribution moved (ask rate / "
                              "confidence); check upstream "
                              "changes and label an audit slice")
        elif current["committed_labelled"] == 0:
            status = "insufficient_labels"
            recommendation = ("no labelled committed cases in "
                              "window: error rate unobserved, "
                              "health unknown -- label an audit "
                              "slice")
        elif abs(z_ask) > z_crit * 0.7 or ks > ks_crit * 0.7 \
                or z_err > z_crit * 0.7:
            status = "watch"
            recommendation = "one signal drifting; keep watching"
        else:
            status = "ok"
            recommendation = "within calibration behaviour"
        return {"status": status,
                "recommendation": recommendation,
                "baseline": base, "current": current,
                "signals": signals, "alpha": self.alpha,
                "threshold": self.threshold,
                "caveat": OUTER_CAVEAT, **_price_label({})}

    def recalibrate(self, recent_cases, error_cost=None,
                    ask_cost=None, answer_reliability=None,
                    min_labelled=200,
                    illustrative_prices=False):
        """Refit the confidence threshold on recent labels.

        Abstains (status ``collect_labels``) below
        ``min_labelled`` labelled recent cases, or when the
        score no longer discriminates (AUROC below 0.55 on
        recent data -- a new threshold on a dead score is
        theatre). On success returns the new threshold from
        the spine priced sweep and adopts it as the monitor's
        threshold with the recent batch as new baseline.
        """
        summaries = [self._summarise(c) for c in recent_cases]
        labelled = [s for s in summaries
                    if s["correct"] is not None]
        if len(labelled) < min_labelled:
            return {"status": "collect_labels",
                    "n_labelled": len(labelled),
                    "labels_needed": min_labelled - len(labelled),
                    "threshold": self.threshold,
                    "caveat": OUTER_CAVEAT, **_price_label({})}
        confidences = [s["confidence"] for s in labelled]
        correct = [bool(s["correct"]) for s in labelled]
        discrimination = _auroc(confidences, correct)
        if discrimination is None:
            return {"status": "insufficient_errors",
                    "auroc": None, "n_labelled": len(labelled),
                    "threshold": self.threshold,
                    "recommendation": "recent labels contain no "
                    "errors (or no correct cases) to price a "
                    "threshold against; keep collecting",
                    "caveat": OUTER_CAVEAT, **_price_label({})}
        if discrimination < 0.55:
            return {"status": "score_not_discriminating",
                    "auroc": discrimination,
                    "n_labelled": len(labelled),
                    "threshold": self.threshold,
                    "recommendation": "confidence no longer "
                    "separates right from wrong on recent data; "
                    "fix the model/score before refitting a "
                    "threshold",
                    "caveat": OUTER_CAVEAT, **_price_label({})}
        case_errors = [s["case"].error_cost for s in labelled]
        case_asks = [s["case"].ask_cost for s in labelled]
        per_case = all(v is not None for v in case_errors) \
            and all(v is not None for v in case_asks)
        specs = {"answer_reliability": (answer_reliability, 1.0)}
        if not per_case or error_cost is not None:
            specs["error_cost"] = (error_cost, 20.0)
        if not per_case or ask_cost is not None:
            specs["ask_cost"] = (ask_cost, 1.0)
        values, assumed = _resolve_prices(
            specs, illustrative_prices=illustrative_prices,
            door="LiveMonitor.recalibrate")
        best = best_threshold(
            confidences, correct,
            error_costs=(case_errors if per_case
                         and error_cost is None
                         else [values["error_cost"]] * len(labelled)),
            ask_costs=(case_asks if per_case and ask_cost is None
                       else [values["ask_cost"]] * len(labelled)),
            answer_reliability=values["answer_reliability"])
        old = self.threshold
        self.threshold = best["threshold"]
        self.baseline = self._aggregate(
            [self._summarise(s["case"]) for s in summaries])
        self._baseline_conf = sorted(s["confidence"]
                                     for s in summaries)
        self._history = []
        self._cusum = 0.0
        self._set_cusum_rates()
        return {"status": "recalibrated",
                "old_threshold": old,
                "new_threshold": self.threshold,
                "auroc": discrimination,
                "n_labelled": len(labelled),
                "always_ask": self.threshold == float("inf"),
                "expected_loss": best.get("loss"),
                "ask_rate": best.get("ask_rate"),
                "caveat": OUTER_CAVEAT, **_price_label(assumed)}

    def to_dict(self):
        return {"threshold": ("inf" if self.threshold == float("inf")
                              else self.threshold),
                "alpha": self.alpha,
                "min_batch": self.min_batch,
                "window": self.window,
                "cusum_delta": self.cusum_delta,
                "cusum_threshold": self.cusum_threshold,
                "baseline": self.baseline,
                "baseline_confidences": self._baseline_conf,
                "cusum": self._cusum}

    @classmethod
    def from_dict(cls, data):
        monitor = cls.__new__(cls)
        monitor.threshold = (float("inf")
                             if data["threshold"] == "inf"
                             else data["threshold"])
        monitor.alpha = data["alpha"]
        monitor.min_batch = data["min_batch"]
        monitor.window = data["window"]
        monitor.cusum_delta = data["cusum_delta"]
        monitor.cusum_threshold = data["cusum_threshold"]
        monitor.baseline = data["baseline"]
        monitor._baseline_conf = sorted(
            data["baseline_confidences"])
        monitor._history = []
        monitor._cusum = data.get("cusum", 0.0)
        monitor._set_cusum_rates()
        return monitor
