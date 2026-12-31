"""Budget pacing: fixed review budget, uneven arrivals, offline plan.

Not live streaming (excluded): a planning calculation. Cases
arrive over periods; the review budget is fixed for the horizon.
Spend asks early on mediocre cases, or spread them across
periods? Policies allocate the budget across periods; within a
period the least-confident cases are asked first; unused
allocation rolls forward. Compared against front-loaded greedy
(spend as cases arrive) and the oracle-global allocation (all
cases seen at once -- an upper bound no online policy reaches).

Ask loss model: perfect resolution, flat ask cost (ask=1, wrong=cost_ratio, asked cases resolved; no reliability parameter). Unified table: docs/reliability.md.
"""
import math
from dataclasses import dataclass

PACING_CAVEAT = ("Offline planning on declared arrival/uncertainty "
                 "patterns; realised arrivals differ. Oracle-global "
                 "is an upper bound, not an achievable policy.")
PACING_STRATEGIES = ("equal", "proportional")


@dataclass
class PacingCase:
    period: int
    confidence: float
    wrong: bool = None
    case_id: object = None


def _as_case(c):
    if isinstance(c, PacingCase):
        return c
    if isinstance(c, dict):
        return PacingCase(**{k: v for k, v in c.items()
                             if k in PacingCase.__dataclass_fields__})
    raise TypeError("cases must be PacingCase or dict")


def pacing_plan(arrivals, budget, strategy="proportional"):
    """Allocate `budget` asks across periods given forecast arrivals.

    equal: same asks each period. proportional: by forecast
    arrivals (the measured winner; see below). Returns list of
    per-period allocations summing to <= budget.

    A "reserve" strategy (hold part of the budget for later
    periods) was removed 2026-12-30: on BANKING77 and AG News
    real scored cases it was worse than proportional on both
    (experiments/ranked-scenarios-2026-12-26/). Reserving only
    pays if later cases really are worse, which is a measured
    claim about your arrivals, not a default -- if you have
    that evidence, encode it in the arrival forecast itself
    (weight later periods up) and use proportional.
    """
    arrivals = [float(a) for a in arrivals]
    if strategy not in PACING_STRATEGIES:
        raise ValueError(
            "strategy must be one of %r (reserve was removed "
            "2026-12-30: worse than proportional on both real "
            "sources tested; weight later arrivals up in the "
            "forecast instead)" % (PACING_STRATEGIES,))
    if budget < 0 or any(a < 0 for a in arrivals) or not arrivals:
        raise ValueError("budget/arrivals must be non-negative, non-empty")
    n = len(arrivals)
    if strategy == "equal":
        weights = [1.0] * n
    else:
        weights = arrivals[:]
    wsum = sum(weights) or 1.0
    alloc = [int(math.floor(budget * w / wsum)) for w in weights]
    # distribute remainder to largest fractional parts
    rem = int(budget) - sum(alloc)
    order = sorted(range(n),
                   key=lambda i: -(budget * weights[i] / wsum - alloc[i]))
    for i in order[:rem]:
        alloc[i] += 1
    return alloc


def _run_policy(cases, allocations, cost_ratio):
    """Ask least-confident within each period up to allocation;
    unused rolls forward. Returns loss accounting."""
    periods = sorted(set(c.period for c in cases))
    alloc = dict(zip(range(len(allocations)), allocations))
    # map period value -> allocation index by order
    alloc_by_period = {p: alloc.get(i, 0) for i, p in enumerate(periods)}
    asks = wrong_commits = 0
    carry = 0
    for p in periods:
        here = sorted([c for c in cases if c.period == p],
                      key=lambda c: c.confidence)
        spend = min(len(here), alloc_by_period[p] + carry)
        carry = alloc_by_period[p] + carry - spend
        asks += spend
        wrong_commits += sum(1 for c in here[spend:] if c.wrong)
    n = len(cases)
    loss = (asks + cost_ratio * wrong_commits) / n
    return {"loss": loss, "asks": asks, "ask_rate": asks / n,
            "wrong_commits": wrong_commits, "unused_budget": carry}


def evaluate_pacing(cases, budget, cost_ratio=20.0,
                    strategies=PACING_STRATEGIES):
    """Compare pacing policies on realised cases (wrong known).

    Baselines: front_loaded (spend budget on earliest periods'
    least-confident), oracle_global (least-confident overall).
    Arrival forecast for planning = realised arrivals (declared:
    forecast error is a separate, unmodelled risk).
    """
    cases = [_as_case(c) for c in cases]
    if any(c.wrong is None for c in cases):
        raise ValueError("evaluate_pacing needs wrong labels; "
                         "use pacing_plan for label-free planning")
    periods = sorted(set(c.period for c in cases))
    arrivals = [sum(1 for c in cases if c.period == p) for p in periods]
    out = {"n": len(cases), "budget": budget, "periods": len(periods),
           "arrivals": arrivals, "caveat": PACING_CAVEAT, "policies": {}}
    for s in strategies:
        alloc = pacing_plan(arrivals, budget, s)
        out["policies"][s] = dict(_run_policy(cases, alloc, cost_ratio),
                                  allocation=alloc)
    front = [0] * len(periods)
    left = int(budget)
    for i, a in enumerate(arrivals):
        front[i] = min(a, left)
        left -= front[i]
    out["policies"]["front_loaded"] = dict(
        _run_policy(cases, front, cost_ratio), allocation=front)
    oracle_alloc = [0] * len(periods)
    ranked = sorted(cases, key=lambda c: c.confidence)[:int(budget)]
    for c in ranked:
        oracle_alloc[periods.index(c.period)] += 1
    # oracle spends exactly on global least-confident: direct loss
    asked = set(id(c) for c in ranked)
    wrong = sum(1 for c in cases if id(c) not in asked and c.wrong)
    out["policies"]["oracle_global"] = {
        "loss": (len(ranked) + cost_ratio * wrong) / len(cases),
        "asks": len(ranked), "ask_rate": len(ranked) / len(cases),
        "wrong_commits": wrong, "unused_budget": int(budget) - len(ranked),
        "allocation": oracle_alloc}
    return out
