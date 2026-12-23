"""Experiment screening: when "ask" creates information, not reveals it.

The priced gate assumes asking reveals a label that already exists:
the operator knows which candidate is right. Materials and
experiment screening break that assumption. Testing a candidate
alloy / compound / formulation *creates* the measurement; before
the test there is no label to reveal, only a predictive
distribution, and the test itself is noisy, slow and budgeted.

This module prices that different ask:

- Each candidate carries a predictive ``mean`` and ``sd`` from the
  caller's own model (any regressor / surrogate / expert prior).
- A decision threshold ``tau`` defines acceptance (property at
  least tau; flip signs for at-most). Payoff of accepting a
  candidate whose true value is v is max(v - tau, 0) in the
  caller's payoff units; rejecting pays 0. Declared, not assumed:
  if the payoff shape is different, this module does not apply.
- ``value_of_test`` computes EVSI (expected value of sample
  information) for one noisy test: how much the expected payoff
  rises when the accept/reject decision is made after seeing a
  measurement with noise ``test_sd``, minus before. Net value
  subtracts ``test_cost`` converted into payoff units by the
  caller. EVPI (perfect test, test_sd=0) is the ceiling.
- ``select_batch`` spends a budget greedily by net VoI per cost,
  with an optional per-group cap (batch diversity / plate layout /
  one-per-family constraints are operational, declared here).
- ``compare_ask_vs_test`` puts the two asks side by side: asking
  an expert who reveals the label with some reliability (the gate's
  ask) versus running a test that creates a noisy measurement.
  They are different purchases and the numbers are not
  interchangeable.

Honest boundary vs Bayesian optimisation / active learning: this
module fits no surrogate, models no correlation between candidates
(beyond a declared group cap), and searches no design space. If
candidates are points in a continuous space and each test should
update a model of the whole space, that is Bayesian optimisation
(BoTorch, Ax, scikit-optimize) and this module is the wrong tool.
What it does cover is the common screening shape those tools
overshoot: a fixed candidate list, predictive mean/sd already in
hand, a test budget, and the question "which tests are worth
paying for, and is testing worth it at all versus committing on
the prediction?" Candidate correlation, if strong, makes greedy
per-candidate VoI overstate batch value -- stated in results.
"""

import math
import random
from dataclasses import dataclass

SCREENING_CAVEAT = (
    "VoI prices the caller's predictive mean/sd and declared "
    "payoff shape max(v-tau,0); candidates are treated as "
    "independent, so correlated batches overstate value. This is "
    "not Bayesian optimisation: no surrogate is fitted and no "
    "design space is searched."
)


def _phi(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _Phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _expected_payoff(mean, sd, tau):
    """E[max(v-tau,0)] for v ~ N(mean, sd^2)."""
    if sd <= 0:
        return max(mean - tau, 0.0)
    z = (mean - tau) / sd
    return sd * _phi(z) + (mean - tau) * _Phi(z)


@dataclass
class ScreenCandidate:
    """One candidate for testing.

    mean/sd: predictive distribution of the property.
    cost: test cost in budget units (money, slots, days).
    true_value: known only in evaluation / simulation; never read
        by value_of_test or select_batch.
    group: optional family/plate/cluster label for batch caps.
    """

    mean: float
    sd: float
    cost: float = 1.0
    label: object = None
    true_value: float = None
    group: object = None
    shared_sd: float = 0.0

    def __post_init__(self):
        for name in ("mean", "sd", "cost"):
            v = float(getattr(self, name))
            if not math.isfinite(v):
                raise ValueError("%s must be finite" % name)
        if self.sd < 0:
            raise ValueError("sd must be >= 0")
        if not 0.0 <= float(self.shared_sd) <= self.sd:
            raise ValueError("shared_sd must be in [0, sd]: it is "
                             "the group-shared part of sd")
        if self.cost <= 0:
            raise ValueError("cost must be > 0")


def value_of_test(candidate, tau, test_sd=0.0, test_cost_payoff=0.0):
    """EVSI of one noisy test of this candidate.

    Prior v ~ N(mean, sd^2). A test observes y = v + noise,
    noise sd = test_sd; posterior mean m(y) with posterior sd s.
    After the test, accept iff expected payoff of accepting is
    positive, i.e. decide on the posterior. EVSI = E_y[payoff
    under posterior decision] - payoff under prior decision.
    Computed by deterministic quadrature over y (no sampling
    noise in the result). test_cost_payoff is the test cost
    already converted into payoff units by the caller.

    Returns dict with evsi, evpi (test_sd=0 ceiling), net
    (evsi - test_cost_payoff), prior_payoff, and accept_now
    (whether committing without testing accepts).
    """
    if test_sd < 0:
        raise ValueError("test_sd must be >= 0")
    mu, sd = float(candidate.mean), float(candidate.sd)
    prior = _expected_payoff(mu, sd, tau)
    # Prior decision: accept iff mu > tau (expected payoff of
    # accepting is E[v-tau] = mu-tau when forced; the option value
    # _expected_payoff is what a perfect test would unlock).
    prior_decision_payoff = max(mu - tau, 0.0)
    evpi = _expected_payoff(mu, sd, tau) - prior_decision_payoff
    if sd == 0:
        evsi = 0.0
    elif test_sd == 0:
        evsi = evpi
    else:
        # Posterior: m ~ N(mu, sd^4/(sd^2+test_sd^2)) marginally;
        # posterior sd s constant. After seeing m, accept iff
        # m > tau, expected payoff then E[max(v-tau,0)|m] but the
        # decision payoff booked is max(m-tau,0) in expectation
        # over v given m -- i.e. E_m[max(m-tau,0)].
        var_m = sd ** 4 / (sd ** 2 + test_sd ** 2)
        evsi = _expected_payoff(mu, math.sqrt(var_m), tau) \
            - prior_decision_payoff
    return {
        "evsi": evsi,
        "evpi": evpi,
        "net": evsi - float(test_cost_payoff),
        "prior_payoff": prior_decision_payoff,
        "option_value": prior,
        "accept_now": mu > tau,
        "label": candidate.label,
        "caveat": SCREENING_CAVEAT,
    }


def compare_ask_vs_test(candidate, tau, test_sd=0.0,
                        test_cost_payoff=0.0, expert_cost_payoff=0.0,
                        expert_reliability=1.0):
    """Price label-revealing ask vs information-creating test.

    Expert ask: reveals whether v >= tau (the label) with
    reliability r; if the expert is wrong the decision flips.
    Expected payoff = r * E[max(v-tau,0)] + (1-r) * E[max(tau-v,0)
    booked as loss avoided... ] -- modelled conservatively as
    r * option_value - (1-r) * downside, where downside =
    E[max(tau-v,0)] when accepting on a wrong "yes" below tau is
    booked at v-tau (negative). Test: value_of_test EVSI.
    Both net of their declared costs in payoff units.
    """
    if not 0.0 <= expert_reliability <= 1.0:
        raise ValueError("expert_reliability must be in [0, 1]")
    mu, sd = float(candidate.mean), float(candidate.sd)
    option = _expected_payoff(mu, sd, tau)
    downside = _expected_payoff(-mu, sd, -tau)  # E[max(tau-v,0)]
    expert_gross = expert_reliability * option \
        - (1.0 - expert_reliability) * downside
    prior_decision = max(mu - tau, 0.0)
    test = value_of_test(candidate, tau, test_sd=test_sd,
                         test_cost_payoff=test_cost_payoff)
    return {
        "prior_decision_payoff": prior_decision,
        "expert_ask": {
            "gross_value": expert_gross - prior_decision,
            "net": expert_gross - prior_decision
                   - float(expert_cost_payoff),
            "kind": "label-revealing: the answer exists before "
                    "asking; reliability is the only noise",
        },
        "test": {
            "gross_value": test["evsi"],
            "net": test["net"],
            "kind": "information-creating: the measurement does "
                    "not exist before testing; test_sd is noise "
                    "in the created information",
        },
        "caveat": SCREENING_CAVEAT,
    }


def select_batch(candidates, tau, budget, test_sd=0.0,
                 cost_in_payoff=0.0, strategy="voi",
                 max_per_group=None):
    """Greedy batch selection under a test budget.

    strategy: "voi" (net VoI per cost, only positive-net picks),
    "mean" (highest predicted), "ucb" (mean + sd), "uncertainty"
    (largest sd), "random" is deliberately absent -- use
    evaluate_screening for the random control.
    cost_in_payoff: conversion, payoff units per budget unit, used
    only for the voi net calculation; budget itself is in cost
    units. max_per_group caps picks per candidate.group.
    Returns dict: selected indices in pick order, per-pick rows
    with evsi/net, total cost, unspent budget, caveat.
    """
    if strategy not in ("voi", "mean", "ucb", "uncertainty"):
        raise ValueError("unknown strategy %r" % (strategy,))
    if strategy == "voi" and any(c.shared_sd > 0 for c in candidates):
        return _select_batch_correlated(
            candidates, tau, budget, test_sd, cost_in_payoff,
            max_per_group)
    rows = []
    for i, c in enumerate(candidates):
        v = value_of_test(c, tau, test_sd=test_sd,
                          test_cost_payoff=cost_in_payoff * c.cost)
        if strategy == "voi":
            score = v["net"] / c.cost
        elif strategy == "mean":
            score = c.mean
        elif strategy == "ucb":
            score = c.mean + c.sd
        else:
            score = c.sd
        rows.append({"index": i, "label": c.label, "score": score,
                     "evsi": v["evsi"], "net": v["net"],
                     "cost": c.cost, "group": c.group})
    rows.sort(key=lambda r: r["score"], reverse=True)
    selected, spent, group_counts = [], 0.0, {}
    for r in rows:
        if spent + r["cost"] > budget:
            continue
        if strategy == "voi" and r["net"] <= 0:
            continue
        if max_per_group is not None and r["group"] is not None:
            if group_counts.get(r["group"], 0) >= max_per_group:
                continue
        selected.append(r)
        spent += r["cost"]
        if r["group"] is not None:
            group_counts[r["group"]] = \
                group_counts.get(r["group"], 0) + 1
    return {
        "strategy": strategy,
        "selected": [r["index"] for r in selected],
        "picks": selected,
        "total_cost": spent,
        "unspent": budget - spent,
        "expected_evsi_sum": sum(r["evsi"] for r in selected),
        "caveat": SCREENING_CAVEAT,
    }


def _select_batch_correlated(candidates, tau, budget, test_sd,
                             cost_in_payoff, max_per_group):
    """Greedy VoI when tests inform untested group-mates.

    Model (declared approximation): within a group, candidate
    values share a latent offset g with sd = shared_sd; the rest
    of each sd is idiosyncratic. Testing one candidate shrinks
    the posterior sd of g for its group, so remaining group-mates
    carry less uncertainty and their marginal test value falls.
    Means are not updated (the test outcome is unknown at
    selection time; expected update is zero). This is the
    screening shape where an experiment creates information about
    candidates never tested -- and where independence-assuming
    greedy overstates batch value and over-samples one family.
    """
    import copy as _copy
    pool = [_copy.copy(c) for c in candidates]
    selected, spent, group_counts = [], 0.0, {}
    while True:
        best = None
        for i, c in enumerate(pool):
            if c is None or spent + c.cost > budget:
                continue
            if max_per_group is not None and c.group is not None \
                    and group_counts.get(c.group, 0) >= max_per_group:
                continue
            v = value_of_test(c, tau, test_sd=test_sd,
                              test_cost_payoff=cost_in_payoff * c.cost)
            if v["net"] <= 0:
                continue
            score = v["net"] / c.cost
            if best is None or score > best[0]:
                best = (score, i, v)
        if best is None:
            break
        _, i, v = best
        c = pool[i]
        selected.append({"index": i, "label": c.label,
                         "score": best[0], "evsi": v["evsi"],
                         "net": v["net"], "cost": c.cost,
                         "group": c.group})
        spent += c.cost
        if c.group is not None:
            group_counts[c.group] = group_counts.get(c.group, 0) + 1
        # Shrink group-mates' shared uncertainty.
        if c.group is not None and c.shared_sd > 0:
            idio2 = max(c.sd ** 2 - c.shared_sd ** 2, 0.0)
            post_g_var = 1.0 / (1.0 / c.shared_sd ** 2
                                + 1.0 / (idio2 + test_sd ** 2))
            for j, other in enumerate(pool):
                if other is None or j == i or other.group != c.group:
                    continue
                other_idio2 = max(other.sd ** 2
                                  - other.shared_sd ** 2, 0.0)
                other.shared_sd = math.sqrt(post_g_var)
                other.sd = math.sqrt(other_idio2 + post_g_var)
        pool[i] = None
    return {
        "strategy": "voi",
        "selected": [r["index"] for r in selected],
        "picks": selected,
        "total_cost": spent,
        "unspent": budget - spent,
        "expected_evsi_sum": sum(r["evsi"] for r in selected),
        "correlated": True,
        "caveat": SCREENING_CAVEAT + " Correlated greedy: group "
                  "shared_sd shrinks after each pick (declared "
                  "latent-offset approximation).",
    }


def evaluate_screening(candidates, tau, budget, test_sd=0.0,
                       cost_in_payoff=0.0, strategies=("voi", "mean",
                       "ucb", "uncertainty"), n_random=500, seed=0,
                       max_per_group=None):
    """Realised payoff of batch strategies on candidates whose
    true_value is known (held-out / simulation evaluation only).

    Payoff bookkeeping: tested candidates are accepted iff their
    measured value (true + noise, seeded) >= tau, booking
    max(true-tau, 0) if accepted and true >= tau, else true-tau
    (negative) if accepted below tau; untested candidates are
    accepted iff mean > tau on the same booking. Test costs are
    subtracted at cost_in_payoff per budget unit. Random control:
    random feasible batches at the same budget, median reported.
    This evaluates selection on one pool; replicate pools for
    intervals (the experiment scripts do).
    """
    if any(c.true_value is None for c in candidates):
        raise ValueError("evaluate_screening needs true_value on "
                         "every candidate (evaluation only)")
    rng = random.Random(seed)

    def payoff(selected):
        total = -cost_in_payoff * sum(candidates[i].cost
                                      for i in selected)
        chosen = set(selected)
        for i, c in enumerate(candidates):
            if i in chosen:
                measured = c.true_value + rng.gauss(0, test_sd) \
                    if test_sd else c.true_value
                accept = measured >= tau
            else:
                accept = c.mean > tau
            if accept:
                total += c.true_value - tau
        return total

    out = {}
    for strategy in strategies:
        sel = select_batch(candidates, tau, budget, test_sd=test_sd,
                           cost_in_payoff=cost_in_payoff,
                           strategy=strategy,
                           max_per_group=max_per_group)
        out[strategy] = {"payoff": payoff(sel["selected"]),
                         "n_tested": len(sel["selected"]),
                         "total_cost": sel["total_cost"]}
    # No-test baseline: commit on predictions.
    out["no_test"] = {"payoff": payoff([]), "n_tested": 0,
                      "total_cost": 0.0}
    rand = []
    idx = list(range(len(candidates)))
    for _ in range(n_random):
        rng.shuffle(idx)
        sel, spent = [], 0.0
        for i in idx:
            if spent + candidates[i].cost <= budget:
                sel.append(i)
                spent += candidates[i].cost
        rand.append(payoff(sel))
    rand.sort()
    out["random_median"] = {"payoff": rand[len(rand) // 2],
                            "n_tested": None, "total_cost": budget}
    out["caveat"] = SCREENING_CAVEAT
    return out
