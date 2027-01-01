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
  candidate whose true value is v is v - tau in the caller's
  payoff units (negative below tau); rejecting pays 0, so the
  prior decision payoff is max(mean - tau, 0) and E[max(v-tau,0)]
  is the option value a perfect test unlocks. Declared, not assumed:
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

Correlated candidates (families sharing a latent offset):
``group`` + ``shared_sd`` declare the factor model
v_i = mean_i + shared_sd_i * g_group + idiosyncratic, g ~ N(0, 1),
so Cov(v_i, v_j) = shared_sd_i * shared_sd_j within a group.
Greedy selection then prices the *proper conditional* marginal
EVSI of each next test: the expected rise in total decision
payoff over ALL candidates (the tested one's own decision plus
the spillover to group-mates whose accept/reject decision the
result also informs), conditional on the tests already picked
(batch) or already observed (sequential). Redundancy is priced
against the already-informed baseline, not the prior: a second
test in a family is worth less because the first already moved
the mates' decisions, and a first test in a large family is
worth more than its own EVSI because of spillover. An earlier
version only shrank mates' sd after a pick -- it never credited
spillover and priced mates against the uninformed baseline, and
it lost to independence-assuming greedy in simulation
(2026-12-23); that approximation is gone.

Sequential screening (``ScreeningSession`` / ``sequential_screen``):
test one (or one round), record the measured value, posterior
means/covariances of the whole family update by exact Gaussian
conditioning, re-price every remaining candidate, and stop when
the best marginal EVSI no longer exceeds its cost -- the VoI
stopping rule. One-step lookahead (knowledge-gradient style):
it does not solve the full Bellman recursion, so under strong
complementarities a myopic stop can be early; stated in results.

Wrap, don't rebuild: BoTorch / Ax / scikit-optimize already fit
surrogates, search design spaces and compute acquisition
functions. The bridge adapters at the end of this module consume
their posterior / GP / acquisition outputs by duck typing (no
imports, zero-dep core) and price them: is the proposed batch
worth its cost, which proposed tests are redundant, when should
the campaign stop and commit? Core stays commit/ask pricing.

Honest boundary vs Bayesian optimisation / active learning: this
module fits no surrogate, models correlation only through the
declared group factor, and searches no design space. If
candidates are points in a continuous space and each test should
update a model of the whole space, that is Bayesian optimisation
(BoTorch, Ax, scikit-optimize) and this module is the wrong tool.
What it does cover is the common screening shape those tools
overshoot: a fixed candidate list, predictive mean/sd already in
hand, a test budget, and the question "which tests are worth
paying for, in what order, and when is testing no longer worth
it versus committing on the prediction?"

Ask loss models: expert = flip; test = information-creating noisy test. No silent prices (breaking change): test_sd / test cost / expert cost / expert reliability / candidate cost have no defaults -- omitting any raises unless illustrative_prices=True fills the old perfect/free values (test_sd=0, costs 0, expert_reliability=1, candidate cost=1), labelled prices_assumed in every output. Unified table: docs/reliability.md.
"""

import math
import operator
import random
import warnings
from array import array
from dataclasses import dataclass, field

from commit_or_ask._core import _price_label, _resolve_prices

SCREENING_CAVEAT = (
    "VoI prices the caller's predictive mean/sd and declared "
    "payoff shape v-tau for accept, 0 for reject; correlation is only the declared "
    "group factor (shared_sd), so undeclared correlation still "
    "overstates batch value. Stopping is one-step lookahead, not "
    "Bellman-optimal. This is not Bayesian optimisation: no "
    "surrogate is fitted and no design space is searched."
)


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


def _candidate_assumed(candidates):
    """prices_assumed entry for illustrative candidate costs."""
    if any(getattr(c, "prices_assumed", None)
           for c in candidates):
        return {"candidate_cost": 1.0}
    return {}


def _resolve_test_params(test_sd, cost, cost_name="cost_in_payoff",
                         expert_reliability="declared",
                         expert_cost_payoff="declared",
                         illustrative_prices=False,
                         door="screening"):
    """Resolve test/expert prices with no silent defaults.

    Omitting test_sd / cost / expert_reliability /
    expert_cost_payoff used to warn and assume a perfect test
    (test_sd=0, EVPI not EVSI), a free test/expert (cost 0)
    and a perfect expert (reliability 1). Now omission raises
    (breaking change) unless illustrative_prices=True fills
    exactly those old values as explicitly illustrative
    prices. Passing 0 / 0.0 / 1.0 explicitly declares the
    assumption as the caller's own. The "declared" sentinel
    means the parameter does not apply to this door and is
    not resolved at all. Returns (test_sd, cost,
    expert_reliability, expert_cost_payoff, assumed dict);
    assumed names every illustrative fill so outputs can
    label it. See docs/reliability.md.
    """
    specs = {"test_sd": (test_sd, 0.0), cost_name: (cost, 0.0)}
    if expert_reliability != "declared":
        specs["expert_reliability"] = (expert_reliability, 1.0)
    if expert_cost_payoff != "declared":
        specs["expert_cost_payoff"] = (expert_cost_payoff, 0.0)
    values, assumed = _no_silent_prices(
        specs, illustrative_prices, door)
    for name, value in values.items():
        if not math.isfinite(float(value)):
            raise ValueError("%s must be finite, got %r"
                             % (name, value))
    return (float(values["test_sd"]), float(values[cost_name]),
            values.get("expert_reliability"),
            values.get("expert_cost_payoff"), assumed)


def _phi(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _Phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _expected_payoff(mean, sd, tau):
    """E[max(v-tau,0)] for v ~ N(mean, sd^2)."""
    if sd <= 0:
        return max(mean - tau, 0.0)
    z = (mean - tau) / sd
    if z > 10.0:
        return mean - tau
    if z < -10.0:
        return 0.0
    return sd * _phi(z) + (mean - tau) * _Phi(z)


@dataclass
class ScreenCandidate:
    """One candidate for testing.

    mean/sd: predictive distribution of the property.
    cost: test cost in budget units (money, slots, days). No
        silent default (breaking change): cost=None raises
        unless illustrative_prices=True, which fills the old
        default cost=1.0 as an explicitly illustrative price,
        recorded in ``prices_assumed`` ({"cost": 1.0}) and
        labelled in screening outputs that price this
        candidate.
    true_value: known only in evaluation / simulation; never read
        by value_of_test or select_batch.
    group: optional family/plate/cluster label for batch caps and
        for the shared-latent correlation model.
    shared_sd: the group-shared part of sd; within a group
        Cov(v_i, v_j) = shared_sd_i * shared_sd_j.
    """

    mean: float
    sd: float
    cost: float = None
    label: object = None
    true_value: float = None
    group: object = None
    shared_sd: float = 0.0
    illustrative_prices: bool = field(default=False,
                                      compare=False)
    prices_assumed: dict = field(default_factory=dict,
                                 init=False, compare=False)

    def __post_init__(self):
        prices, assumed = _no_silent_prices(
            {"cost": (self.cost, 1.0)}, self.illustrative_prices,
            "screening ScreenCandidate")
        self.cost = prices["cost"]
        self.prices_assumed = assumed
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


def value_of_test(candidate, tau, test_sd=None,
                  test_cost_payoff=None,
                  illustrative_prices=False):
    """EVSI of one noisy test of this candidate, alone.

    Prior v ~ N(mean, sd^2). A test observes y = v + noise,
    noise sd = test_sd; posterior mean m(y) with posterior sd s.
    After the test, accept iff expected payoff of accepting is
    positive, i.e. decide on the posterior. EVSI = E_y[payoff
    under posterior decision] - payoff under prior decision.
    Closed form: the posterior mean is marginally
    N(mean, sd^4 / (sd^2 + test_sd^2)), so EVSI is the option
    value at that sd minus the prior decision payoff.
    test_cost_payoff is the test cost already converted into
    payoff units by the caller.

    This prices the candidate's own decision only. For the value
    of a test inside a correlated family (own + spillover,
    conditional on tests already picked/observed) use
    marginal_value_of_test or ScreeningSession.marginal.

    Returns dict with evsi, evpi (test_sd=0 ceiling), net
    (evsi - test_cost_payoff), prior_payoff, and accept_now
    (whether committing without testing accepts).
    test_sd/test_cost_payoff have no silent defaults
    (breaking change): omitting either raises unless
    illustrative_prices=True fills test_sd=0 (perfect test)
    and/or test_cost_payoff=0 (free test) as explicitly
    illustrative prices, labelled ``prices_assumed`` in the
    output. Pass 0 explicitly to declare perfect/free as
    your own assumption. Loss model: docs/reliability.md.
    """
    test_sd, test_cost_payoff, _rel, _ecost, assumed = \
        _resolve_test_params(
            test_sd, test_cost_payoff, "test_cost_payoff",
            illustrative_prices=illustrative_prices,
            door="screening value_of_test")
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
        "prices_assumed": assumed,
        "illustrative_prices": bool(assumed),
        "price_label": _assumed_label(assumed),
        "caveat": SCREENING_CAVEAT,
    }


def compare_ask_vs_test(candidate, tau, test_sd=None,
                        test_cost_payoff=None,
                        expert_cost_payoff=None,
                        expert_reliability=None,
                        illustrative_prices=False):
    """Price label-revealing ask vs information-creating test.

    Expert ask: reveals whether v >= tau (the label) with
    reliability r; if the expert is wrong the decision flips.
    Expected payoff = r * E[max(v-tau,0)] + (1-r) * E[max(tau-v,0)
    booked as loss avoided... ] -- modelled conservatively as
    r * option_value - (1-r) * downside, where downside =
    E[max(tau-v,0)] when accepting on a wrong "yes" below tau is
    booked at v-tau (negative). Test: value_of_test EVSI.
    Both net of their declared costs in payoff units.
    test_sd / test_cost_payoff / expert_cost_payoff /
    expert_reliability have no silent defaults (breaking
    change): omitting any raises unless
    illustrative_prices=True fills the old perfect/free
    values (test_sd=0, both costs 0, expert_reliability=1)
    as explicitly illustrative prices, labelled
    ``prices_assumed`` in the output. Pass explicit values
    -- 0/1.0 declares the assumption as your own. Loss
    models for the two asks differ: docs/reliability.md.
    """
    (test_sd, test_cost_payoff, expert_reliability,
     expert_cost_payoff, assumed) = _resolve_test_params(
        test_sd, test_cost_payoff, "test_cost_payoff",
        expert_reliability,
        expert_cost_payoff=expert_cost_payoff,
        illustrative_prices=illustrative_prices,
        door="screening compare_ask_vs_test")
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
            "prices_assumed": {
                k: assumed[k] for k in
                ("expert_cost_payoff", "expert_reliability")
                if k in assumed},
            "illustrative_prices": any(
                k in assumed for k in
                ("expert_cost_payoff", "expert_reliability")),
            "kind": "label-revealing: the answer exists before "
                    "asking; reliability is the only noise",
        },
        "test": {
            "gross_value": test["evsi"],
            "net": test["net"],
            "prices_assumed": {
                k: assumed[k] for k in
                ("test_sd", "test_cost_payoff")
                if k in assumed},
            "illustrative_prices": any(
                k in assumed for k in
                ("test_sd", "test_cost_payoff")),
            "kind": "information-creating: the measurement does "
                    "not exist before testing; test_sd is noise "
                    "in the created information",
        },
        "prices_assumed": assumed,
        "illustrative_prices": bool(assumed),
        "price_label": _assumed_label(assumed),
        "caveat": SCREENING_CAVEAT,
    }


class ScreeningSession:
    """Stateful sequential screening over a fixed candidate list.

    Holds posterior means and the posterior covariance of true
    values under the declared group-factor model. Two ways to
    consume a test:

    - ``plan(index)``: batch planning. The outcome is not known
      yet; covariance updates exactly (Gaussian posterior
      covariance does not depend on the observed value) and means
      stay at their current values (expected update is zero).
      Marginal EVSI priced after planning picks is therefore the
      proper conditional batch value.
    - ``record(index, measured)``: sequential screening. Means and
      covariance both update from the actual measurement, so
      group-mates' decisions move before the next pick is priced.

    ``marginal(index)`` is the exact one-step conditional EVSI of
    testing ``index`` next. Candidate i's posterior mean after
    all planned-but-unobserved tests plus this one is marginally
    N(m_i, planned_var_i + delta_i) given observed results,
    where delta_i = Cov(v_i, v_index)^2 / (Var(v_index) +
    test_sd^2) under the current posterior covariance; the gain
    is E[max(m_i' - tau, 0)] at the larger variance minus at
    planned_var_i alone. Pricing a batch pick against the prior
    baseline instead of the already-planned baseline overstates
    redundancy-adjusted value -- the planned_var term is what
    makes batch marginals properly conditional. Split into
    ``own_evsi`` (i = index) and ``spillover_evsi`` (group-mates).
    ``next_test`` picks the best net-per-cost and applies the
    stopping rule: stop when the best marginal net (EVSI minus
    cost in payoff units) is <= ``min_net``.

    Planned tests may later be recorded, in plan order (the
    stored Kalman gains are sequential); recording an unplanned
    test while planned results are outstanding raises, because
    its gain would have to condition on unobserved outcomes.

    test_sd / cost_in_payoff have no silent defaults (breaking
    change): omitting either raises unless
    illustrative_prices=True fills test_sd=0 (perfect test)
    and/or cost_in_payoff=0 (free tests) as explicitly
    illustrative prices, recorded in ``session.prices_assumed``
    and labelled in marginal / next_test / plan / record
    outputs. Candidates whose own cost was illustrative
    (ScreenCandidate(illustrative_prices=True)) are labelled
    ``candidate_cost`` in those outputs too. The session
    label attributes carry the same labelling for the bare
    state queries: ``session.price_label`` is the human
    illustrative-prices label (None when every price was
    declared, as in the dict outputs) and ``session.label``
    is that label, or an explicit "no illustrative prices
    assumed" statement when declared -- use
    ``expected_payoff_labelled()`` / ``decisions_labelled()``
    for dict forms that carry the label with the value,
    since the bare ``expected_payoff()`` float and
    ``decisions()`` list cannot.

    Cost: marginal() is O(group size); a greedy round over the
    pool is O(pool x group size). Families are normally small;
    a single group of thousands makes greedy quadratic in pool
    size per pick -- split such pools or cap the group. The
    family covariance is a dense G x G matrix (array('d') rows,
    8 bytes per entry): construction warns above
    FAMILY_WARN_SIZE members and refuses above max_family_size
    (default 10000, ~800 MB of matrix) instead of dying in the
    allocator; pass max_family_size=None only if the memory is
    really there. Candidates outside a correlated family carry
    a scalar variance, no matrix at all.
    """

    FAMILY_WARN_SIZE = 500

    def __init__(self, candidates, tau, test_sd=None,
                 cost_in_payoff=None, max_family_size=10000,
                 illustrative_prices=False):
        (test_sd, cost_in_payoff, _rel, _ecost,
         self.prices_assumed) = _resolve_test_params(
            test_sd, cost_in_payoff,
            illustrative_prices=illustrative_prices,
            door="screening ScreeningSession")
        if test_sd < 0:
            raise ValueError("test_sd must be >= 0")
        self.candidates = list(candidates)
        self.prices_assumed = dict(
            self.prices_assumed,
            **_candidate_assumed(self.candidates))
        self.illustrative_prices = bool(self.prices_assumed)
        # Session label attributes (see class docstring):
        # price_label matches the dict outputs (None when
        # declared); label is never None, so bare
        # expected_payoff()/decisions() consumers can always
        # state which prices the session assumed.
        self.price_label = _assumed_label(self.prices_assumed)
        self.label = self.price_label or (
            "no illustrative prices assumed; test_sd and "
            "cost_in_payoff declared")
        self.tau = float(tau)
        self.test_sd = float(test_sd)
        self.cost_in_payoff = float(cost_in_payoff)
        self.means = [float(c.mean) for c in self.candidates]
        self.tested = []          # indices, in order consumed
        self._tested_set = set()
        self._planned = []        # plan records, in plan order
        self._planned_var = [0.0] * len(self.candidates)
        self.spent = 0.0
        self.history = []
        # Covariance blocks: one per group with shared_sd > 0.
        # _block_of[i] = (indices, matrix, position of i) for a
        # family member, None for a singleton, whose variance
        # lives in _var[i] (a 1x1 list-of-lists per candidate
        # was most of the construction cost on independent
        # pools). Family matrices are array('d') rows mutated
        # in place: 8 bytes/entry instead of a float object
        # plus a list slot (~36).
        self._block_of = [None] * len(self.candidates)
        self._var = [float(c.sd) ** 2 for c in self.candidates]
        groups = {}
        for i, c in enumerate(self.candidates):
            if c.group is not None and c.shared_sd > 0:
                groups.setdefault(c.group, []).append(i)
        for group, idxs in groups.items():
            if len(idxs) < 2:
                continue
            size = len(idxs)
            if max_family_size is not None \
                    and size > max_family_size:
                raise ValueError(
                    "correlated family %r has %d members; its "
                    "dense covariance matrix alone would be "
                    "~%.0f MB and greedy pricing is quadratic "
                    "in family size. Split the family, declare "
                    "a smaller shared_sd group, or pass "
                    "max_family_size=None if the memory is "
                    "really available"
                    % (group, size, size * size * 8 / 1e6))
            if size > self.FAMILY_WARN_SIZE:
                warnings.warn(
                    "correlated family %r has %d members: dense "
                    "covariance ~%.0f MB and greedy pricing "
                    "quadratic in family size per pick; split "
                    "the family if this was not intended"
                    % (group, size, size * size * 8 / 1e6),
                    UserWarning, stacklevel=2)
            shared = [self.candidates[i].shared_sd for i in idxs]
            mat = []
            for pos_a, a in enumerate(idxs):
                row = array("d", (shared[pos_a] * shared[pos_b]
                                  for pos_b in range(size)))
                row[pos_a] = self.candidates[a].sd ** 2
                mat.append(row)
            for pos, i in enumerate(idxs):
                self._block_of[i] = (idxs, mat, pos)

    # -- state queries -------------------------------------------------
    def posterior_sd(self, index):
        block = self._block_of[index]
        if block is None:
            return math.sqrt(max(self._var[index], 0.0))
        _idxs, mat, pos = block
        return math.sqrt(max(mat[pos][pos], 0.0))

    def _label_fields(self):
        """Price-labelling fields for the labelled dict forms
        of the bare state queries."""
        return {"prices_assumed": dict(self.prices_assumed),
                "illustrative_prices": self.illustrative_prices,
                "price_label": self.price_label,
                "label": self.label,
                "test_sd": self.test_sd,
                "cost_in_payoff": self.cost_in_payoff,
                "tau": self.tau,
                "caveat": SCREENING_CAVEAT}

    def expected_payoff(self):
        """Expected decision payoff under current beliefs,
        including planned-but-unobserved tests: sum over i of
        E[max(m_i' - tau, 0)], m_i' ~ N(mean_i, planned_var_i).
        With nothing planned this is sum max(mean_i - tau, 0).
        Bare float: it cannot carry the price label, so when
        the session assumed illustrative prices use
        expected_payoff_labelled() (or session.label /
        session.price_label) wherever the number is reported."""
        return sum(_expected_payoff(m, math.sqrt(pv), self.tau)
                   for m, pv in zip(self.means,
                                    self._planned_var))

    def expected_payoff_labelled(self):
        """expected_payoff() as a labelled dict: the value
        plus prices_assumed / illustrative_prices /
        price_label / label, the test_sd / cost_in_payoff /
        tau it was computed at, and the current decisions."""
        return {"expected_payoff": self.expected_payoff(),
                "decisions": self.decisions(),
                **self._label_fields()}

    def decisions(self):
        """Accept iff posterior mean > tau, per candidate.
        Bare list: it cannot carry the price label, so when
        the session assumed illustrative prices use
        decisions_labelled() (or session.label /
        session.price_label) wherever the decisions are
        reported."""
        return [m > self.tau for m in self.means]

    def decisions_labelled(self):
        """decisions() as a labelled dict: the accept list,
        per-candidate posterior mean / tau / accept / tested,
        plus prices_assumed / illustrative_prices /
        price_label / label and the prices used."""
        decisions = self.decisions()
        return {
            "decisions": decisions,
            "candidates": [
                {"index": i,
                 "label": self.candidates[i].label,
                 "posterior_mean": self.means[i],
                 "tau": self.tau,
                 "accept": decisions[i],
                 "tested": i in self._tested_set}
                for i in range(len(self.candidates))],
            **self._label_fields()}

    def is_tested(self, index):
        return index in self._tested_set

    # -- pricing -------------------------------------------------------
    def _marginal_values(self, index, baseline=None):
        """(evsi, own, spillover, net, score) for testing index
        next. Tuple form: next_test prices the whole pool per
        pick and building a dict per candidate per pick was a
        measurable share of greedy selection."""
        block = self._block_of[index]
        own = spill = 0.0
        if block is None:
            var = self._var[index]
            denom = var + self.test_sd ** 2
            if denom > 0 and var != 0.0:
                pv = self._planned_var[index]
                base = baseline[index] if baseline is not None \
                    else _expected_payoff(
                        self.means[index], math.sqrt(pv), self.tau)
                own = _expected_payoff(
                    self.means[index],
                    math.sqrt(pv + var * var / denom),
                    self.tau) - base
        else:
            idxs, mat, pos = block
            denom = mat[pos][pos] + self.test_sd ** 2
            if denom > 0:
                means = self.means
                planned = self._planned_var
                tau = self.tau
                sqrt = math.sqrt
                for p, i in enumerate(idxs):
                    cov = mat[p][pos]
                    if cov == 0.0:
                        continue
                    delta_var = cov * cov / denom
                    pv = planned[i]
                    base = baseline[i] if baseline is not None \
                        else _expected_payoff(
                            means[i], sqrt(pv), tau)
                    gain = _expected_payoff(
                        means[i], sqrt(pv + delta_var), tau) - base
                    if i == index:
                        own = gain
                    else:
                        spill += gain
        evsi = own + spill
        cost = self.candidates[index].cost
        cost_payoff = self.cost_in_payoff * cost
        net = evsi - cost_payoff
        return evsi, own, spill, net, net / cost

    def marginal(self, index, _baseline=None):
        """Conditional EVSI of testing ``index`` next (own +
        spillover), net of its cost in payoff units."""
        if index in self._tested_set:
            raise ValueError("candidate %r already tested/planned"
                             % (index,))
        evsi, own, spill, net, score = self._marginal_values(
            index, _baseline)
        candidate = self.candidates[index]
        assumed = dict(self.prices_assumed)
        if getattr(candidate, "prices_assumed", None):
            assumed["candidate_cost"] = candidate.cost
        return {
            "index": index,
            "label": candidate.label,
            "evsi": evsi,
            "own_evsi": own,
            "spillover_evsi": spill,
            "net": net,
            "cost": candidate.cost,
            "cost_payoff": self.cost_in_payoff * candidate.cost,
            "score": score,
            "group": candidate.group,
            "prices_assumed": assumed,
            "illustrative_prices": bool(assumed),
            "price_label": _assumed_label(assumed),
        }

    def next_test(self, budget_remaining=None, max_per_group=None,
                  min_net=0.0):
        """Best next test by net VoI per cost, or a stop verdict.

        Stopping rule: if the best affordable marginal net is
        <= min_net (default 0: VoI no longer exceeds cost), stop
        and commit on current posterior means. Returns a dict;
        ``index`` is None when stopping, with ``stop_reason`` in
        {"voi_below_cost", "budget_exhausted", "no_candidates",
        "group_cap_exhausted"}
        and the best marginal found, so the caller can see how
        close the decision was.
        """
        group_counts = {}
        for i in self.tested:
            g = self.candidates[i].group
            if g is not None:
                group_counts[g] = group_counts.get(g, 0) + 1
        baseline = [_expected_payoff(m, math.sqrt(pv), self.tau)
                    for m, pv in zip(self.means,
                                     self._planned_var)]
        # (index, evsi, own, spill, net, score) tuples; the
        # public dict is built once, for the winner.
        best = None        # best score among affordable picks
                           # whose net clears min_net
        best_any = None    # best ignoring budget (for the reason)
        best_affordable = None  # highest net among affordable
        any_left = any_uncapped = any_affordable = False
        tested_set = self._tested_set
        for i, c in enumerate(self.candidates):
            if i in tested_set:
                continue
            any_left = True
            if max_per_group is not None and c.group is not None \
                    and group_counts.get(c.group, 0) \
                    >= max_per_group:
                continue
            any_uncapped = True
            values = self._marginal_values(i, baseline)
            entry = (i,) + values
            if best_any is None or values[4] > best_any[5]:
                best_any = entry
            if budget_remaining is not None \
                    and c.cost > budget_remaining:
                continue
            any_affordable = True
            if best_affordable is None \
                    or values[3] > best_affordable[4]:
                best_affordable = entry
            if values[3] > min_net and (best is None
                                        or values[4] > best[5]):
                best = entry
        if best is not None:
            out = self.marginal(best[0], _baseline=baseline)
            out["stop_reason"] = None
            out["caveat"] = SCREENING_CAVEAT
            return out
        if not any_left:
            reason = "no_candidates"
        elif not any_uncapped:
            reason = "group_cap_exhausted"
        elif not any_affordable:
            reason = "budget_exhausted"
        else:
            reason = "voi_below_cost"
        chosen = best_affordable \
            if best_affordable is not None else best_any
        return {"index": None, "stop_reason": reason,
                "best_marginal": (self.marginal(
                    chosen[0], _baseline=baseline)
                    if chosen is not None else None),
                "min_net": min_net,
                "prices_assumed": dict(self.prices_assumed),
                "illustrative_prices": bool(self.prices_assumed),
                "price_label": _assumed_label(
                    self.prices_assumed),
                "caveat": SCREENING_CAVEAT}

    # -- consuming tests ------------------------------------------------
    def _consume_covariance(self, index):
        block = self._block_of[index]
        if block is None:
            var = self._var[index]
            denom = var + self.test_sd ** 2
            if denom > 0:
                self._var[index] = max(var - var * var / denom, 0.0)
            return [index], [var], denom
        idxs, mat, pos = block
        denom = mat[pos][pos] + self.test_sd ** 2
        col = [mat[p][pos] for p in range(len(idxs))]
        if denom <= 0:
            # No remaining uncertainty and a perfect test: the
            # outcome is already known; consuming it is a no-op
            # (record() checks consistency with the known mean).
            return idxs, col, denom
        for a in range(len(idxs)):
            if col[a] == 0.0:
                continue
            fa = col[a] / denom
            row = mat[a]
            for b in range(len(idxs)):
                row[b] -= fa * col[b]
        # Numerical hygiene: variances never below 0.
        for a in range(len(idxs)):
            if mat[a][a] < 0.0 and mat[a][a] > -1e-12:
                mat[a][a] = 0.0
        return idxs, col, denom

    def plan(self, index):
        """Plan a batch test: covariance updates, means do not
        (outcome unknown). Returns the marginal priced *before*
        planning, i.e. this pick's conditional contribution.
        The Kalman gain is stored so the result can be recorded
        later, in plan order."""
        m = self.marginal(index)
        idxs, col, denom = self._consume_covariance(index)
        gain, delta = {}, {}
        if denom > 0:
            for p, i in enumerate(idxs):
                if col[p]:
                    gain[i] = col[p] / denom
                    delta[i] = col[p] * col[p] / denom
                    self._planned_var[i] += delta[i]
        self._planned.append({"index": index, "gain": gain,
                              "delta": delta, "marginal": m,
                              "recorded": False})
        self.tested.append(index)
        self._tested_set.add(index)
        self.spent += self.candidates[index].cost
        self.history.append(dict(m, kind="planned"))
        return m

    def record(self, index, measured):
        """Record an actual measurement: posterior means and
        covariance update for the whole family. Returns the
        marginal priced before the result plus the outcome and
        the tested candidate's posterior mean/sd after."""
        if not math.isfinite(float(measured)):
            raise ValueError("measured must be finite")
        pending = [p for p in self._planned if not p["recorded"]]
        if pending:
            if pending[0]["index"] != index:
                raise ValueError(
                    "planned results must be recorded in plan "
                    "order (next planned is %r); recording %r now "
                    "would condition on unobserved outcomes"
                    % (pending[0]["index"], index))
            rec = pending[0]
            rec["recorded"] = True
            innov = float(measured) - self.means[index]
            if not rec["gain"] and abs(innov) > 1e-9:
                raise ValueError(
                    "measured %r contradicts the declared model: "
                    "candidate %r had no remaining uncertainty "
                    "around %r and test_sd=0"
                    % (measured, index, self.means[index]))
            for i, gcoef in rec["gain"].items():
                self.means[i] += gcoef * innov
            for i, d in rec["delta"].items():
                self._planned_var[i] = max(
                    self._planned_var[i] - d, 0.0)
            out = dict(rec["marginal"], kind="recorded",
                       measured=float(measured),
                       posterior_mean=self.means[index],
                       posterior_sd=self.posterior_sd(index))
            self.history.append(out)
            return out
        m = self.marginal(index)
        idxs, col, denom = self._consume_covariance(index)
        innov = float(measured) - self.means[index]
        if denom <= 0:
            if abs(innov) > 1e-9:
                raise ValueError(
                    "measured %r contradicts the declared model: "
                    "candidate %r has no remaining uncertainty "
                    "around %r and test_sd=0"
                    % (measured, index, self.means[index]))
        else:
            for p, i in enumerate(idxs):
                if col[p]:
                    self.means[i] += col[p] / denom * innov
        self.tested.append(index)
        self._tested_set.add(index)
        self.spent += self.candidates[index].cost
        out = dict(m, kind="recorded", measured=float(measured),
                   posterior_mean=self.means[index],
                   posterior_sd=self.posterior_sd(index))
        self.history.append(out)
        return out


def marginal_value_of_test(candidates, index, tau, test_sd=None,
                           selected=(), cost_in_payoff=None,
                           illustrative_prices=False):
    """Conditional EVSI of testing ``index`` given the tests in
    ``selected`` are already in the batch (outcomes unknown).
    Own + spillover split included; see ScreeningSession.
    test_sd / cost_in_payoff have no silent defaults: omitting
    either raises unless illustrative_prices=True (perfect /
    free test, labelled ``prices_assumed``)."""
    session = ScreeningSession(
        candidates, tau, test_sd=test_sd,
        cost_in_payoff=cost_in_payoff,
        illustrative_prices=illustrative_prices)
    for j in selected:
        session.plan(j)
    out = session.marginal(index)
    out["selected_before"] = list(selected)
    out["caveat"] = SCREENING_CAVEAT
    return out


def batch_evsi(candidates, selected, tau, test_sd=None,
               cost_in_payoff=None, illustrative_prices=False):
    """Exact expected value of a test set as a set (batch chosen
    before outcomes): total EVSI, per-pick marginal contributions
    in the given order (the diminishing-returns curve), net of
    cost, and expected decision payoff after the batch.
    test_sd / cost_in_payoff have no silent defaults: omitting
    either raises unless illustrative_prices=True (perfect /
    free test, labelled ``prices_assumed``)."""
    session = ScreeningSession(
        candidates, tau, test_sd=test_sd,
        cost_in_payoff=cost_in_payoff,
        illustrative_prices=illustrative_prices)
    cost_in_payoff = session.cost_in_payoff
    baseline = session.expected_payoff()
    picks = [session.plan(j) for j in selected]
    total = sum(p["evsi"] for p in picks)
    return {
        "selected": list(selected),
        "evsi": total,
        "net": total - cost_in_payoff * session.spent,
        "total_cost": session.spent,
        "baseline_expected_payoff": baseline,
        "expected_payoff_after": baseline + total,
        "marginal_curve": [p["evsi"] for p in picks],
        "picks": picks,
        "prices_assumed": dict(session.prices_assumed),
        "illustrative_prices": bool(session.prices_assumed),
        "price_label": _assumed_label(session.prices_assumed),
        "caveat": SCREENING_CAVEAT,
    }


def should_stop(candidates, tau, selected=(), test_sd=None,
                cost_in_payoff=None, budget_remaining=None,
                max_per_group=None, min_net=0.0,
                illustrative_prices=False):
    """VoI stopping check for a batch already containing
    ``selected``: True when no remaining test's conditional EVSI
    exceeds its cost (net > min_net). One-step lookahead.
    test_sd / cost_in_payoff have no silent defaults: omitting
    either raises unless illustrative_prices=True (perfect /
    free test, labelled ``prices_assumed``)."""
    session = ScreeningSession(
        candidates, tau, test_sd=test_sd,
        cost_in_payoff=cost_in_payoff,
        illustrative_prices=illustrative_prices)
    for j in selected:
        session.plan(j)
    nxt = session.next_test(budget_remaining=budget_remaining,
                            max_per_group=max_per_group,
                            min_net=min_net)
    return {"stop": nxt["index"] is None,
            "stop_reason": nxt["stop_reason"],
            "next": nxt,
            "prices_assumed": dict(session.prices_assumed),
            "illustrative_prices": bool(session.prices_assumed),
            "price_label": _assumed_label(session.prices_assumed),
            "caveat": SCREENING_CAVEAT}


def select_batch(candidates, tau, budget, test_sd=None,
                 cost_in_payoff=None, strategy="voi",
                 max_per_group=None, illustrative_prices=False):
    """Greedy batch selection under a test budget.

    strategy: "voi" (proper conditional marginal EVSI -- own +
    spillover, redundancy priced -- net per cost, positive-net
    picks only, stopping when VoI <= cost), "mean" (highest
    predicted), "ucb" (mean + sd), "uncertainty" (largest sd).
    "random" is deliberately absent -- use evaluate_screening for
    the random control.
    cost_in_payoff: conversion, payoff units per budget unit, used
    only for the voi net calculation; budget itself is in cost
    units. max_per_group caps picks per candidate.group.
    Returns dict: selected indices in pick order, per-pick rows
    with marginal evsi/own/spillover/net and cumulative evsi (the
    diminishing-returns curve), total cost, unspent budget,
    stop_reason, caveat. ``expected_evsi_sum`` is the batch EVSI
    as a set, spillover included. test_sd / cost_in_payoff have
    no silent defaults (breaking change): omitting either
    raises unless illustrative_prices=True fills test_sd=0 /
    cost_in_payoff=0 (perfect / free test) as explicitly
    illustrative prices, labelled ``prices_assumed``.
    """
    if strategy not in ("voi", "mean", "ucb", "uncertainty"):
        raise ValueError("unknown strategy %r" % (strategy,))
    if strategy == "voi":
        return _select_batch_voi(
            candidates, tau, budget, test_sd, cost_in_payoff,
            max_per_group,
            illustrative_prices=illustrative_prices)
    test_sd, cost_in_payoff, _rel, _ecost, assumed = \
        _resolve_test_params(
            test_sd, cost_in_payoff,
            illustrative_prices=illustrative_prices,
            door="screening select_batch")
    assumed = dict(assumed, **_candidate_assumed(candidates))
    rows = []
    for i, c in enumerate(candidates):
        v = value_of_test(c, tau, test_sd=test_sd,
                          test_cost_payoff=cost_in_payoff * c.cost)
        if strategy == "mean":
            score = c.mean
        elif strategy == "ucb":
            score = c.mean + c.sd
        else:
            score = c.sd
        rows.append({"index": i, "label": c.label, "score": score,
                     "evsi": v["evsi"], "own_evsi": v["evsi"],
                     "spillover_evsi": 0.0,
                     "net": v["net"], "cost": c.cost,
                     "group": c.group,
                     "prices_assumed": assumed,
                     "illustrative_prices": bool(assumed)})
    rows.sort(key=lambda r: r["score"], reverse=True)
    selected, spent, group_counts = [], 0.0, {}
    for r in rows:
        if spent + r["cost"] > budget:
            continue
        if max_per_group is not None and r["group"] is not None:
            if group_counts.get(r["group"], 0) >= max_per_group:
                continue
        selected.append(r)
        spent += r["cost"]
        if r["group"] is not None:
            group_counts[r["group"]] = \
                group_counts.get(r["group"], 0) + 1
    # Batch value as a set under the declared correlation model,
    # whatever the selection rule was.
    batch = batch_evsi(candidates,
                       [r["index"] for r in selected], tau,
                       test_sd=test_sd,
                       cost_in_payoff=cost_in_payoff)
    return {
        "strategy": strategy,
        "selected": [r["index"] for r in selected],
        "picks": selected,
        "total_cost": spent,
        "unspent": budget - spent,
        "expected_evsi_sum": batch["evsi"],
        "marginal_curve": batch["marginal_curve"],
        "stop_reason": None,
        "prices_assumed": assumed,
        "illustrative_prices": bool(assumed),
        "price_label": _assumed_label(assumed),
        "caveat": SCREENING_CAVEAT,
    }


def _select_batch_voi(candidates, tau, budget, test_sd,
                      cost_in_payoff, max_per_group,
                      illustrative_prices=False):
    session = ScreeningSession(
        candidates, tau, test_sd=test_sd,
        cost_in_payoff=cost_in_payoff,
        illustrative_prices=illustrative_prices)
    picks, cumulative = [], 0.0
    while True:
        nxt = session.next_test(
            budget_remaining=budget - session.spent,
            max_per_group=max_per_group)
        if nxt["index"] is None:
            stop_reason = nxt["stop_reason"]
            break
        m = session.plan(nxt["index"])
        cumulative += m["evsi"]
        picks.append(dict(m, cumulative_evsi=cumulative))
    return {
        "strategy": "voi",
        "selected": [p["index"] for p in picks],
        "picks": picks,
        "total_cost": session.spent,
        "unspent": budget - session.spent,
        "expected_evsi_sum": cumulative,
        "marginal_curve": [p["evsi"] for p in picks],
        "correlated": any(c.shared_sd > 0 for c in candidates),
        "stop_reason": stop_reason,
        "prices_assumed": dict(session.prices_assumed),
        "illustrative_prices": bool(session.prices_assumed),
        "price_label": _assumed_label(session.prices_assumed),
        "caveat": SCREENING_CAVEAT,
    }


def sequential_screen(candidates, tau, observe, budget=None,
                      test_sd=None, cost_in_payoff=None,
                      max_per_group=None, min_net=0.0,
                      max_tests=None, illustrative_prices=False):
    """Sequential test-then-commit policy.

    Loop: price every remaining candidate's conditional marginal
    EVSI given results so far, test the best net-per-cost one via
    ``observe(index, candidate) -> measured value``, update the
    family posterior, repeat. Stop when the best marginal net
    <= min_net (VoI no longer exceeds cost), the budget is spent,
    max_tests is reached, or no candidates remain -- then commit:
    accept iff posterior mean > tau.

    observe is the caller's lab: in production it runs/awaits the
    real test; in evaluation it returns true_value + noise. This
    function never reads true_value itself. test_sd /
    cost_in_payoff have no silent defaults: omitting either
    raises unless illustrative_prices=True (perfect / free
    test, labelled ``prices_assumed``).
    """
    session = ScreeningSession(
        candidates, tau, test_sd=test_sd,
        cost_in_payoff=cost_in_payoff,
        illustrative_prices=illustrative_prices)
    baseline = session.expected_payoff()
    while True:
        if max_tests is not None \
                and len(session.tested) >= max_tests:
            stop_reason = "max_tests"
            break
        remaining = None if budget is None \
            else budget - session.spent
        nxt = session.next_test(budget_remaining=remaining,
                                max_per_group=max_per_group,
                                min_net=min_net)
        if nxt["index"] is None:
            stop_reason = nxt["stop_reason"]
            break
        i = nxt["index"]
        measured = observe(i, candidates[i])
        session.record(i, measured)
    return {
        "tested": list(session.tested),
        "history": session.history,
        "n_tested": len(session.tested),
        "total_cost": session.spent,
        "unspent": None if budget is None
                   else budget - session.spent,
        "stop_reason": stop_reason,
        "decisions": session.decisions(),
        "posterior_means": list(session.means),
        "posterior_sds": [session.posterior_sd(i)
                          for i in range(len(candidates))],
        "baseline_expected_payoff": baseline,
        "expected_payoff": session.expected_payoff(),
        "prices_assumed": dict(session.prices_assumed),
        "illustrative_prices": bool(session.prices_assumed),
        "price_label": _assumed_label(session.prices_assumed),
        "caveat": SCREENING_CAVEAT,
    }


def _adaptive_n_random(n_candidates):
    """Default random-control replicates for a pool this size.

    500 replicates while the pool is small; beyond that the
    count scales down so replicates x pool stays near a
    million candidate-visits, floored at 20 (a median of 20 is
    coarse, and the count is reported so it can be read as
    such). An explicit n_random is always respected.
    """
    return max(20, min(500, 1000000 // max(1, n_candidates)))


def evaluate_screening(candidates, tau, budget, test_sd=None,
                       cost_in_payoff=None, strategies=("voi", "mean",
                       "ucb", "uncertainty"), n_random=None, seed=0,
                       max_per_group=None,
                       illustrative_prices=False):
    """Realised payoff of batch strategies on candidates whose
    true_value is known (held-out / simulation evaluation only).

    Payoff bookkeeping: the selected batch is measured (true +
    seeded noise), posterior means update for tested candidates
    AND their group-mates, and every candidate is accepted iff
    its posterior mean > tau, booking true - tau if accepted.
    Test costs are subtracted at cost_in_payoff per budget unit.
    All strategies share this decision rule; only selection
    differs. (Before 2026-12-23 untested candidates were decided
    on prior means, which made spillover unpayable and correlated
    selection look worse than it is.) Random control: random
    feasible batches at the same budget, median reported.
    This evaluates selection on one pool; replicate pools for
    intervals (the experiment scripts do).

    n_random=None (default) adapts the replicate count to pool
    size (500 up to 2k candidates, scaling down to a floor of
    20; the count used is reported as
    random_median["n_random"]). The old fixed default of 500
    replicates, each shuffling and rescanning the whole pool
    and rebuilding a full ScreeningSession, cost ~14 s CPU at
    10k candidates and ~140 s at 100k. An explicit n_random is
    respected exactly; n_random=0 skips the control
    (random_median payoff None) instead of crashing. Payoffs
    are computed from the affected candidates only (tested +
    family mates) against the no-test baseline, and the random
    fill scan stops once nothing further fits the budget;
    neither changes the payoff distribution, and the seeded
    noise draws keep their order. test_sd / cost_in_payoff
    have no silent defaults: omitting either raises unless
    illustrative_prices=True (perfect / free test, labelled
    ``prices_assumed`` in the output).
    """
    test_sd, cost_in_payoff, _rel, _ecost, assumed = \
        _resolve_test_params(
            test_sd, cost_in_payoff,
            illustrative_prices=illustrative_prices,
            door="screening evaluate_screening")
    candidates = list(candidates)
    if any(c.true_value is None for c in candidates):
        raise ValueError("evaluate_screening needs true_value on "
                         "every candidate (evaluation only)")
    if n_random is None:
        n_random = _adaptive_n_random(len(candidates))
    else:
        if isinstance(n_random, bool) \
                or type(n_random).__name__ == "bool_":
            raise ValueError("n_random must be a non-negative "
                             "integer or None")
        try:
            n_random = operator.index(n_random)
        except TypeError:
            raise ValueError("n_random must be a non-negative "
                             "integer or None, got %r"
                             % (n_random,))
        if n_random < 0:
            raise ValueError("n_random must be >= 0 (0 skips the "
                             "random control), got %r" % (n_random,))
    rng = random.Random(seed)
    n = len(candidates)
    # Family mates per candidate (only correlated groups move
    # when a mate is tested), and the no-test baseline payoff
    # with each candidate's prior contribution to it.
    families = {}
    for i, c in enumerate(candidates):
        if c.group is not None and c.shared_sd > 0:
            families.setdefault(c.group, []).append(i)
    mates_of = {}
    for idxs in families.values():
        if len(idxs) >= 2:
            for i in idxs:
                mates_of[i] = idxs
    prior_contrib = [
        (c.true_value - tau) if c.mean > tau else 0.0
        for c in candidates]
    baseline_payoff = sum(prior_contrib)

    def payoff(selected):
        if not selected:
            return baseline_payoff
        # Measurements first, in selected order: the seeded
        # noise sequence matches the old record-as-you-go form.
        measured = [
            candidates[i].true_value
            + (rng.gauss(0, test_sd) if test_sd else 0.0)
            for i in selected]
        affected = set(selected)
        for i in selected:
            mates = mates_of.get(i)
            if mates:
                affected.update(mates)
        affected = sorted(affected)
        position = {i: pos for pos, i in enumerate(affected)}
        session = ScreeningSession(
            [candidates[i] for i in affected], tau,
            test_sd=test_sd, cost_in_payoff=cost_in_payoff)
        for i, value in zip(selected, measured):
            session.record(position[i], value)
        total = baseline_payoff \
            - cost_in_payoff * session.spent
        for pos, i in enumerate(affected):
            total -= prior_contrib[i]
            if session.means[pos] > tau:
                total += candidates[i].true_value - tau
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
    if n_random == 0:
        out["random_median"] = {"payoff": None, "n_tested": None,
                                "total_cost": budget,
                                "n_random": 0}
    else:
        rand = []
        idx = list(range(n))
        min_cost = min((c.cost for c in candidates), default=0.0)
        costs = [c.cost for c in candidates]
        for _ in range(n_random):
            rng.shuffle(idx)
            sel, spent = [], 0.0
            for i in idx:
                if spent + costs[i] <= budget:
                    sel.append(i)
                    spent += costs[i]
                    if spent + min_cost > budget:
                        break
            rand.append(payoff(sel))
        rand.sort()
        out["random_median"] = {
            "payoff": rand[len(rand) // 2], "n_tested": None,
            "total_cost": budget, "n_random": n_random}
    assumed = dict(assumed, **_candidate_assumed(candidates))
    out["prices_assumed"] = assumed
    out["illustrative_prices"] = bool(assumed)
    out["price_label"] = _assumed_label(assumed)
    out["caveat"] = SCREENING_CAVEAT
    return out


# ---------- BO bridge: wrap, don't rebuild ----------
# BoTorch / Ax / scikit-optimize fit surrogates, search design
# spaces and compute acquisition functions. This module does none
# of that. The adapters below consume their outputs -- posterior
# mean/variance/covariance, GP predictions, acquisition values --
# by duck typing (no imports of those libraries, zero-dep core
# preserved) and turn them into ScreenCandidates so the commit/
# ask pricing above (EVSI, spillover, stopping) can price what
# the BO loop proposes: is the next batch worth its cost, which
# proposed tests are redundant given family correlation, and when
# should the campaign stop and commit?


def _float_list(values):
    """Flatten a list / tuple / numpy array / torch tensor (duck
    typed) to a list of floats. Tensors: detach/cpu/numpy/tolist
    are called only if present."""
    v = values
    for attr in ("detach", "cpu", "numpy"):
        fn = getattr(v, attr, None)
        if callable(fn):
            try:
                v = fn()
            except Exception:
                break
    tolist = getattr(v, "tolist", None)
    if callable(tolist):
        v = tolist()
    if isinstance(v, (int, float)):
        return [float(v)]
    out = []

    def walk(x):
        if isinstance(x, (list, tuple)):
            for item in x:
                walk(item)
        else:
            out.append(float(x))

    walk(v)
    return out


def _broadcast(values, n, default, name):
    if values is None:
        return [default] * n
    if isinstance(values, (int, float)):
        return [values] * n
    vals = list(values)
    if len(vals) != n:
        raise ValueError("%s has length %d, expected %d"
                         % (name, len(vals), n))
    return vals


def candidates_from_posterior(means, sds=None, variances=None,
                              costs=None, labels=None, groups=None,
                              shared_sds=None,
                              illustrative_prices=False):
    """ScreenCandidates from any surrogate's posterior summary.

    means/sds/variances may be lists, numpy arrays or torch
    tensors (duck typed, flattened). Exactly one of sds /
    variances. This is the generic bridge: BoTorch posterior,
    Ax predictions, skopt GP, or your own model all reduce to
    mean + sd per candidate before pricing. costs has no
    silent default (breaking change): omitting costs raises
    unless illustrative_prices=True fills cost=1.0 per
    candidate as an explicitly illustrative price, labelled
    ``prices_assumed`` on each candidate. A costs list with
    None entries behaves the same per candidate.
    """
    mu = _float_list(means)
    if (sds is None) == (variances is None):
        raise ValueError("pass exactly one of sds / variances")
    if sds is not None:
        sd = _float_list(sds)
    else:
        sd = [math.sqrt(max(v, 0.0))
              for v in _float_list(variances)]
    if len(sd) != len(mu):
        raise ValueError("means/sds length mismatch: %d vs %d"
                         % (len(mu), len(sd)))
    n = len(mu)
    if costs is None:
        # No silent candidate cost: raise, or fill the
        # illustrative 1.0 and let each candidate label it.
        _no_silent_prices(
            {"costs": (None, 1.0)}, illustrative_prices,
            "screening candidates_from_posterior")
        costs = [None] * n
    else:
        costs = _broadcast(costs, n, None, "costs")
    labels = _broadcast(labels, n, None, "labels")
    groups = _broadcast(groups, n, None, "groups")
    shared = _broadcast(shared_sds, n, 0.0, "shared_sds")
    return [ScreenCandidate(
                mean=mu[i], sd=sd[i], cost=costs[i],
                label=labels[i], group=groups[i],
                shared_sd=shared[i],
                illustrative_prices=illustrative_prices)
            for i in range(n)]


def candidates_from_botorch_posterior(posterior, costs=None,
                                      labels=None, groups=None,
                                      shared_sds=None,
                                      illustrative_prices=False):
    """From a BoTorch posterior object (duck typed): reads
    ``posterior.mean`` and ``posterior.variance`` only. No
    BoTorch import; works with any object exposing those two
    attributes as tensors/arrays/lists. costs: required, or
    illustrative_prices=True for labelled cost=1.0 each (see
    candidates_from_posterior)."""
    return candidates_from_posterior(
        posterior.mean, variances=posterior.variance,
        costs=costs, labels=labels, groups=groups,
        shared_sds=shared_sds,
        illustrative_prices=illustrative_prices)


def candidates_from_covariance(means, covariance, groups,
                               costs=None, labels=None,
                               illustrative_prices=False):
    """From a full posterior covariance (e.g. BoTorch
    ``posterior.mvn.covariance_matrix``, duck typed as nested
    lists / array / tensor) plus a group label per candidate.

    sd_i = sqrt(C_ii). The group factor is approximated by
    shared_sd_i = sqrt(mean off-diagonal covariance within i's
    group), clipped to [0, sd_i] -- a declared approximation of
    the BO posterior correlation, not the full covariance. If
    the full covariance matters, price inside the BO library;
    this bridge exists so spillover/redundancy/stopping can be
    priced on the same candidates the BO loop proposed.
    costs: required, or illustrative_prices=True for labelled
    cost=1.0 each (see candidates_from_posterior).
    """
    mu = _float_list(means)
    n = len(mu)
    cov_raw = covariance
    for attr in ("detach", "cpu", "numpy"):
        fn = getattr(cov_raw, attr, None)
        if callable(fn):
            try:
                cov_raw = fn()
            except Exception:
                break
    tolist = getattr(cov_raw, "tolist", None)
    if callable(tolist):
        cov_raw = tolist()
    cov = [[float(x) for x in row] for row in cov_raw]
    if len(cov) != n or any(len(r) != n for r in cov):
        raise ValueError("covariance must be %d x %d" % (n, n))
    groups = _broadcast(groups, n, None, "groups")
    sds, shared = [], []
    for i in range(n):
        sd_i = math.sqrt(max(cov[i][i], 0.0))
        sds.append(sd_i)
        mates = [cov[i][j] for j in range(n)
                 if j != i and groups[j] is not None
                 and groups[j] == groups[i]]
        if mates:
            mean_off = sum(mates) / len(mates)
            shared.append(min(sd_i,
                              math.sqrt(max(mean_off, 0.0))))
        else:
            shared.append(0.0)
    return candidates_from_posterior(
        mu, sds=sds, costs=costs, labels=labels, groups=groups,
        shared_sds=shared,
        illustrative_prices=illustrative_prices)


def candidates_from_skopt_gp(model, X, costs=None, labels=None,
                             groups=None, shared_sds=None,
                             illustrative_prices=False):
    """From a scikit-optimize GP (duck typed): calls
    ``model.predict(X, return_std=True)``. ``model`` is typically
    ``result.models[-1]`` from ``gp_minimize`` / ``Optimizer``.
    Note skopt usually models a loss to minimise: flip signs
    (means and tau) if your objective is a loss. costs:
    required, or illustrative_prices=True for labelled
    cost=1.0 each (see candidates_from_posterior)."""
    means, stds = model.predict(X, return_std=True)
    return candidates_from_posterior(
        means, sds=stds, costs=costs, labels=labels,
        groups=groups, shared_sds=shared_sds,
        illustrative_prices=illustrative_prices)


def candidates_from_ax_predictions(means, sems=None,
                                   covariances=None, metric=None,
                                   costs=None,
                                   illustrative_prices=False):
    """From Ax model-bridge predictions (duck typed dicts).

    Ax ``predict`` returns (means, covariances) dicts keyed by
    arm name, values either floats or {metric: float}; sems may
    be passed instead of covariances in the same shape. Labels
    are the arm names, in dict order. ``metric`` selects the
    metric when values are per-metric dicts (required then).
    costs: required, or illustrative_prices=True for labelled
    cost=1.0 each (see candidates_from_posterior).
    """
    def pick(d, arm):
        v = d[arm]
        if isinstance(v, dict):
            if metric is None:
                if len(v) != 1:
                    raise ValueError(
                        "per-metric dicts need metric= to select")
                return float(next(iter(v.values())))
            return float(v[metric])
        return float(v)

    arms = list(means.keys())
    mu = [pick(means, a) for a in arms]
    if (sems is None) == (covariances is None):
        raise ValueError("pass exactly one of sems / covariances")
    if sems is not None:
        sd = [abs(pick(sems, a)) for a in arms]
    else:
        sd = []
        for a in arms:
            v = covariances[a]
            if isinstance(v, dict):
                # {metric: {metric: cov}} or {metric: cov}
                inner = v[metric] if metric is not None \
                    else next(iter(v.values()))
                if isinstance(inner, dict):
                    inner = inner[metric] if metric is not None \
                        else next(iter(inner.values()))
                var = float(inner)
            else:
                var = float(v)
            sd.append(math.sqrt(max(var, 0.0)))
    return candidates_from_posterior(
        mu, sds=sd, costs=costs, labels=arms,
        illustrative_prices=illustrative_prices)


def compare_acquisition_to_voi(candidates, acquisition, tau,
                               test_sd=None, cost_in_payoff=None,
                               budget=None,
                               illustrative_prices=False):
    """Price a BO acquisition ranking against VoI pricing.

    ``acquisition`` is any per-candidate acquisition values
    (BoTorch EI/UCB/qEI marginals, Ax, skopt -- list/array/
    tensor, duck typed; higher = BO wants it more). Returns
    per-candidate rows with acquisition value, conditional
    marginal EVSI (own + spillover, priced from scratch) and
    net, both rankings' top pick, whether they agree, and --
    if budget is given -- the acquisition-order batch vs the
    VoI batch and their overlap. The acquisition function says
    where the surrogate wants data; VoI says whether the test
    is worth its cost for the accept/reject decision and when
    to stop. They answer different questions; disagreement is
    information, not an error in either. test_sd /
    cost_in_payoff have no silent defaults: omitting either
    raises unless illustrative_prices=True (perfect / free
    test, labelled ``prices_assumed``).
    """
    acq = _float_list(acquisition)
    if len(acq) != len(candidates):
        raise ValueError("acquisition length %d != candidates %d"
                         % (len(acq), len(candidates)))
    session = ScreeningSession(
        candidates, tau, test_sd=test_sd,
        cost_in_payoff=cost_in_payoff,
        illustrative_prices=illustrative_prices)
    test_sd, cost_in_payoff = session.test_sd, \
        session.cost_in_payoff
    rows = []
    for i, c in enumerate(candidates):
        m = session.marginal(i)
        rows.append({"index": i, "label": c.label,
                     "acquisition": acq[i], "evsi": m["evsi"],
                     "own_evsi": m["own_evsi"],
                     "spillover_evsi": m["spillover_evsi"],
                     "net": m["net"], "cost": c.cost})
    top_acq = max(rows, key=lambda r: r["acquisition"])["index"] \
        if rows else None
    top_voi = max(rows, key=lambda r: r["net"] / r["cost"])["index"] \
        if rows else None
    out = {"rows": rows, "top_acquisition": top_acq,
           "top_voi": top_voi,
           "agree_on_top": top_acq == top_voi,
           "prices_assumed": dict(session.prices_assumed),
           "illustrative_prices": bool(session.prices_assumed),
           "price_label": _assumed_label(session.prices_assumed),
           "caveat": SCREENING_CAVEAT}
    if budget is not None:
        order = sorted(rows, key=lambda r: -r["acquisition"])
        acq_batch, spent = [], 0.0
        for r in order:
            if spent + r["cost"] <= budget:
                acq_batch.append(r["index"])
                spent += r["cost"]
        voi_batch = select_batch(
            candidates, tau, budget, test_sd=test_sd,
            cost_in_payoff=cost_in_payoff)["selected"]
        out["acquisition_batch"] = acq_batch
        out["voi_batch"] = voi_batch
        out["batch_overlap"] = len(set(acq_batch)
                                   & set(voi_batch))
        out["acquisition_batch_evsi"] = batch_evsi(
            candidates, acq_batch, tau, test_sd=test_sd,
            cost_in_payoff=cost_in_payoff)["evsi"]
        out["voi_batch_evsi"] = batch_evsi(
            candidates, voi_batch, tau, test_sd=test_sd,
            cost_in_payoff=cost_in_payoff)["evsi"]
    return out
