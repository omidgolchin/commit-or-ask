"""Sequential commit-or-ask: gates for multi-step episodes.

Research-grade module. The single-case gate treats every commit as
independent. Agents do not work that way: they commit step after
step, and a wrong commit early can poison everything downstream --
the wrong tool is fetched, the wrong document grounds the answer,
the wrong allocation constrains the plan. Asking early and asking
late are not worth the same.

An episode is a sequence of steps. Each step has candidate scores
and a gold candidate. Loss is counted in units of one ask:

    ask at a step            costs 1 (plus, with probability
                             1 - answer_reliability, the wrong-commit
                             cost anyway: the answer did not resolve)
    wrong commit at step t   costs cost_ratio * (1 + propagation *
                             steps_remaining_after_t)

so `propagation` prices how much an early error compounds: with
propagation=0.5 and four steps after this one, a wrong commit costs
three times a wrong commit at the final step. Set propagation=0 and
the model collapses to independent per-step loss.

Policies compared, all fitted to the same calibration ask budget
(achieved test ask rates differ -- ties at the budget quantile and
distribution shift see to that -- and are reported alongside the
losses, so the match can be checked rather than assumed):

    never_ask     commit everywhere (the baseline)
    independent   one threshold for every step, fitted pooled --
                  the single-case gate applied step by step
    allocated     threshold scaled by downstream weight
                  (1 + propagation * steps_remaining), budget quantile
                  taken on weight-adjusted confidence, so the budget
                  flows to steps where a wrong commit is most
                  expensive downstream -- the weight is assumed from
                  position alone
    estimated     same construction, but the weight per
                  steps-remaining bucket is estimated from the
                  calibration episodes instead of assumed:
                  weight = error_rate * (1 + damage), where
                  error_rate is the bucket's calibration top-pick
                  error rate. What damage means depends on
                  SequentialGate's damage_estimator:

                  "adjusted_cumulative" (default): cumulative
                  excess downstream wrongs. For each downstream
                  lag, take the excess probability that the step
                  at that lag is wrong after a wrong commit here
                  versus after a correct one, difficulty-adjusted
                  (below), and sum over lags; the sum is floored
                  at 0 and capped at steps remaining, so damage
                  can exceed 1 -- it is a count of excess wrong
                  steps, not a probability. Adjustment: within a
                  bucket and lag, pairs are stratified into
                  rank quintiles of a difficulty proxy (mean
                  confidence of earlier steps; this step's own
                  confidence at the first step, where there are
                  no earlier steps) and the stratum differences
                  are averaged weighted by pair share over usable
                  strata. A lag falls back to its unadjusted
                  difference when it has fewer than 100 usable
                  pairs or usable strata cover under half of
                  them; a lag whose difference cannot be formed
                  at all (one conditional group empty) contributes
                  0. Downstream confidences are never conditioned
                  on: they are downstream of the commit being
                  priced.

                  "next_step" (legacy): the earlier estimator --
                  damage is only the lag-1 excess probability
                  above, unadjusted, floored at 0 (so at most 1).

                  For fixed-length episodes a steps-remaining bucket
                  is a position, so this is per-position weighting;
                  varying lengths pool by steps remaining. The last
                  step has damage 0 (nothing downstream), as does a
                  bucket where the lag-1 difference cannot be
                  estimated from calibration (no usable pairs, or
                  one of the two conditional groups empty); such
                  buckets are marked in estimated_damage_known.
                  A bucket with zero calibration errors gets weight
                  0.5 / n_bucket (half an error) instead of 0, so
                  its threshold stays finite and it asks
                  essentially never. Damage is associational, not
                  causal, under either estimator: hard episodes
                  fail at consecutive steps even when no step
                  poisons the next, and that inflates it; the
                  difficulty adjustment only partly removes that.
                  Estimating it costs O(steps^2) calibration pairs
                  per episode in the worst case.
    estimated_error
                  the ablation control for estimated: weight =
                  error_rate alone, same construction. Compare
                  estimated vs estimated_error on your calibration
                  episodes to see whether the damage term earns
                  anything in your setting before trusting it.
                  Evidence so far (2026-12-23, docs/sequential.md):
                  the adjusted-cumulative term gained a lot over
                  err-only under strong synthetic contamination
                  and was no worse than the legacy term point-wise
                  on real 3-4-hop data, but the damage term still
                  has no demonstrated value on real data -- versus
                  err-only it point-hurt on MuSiQue (+0.046
                  ask-units/episode) and was near zero on
                  HotpotQA (+0.001), intervals including 0.
    oracle        asks on wrong steps first (highest downstream
                  weight first) up to a global cap of
                  round(ask_budget * total known-gold steps) asks
                  across the whole test set; a bound, not a policy
                  -- it uses gold. It is a cap, not a matched rate:
                  if fewer steps are wrong than the cap, it asks
                  less than the budget. (In simulate_policy the
                  oracle cap is per episode, rounded, so its ask
                  rate there is only approximately the budget.)

Estimands: episode expected loss difference versus never-ask, and
allocated / estimated versus independent at approximately matched
ask rate (achieved rates reported), with
cluster bootstrap intervals resampling whole episodes.

A synthetic simulator is included (labelled synthetic) where early
wrong commits literally contaminate later steps: each wrong commit
shrinks the correct candidate's score advantage for the rest of the
episode. Policies run interactively on paired latent episodes, so
the comparison is not an artefact of pre-generated scores.

Ask loss model: unresolved-wrong, as Gate (see loss table below). Unified table: docs/reliability.md.
"""

import operator
import random
import warnings
from dataclasses import dataclass, field

from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.gate import (
    _as_finite_float,
    _as_list,
    _ask_loss,
    _bootstrap_mean_ci_from_units,
    _confidence_and_choice,
    _correctness,
    _normalise_gold,
    _validate_cost_ratio,
    _validate_n_boot,
    _validate_reliability,
    _validate_score_type,
    _validate_signal,
    _validate_top_k,
    _validate_unit_interval,
    check_scores,
    confidence,
)


@dataclass
class Step:
    """One episode step: candidate scores, gold (index/"wrong"/None), labels."""
    scores: list
    gold: object = None        # correct index, "wrong", or None
    labels: list = None


@dataclass
class Episode:
    """A sequence of Steps forming one multi-step episode."""
    steps: list                # list[Step]
    episode_id: object = None


def make_episode(step_scores, golds=None, labels=None, episode_id=None):
    """Build an Episode from per-step score lists (+ gold per step).

    golds, if given, must align with step_scores; each gold is
    validated against that step's candidate count (None/NaN =
    unknown, "wrong" = known-wrong). labels, if given, is the
    shared candidate-label list applied to every step. An episode
    with no steps is an error.
    """
    step_scores = [list(scores) for scores in step_scores]
    if not step_scores:
        raise ValueError("an episode needs at least one step")
    golds = list(golds) if golds is not None else [None] * len(step_scores)
    if len(golds) != len(step_scores):
        raise ValueError("golds must align with step_scores "
                         "(%d golds, %d steps)"
                         % (len(golds), len(step_scores)))
    steps = []
    for scores, gold in zip(step_scores, golds):
        values = _as_list(scores)
        steps.append(Step(values, _normalise_gold(gold, len(values)),
                          list(labels) if labels is not None else None))
    return Episode(steps, episode_id)


def _validate_episodes(episodes, what="episodes"):
    """Episodes must be Episode objects (see make_episode).

    A list of (scores, gold) tuples is the natural first guess;
    without this check it died as AttributeError: 'list' object
    has no attribute 'steps', which teaches nothing.
    """
    if episodes is None or isinstance(episodes, (str, bytes)):
        raise TypeError(
            "%s must be a list of Episode objects; build each "
            "one with make_episode(step_scores, golds), e.g. "
            "make_episode([[2.0, 0.1], [0.2, 0.9]], golds=[0, 1])"
            % what)
    episodes = list(episodes)
    for i, ep in enumerate(episodes):
        steps = getattr(ep, "steps", None)
        if steps is None or not all(
                hasattr(step, "scores") for step in steps):
            raise TypeError(
                "%s[%d] is a %s, not an Episode; build episodes "
                "with make_episode(step_scores, golds), e.g. "
                "make_episode([[2.0, 0.1], [0.2, 0.9]], "
                "golds=[0, 1])" % (what, i, type(ep).__name__))
        if not steps:
            raise ValueError(
                "%s[%d] has no steps; an episode needs at "
                "least one step" % (what, i))
    return episodes


def _weight(remaining, propagation):
    return 1.0 + propagation * remaining


DAMAGE_ESTIMATORS = ("adjusted_cumulative", "next_step")

# Prerequisite for using the damage term at all (narrowed
# 2026-12-30): step-weighted mean measured damage over known
# buckets with steps remaining must reach this. Below it the
# term reweights buckets by <25% on associational estimates
# with no demonstrated real-data value (MuSiQue point-hurt,
# HotpotQA near zero), so decide_step/threshold refuse the
# "estimated" policy and error-only is the recommendation.
# evaluate_sequential still reports every policy: comparing
# arms on labelled data is how the term could earn its way
# back, and that comparison is explicit, not a default.
DAMAGE_PREREQUISITE = 0.25


def _validate_damage_estimator(value):
    if value not in DAMAGE_ESTIMATORS:
        raise ValueError("damage_estimator must be one of %s, got %r"
                         % (DAMAGE_ESTIMATORS, value))
    return value


def _excess_wrong(rows):
    """rows: (this_wrong, downstream_wrong). Excess downstream
    wrong probability after a wrong commit versus a correct one,
    unfloored; None if either conditional group is empty."""
    n_wrong = n_correct = down_wrong = down_correct = 0
    for wrong, down in rows:
        if wrong:
            n_wrong += 1
            down_wrong += down
        else:
            n_correct += 1
            down_correct += down
    if not n_wrong or not n_correct:
        return None
    return down_wrong / n_wrong - down_correct / n_correct


def _adjusted_excess_wrong(rows):
    """Difficulty-adjusted excess wrong probability, or None.

    rows: (this_wrong, downstream_wrong, proxy). Pairs are split
    into rank quintiles of the proxy; each stratum's excess is
    weighted by its share of the pairs in usable strata (a
    stratum with an empty conditional group is unusable).
    Returns None -- the caller falls back to the unadjusted
    difference -- with fewer than 100 pairs, no usable stratum,
    or usable strata covering under half the pairs.
    """
    n = len(rows)
    if n < 100:
        return None
    order = sorted(range(n), key=lambda i: rows[i][2])
    strata = [[] for _ in range(5)]
    for rank, i in enumerate(order):
        strata[min(4, rank * 5 // n)].append(rows[i])
    usable = []
    covered = 0
    for stratum in strata:
        diff = _excess_wrong([(wrong, down)
                               for wrong, down, _ in stratum])
        if diff is not None:
            usable.append((diff, len(stratum)))
            covered += len(stratum)
    if not usable or covered < 0.5 * n:
        return None
    return sum(diff * k for diff, k in usable) / covered


class SequentialGate:
    """Budget-allocated thresholds across episode steps.

    fit() on calibration episodes with an ask_budget (asks per step,
    e.g. 0.15). The independent, allocated and estimated policies
    are all fitted to the same budget on calibration; achieved
    calibration ask rates are in fit_info and achieved test ask
    rates in evaluate_sequential(), because ties at the budget
    quantile can undershoot the budget and test rates drift --
    the comparison is at approximately matched ask rate, and the
    achieved rates are the evidence. Changing signal, cost_ratio,
    propagation, answer_reliability, score_type, top_k or
    damage_estimator after fit() invalidates the fitted thresholds.

    damage_estimator picks what the estimated policy's damage
    term means (see the module docstring for both definitions):
    "adjusted_cumulative" (default) is cumulative excess
    downstream wrongs, difficulty-adjusted per lag, floored at 0
    and capped at steps remaining -- it can exceed 1, because it
    counts excess wrong steps rather than a probability.
    "next_step" is the legacy estimator: the unadjusted excess
    probability that the next step is wrong, floored at 0.
    Either way damage is associational, not causal.

    After fit(), the estimated policy's ingredients are exposed for
    inspection, keyed by steps remaining: estimated_weights,
    estimated_error_rates, estimated_damage,
    estimated_damage_known (False where damage could not be
    estimated and was set to 0: the last step, or a bucket whose
    lag-1 difference has an empty conditional group -- under
    "adjusted_cumulative" such a bucket gets 0 even if a later
    lag alone could be estimated, and unusable later lags in a
    known bucket contribute 0 to the sum), estimated_step_counts
    and estimated_thresholds; the err-only ablation's
    estimated_error_weights / estimated_error_thresholds are
    exposed the same way. Weights come only from the calibration
    episodes passed to fit().

    No silent prices (breaking change): cost_ratio and
    answer_reliability have no defaults -- a reliability of 1.0
    (asking always resolves the step) is a price-like
    assumption, not a fact. Pass both explicitly, or pass
    illustrative_prices=True to use the labelled illustrative
    cost_ratio=20 / answer_reliability=1.0; assumed values are
    recorded on self.prices_assumed / self.illustrative_prices
    and labelled in fit_info and evaluate_sequential() /
    compare_policies_simulated() results, which also echo the
    answer_reliability in force either way. (decide_step
    returns the action string only; read the reliability and
    label off the gate / fit_info.)
    """

    _INVALIDATING = ("signal", "cost_ratio", "propagation",
                     "answer_reliability", "score_type", "top_k",
                     "damage_estimator")

    def __init__(self, signal="margin", cost_ratio=None,
                 propagation=0.5, answer_reliability=None,
                 score_type="logits", top_k=None,
                 damage_estimator="adjusted_cumulative",
                 illustrative_prices=False):
        prices, assumed = _resolve_prices(
            {"cost_ratio": (cost_ratio, 20.0),
             "answer_reliability": (answer_reliability, 1.0)},
            illustrative_prices=illustrative_prices,
            door="SequentialGate")
        self.ask_budget = None
        self.independent_threshold = None
        self.allocated_thresholds = {}   # steps_remaining -> threshold
        self.estimated_thresholds = {}   # steps_remaining -> threshold
        self.estimated_error_thresholds = {}
        self.estimated_error_weights = {}
        self.estimated_weights = {}      # steps_remaining -> weight
        self.estimated_error_rates = {}  # steps_remaining -> error rate
        self.estimated_damage = {}       # steps_remaining -> damage
        self.estimated_damage_known = {}  # steps_remaining -> bool
        self.estimated_step_counts = {}  # steps_remaining -> known steps
        self.fit_info = {}
        self.warnings = []
        self.signal = signal
        self.cost_ratio = prices["cost_ratio"]
        self.propagation = propagation
        self.answer_reliability = prices["answer_reliability"]
        self.score_type = score_type
        self.top_k = top_k
        self.damage_estimator = damage_estimator
        self.prices_assumed = assumed
        self.illustrative_prices = bool(assumed)
        self._illustrative_opt_in = bool(illustrative_prices)

    def __setattr__(self, name, value):
        if name in self._INVALIDATING:
            if name == "signal":
                value = _validate_signal(value)
            elif name == "cost_ratio":
                value = _validate_cost_ratio(value)
            elif name == "propagation":
                value = _as_finite_float(value, "propagation")
                if value < 0:
                    raise ValueError("propagation must be >= 0")
            elif name == "answer_reliability":
                value = _validate_reliability(value)
            elif name == "score_type":
                value = _validate_score_type(value)
            elif name == "top_k":
                value = _validate_top_k(value)
            elif name == "damage_estimator":
                value = _validate_damage_estimator(value)
            sentinel = object()
            old = self.__dict__.get(name, sentinel)
            super().__setattr__(name, value)
            if (old is not sentinel and old != value
                    and self.ask_budget is not None):
                self._clear_fitted()
            assumed = self.__dict__.get("prices_assumed")
            if assumed and name in assumed:
                # Explicit assignment declares that price; it is
                # no longer an assumed illustrative one.
                assumed = dict(assumed)
                del assumed[name]
                super().__setattr__("prices_assumed", assumed)
                super().__setattr__("illustrative_prices",
                                    bool(assumed))
        else:
            super().__setattr__(name, value)

    def _clear_fitted(self):
        self.ask_budget = None
        self.independent_threshold = None
        self.allocated_thresholds = {}
        self.estimated_thresholds = {}
        self.estimated_error_thresholds = {}
        self.estimated_error_weights = {}
        self.estimated_weights = {}
        self.estimated_error_rates = {}
        self.estimated_damage = {}
        self.estimated_damage_known = {}
        self.estimated_step_counts = {}
        self.fit_info = {}

    # -- internals -------------------------------------------------------

    def _episode_facts(self, episodes):
        """Per episode, [(confidence, correct-or-None)] per step.

        Only the gate's own signal is computed
        (_confidence_and_choice, numerics identical to
        signals()), not margin+top1+entropy for every step;
        fit() shares one pass between _step_rows and
        _estimate_weights instead of computing signals twice.
        """
        facts = []
        for ep in episodes:
            ep_facts = []
            for step in ep.steps:
                values = _as_list(step.scores)
                conf, choice = _confidence_and_choice(
                    values, self.signal, self.score_type)
                gold = _normalise_gold(step.gold, len(values))
                ep_facts.append(
                    (conf, _correctness(choice, gold)))
            facts.append(ep_facts)
        return facts

    def _step_rows(self, episodes, facts=None):
        """(confidence, correct, remaining) for every known-gold step."""
        if facts is None:
            facts = self._episode_facts(episodes)
        rows = []
        for ep_facts in facts:
            total = len(ep_facts)
            for t, (conf, correct) in enumerate(ep_facts):
                if correct is None:
                    continue
                rows.append((conf, correct, total - 1 - t))
        if not rows:
            raise ValueError("no steps with known gold")
        return rows

    def _ask_rate(self, rows, threshold_of):
        asked = sum(1 for conf, _, rem in rows
                    if conf < threshold_of(rem))
        return asked / len(rows)

    def _fit_at_budget(self, rows, ask_budget, weight_of=None):
        """Thresholds meeting the ask budget on calibration.

        Independent (weight_of=None): one threshold at the budget
        quantile of confidence. Weighted (allocated / estimated):
        confidence is divided by the bucket weight for its steps
        remaining and the budget quantile is taken on that adjusted
        score, so a heavier bucket asks at a higher raw confidence.
        One parameter, budget met on calibration up to ties, no
        per-bucket overfitting. Ties caveat: when the budget
        boundary falls inside a group of equal (adjusted)
        confidences, that whole group commits, so the achieved
        calibration ask rate can undershoot the budget; fit_info
        reports the achieved rates.

        (An earlier Lagrangian version -- per-bucket thresholds from
        a common shadow price -- could not hit the budget: empirical
        marginal benefit is non-monotone, so some ask rates are
        unreachable at any shadow price. The quantile form meets
        the budget up to ties, which matched-rate comparison needs.)
        """
        if weight_of is not None:
            adjusted = sorted(
                conf / weight_of(rem) for conf, _, rem in rows)
        else:
            adjusted = sorted(conf for conf, _, _ in rows)
        n = len(adjusted)
        k = int(round(ask_budget * n))   # number of asks allowed
        if k <= 0:
            base = adjusted[0] - 1e-9
        elif k >= n:
            base = float("inf")
        else:
            base = (adjusted[k - 1] + adjusted[k]) / 2.0
        if weight_of is not None:
            thresholds = {
                rem: base * weight_of(rem)
                for rem in set(r for _, _, r in rows)}
            rate = self._ask_rate(rows, lambda rem: thresholds[rem])
        else:
            thresholds = {0: base}
            rate = self._ask_rate(rows, lambda rem: base)
        return thresholds, rate

    def _estimate_weights(self, episodes, facts=None):
        """Estimated bucket weights from calibration episodes only.

        Per steps-remaining bucket: error_rate is the share of
        known-gold steps whose top pick is wrong, and
        weight = error_rate * (1 + damage). Damage follows
        self.damage_estimator, over calibration steps with known
        gold here and known gold at the downstream lag:

        "adjusted_cumulative" (default): for each lag
        1..remaining, the excess probability that the step at
        that lag is wrong after a wrong commit here versus after
        a correct one, difficulty-adjusted by rank-quintile
        strata of the proxy (mean confidence of earlier steps;
        this step's confidence at the first step) when the lag
        has at least 100 usable pairs and usable strata cover at
        least half of them, else the lag's unadjusted difference.
        Damage is the sum over lags -- cumulative excess
        downstream wrongs -- floored at 0 and capped at
        remaining, so it can exceed 1. A lag whose difference
        cannot be formed (one conditional group empty)
        contributes 0 to the sum.

        "next_step" (legacy): only the lag-1 difference,
        unadjusted, floored at 0.

        Damage is 0 with known=False when it cannot be estimated:
        the last step (remaining=0, nothing downstream), or a
        bucket whose lag-1 difference cannot be formed (no usable
        lag-1 pairs, e.g. next-step gold missing, or this step
        never wrong / never correct among them). Under
        "adjusted_cumulative" that rule applies even if a later
        lag alone could be estimated; in a known bucket, unusable
        later lags contribute 0. A zero error rate would give
        weight 0 and an undefined adjusted confidence, so that
        bucket's weight is floored to half an error,
        0.5 / n_bucket. Damage is associational, not causal.
        Cost: O(steps^2) pairs per calibration episode worst
        case (every step against every later step).
        """
        counts = {}    # remaining -> [known, wrong]
        pairs = {}     # remaining -> [(wrong, [wrong at lag or
                       #               None], proxy)]
        if facts is None:
            facts = self._episode_facts(episodes)
        for ep_facts in facts:
            total = len(ep_facts)
            confs = [conf for conf, _ in ep_facts]
            corrects = [correct for _, correct in ep_facts]
            # Prefix sums: the difficulty proxy is the mean of
            # earlier confidences; summing confs[:t] per step
            # made long episodes quadratic in episode length.
            prefix = [0.0]
            for conf in confs:
                prefix.append(prefix[-1] + conf)
            for t, correct in enumerate(corrects):
                if correct is None:
                    continue
                remaining = total - 1 - t
                bucket = counts.setdefault(remaining, [0, 0])
                bucket[0] += 1
                bucket[1] += 0 if correct else 1
                if remaining == 0:
                    continue
                downstream = [
                    None if corrects[t + lag] is None
                    else not corrects[t + lag]
                    for lag in range(1, remaining + 1)]
                # Difficulty proxy, pre-treatment w.r.t. step t:
                # earlier steps' mean confidence, or this step's
                # own confidence when there are no earlier steps.
                proxy = (confs[t] if t == 0
                         else prefix[t] / t)
                pairs.setdefault(remaining, []).append(
                    (not correct, downstream, proxy))
        error_rates, damage, damage_known, weights, step_counts = \
            {}, {}, {}, {}, {}
        for remaining in sorted(counts):
            n_known, n_wrong = counts[remaining]
            err = n_wrong / n_known
            dmg, known = 0.0, False
            if remaining > 0:
                bucket_pairs = pairs.get(remaining, [])
                lag_rows = [
                    [(wrong, down[lag], proxy)
                     for wrong, down, proxy in bucket_pairs
                     if down[lag] is not None]
                    for lag in range(remaining)]
                first = _excess_wrong(
                    [(wrong, down)
                     for wrong, down, _ in lag_rows[0]])
                if first is not None:
                    known = True
                    if self.damage_estimator == "next_step":
                        dmg = max(0.0, first)
                    else:
                        total_damage = 0.0
                        for lag, rows in enumerate(lag_rows):
                            diff = first if lag == 0 else \
                                _excess_wrong(
                                    [(wrong, down)
                                     for wrong, down, _ in rows])
                            if diff is None:
                                continue
                            adjusted = _adjusted_excess_wrong(rows)
                            total_damage += (diff if adjusted is None
                                             else adjusted)
                        dmg = min(float(remaining),
                                  max(0.0, total_damage))
            weight = err * (1.0 + dmg)
            if weight <= 0.0:
                weight = 0.5 / n_known
            error_rates[remaining] = err
            damage[remaining] = dmg
            damage_known[remaining] = known
            weights[remaining] = weight
            step_counts[remaining] = n_known
        return weights, error_rates, damage, damage_known, step_counts


    # -- fitting ----------------------------------------------------------

    def fit(self, episodes, ask_budget=0.15, top_k=None):
        """Fit all policies to ask_budget on calibration episodes.

        episodes: list of Episode, built with
        make_episode(step_scores, golds) -- one score list and
        one gold index per step.

        Refit clears previous thresholds/weights first; a failed
        fit leaves the gate unfitted. Score sanity warnings
        (including the top-k truncation warning when top_k is set)
        are collected in self.warnings and issued as UserWarnings.
        """
        self._clear_fitted()
        self.warnings = []
        if top_k is not None:
            self.top_k = top_k
        ask_budget = _validate_unit_interval(ask_budget, "ask_budget")
        episodes = _validate_episodes(episodes,
                                      "calibration episodes")
        if not episodes:
            raise ValueError("need at least one calibration episode")
        facts = self._episode_facts(episodes)
        rows = self._step_rows(episodes, facts)
        step_cases = [step.scores for ep in episodes
                      for step in ep.steps]
        step_gold = [step.gold for ep in episodes
                     for step in ep.steps]
        self.warnings = check_scores(step_cases, step_gold,
                                     self.score_type, self.signal,
                                     top_k=self.top_k)
        for note in self.warnings:
            warnings.warn(note["message"], UserWarning, stacklevel=2)
        self.ask_budget = float(ask_budget)

        ind, ind_rate = self._fit_at_budget(rows, ask_budget)
        self.independent_threshold = ind[0]

        alloc, alloc_rate = self._fit_at_budget(
            rows, ask_budget,
            weight_of=lambda rem: _weight(rem, self.propagation))
        self.allocated_thresholds = alloc

        (self.estimated_weights, self.estimated_error_rates,
         self.estimated_damage, self.estimated_damage_known,
         self.estimated_step_counts) = self._estimate_weights(
            episodes, facts)
        est, est_rate = self._fit_at_budget(
            rows, ask_budget,
            weight_of=lambda rem: self.estimated_weights[rem])
        self.estimated_thresholds = est

        self.estimated_error_weights = {
            rem: (err if err > 0 else
                  0.5 / self.estimated_step_counts[rem])
            for rem, err in self.estimated_error_rates.items()}
        err_thr, err_rate = self._fit_at_budget(
            rows, ask_budget,
            weight_of=lambda rem:
                self.estimated_error_weights[rem])
        self.estimated_error_thresholds = err_thr

        known = [(rem, self.estimated_damage[rem],
                  self.estimated_step_counts[rem])
                 for rem in self.estimated_damage
                 if rem > 0 and self.estimated_damage_known[rem]]
        measured_damage = (
            sum(d * n for _, d, n in known) / sum(n for _, _, n in known)
            if known else None)
        damage_earned = bool(
            measured_damage is not None
            and measured_damage >= DAMAGE_PREREQUISITE)
        self.fit_info = {
            "measured_damage": measured_damage,
            "damage_prerequisite": DAMAGE_PREREQUISITE,
            "damage_earned": damage_earned,
            "recommended_policy": ("estimated" if damage_earned
                                   else "estimated_error"),
            "n_episodes": len(episodes),
            "n_steps_known": len(rows),
            "ask_budget": self.ask_budget,
            "calibration_ask_rate_independent": ind_rate,
            "calibration_ask_rate_allocated": alloc_rate,
            "calibration_ask_rate_estimated": est_rate,
            "calibration_ask_rate_estimated_error": err_rate,
            "signal": self.signal,
            "score_type": self.score_type,
            "cost_ratio": self.cost_ratio,
            "propagation": self.propagation,
            "answer_reliability": self.answer_reliability,
            "top_k": self.top_k,
            "damage_estimator": self.damage_estimator,
            **_price_label(getattr(self, "prices_assumed", {})),
        }
        return self

    def threshold(self, policy, remaining, allow_weak_damage=False):
        """Confidence threshold for policy at steps-remaining bucket.

        policy="estimated" is the damage-term opt-in: it refuses
        (ValueError) when measured calibration damage is below
        DAMAGE_PREREQUISITE, because there the term has no
        demonstrated value and error-only ("estimated_error",
        the decide_step default) is the recommendation. Pass
        allow_weak_damage=True only to inspect/compare the arm
        knowingly; evaluate_sequential reports it regardless.
        """
        if policy == "never_ask":
            return float("-inf")
        if policy == "independent":
            if self.independent_threshold is None:
                raise RuntimeError("gate is not fitted; call fit() first")
            return self.independent_threshold
        if policy == "estimated" and remaining > 0 \
                and not allow_weak_damage \
                and self.estimated_thresholds \
                and not self.fit_info.get("damage_earned"):
            raise ValueError(
                "damage term not earned on calibration: measured "
                "damage %s vs prerequisite %.2f; use "
                "policy='estimated_error' (the default), or pass "
                "allow_weak_damage=True to inspect the damage arm "
                "knowingly"
                % (("%.3f" % self.fit_info["measured_damage"])
                   if self.fit_info.get("measured_damage") is not None
                   else "unknown (no known bucket)",
                   DAMAGE_PREREQUISITE))
        if policy in ("allocated", "estimated", "estimated_error"):
            thresholds = {
                "allocated": self.allocated_thresholds,
                "estimated": self.estimated_thresholds,
                "estimated_error": self.estimated_error_thresholds,
            }[policy]
            if not thresholds:
                raise RuntimeError("gate is not fitted; call fit() first")
            if remaining in thresholds:
                return thresholds[remaining]
            # Unseen episode length: nearest bucket by remaining.
            nearest = min(thresholds,
                          key=lambda r: abs(r - remaining))
            return thresholds[nearest]
        raise ValueError("unknown policy %r" % (policy,))

    def decide_step(self, scores, remaining,
                    policy="estimated_error",
                    allow_weak_damage=False):
        """'commit' or 'ask' for one step with `remaining` steps after it.

        Returns the action string only -- unlike Gate.decide, which
        returns a Decision object; use threshold(policy, remaining)
        and confidence() if the numbers are needed. The default
        policy is "estimated_error" (error-rate weights only,
        narrowed 2026-12-30): error-rate weighting carried the
        HotpotQA win and the damage term has no demonstrated
        real-data value, so policy="estimated" is an opt-in that
        refuses unless measured calibration damage clears
        DAMAGE_PREREQUISITE (allow_weak_damage=True overrides
        knowingly). fit_info["recommended_policy"] says which
        your calibration earned. Position allocation can still
        win where damage compounds by position (the bundled
        simulator). See docs/sequential.md.
        remaining must be a non-negative integer.
        """
        if isinstance(remaining, bool) \
                or type(remaining).__name__ == "bool_":
            raise ValueError("remaining must be a non-negative integer")
        try:
            remaining = operator.index(remaining)
        except TypeError:
            raise ValueError("remaining must be a non-negative integer")
        if remaining < 0:
            raise ValueError("remaining must be a non-negative integer")
        conf = confidence(scores, self.signal, self.score_type)
        return "commit" if conf >= self.threshold(
            policy, remaining,
            allow_weak_damage=allow_weak_damage) else "ask"

def _episode_losses(gate, episodes, ask_budget):
    """Per-episode loss/asks/wrong-commits under each policy.

    Oracle asks are allocated globally across the test set: a cap
    of round(ask_budget * total known-gold steps) asks, spent on
    wrong steps with the most steps remaining first. It is a cap,
    not a matched rate -- with fewer wrong steps than the cap it
    asks less than the budget (achieved rates are reported by
    evaluate_sequential).
    """
    ask = _ask_loss(gate.cost_ratio, gate.answer_reliability)
    policies = ("never_ask", "independent", "allocated",
                "estimated", "estimated_error", "oracle")
    # First pass: per-episode step info, so the oracle cap can be
    # allocated across episodes rather than rounded per episode
    # (per-episode rounding at budget 0.15 on 2-step episodes
    # would give the oracle zero asks -- not a bound at all).
    episodes_info = []
    for ep in episodes:
        total = len(ep.steps)
        step_info = []
        for t, step in enumerate(ep.steps):
            values = _as_list(step.scores)
            conf, choice = _confidence_and_choice(
                values, gate.signal, gate.score_type)
            gold = _normalise_gold(step.gold, len(values))
            correct = _correctness(choice, gold)
            if correct is None:
                continue
            step_info.append((conf, correct, total - 1 - t))
        if step_info:
            episodes_info.append(step_info)
    total_steps = sum(len(info) for info in episodes_info)
    oracle_cap = int(round(ask_budget * total_steps))
    wrong_steps = sorted(
        ((ep_i, i) for ep_i, info in enumerate(episodes_info)
         for i, (_, ok, _) in enumerate(info) if not ok),
        key=lambda pair: -episodes_info[pair[0]][pair[1]][2])
    oracle_asks = {ep_i: set() for ep_i in range(len(episodes_info))}
    for ep_i, i in wrong_steps[:oracle_cap]:
        oracle_asks[ep_i].add(i)

    # One pass over steps for all policies (was one pass per
    # policy), with thresholds cached per (policy, remaining):
    # gate.threshold() rebuilds a dict and, for unseen buckets,
    # scans for the nearest bucket on every call.
    threshold_cache = {}

    def threshold_of(policy, remaining):
        key = (policy, remaining)
        if key not in threshold_cache:
            threshold_cache[key] = gate.threshold(
                policy, remaining, allow_weak_damage=True)
        return threshold_cache[key]

    out = {p: [] for p in policies}
    for ep_i, step_info in enumerate(episodes_info):
        agg = {p: [0.0, 0, 0] for p in policies}
        oracle_set = oracle_asks[ep_i]
        for i, (conf, correct, remaining) in enumerate(step_info):
            wrong_cost = (0.0 if correct else gate.cost_ratio
                          * _weight(remaining, gate.propagation))
            for policy in policies:
                asked = (i in oracle_set if policy == "oracle"
                         else conf < threshold_of(policy, remaining))
                entry = agg[policy]
                if asked:
                    entry[1] += 1
                    entry[0] += ask
                elif not correct:
                    entry[2] += 1
                    entry[0] += wrong_cost
        for policy in policies:
            loss, asks, wrong = agg[policy]
            out[policy].append({
                "loss": loss, "asks": asks, "wrong_commits": wrong,
                "n_steps": len(step_info),
            })
    return out


def _bootstrap_diff_ci(diffs, n_boot, seed):
    """Percentile CI for a mean episode-loss difference.

    Shared aggregated bootstrap (_bootstrap_mean_ci_from_units):
    at >= 2000 episodes with few distinct diff values, resamples
    are multinomial type counts instead of n_episodes index
    draws per replicate -- evaluate_sequential runs ten of
    these, and the naive form was 22x the rest of the
    evaluation at 10k steps. Same bootstrap distribution;
    seeded endpoints at large n differ from the naive version
    within Monte Carlo error. Below 2000 episodes the helper
    draws all resamples in one choices() call, which consumes
    the identical random sequence as per-replicate choices(),
    so seeded intervals there are unchanged.
    """
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0 or not diffs:
        return None
    return _bootstrap_mean_ci_from_units(
        list(diffs), [1] * len(diffs), n_boot, seed)


def evaluate_sequential(gate, episodes, n_boot=1000, seed=0):
    """Episode-level policy comparison on held-out episodes.

    Primary estimands (per episode, negative is good):
      delta_vs_never[policy]  loss(policy) - loss(never_ask)
      allocated_vs_independent  loss(allocated) - loss(independent)
      estimated_vs_independent  loss(estimated) - loss(independent)
      estimated_vs_allocated    loss(estimated) - loss(allocated)
      estimated_vs_estimated_error
                                loss(estimated) -
                                loss(estimated_error): what the
                                (1 + damage) factor alone buys
    at the ask budget the gate was fitted with; achieved ask rates
    are reported per policy (and as achieved_ask_rates) so the
    approximate match can be checked -- ties and shift mean they
    are not exactly the budget, and the oracle is a global cap
    that asks less when few steps are wrong. Intervals are
    cluster bootstrap over whole episodes. n_boot=0 disables
    intervals; negative n_boot is an error.
    """
    if gate.ask_budget is None:
        raise RuntimeError("gate is not fitted; call fit() first")
    n_boot = _validate_n_boot(n_boot)
    episodes = _validate_episodes(episodes, "test episodes")
    if not episodes:
        raise ValueError("need at least one test episode")
    per_policy = _episode_losses(gate, episodes, gate.ask_budget)
    n_ep = len(per_policy["never_ask"])
    if n_ep == 0:
        raise ValueError("no episodes with known-gold steps")
    total_steps = sum(e["n_steps"] for e in per_policy["never_ask"])

    summary = {}
    for policy, rows in per_policy.items():
        summary[policy] = {
            "loss_per_episode": sum(r["loss"] for r in rows) / n_ep,
            "asks_per_episode": sum(r["asks"] for r in rows) / n_ep,
            "ask_rate": sum(r["asks"] for r in rows) / total_steps,
            "wrong_commits_per_episode":
                sum(r["wrong_commits"] for r in rows) / n_ep,
        }

    def diffs(a, b):
        return [x["loss"] - y["loss"]
                for x, y in zip(per_policy[a], per_policy[b])]

    delta_vs_never = {}
    for policy in ("independent", "allocated", "estimated",
                   "estimated_error", "oracle"):
        d = diffs(policy, "never_ask")
        delta_vs_never[policy] = {
            "delta": sum(d) / n_ep,
            "ci": _bootstrap_diff_ci(d, n_boot, seed),
        }

    def paired(a, b, ci_seed):
        d = diffs(a, b)
        return {"delta": sum(d) / n_ep,
                "ci": _bootstrap_diff_ci(d, n_boot, ci_seed)}

    return {
        "n_episodes": n_ep,
        "n_steps": total_steps,
        "ask_budget": gate.ask_budget,
        "achieved_ask_rates": {
            policy: summary[policy]["ask_rate"]
            for policy in summary},
        "oracle_note": ("oracle asks are capped globally at "
                        "round(ask_budget * known-gold steps) and "
                        "spent on wrong steps first; it asks less "
                        "than the budget when fewer steps are "
                        "wrong, so it is a bound, not a "
                        "matched-rate policy"),
        "propagation": gate.propagation,
        "cost_ratio": gate.cost_ratio,
        "answer_reliability": gate.answer_reliability,
        **_price_label(getattr(gate, "prices_assumed", {})),
        "policies": summary,
        "delta_vs_never_ask": delta_vs_never,
        "allocated_vs_independent": paired(
            "allocated", "independent", seed + 1),
        "estimated_vs_independent": paired(
            "estimated", "independent", seed + 2),
        "estimated_vs_allocated": paired(
            "estimated", "allocated", seed + 3),
        "estimated_error_vs_independent": paired(
            "estimated_error", "independent", seed + 4),
        "estimated_vs_estimated_error": paired(
            "estimated", "estimated_error", seed + 5),
    }


# -- synthetic simulator (labelled synthetic) -----------------------------
#
# Latent episodes: each step has a gold candidate and a base advantage
# for it. Scores are gold advantage + noise. Contamination: every
# wrong commit shrinks the gold advantage of all later steps by
# `contamination`, so early errors literally compound. Policies run
# interactively; paired policies see identical latent draws (common
# random numbers), differing only through their own decisions.

@dataclass
class _LatentStep:
    gold: int
    advantage: float
    noise: list


@dataclass
class _LatentEpisode:
    steps: list = field(default_factory=list)


def make_latent_episodes(n_episodes, n_steps=5, n_candidates=4,
                         seed=0, difficulty=1.0):
    """Synthetic latent episodes. difficulty scales the gold advantage:
    higher difficulty = smaller advantage = more errors.
    n_episodes, n_steps must be >= 1, n_candidates >= 2, difficulty
    finite and positive; empty simulations are errors, not empty
    results."""
    for name, value, minimum in (("n_episodes", n_episodes, 1),
                                 ("n_steps", n_steps, 1),
                                 ("n_candidates", n_candidates, 2)):
        if isinstance(value, bool) or type(value).__name__ == "bool_":
            raise ValueError("%s must be an integer >= %d"
                             % (name, minimum))
        try:
            value = operator.index(value)
        except TypeError:
            raise ValueError("%s must be an integer >= %d"
                             % (name, minimum))
        if value < minimum:
            raise ValueError("%s must be an integer >= %d, got %d"
                             % (name, minimum, value))
        if name == "n_episodes":
            n_episodes = value
        elif name == "n_steps":
            n_steps = value
        else:
            n_candidates = value
    difficulty = _as_finite_float(difficulty, "difficulty")
    if difficulty <= 0:
        raise ValueError("difficulty must be positive")
    rng = random.Random(seed)
    episodes = []
    for _ in range(n_episodes):
        steps = []
        for _ in range(n_steps):
            gold = rng.randrange(n_candidates)
            # Advantage varies by step: some steps are clear, some torn.
            advantage = rng.gauss(1.6, 1.1) / difficulty
            noise = [rng.gauss(0, 1) for _ in range(n_candidates)]
            steps.append(_LatentStep(gold, advantage, noise))
        episodes.append(_LatentEpisode(steps))
    return episodes


def _scores_for(step, contamination_level, contamination):
    scores = list(step.noise)
    scores[step.gold] += step.advantage - contamination * contamination_level
    return scores


def latent_to_episodes(latent, contamination=0.6):
    """Logged episodes as an always-commit system would record them:
    scores at each step reflect contamination from earlier wrong top
    picks. This is calibration material, not policy evaluation."""
    latent = list(latent)
    if not latent:
        raise ValueError("latent must contain at least one episode")
    contamination = _as_finite_float(contamination, "contamination")
    episodes = []
    for i, ep in enumerate(latent):
        level = 0
        steps = []
        for step in ep.steps:
            scores = _scores_for(step, level, contamination)
            choice = max(range(len(scores)), key=lambda j: scores[j])
            if choice != step.gold:
                level += 1
            steps.append(Step(scores, step.gold))
        episodes.append(Episode(steps, episode_id=i))
    return episodes


def simulate_policy(gate, latent, policy, contamination=0.6, seed=0):
    """Run one policy interactively over latent episodes.

    Loss: asks cost 1, and with probability 1 - answer_reliability
    the answer does not resolve the case and the wrong-commit cost
    applies anyway (the library's reliability model, realised per
    ask here rather than charged in expectation, and the unresolved
    case contaminates later steps like any wrong commit). Wrong
    commits cost cost_ratio and contaminate later steps. Note the
    propagation weight is *not* also charged here -- compounding
    enters through contamination itself, to avoid double counting.
    The oracle policy asks exactly when the top pick is wrong,
    capped per episode at round(ask_budget * n_steps) asks, so
    its ask rate is only approximately the budget. Returns
    per-episode losses and ask counts.
    """
    if policy not in ("never_ask", "independent", "allocated",
                      "estimated", "estimated_error", "oracle"):
        raise ValueError("unknown policy %r" % (policy,))
    if gate.ask_budget is None and policy != "never_ask":
        raise RuntimeError("gate is not fitted; call fit() first")
    latent = list(latent)
    if not latent:
        raise ValueError("latent must contain at least one episode")
    contamination = _as_finite_float(contamination, "contamination")
    rng = random.Random(seed)
    results = []
    for ep in latent:
        if not ep.steps:
            raise ValueError("latent episode with no steps")
        total = len(ep.steps)
        level = 0
        loss = asks = wrong = 0.0
        for t, step in enumerate(ep.steps):
            scores = _scores_for(step, level, contamination)
            choice = max(range(len(scores)), key=lambda j: scores[j])
            remaining = total - 1 - t
            if policy == "oracle":
                budget_n = int(gate.ask_budget * total + 0.5)
                asked = choice != step.gold and asks < budget_n
            else:
                asked = gate.decide_step(
                    scores, remaining, policy,
                    allow_weak_damage=True) == "ask"
            if asked:
                asks += 1
                loss += 1.0
                resolved = rng.random() < gate.answer_reliability
                if not resolved:
                    # Answer did not resolve; the case ends wrong
                    # and contaminates downstream, matching the
                    # expected-loss model charged elsewhere.
                    wrong += 1
                    loss += gate.cost_ratio
                    level += 1
            elif choice != step.gold:
                wrong += 1
                loss += gate.cost_ratio
                level += 1
        results.append({"loss": loss, "asks": asks,
                        "wrong_commits": wrong, "n_steps": total,
                        "answer_reliability":
                            gate.answer_reliability,
                        **_price_label(getattr(
                            gate, "prices_assumed", {}))})
    return results


def compare_policies_simulated(gate, latent, contamination=0.6,
                               n_boot=1000, seed=0):
    """Paired simulated comparison: same latent episodes, every policy.

    Achieved ask rates are reported per policy; the oracle cap is
    per episode (rounded), so its rate is approximately, not
    exactly, the budget. n_boot=0 disables intervals.
    """
    n_boot = _validate_n_boot(n_boot)
    latent = list(latent)
    if not latent:
        raise ValueError("latent must contain at least one episode")
    policies = ("never_ask", "independent", "allocated",
                "estimated", "estimated_error", "oracle")
    per_policy = {
        p: simulate_policy(gate, latent, p, contamination, seed)
        for p in policies}
    n_ep = len(latent)
    total_steps = sum(r["n_steps"] for r in per_policy["never_ask"])
    summary = {}
    for policy, rows in per_policy.items():
        summary[policy] = {
            "loss_per_episode": sum(r["loss"] for r in rows) / n_ep,
            "asks_per_episode": sum(r["asks"] for r in rows) / n_ep,
            "ask_rate": sum(r["asks"] for r in rows) / total_steps,
            "wrong_commits_per_episode":
                sum(r["wrong_commits"] for r in rows) / n_ep,
        }

    def diff(a, b):
        d = [x["loss"] - y["loss"]
             for x, y in zip(per_policy[a], per_policy[b])]
        return {"delta": sum(d) / n_ep,
                "ci": _bootstrap_diff_ci(d, n_boot, seed)}

    return {
        "synthetic": True,
        **_price_label(getattr(gate, "prices_assumed", {})),
        "n_episodes": n_ep,
        "contamination": contamination,
        "ask_budget": gate.ask_budget,
        "cost_ratio": gate.cost_ratio,
        "answer_reliability": gate.answer_reliability,
        "achieved_ask_rates": {
            policy: summary[policy]["ask_rate"]
            for policy in summary},
        "policies": summary,
        "delta_vs_never_ask": {
            p: diff(p, "never_ask")
            for p in ("independent", "allocated", "estimated",
                      "estimated_error", "oracle")},
        "allocated_vs_independent": diff("allocated", "independent"),
        "estimated_vs_independent": diff("estimated", "independent"),
        "estimated_vs_allocated": diff("estimated", "allocated"),
        "estimated_error_vs_independent": diff(
            "estimated_error", "independent"),
        "estimated_vs_estimated_error": diff(
            "estimated", "estimated_error"),
    }
