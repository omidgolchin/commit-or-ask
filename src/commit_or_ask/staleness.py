"""Stale context: scores computed against a world that may have moved.

Some cases arrive with old context: a cached retrieval result, a
customer record last refreshed months ago, a plan made against
last quarter's prices, a document the model read before the policy
changed. The candidate scores look exactly as confident as fresh
ones -- staleness does not show up in the margin. What the caller
often does know is the age of the context behind each case. This
module lets that age discount the scores before the gate sees
them, ranks cases by staleness for re-verification, and measures
-- where gold labels exist -- whether error actually rises with
age on your system.

The transform is interpolation toward uniform:

    w(age) = 0.5 ** (age / half_life)
    p'(candidate) = w * p(candidate) + (1 - w) / K

At age 0 the case is unchanged; at age = half_life it sits halfway
to uniform; as age grows it approaches uniform (no information).
The top candidate never changes (for w > 0) and the margin scales
exactly by w, so an old case needs a proportionally larger raw
margin to clear the same gate threshold -- which is the point:
age spends the ask budget on old cases first. Output is always
probabilities; gate the transformed cases with
Gate(score_type="probabilities") and triage them with
triage(..., score_type="probabilities").

Deprecated (2026-12-30): age weighting itself --
age_weighted_cases and gated_age_weighted_cases emit
DeprecationWarning. Real time splits showed drift is usually
a level shift between periods, not an age gradient within the
window, and ungated age weighting hurt (AUROC -0.071/-0.008);
the gated variant abstained on every real split. This
module's job is now drift diagnosis and recalibration
scheduling (drift_diagnosis / recalibration_plan /
period_shift_alarm / age_report / stale_triage). The weighting
functions remain callable for reproducing old results, not
as a recommended door.

Revival (2026-12-22): the tools
below start from that finding instead of assuming the gradient.
drift_diagnosis / recalibration_plan compare a labelled recent
window with the calibration period, say whether recalibration
is due, and estimate how much recent labelled data suffices to
refit the threshold (learning curve + analytic floors).
gated_age_weighted_cases applies age weighting only when a
within-window gradient and a permutation-tested matched-ask
benefit are measured on labelled data, and abstains (returns
unweighted cases, reasons named) otherwise.
period_shift_alarm watches the unlabelled margin/score
distribution for period shift; it cannot see a
confident-but-stale level shift whose margins stay flat.

Honest limits, stated once here and repeated on every surface:

- Age is a proxy, not a measurement. Old context is often still
  right, and fresh context can already be wrong. The transform
  prices a suspicion; it does not detect that any particular case
  went stale.
- half_life is caller-chosen, not learned. Nothing here fits it
  to your data, because without age-labelled gold there is
  nothing to fit it to -- and with such gold, age_report's
  per-bin recalibration is usually the better tool. A half-life
  picked because it "felt right" is a threshold with plausible
  deniability; validate it against labelled outcomes by age
  (age_report) or treat results as sensitivity analysis.
- Age units are the caller's. Days, hours, versions since
  refresh, sessions -- the library only ever sees age / half_life,
  so both must be in the same unit, and that unit is yours to
  state wherever you report the numbers.
- Confident-but-stale is undetectable per case without gold. A
  case whose world changed can carry margin 0.99 and be wrong;
  no function here can point at it. Age weighting only makes the
  gate ask more often on old cases as a class, and stale_triage
  ranks old-and-unsure first -- old-and-confident ranks low
  there, by construction. Finding whether staleness actually
  bites, and at what age, needs labelled cases across ages:
  that is age_report.
- Weighting when the world did not move costs asks. If error
  does not rise with age in your system, age weighting spends
  the budget on old-but-fine cases and delta_L gets worse. The
  no-drift control in experiments/staleness-2026-12-22/ prices
  exactly that.
"""

import math
import operator
import random
import warnings

from ._core import _price_label, _resolve_prices
from .gate import (
    Gate,
    KNOWN_WRONG,
    _as_finite_float,
    _as_list,
    _auroc_rows,
    _budget_threshold,
    _normalise_gold,
    _normalise_labels,
    _validate_cost_ratio,
    _validate_score_type,
    _validate_unit_interval,
    fit_temperature,
    signals,
    to_probabilities,
)

ASK_LOSS_MODEL = (
    "perfect-resolution: an ask costs 1 and fully resolves "
    "the case (answer_reliability=1.0); priced delta_L "
    "figures here charge no residual error cost on asks")

_CAVEAT = (
    "age is a proxy for staleness, not a measurement; half_life "
    "is caller-chosen, not learned; a confident-but-stale case "
    "cannot be identified per case without gold")


def _resolve_ratio(cost_ratio, illustrative_prices, door):
    values, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0)},
        illustrative_prices=illustrative_prices, door=door)
    return _validate_cost_ratio(values["cost_ratio"]), assumed


def _assumed_sentence(assumed):
    return ("illustrative prices assumed (%s), not "
            "caller-declared; priced figures use assumed "
            "prices" % ", ".join(
                "%s=%g" % item for item in assumed.items()))


def _validate_half_life(half_life):
    out = _as_finite_float(half_life, "half_life")
    if out <= 0:
        raise ValueError(
            "half_life must be positive (in the same units as "
            "ages), got %r" % (half_life,))
    return out


def _validate_ages(ages, n_cases):
    if isinstance(ages, (str, bytes)):
        raise ValueError(
            "ages must be one age per case (%d ages), not a "
            "single string" % n_cases)
    ages = list(ages)
    if len(ages) != n_cases:
        raise ValueError(
            "ages must align with cases (%d ages, %d cases)"
            % (len(ages), n_cases))
    out = []
    for i, age in enumerate(ages):
        value = _as_finite_float(age, "ages[%d]" % i)
        if value < 0:
            raise ValueError(
                "ages[%d] must be >= 0 (age of the context "
                "behind the case, in the caller's units), got %r"
                % (i, age))
        out.append(value)
    return out


def _validate_cases(cases):
    cases = list(cases)
    if not cases:
        raise ValueError("no cases: cases is empty")
    first = cases[0]
    if isinstance(first, (int, float)) \
            and not isinstance(first, bool):
        raise ValueError(
            "cases must be a list of score lists (one per case), "
            "not a single case's scores; wrap it: [scores]")
    return cases


def decay_weight(age, half_life):
    """Trust weight for a context of this age: 0.5 ** (age/half_life).

    1.0 at age 0, 0.5 at age = half_life, approaching 0 as age
    grows. Age and half_life share the caller's units. This is
    the w in age_weighted_cases; exposed so callers can log or
    threshold the weight itself.
    """
    half_life = _validate_half_life(half_life)
    age = _as_finite_float(age, "age")
    if age < 0:
        raise ValueError("age must be >= 0, got %r" % (age,))
    return 0.5 ** (age / half_life)


def _age_weighted_cases_impl(cases, ages, half_life,
                             score_type="probabilities"):
    """Discount each case's scores toward uniform by context age.

    For a case with K candidates, probabilities p and age a:

        w = 0.5 ** (a / half_life)
        p'(candidate) = w * p(candidate) + (1 - w) / K

    score_type says what the input scores are ("probabilities",
    "logits" or "scores", as in Gate); they are turned into
    probabilities first (softmax for logits; for generic "scores"
    softmax is a normalisation convenience, not a calibration).
    The output is always a list of probability lists, in the
    original candidate order, so gold indices and labels carry
    over unchanged and the transformed cases feed Gate /
    evaluate / triage with score_type="probabilities".

    Properties worth knowing: the top candidate is preserved
    while w > 0; margin and top1-minus-uniform scale exactly by
    w; entropy rises toward maximum. At extreme ages w underflows
    to 0 and the case becomes exactly uniform -- every candidate
    tied, choice decided by index order -- which is the honest
    limit of "this context says nothing", but it also destroys
    the ranking among candidates; a warning is issued when any
    weight falls below 1e-12 (age beyond ~40 half-lives).

    ages: age of the context behind each case, caller's units,
    >= 0. half_life: age at which trust halves, same units,
    caller-chosen and not learned -- see the module docstring.
    Fit the gate on transformed calibration cases (with their
    ages) and transform live cases the same way. Transforming
    only the live side (fresh calibration, stale deployment)
    breaks the threshold's margin scale: shrunk live margins
    clear a fresh-fitted cut far less often, so the ask rate
    inflates well past any fitted budget -- in validation
    (experiments/staleness-2026-12-22/) a 10% budget door asked
    on 70% of stale cases. That may be the intent (ask much
    more when context is old), but price the ask volume before
    deploying it, and never read the resulting delta_L as a
    budget-door improvement: it is mostly "asking more".
    """
    _validate_score_type(score_type)
    half_life = _validate_half_life(half_life)
    cases = _validate_cases(cases)
    ages = _validate_ages(ages, len(cases))
    out = []
    collapsed = 0
    for scores, age in zip(cases, ages):
        probs = to_probabilities(scores, score_type)
        w = 0.5 ** (age / half_life)
        if w < 1e-12:
            collapsed += 1
        uniform = (1.0 - w) / len(probs)
        out.append([w * p + uniform for p in probs])
    if collapsed:
        warnings.warn(
            "%d case(s) have decay weight below 1e-12 (age "
            "beyond ~40 half-lives) and are effectively uniform: "
            "their candidate ranking is destroyed, not just "
            "discounted. Cap ages, raise half_life, or drop "
            "context that old instead of gating on it."
            % collapsed, UserWarning, stacklevel=2)
    return out


def age_weighted_cases(cases, ages, half_life,
                       score_type="probabilities"):
    """DEPRECATED (2026-12-30): age weighting hurt on real time
    splits; use drift_diagnosis / recalibration_plan instead.
    Kept callable to reproduce old results."""
    warnings.warn(
        "age_weighted_cases is deprecated (2026-12-30): age "
        "weighting hurt on real time splits (drift is usually "
        "a level shift, not an age gradient). Use "
        "drift_diagnosis/recalibration_plan; this remains only "
        "to reproduce old results.",
        DeprecationWarning, stacklevel=2)
    return _age_weighted_cases_impl(cases, ages, half_life,
                                    score_type=score_type)


def _validate_limit(limit):
    if limit is None:
        return None
    if isinstance(limit, bool) or type(limit).__name__ == "bool_":
        raise ValueError("limit must be a non-negative integer "
                         "or None")
    try:
        out = operator.index(limit)
    except TypeError:
        as_float = _as_finite_float(limit, "limit")
        if as_float != int(as_float):
            raise ValueError("limit must be a non-negative "
                             "integer or None")
        out = int(as_float)
    if out < 0:
        raise ValueError("limit must be >= 0, got %d" % out)
    return out


def stale_triage(cases, ages, half_life, labels=None, limit=None,
                 score_type="probabilities", case_ids=None):
    """Rank cases for re-verification: staleness x uncertainty.

        staleness   = 1 - 0.5 ** (age / half_life)   in [0, 1)
        uncertainty = 1 - margin                     in [0, 1]
        stale_priority = staleness * uncertainty

    Margin is the probability margin (inputs are turned into
    probabilities per score_type first). Old-and-unsure ranks
    first: those are the cases where refreshing the context or
    asking a human is most likely to change the answer. Rows
    carry every component (age, half_lives, decay_weight,
    staleness, margin, top1, entropy, uncertainty,
    age_weighted_margin, top-two question) so the ranking can be
    re-sorted or audited, plus the caveat on every row.

    Read the ranking for what it is. It is a re-verification
    queue, not an error ranking and not a gate: no gold is used
    and no threshold is implied. Fresh-but-uncertain cases rank
    low here by design -- plain triage / the gate already handle
    those. Old-but-confident cases also rank low, because their
    uncertainty is small; if the world moved under a confident
    case, this ranking will not surface it (nothing per-case
    can, without gold -- see age_report). What stale_triage buys
    is ordering the refresh/ask workload where age and doubt
    coincide.

    labels: flat shared list or per-case label lists, as
    elsewhere. limit caps the rows returned. ages/half_life as
    in age_weighted_cases.
    """
    _validate_score_type(score_type)
    half_life = _validate_half_life(half_life)
    limit = _validate_limit(limit)
    cases = _validate_cases(cases)
    ages = _validate_ages(ages, len(cases))
    per_case_labels = _normalise_labels(labels, cases)
    if case_ids is not None:
        case_ids = list(case_ids)
        if len(case_ids) != len(cases):
            raise ValueError(
                "case_ids must align with cases (%d vs %d)"
                % (len(case_ids), len(cases)))
    rows = []
    for i, (scores, age) in enumerate(zip(cases, ages)):
        values = _as_list(scores)
        probs = to_probabilities(values, score_type)
        order = sorted(range(len(probs)),
                       key=lambda j: probs[j], reverse=True)
        top, runner = order[0], order[1]
        margin = probs[top] - probs[runner]
        entropy = -sum(p * math.log(p) for p in probs if p > 0) \
            / math.log(len(probs))
        w = 0.5 ** (age / half_life)
        staleness = 1.0 - w
        uncertainty = 1.0 - margin
        case_labels = per_case_labels[i]

        def label_of(j, case_labels=case_labels):
            return case_labels[j] if case_labels is not None else j

        rows.append({
            "index": i,
            "case_id": case_ids[i] if case_ids is not None else None,
            "age": age,
            "half_lives": age / half_life,
            "decay_weight": w,
            "staleness": staleness,
            "choice": top,
            "label": label_of(top),
            "runner_up": runner,
            "runner_up_label": label_of(runner),
            "margin": margin,
            "top1": probs[top],
            "entropy": entropy,
            "uncertainty": uncertainty,
            "stale_priority": staleness * uncertainty,
            "age_weighted_margin": w * margin,
            "question": "%s or %s?" % (
                case_labels[top] if case_labels is not None
                else "candidate %d" % top,
                case_labels[runner] if case_labels is not None
                else "candidate %d" % runner),
            "caveat": ("staleness x uncertainty ranking for "
                       "re-verification; not an error "
                       "probability; " + _CAVEAT),
        })
    rows.sort(key=lambda r: (-r["stale_priority"], -r["age"],
                             r["index"]))
    if limit is not None:
        rows = rows[:limit]
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def _bin_edges(bins, ages):
    """bins int -> equal-width edges over the age range;
    bins sequence -> explicit edges, validated."""
    if isinstance(bins, bool):
        raise ValueError("bins must be a positive integer or a "
                         "sequence of increasing age edges")
    if isinstance(bins, int) or type(bins).__name__ in (
            "int64", "int32"):
        n_bins = operator.index(bins)
        if n_bins < 1:
            raise ValueError("bins must be >= 1, got %d" % n_bins)
        lo, hi = min(ages), max(ages)
        if lo == hi:
            return [lo, hi]
        step = (hi - lo) / n_bins
        return [lo + step * i for i in range(n_bins)] + [hi]
    edges = [_as_finite_float(e, "bins edge") for e in bins]
    if len(edges) < 2:
        raise ValueError(
            "bins as edges needs at least two edges, got %r"
            % (bins,))
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(
            "bins edges must be strictly increasing, got %r"
            % (edges,))
    outside = [a for a in ages if a < edges[0] or a > edges[-1]]
    if outside:
        raise ValueError(
            "%d age(s) fall outside the bins edges [%g, %g] "
            "(e.g. %g); widen the edges so every case is in a "
            "bin -- silently dropping the oldest cases would "
            "hide exactly the staleness being measured"
            % (len(outside), edges[0], edges[-1], outside[0]))
    return edges


def _bin_index(age, edges):
    # [edges[i], edges[i+1]) per bin, last bin inclusive right.
    for i in range(len(edges) - 2):
        if age < edges[i + 1]:
            return i
    return len(edges) - 2


def _recalibration(bin_cases, bin_gold, score_type, cost_ratio,
                   ask_budget, min_gold_per_bin, assumed=None):
    """Per-bin threshold/temperature suggestion, or why not.

    Enough gold means at least min_gold_per_bin known-gold cases
    (index or known-wrong) with both correct and wrong top picks
    present -- a threshold fitted on one class is a degeneracy,
    not a recalibration. Temperature additionally needs
    min_gold_per_bin gold-index cases (known-wrong has no NLL).
    """
    known = [g for g in bin_gold
             if _normalise_gold(g) is not None]
    n_known = len(known)
    base = {**_price_label(assumed or {}),
            "ask_loss_model": ASK_LOSS_MODEL,
            "n_known_gold": n_known,
            "min_gold_per_bin": min_gold_per_bin}
    if n_known < min_gold_per_bin:
        return dict(base,
                    status="insufficient_gold",
                    suggestion=(
                        "insufficient gold in this age bin "
                        "(%d known-gold, need >= %d): do not "
                        "recalibrate on this bin alone -- pool "
                        "adjacent bins, label more cases at this "
                        "age, or keep the global threshold and "
                        "say so" % (n_known, min_gold_per_bin)))
    correct = []
    for scores, g in zip(bin_cases, bin_gold):
        gold = _normalise_gold(g, len(_as_list(scores)))
        if gold is None:
            continue
        sig = signals(scores, score_type)
        correct.append(gold != KNOWN_WRONG
                       and sig["choice"] == gold)
    if all(correct) or not any(correct):
        return dict(base,
                    status="insufficient_gold",
                    suggestion=(
                        "all %d known-gold cases in this age bin "
                        "have the same outcome (%s): a per-bin "
                        "threshold cannot be fitted on one class; "
                        "pool bins or label more cases at this age"
                        % (n_known,
                           "all correct" if all(correct)
                           else "all wrong")))
    notes = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gate = Gate(signal="margin",
                    cost_ratio=None if assumed else cost_ratio,
                    score_type=score_type,
                    # Perfect-resolution ask model, echoed as
                    # ask_loss_model in every priced output.
                    answer_reliability=1.0,
                    illustrative_prices=bool(assumed))
        gate.fit(bin_cases, bin_gold, ask_budget=ask_budget)
    notes.extend(str(w.message) for w in caught)
    priced = gate.threshold_info["cost_ratio=%g" % cost_ratio]
    budget_name = "ask_budget=%g" % ask_budget
    budget = gate.threshold_info[budget_name]

    def threshold_or_none(value):
        return None if value == float("inf") else value

    suggestion = {
        "status": "ok",
        "suggestion": (
            "enough gold to recalibrate this bin: margin "
            "threshold %s at cost_ratio=%g (ask rate %.3f on "
            "this bin), or %s at ask_budget=%g (achieved ask "
            "rate %.3f); fitted and measured on the same bin, "
            "so treat as a starting point and validate "
            "held-out before deploying per-age thresholds"
            % (_fmt_threshold(gate.threshold), cost_ratio,
               priced["ask_rate"],
               _fmt_threshold(gate.named_thresholds[budget_name]),
               ask_budget, budget["ask_rate"]))
            + ("; " + _assumed_sentence(assumed)
               if assumed else ""),
        "threshold_cost_ratio": threshold_or_none(gate.threshold),
        "threshold_always_ask": gate.threshold == float("inf"),
        "ask_rate_at_threshold": priced["ask_rate"],
        "threshold_ask_budget":
            threshold_or_none(gate.named_thresholds[budget_name]),
        "budget_always_ask":
            gate.named_thresholds[budget_name] == float("inf"),
        "ask_rate_at_budget_threshold": budget["ask_rate"],
        "cost_ratio": cost_ratio,
        "ask_budget": ask_budget,
    }
    suggestion.update(base)
    for info in (priced, budget):
        if info.get("degeneracy"):
            suggestion["suggestion"] += "; note: " \
                + info["degeneracy"]
    # Temperature: gold-index cases only. For probabilities the
    # logits are log p (defined up to a constant, which softmax
    # ignores); the fitted T then applies to log-probabilities.
    index_rows = [(scores, _normalise_gold(g, len(_as_list(scores))))
                  for scores, g in zip(bin_cases, bin_gold)]
    index_rows = [(s, g) for s, g in index_rows
                  if g is not None and g != KNOWN_WRONG]
    if len(index_rows) >= min_gold_per_bin:
        if score_type == "probabilities":
            temp_cases = [
                [math.log(max(p, 1e-12))
                 for p in to_probabilities(s, score_type)]
                for s, _ in index_rows]
            scale = "log-probabilities"
        else:
            temp_cases = [list(s) for s, _ in index_rows]
            scale = "raw scores"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = fit_temperature(
                temp_cases, [g for _, g in index_rows])
        notes.extend(str(w.message) for w in caught)
        suggestion["temperature"] = fitted["temperature"]
        suggestion["temperature_scale"] = scale
        suggestion["temperature_n"] = fitted["n"]
        suggestion["suggestion"] += (
            "%s Temperature %.3g on %s (T > 1 softens "
            "overconfident margins at this age)"
            % ("" if suggestion["suggestion"].endswith(".")
               else ".",
               fitted["temperature"], scale))
    else:
        suggestion["temperature"] = None
        suggestion["suggestion"] += (
            "%s Temperature not fitted: only %d gold-index cases "
            "(known-wrong cannot give an NLL), need >= %d"
            % ("" if suggestion["suggestion"].endswith(".")
               else ".", len(index_rows), min_gold_per_bin))
    if notes:
        suggestion["fit_warnings"] = notes
    return suggestion


def _fmt_threshold(value):
    return "inf (always ask)" if value == float("inf") \
        else "%.6g" % value


def age_report(cases, gold, ages, bins=5,
               score_type="probabilities", cost_ratio=None,
               ask_budget=0.10, min_gold_per_bin=100,
               illustrative_prices=False):
    """Error and margin by age bin, with recalibration suggestions.

    The labelled check the rest of this module cannot do without
    gold: does error actually rise with context age on your
    system, and does the margin see it coming? Per bin: n,
    known/unknown/known-wrong gold counts, age range and mean,
    error rate of the top pick, mean margin / top1 / entropy,
    AUROC of margin as an error detector within the bin, and the
    overconfidence gap (mean top1 probability minus accuracy;
    None for score_type="scores", where top1 is not a
    probability). Margin/top1 are in score_type units.

    bins: an integer for that many equal-width bins over the
    observed age range, or an explicit sequence of increasing
    age edges (every age must fall inside; the last bin is
    inclusive on the right). Explicit edges in your age units
    ("0-7d, 7-30d, 30-90d, 90d+") usually read better than
    equal-width bins over a skewed age distribution.

    Recalibration suggestion per bin: with at least
    min_gold_per_bin known-gold cases and both outcomes present,
    a margin threshold fitted on the bin (priced at cost_ratio,
    and at ask_budget) and, with enough gold-index cases, a
    temperature for the bin. Otherwise the bin says
    "insufficient_gold" and why -- a per-bin threshold fitted on
    a handful of labels is noise with a decimal point. Fitted
    and measured on the same bin: a starting point to validate
    held-out, not a deployed threshold.

    The trend summary compares the youngest and oldest bins with
    known gold, descriptively (no significance claim; read the
    bin counts). Error rising with age while margin stays flat
    is the confident-but-stale signature: the gate cannot see
    those errors coming, and age weighting / context refresh /
    per-age thresholds are the candidate defences. Error flat
    in age means the weighting assumption is unsupported on
    this labelled sample, whatever the intuition.

    gold: candidate index, None (unknown, excluded from rates
    but counted), or KNOWN_WRONG, as elsewhere.

    Breaking (no silent prices): cost_ratio defaults to None;
    declare it, or pass illustrative_prices=True for the old
    cost_ratio=20, labelled illustrative_prices/prices_assumed
    in the result (and markdown/reasons where rendered).
    """
    _validate_score_type(score_type)
    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices, "age_report")
    ask_budget = _validate_unit_interval(ask_budget, "ask_budget")
    if isinstance(min_gold_per_bin, bool):
        raise ValueError("min_gold_per_bin must be a positive "
                         "integer")
    try:
        min_gold_per_bin = operator.index(min_gold_per_bin)
    except TypeError:
        as_float = _as_finite_float(min_gold_per_bin,
                                    "min_gold_per_bin")
        if as_float != int(as_float):
            raise ValueError("min_gold_per_bin must be a "
                             "positive integer")
        min_gold_per_bin = int(as_float)
    if min_gold_per_bin < 1:
        raise ValueError("min_gold_per_bin must be >= 1")
    cases = _validate_cases(cases)
    gold = list(gold)
    if len(gold) != len(cases):
        raise ValueError(
            "gold must align with cases (%d gold, %d cases)"
            % (len(gold), len(cases)))
    ages = _validate_ages(ages, len(cases))
    edges = _bin_edges(bins, ages)

    members = [[] for _ in range(len(edges) - 1)]
    for i, age in enumerate(ages):
        members[_bin_index(age, edges)].append(i)

    bin_rows = []
    all_rows = []  # (margin, correct) for the overall AUROC
    for b, idxs in enumerate(members):
        bin_cases = [cases[i] for i in idxs]
        bin_gold = [gold[i] for i in idxs]
        rows = []
        n_unknown = n_known_wrong = 0
        margins, top1s, entropies = [], [], []
        for scores, g in zip(bin_cases, bin_gold):
            values = _as_list(scores)
            gold_index = _normalise_gold(g, len(values))
            sig = signals(values, score_type)
            margins.append(sig["margin"])
            top1s.append(sig["top1"])
            entropies.append(sig["entropy"])
            if gold_index is None:
                n_unknown += 1
            elif gold_index == KNOWN_WRONG:
                n_known_wrong += 1
                rows.append((sig["margin"], False))
            else:
                rows.append((sig["margin"],
                             sig["choice"] == gold_index))
        all_rows.extend(rows)
        n = len(idxs)
        n_known = len(rows)
        error_rate = (sum(1 for _, c in rows if not c) / n_known
                      if n_known else None)
        mean_top1 = sum(top1s) / n if n else None
        bin_rows.append({
            "bin": b,
            "age_low": edges[b],
            "age_high": edges[b + 1],
            "age_mean": (sum(ages[i] for i in idxs) / n
                         if n else None),
            "n": n,
            "n_known_gold": n_known,
            "n_unknown_gold": n_unknown,
            "n_known_wrong": n_known_wrong,
            "error_rate": error_rate,
            "mean_margin": sum(margins) / n if n else None,
            "mean_top1": mean_top1,
            "mean_entropy": sum(entropies) / n if n else None,
            "auroc": _auroc_rows(rows),
            "overconfidence_gap": (
                mean_top1 - (1.0 - error_rate)
                if (score_type != "scores"
                    and error_rate is not None) else None),
            "recalibration": _recalibration(
                bin_cases, bin_gold, score_type, cost_ratio,
                ask_budget, min_gold_per_bin,
                assumed=assumed) if n else {
                    **_price_label(assumed),
                    "ask_loss_model": ASK_LOSS_MODEL,
                    "status": "insufficient_gold",
                    "n_known_gold": 0,
                    "min_gold_per_bin": min_gold_per_bin,
                    "suggestion": "no cases in this age bin"},
        })

    labelled = [r for r in bin_rows if r["n_known_gold"]]
    if len(labelled) >= 2:
        first, last = labelled[0], labelled[-1]
        trend = {
            "youngest_bin": first["bin"],
            "oldest_bin": last["bin"],
            "error_rate_youngest": first["error_rate"],
            "error_rate_oldest": last["error_rate"],
            "error_rate_diff_oldest_minus_youngest":
                last["error_rate"] - first["error_rate"],
            "mean_margin_youngest": first["mean_margin"],
            "mean_margin_oldest": last["mean_margin"],
            "mean_margin_diff_oldest_minus_youngest":
                last["mean_margin"] - first["mean_margin"],
            "basis": ("descriptive youngest-vs-oldest bin "
                      "comparison; no significance claim -- "
                      "read the bin counts"),
        }
    else:
        trend = {
            "youngest_bin": None, "oldest_bin": None,
            "error_rate_diff_oldest_minus_youngest": None,
            "mean_margin_diff_oldest_minus_youngest": None,
            "basis": ("fewer than two age bins have known "
                      "gold; no age trend can be read"),
        }

    suggestions = []
    error_diff = trend["error_rate_diff_oldest_minus_youngest"]
    margin_diff = trend["mean_margin_diff_oldest_minus_youngest"]
    # 0.02 is a wording heuristic for "worth naming", not a
    # significance threshold; the basis line above says so.
    if error_diff is None:
        suggestions.append(
            "label cases across ages before drawing any "
            "staleness conclusion: fewer than two bins have "
            "known gold")
    elif error_diff > 0.02 and margin_diff > -0.02:
        suggestions.append(
            "confident-but-stale signature: error rises with "
            "age (%.3f youngest bin to %.3f oldest) while mean "
            "margin barely moves (%+.3f) -- the gate cannot see "
            "these errors coming from the scores alone. "
            "Candidate defences: drift_diagnosis/"
            "recalibration_plan, per-age thresholds where bins "
            "have enough gold, or refreshing context past an "
            "age limit (age weighting is deprecated). "
            "A between-bin gradient "
            "can be a level shift between periods, not an "
            "age gradient within the deployment window -- on "
            "real time splits (Amazon/arXiv, 2026-12-22) age "
            "weighting hurt ranking despite this signature. "
            "Check matched-ask delta_L and an age-permutation "
            "control on held-out gold first"
            % (trend["error_rate_youngest"],
               trend["error_rate_oldest"], margin_diff))
    elif error_diff > 0.02:
        suggestions.append(
            "error rises with age (%.3f to %.3f) and margin "
            "falls with it (%+.3f): the signal already sees "
            "part of the staleness. Per-age recalibration "
            "where bins allow is the candidate defence "
            "(age weighting deprecated)"
            % (trend["error_rate_youngest"],
               trend["error_rate_oldest"], margin_diff))
    elif error_diff < -0.02:
        suggestions.append(
            "error falls with age on this labelled sample "
            "(%.3f youngest bin to %.3f oldest): age weighting "
            "would spend asks the wrong way here. Check what "
            "age is proxying for (case mix, source, difficulty) "
            "before using it"
            % (trend["error_rate_youngest"],
               trend["error_rate_oldest"]))
    else:
        suggestions.append(
            "no clear error gradient by age on this labelled "
            "sample (youngest %.3f, oldest %.3f): the age-"
            "weighting assumption is unsupported here, whatever "
            "the intuition -- weighting would spend asks on "
            "old cases without measured benefit"
            % (trend["error_rate_youngest"],
               trend["error_rate_oldest"]))
    insufficient = [r["bin"] for r in bin_rows
                    if r["recalibration"]["status"]
                    == "insufficient_gold" and r["n"]]
    if insufficient:
        suggestions.append(
            "bins %s have insufficient gold for per-bin "
            "recalibration (need >= %d known-gold per bin); "
            "pool adjacent bins or label more cases at those "
            "ages instead of fitting thresholds on noise"
            % (insufficient, min_gold_per_bin))

    n_known_total = len(all_rows)
    return {
        **_price_label(assumed),
        "ask_loss_model": ASK_LOSS_MODEL,
        "n": len(cases),
        "n_known_gold": n_known_total,
        "n_unknown_gold": len(cases) - n_known_total,
        "error_rate": (sum(1 for _, c in all_rows if not c)
                       / n_known_total if n_known_total else None),
        "auroc": _auroc_rows(all_rows),
        "age_min": min(ages),
        "age_max": max(ages),
        "age_mean": sum(ages) / len(ages),
        "score_type": score_type,
        "cost_ratio": cost_ratio,
        "ask_budget": ask_budget,
        "min_gold_per_bin": min_gold_per_bin,
        "bin_edges": edges,
        "bins": bin_rows,
        "trend": trend,
        "suggestions": suggestions,
        "caveats": [
            _CAVEAT,
            "age bins describe this labelled sample; case mix "
            "can confound age (old cases may be harder for "
            "reasons unrelated to staleness)",
            "per-bin thresholds/temperatures are fitted and "
            "measured on the same bin; validate held-out "
            "before deploying per-age recalibration",
            "unknown-gold cases are excluded from error rates; "
            "if unknownness correlates with age or difficulty, "
            "the age gradient is biased",
        ],
        "basis": ("error/margin by context-age bin on labelled "
                  "cases; ages in the caller's units"),
    }


def _fmt(value, digits=3):
    return "n/a" if value is None else "%.*f" % (digits, value)


def markdown_age_report(report):
    """Render an age_report dict as markdown.

    Table of bins (age range, n, known gold, error rate, mean
    margin/top1, AUROC, overconfidence gap), the trend line,
    per-bin recalibration suggestions, overall suggestions and
    caveats. Ages print in the caller's units, unlabelled by the
    library -- state the unit wherever you publish the report.
    """
    lines = [
        "# Age report: error and margin by context age",
        "",
        "n=%d cases (%d known gold), overall error rate %s, "
        "AUROC %s. Ages %g to %g (mean %g), caller's units. "
        "Score type: %s."
        % (report["n"], report["n_known_gold"],
           _fmt(report["error_rate"]), _fmt(report["auroc"]),
           report["age_min"], report["age_max"],
           report["age_mean"], report["score_type"])
        + (" Illustrative prices assumed (%s), not "
           "caller-declared."
           % ", ".join("%s=%g" % item for item in
                       report["prices_assumed"].items())
           if report.get("prices_assumed") else "")
        + " Ask loss model: %s."
        % report.get("ask_loss_model", ASK_LOSS_MODEL),
        "",
        "| age bin | n | known gold | error rate | mean margin "
        "| mean top1 | AUROC | overconfidence gap |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["bins"]:
        lines.append(
            "| %g-%g | %d | %d | %s | %s | %s | %s | %s |"
            % (row["age_low"], row["age_high"], row["n"],
               row["n_known_gold"], _fmt(row["error_rate"]),
               _fmt(row["mean_margin"]), _fmt(row["mean_top1"]),
               _fmt(row["auroc"]),
               _fmt(row["overconfidence_gap"])))
    trend = report["trend"]
    lines += ["", "## Trend (youngest vs oldest labelled bin)", ""]
    if trend["error_rate_diff_oldest_minus_youngest"] is None:
        lines.append("No trend readable: " + trend["basis"] + ".")
    else:
        lines.append(
            "Error rate %s (bin %d) to %s (bin %d), diff %+.3f; "
            "mean margin diff %+.3f. %s."
            % (_fmt(trend["error_rate_youngest"]),
               trend["youngest_bin"],
               _fmt(trend["error_rate_oldest"]),
               trend["oldest_bin"],
               trend["error_rate_diff_oldest_minus_youngest"],
               trend["mean_margin_diff_oldest_minus_youngest"],
               trend["basis"]))
    lines += ["", "## Recalibration by age bin", ""]
    for row in report["bins"]:
        lines.append("- Bin %d (age %g-%g): %s"
                     % (row["bin"], row["age_low"],
                        row["age_high"],
                        row["recalibration"]["suggestion"]))
    lines += ["", "## Suggestions", ""]
    lines += ["- " + s for s in report["suggestions"]]
    lines += ["", "## Caveats", ""]
    lines += ["- " + c for c in report["caveats"]]
    lines.append("")
    return "\n".join(lines)


# -- revival: drift diagnosis, gated weighting, shift alarm --------
#
# Frozen rules (experiments/revival-2026-12-22/staleness/
# PROTOCOL.md, written before validation): materiality and
# effect-size gates first, p-values second; abstain rather than
# advise on too little gold; never search the half-life on the
# same gold that gates it.

_Z95 = 1.959963984540054


def _validate_positive_int(value, name, minimum=1):
    if isinstance(value, bool) \
            or type(value).__name__ == "bool_":
        raise ValueError("%s must be an integer >= %d"
                         % (name, minimum))
    try:
        out = operator.index(value)
    except TypeError:
        as_float = _as_finite_float(value, name)
        if as_float != int(as_float):
            raise ValueError("%s must be an integer >= %d"
                             % (name, minimum))
        out = int(as_float)
    if out < minimum:
        raise ValueError("%s must be >= %d, got %d"
                         % (name, minimum, out))
    return out


def _validate_seed(seed):
    if isinstance(seed, bool) \
            or type(seed).__name__ == "bool_":
        raise ValueError("seed must be an integer")
    try:
        return operator.index(seed)
    except TypeError:
        raise ValueError("seed must be an integer, got %r"
                         % (seed,))


def _mean(values):
    return sum(values) / len(values) if values else None


def _quantile(sorted_values, q):
    """Linear-interpolation quantile of a sorted list."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (
        sorted_values[hi] - sorted_values[lo])


def _wilson_ci(k, n, z=_Z95):
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n
                         + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _newcombe_ci(k1, n1, k2, n2, z=_Z95):
    """Newcombe interval for p2 - p1 (Wilson intervals combined)."""
    if n1 == 0 or n2 == 0:
        return None
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = _wilson_ci(k1, n1, z)
    l2, u2 = _wilson_ci(k2, n2, z)
    diff = p2 - p1
    lower = diff - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    upper = diff + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return [lower, upper]


def _period_rows(cases, gold, score_type, what):
    """Per-case margin/top1/entropy/choice + correctness.

    correct is None for unknown gold. Margin/top1 are in
    score_type units, as in age_report.
    """
    cases = _validate_cases(cases)
    gold = list(gold)
    if len(gold) != len(cases):
        raise ValueError(
            "%s gold must align with cases (%d gold, %d cases)"
            % (what, len(gold), len(cases)))
    rows = []
    for scores, g in zip(cases, gold):
        values = _as_list(scores)
        gold_index = _normalise_gold(g, len(values))
        sig = signals(values, score_type)
        if gold_index is None:
            correct = None
        elif gold_index == KNOWN_WRONG:
            correct = False
        else:
            correct = sig["choice"] == gold_index
        rows.append({
            "margin": sig["margin"], "top1": sig["top1"],
            "entropy": sig["entropy"], "choice": sig["choice"],
            "n_candidates": len(values), "correct": correct,
        })
    return rows


def _known(rows):
    return [r for r in rows if r["correct"] is not None]


def _period_summary(rows, score_type):
    known = _known(rows)
    n_known = len(known)
    n_wrong = sum(1 for r in known if not r["correct"])
    error_rate = n_wrong / n_known if n_known else None
    mean_top1 = _mean([r["top1"] for r in rows])
    return {
        "n": len(rows),
        "n_known_gold": n_known,
        "n_unknown_gold": len(rows) - n_known,
        "n_wrong": n_wrong,
        "n_correct": n_known - n_wrong,
        "error_rate": error_rate,
        "error_rate_ci95": _wilson_ci(n_wrong, n_known),
        "mean_margin": _mean([r["margin"] for r in rows]),
        "mean_top1": mean_top1,
        "mean_entropy": _mean([r["entropy"] for r in rows]),
        "auroc": _auroc_rows(
            [(r["margin"], r["correct"]) for r in known]),
        "overconfidence_gap": (
            mean_top1 - (1.0 - error_rate)
            if (score_type != "scores"
                and error_rate is not None) else None),
    }


def _budget_threshold_from_margins(margins, ask_budget):
    """Gate's budget rule on margins alone (ties commit together)."""
    if not margins:
        return None
    return _budget_threshold(
        [(m, True) for m in margins], ask_budget)


def _delta_l_known(known_rows, threshold, cost_ratio):
    """delta_L of asking margin < threshold, known-gold rows.

    Ask loss 1, wrong commit cost_ratio, delta vs always-commit
    (the library definition). None threshold (always ask is
    threshold=inf, handled naturally) or no rows -> None.
    """
    if threshold is None or not known_rows:
        return None
    n = len(known_rows)
    wrong = sum(1 for r in known_rows if not r["correct"])
    loss = sum(1.0 if r["margin"] < threshold
               else (0.0 if r["correct"] else cost_ratio)
               for r in known_rows)
    return loss / n - cost_ratio * wrong / n


def _cross_fitted_delta(known_rows, ask_budget, cost_ratio,
                        n_folds=5):
    """Budget-threshold delta_L, fit on 4/5, scored on 1/5.

    Deterministic folds by index modulo n_folds, in the order
    given. Every case is scored exactly once by a threshold it
    did not fit, so this is the honest in-window estimate of a
    recalibrated threshold (still in-window: a future period
    may drift further).
    """
    n = len(known_rows)
    if n < n_folds:
        return None
    total_loss = 0.0
    wrong = 0
    for fold in range(n_folds):
        train = [r for i, r in enumerate(known_rows)
                 if i % n_folds != fold]
        test = [r for i, r in enumerate(known_rows)
                if i % n_folds == fold]
        thr = _budget_threshold_from_margins(
            [r["margin"] for r in train], ask_budget)
        for r in test:
            if r["margin"] < thr:
                total_loss += 1.0
            elif not r["correct"]:
                total_loss += cost_ratio
            if not r["correct"]:
                wrong += 1
    return total_loss / n - cost_ratio * wrong / n


def drift_diagnosis(reference_cases, reference_gold,
                    recent_cases, recent_gold,
                    score_type="probabilities", cost_ratio=None,
                    ask_budget=0.10, min_recent_gold=200,
                    illustrative_prices=False):
    """Has the level shifted since calibration, and is
    recalibration due?

    Compares a labelled reference (calibration) period with a
    labelled recent audit window. Real drift on the 2026-12-22
    time splits was a level shift between periods, so this --
    not age weighting -- is the first question: error rate
    difference (Newcombe 95% CI), margin/top1/entropy means,
    AUROC each period, ask rate of the stale reference budget
    threshold on recent data, and recent delta_L under the
    stale threshold vs a recent-fitted threshold (in-sample,
    labelled) vs a 5-fold cross-fitted recent threshold.

    Frozen rule (protocol cited above): recommendation is
    "abstain_insufficient_gold" when recent known-gold <
    min_recent_gold or either period has one outcome class;
    "recalibrate" when |error difference| >= 0.01 with CI
    excluding 0, or the stale threshold's recent ask rate
    differs from ask_budget by >= 0.03 with Wilson CI excluding
    ask_budget; else "monitor". Cross-fitted delta_L benefit
    is reported, never a trigger: at high error rates asking
    over budget can price better at cost_ratio while still
    breaking the budget the caller set.

    Ask rates are over all cases in the period (gold or not);
    error rates and delta_L over known-gold cases only.

    Breaking (no silent prices): cost_ratio defaults to None;
    declare it, or pass illustrative_prices=True for the old
    cost_ratio=20, labelled illustrative_prices/prices_assumed
    in the result (and markdown/reasons where rendered).
    """
    _validate_score_type(score_type)
    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices, "drift_diagnosis")
    ask_budget = _validate_unit_interval(ask_budget, "ask_budget")
    min_recent_gold = _validate_positive_int(
        min_recent_gold, "min_recent_gold")
    ref_rows = _period_rows(reference_cases, reference_gold,
                            score_type, "reference")
    rec_rows = _period_rows(recent_cases, recent_gold,
                            score_type, "recent")
    ref = _period_summary(ref_rows, score_type)
    rec = _period_summary(rec_rows, score_type)
    ref_known, rec_known = _known(ref_rows), _known(rec_rows)

    error_diff = None
    error_diff_ci = None
    if ref["error_rate"] is not None \
            and rec["error_rate"] is not None:
        error_diff = rec["error_rate"] - ref["error_rate"]
        error_diff_ci = _newcombe_ci(
            ref["n_wrong"], ref["n_known_gold"],
            rec["n_wrong"], rec["n_known_gold"])

    stale_threshold = _budget_threshold_from_margins(
        [r["margin"] for r in ref_known], ask_budget)
    recent_threshold = _budget_threshold_from_margins(
        [r["margin"] for r in rec_known], ask_budget)

    def ask_rate(rows, threshold):
        if threshold is None or not rows:
            return None, None
        k = sum(1 for r in rows if r["margin"] < threshold)
        return k / len(rows), _wilson_ci(k, len(rows))

    ref_ask, _ = ask_rate(ref_rows, stale_threshold)
    rec_ask, rec_ask_ci = ask_rate(rec_rows, stale_threshold)
    rec_ask_recal, _ = ask_rate(rec_rows, recent_threshold)

    delta_stale = _delta_l_known(rec_known, stale_threshold,
                                 cost_ratio)
    delta_recent_insample = _delta_l_known(
        rec_known, recent_threshold, cost_ratio)
    delta_recent_crossfit = _cross_fitted_delta(
        rec_known, ask_budget, cost_ratio)

    def threshold_or_none(value):
        return None if value is None or value == float("inf") \
            else value

    reasons, triggers = [], []
    one_class = (
        ref["n_wrong"] == 0 or ref["n_correct"] == 0
        or rec["n_wrong"] == 0 or rec["n_correct"] == 0)
    if rec["n_known_gold"] < min_recent_gold or one_class:
        recommendation = "abstain_insufficient_gold"
        diagnosis = "insufficient_gold"
        if rec["n_known_gold"] < min_recent_gold:
            reasons.append(
                "recent known-gold %d < min_recent_gold %d: "
                "label more recent cases before deciding on "
                "recalibration (recalibration_plan estimates "
                "how many)" % (rec["n_known_gold"],
                               min_recent_gold))
        if one_class:
            reasons.append(
                "one period has a single outcome class "
                "(reference wrong/correct %d/%d, recent %d/%d): "
                "error shift and threshold cannot be read"
                % (ref["n_wrong"], ref["n_correct"],
                   rec["n_wrong"], rec["n_correct"]))
    else:
        if error_diff is not None and abs(error_diff) >= 0.01 \
                and error_diff_ci is not None and (
                    error_diff_ci[0] > 0 or error_diff_ci[1] < 0):
            triggers.append("error_level_shift")
            reasons.append(
                "error level shift: %.3f reference to %.3f "
                "recent (diff %+.3f, 95%% CI [%+.3f, %+.3f])"
                % (ref["error_rate"], rec["error_rate"],
                   error_diff, error_diff_ci[0],
                   error_diff_ci[1]))
        if rec_ask is not None \
                and abs(rec_ask - ask_budget) >= 0.03 \
                and rec_ask_ci is not None and (
                    rec_ask_ci[0] > ask_budget
                    or rec_ask_ci[1] < ask_budget):
            triggers.append("budget_door_drift")
            reasons.append(
                "budget door drift: stale threshold asks %.3f "
                "on recent data vs ask_budget %.3f (95%% CI "
                "[%.3f, %.3f])"
                % (rec_ask, ask_budget, rec_ask_ci[0],
                   rec_ask_ci[1]))
        if triggers:
            recommendation = "recalibrate"
        else:
            recommendation = "monitor"
            reasons.append(
                "no material level shift or budget-door drift "
                "detected on this recent window (error diff "
                "%s, stale ask rate %s vs budget %.3f); keep "
                "auditing -- absence of a detected shift on "
                "%d labelled recent cases is not proof of no "
                "drift" % (
                    "%+.3f" % error_diff
                    if error_diff is not None else "n/a",
                    "%.3f" % rec_ask if rec_ask is not None
                    else "n/a",
                    ask_budget, rec["n_known_gold"]))
        if "error_level_shift" in triggers:
            diagnosis = ("level_shift_error_up"
                         if error_diff > 0
                         else "level_shift_error_down")
        else:
            diagnosis = "no_level_shift_detected"

    if assumed:
        reasons.append(_assumed_sentence(assumed))
    return {
        **_price_label(assumed),
        "ask_loss_model": ASK_LOSS_MODEL,
        "diagnosis": diagnosis,
        "recommendation": recommendation,
        "triggers": triggers,
        "reasons": reasons,
        "reference": ref,
        "recent": rec,
        "error_rate_diff_recent_minus_reference": error_diff,
        "error_rate_diff_ci95": error_diff_ci,
        "mean_margin_diff_recent_minus_reference": (
            rec["mean_margin"] - ref["mean_margin"]),
        "auroc_diff_recent_minus_reference": (
            rec["auroc"] - ref["auroc"]
            if rec["auroc"] is not None
            and ref["auroc"] is not None else None),
        "ask_budget": ask_budget,
        "cost_ratio": cost_ratio,
        "score_type": score_type,
        "min_recent_gold": min_recent_gold,
        "stale_threshold": threshold_or_none(stale_threshold),
        "stale_threshold_always_ask":
            stale_threshold == float("inf"),
        "recent_threshold": threshold_or_none(recent_threshold),
        "recent_threshold_always_ask":
            recent_threshold == float("inf"),
        "ask_rate_reference_at_stale_threshold": ref_ask,
        "ask_rate_recent_at_stale_threshold": rec_ask,
        "ask_rate_recent_at_stale_threshold_ci95": rec_ask_ci,
        "ask_rate_recent_at_recent_threshold": rec_ask_recal,
        "delta_L_recent_stale_threshold": delta_stale,
        "delta_L_recent_recalibrated_in_sample":
            delta_recent_insample,
        "delta_L_recent_recalibrated_cross_fitted":
            delta_recent_crossfit,
        "delta_L_benefit_cross_fitted": (
            delta_stale - delta_recent_crossfit
            if delta_stale is not None
            and delta_recent_crossfit is not None else None),
        "caveats": [
            "recent window is labelled audit data; if it was "
            "selected non-randomly (only asked cases labelled, "
            "only easy cases labelled), the level shift read "
            "here is biased",
            "cross-fitted delta_L is in-window: the next "
            "period may drift further, so recalibration "
            "restores the threshold for the recent level, "
            "not forever",
            "delta_L benefit is reported, not a trigger: "
            "asking over budget can price better at "
            "cost_ratio while breaking the ask budget",
            _CAVEAT,
        ],
        "basis": ("labelled reference vs recent window; "
                  "materiality gates frozen in "
                  "experiments/revival-2026-12-22/staleness/"
                  "PROTOCOL.md"),
    }


def recalibration_plan(reference_cases, reference_gold,
                       recent_cases, recent_gold,
                       score_type="probabilities",
                       cost_ratio=None, ask_budget=0.10,
                       min_recent_gold=200,
                       candidate_sizes=None,
                       tolerance_ask=0.02,
                       tolerance_delta=0.02,
                       n_repeats=20, seed=0,
                       illustrative_prices=False):
    """When to recalibrate, and how much recent data suffices.

    drift_diagnosis plus a learning-curve estimate of the
    recent labelled sample size needed to refit the budget
    threshold. For each candidate size m (default geometric
    grid 50..6400, restricted to m <= recent known-gold / 2 so
    a held-out complement exists): n_repeats seeded subsamples
    of recent known-gold, budget threshold fitted on the
    subsample, ask rate and delta_L measured on the complement.

    Frozen sufficiency criterion: smallest m with mean
    |ask - ask_budget| <= tolerance_ask, 80th percentile of
    |ask - ask_budget| <= 1.5 * tolerance_ask, and mean
    complement delta_L <= cross-fitted full-recent delta_L +
    tolerance_delta. If no grid size qualifies, the ask
    deviation is extrapolated with the m^-1/2 law (labelled
    extrapolated_power_law). Analytic floors bind from below:
    estimating an ask rate b to tolerance_ask needs about
    1.96^2 b(1-b) / tolerance_ask^2 cases (865 at b=0.10,
    tolerance 0.02), and ~30 expected errors needs about
    30 / recent_error_rate cases. sufficient_n is the max of
    the curve estimate and the floors, with its basis named --
    a learning curve on one window cannot repeal binomial
    arithmetic.

    Schedule: "recalibrate_now" (diagnosis says recalibrate
    and recent gold >= sufficient_n), "collect_more_labels"
    (recalibrate, but shortfall named), "monitor", or the
    diagnosis abstention propagated. The curve is in-window:
    it prices threshold-fitting noise, not future drift, so
    sufficient_n for the recent level is a floor for the next
    period, not a guarantee.

    Breaking (no silent prices): cost_ratio defaults to None;
    declare it, or pass illustrative_prices=True for the old
    cost_ratio=20, labelled illustrative_prices/prices_assumed
    in the result (and markdown/reasons where rendered).
    """
    tolerance_ask = _as_finite_float(tolerance_ask,
                                     "tolerance_ask")
    if tolerance_ask <= 0:
        raise ValueError("tolerance_ask must be positive")
    tolerance_delta = _as_finite_float(tolerance_delta,
                                       "tolerance_delta")
    if tolerance_delta < 0:
        raise ValueError("tolerance_delta must be >= 0")
    n_repeats = _validate_positive_int(n_repeats, "n_repeats")
    seed = _validate_seed(seed)
    if candidate_sizes is None:
        candidate_sizes = [50, 100, 200, 400, 800, 1600,
                           3200, 6400]
    sizes = sorted({_validate_positive_int(s, "candidate_sizes")
                    for s in candidate_sizes})

    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices, "recalibration_plan")
    diagnosis = drift_diagnosis(
        reference_cases, reference_gold, recent_cases,
        recent_gold, score_type=score_type,
        cost_ratio=None if assumed else cost_ratio,
        ask_budget=ask_budget,
        min_recent_gold=min_recent_gold,
        illustrative_prices=bool(assumed))
    rec_rows = _period_rows(recent_cases, recent_gold,
                            score_type, "recent")
    known = _known(rec_rows)
    n_known = len(known)
    ask_budget = diagnosis["ask_budget"]
    cost_ratio = diagnosis["cost_ratio"]
    target_delta = diagnosis[
        "delta_L_recent_recalibrated_cross_fitted"]

    rng = random.Random(seed)
    curve = []
    for m in sizes:
        if m > n_known // 2:
            continue
        ask_devs, deltas, thresholds = [], [], []
        for _ in range(n_repeats):
            chosen = set(rng.sample(range(n_known), m))
            fit_rows = [known[i] for i in sorted(chosen)]
            eval_rows = [known[i] for i in range(n_known)
                         if i not in chosen]
            thr = _budget_threshold_from_margins(
                [r["margin"] for r in fit_rows], ask_budget)
            ask = _mean([1.0 if r["margin"] < thr else 0.0
                         for r in eval_rows])
            ask_devs.append(abs(ask - ask_budget))
            deltas.append(_delta_l_known(eval_rows, thr,
                                         cost_ratio))
            if thr != float("inf"):
                thresholds.append(thr)
        sorted_devs = sorted(ask_devs)
        mean_delta = _mean(deltas)
        curve.append({
            "n_fit": m,
            "n_repeats": n_repeats,
            "mean_abs_ask_deviation": _mean(ask_devs),
            "p80_abs_ask_deviation": _quantile(sorted_devs, 0.8),
            "mean_delta_L_complement": mean_delta,
            "mean_threshold": _mean(thresholds),
            "meets_criterion": bool(
                _mean(ask_devs) <= tolerance_ask
                and _quantile(sorted_devs, 0.8)
                <= 1.5 * tolerance_ask
                and (target_delta is None
                     or mean_delta
                     <= target_delta + tolerance_delta)),
        })

    empirical = None
    for point in curve:
        if point["meets_criterion"]:
            empirical = point["n_fit"]
            break
    extrapolated = None
    if empirical is None and curve:
        a_values = sorted(
            point["mean_abs_ask_deviation"]
            * math.sqrt(point["n_fit"]) for point in curve)
        a = _quantile(a_values, 0.5)
        if a is not None and a > 0:
            extrapolated = int(math.ceil(
                (a / tolerance_ask) ** 2))
    curve_estimate = empirical if empirical is not None \
        else extrapolated

    ask_floor = int(math.ceil(
        _Z95 ** 2 * ask_budget * (1 - ask_budget)
        / tolerance_ask ** 2)) if 0 < ask_budget < 1 else None
    error_rate = diagnosis["recent"]["error_rate"]
    error_floor = (int(math.ceil(30.0 / error_rate))
                   if error_rate else None)
    floors = [f for f in (ask_floor, error_floor)
              if f is not None]
    analytic_floor = max(floors) if floors else None

    candidates = [c for c in (curve_estimate, analytic_floor)
                  if c is not None]
    sufficient_n = max(candidates) if candidates else None
    if sufficient_n is None:
        basis = "not_estimable"
    elif analytic_floor is not None and (
            curve_estimate is None
            or analytic_floor >= curve_estimate):
        basis = "analytic_floor"
    elif empirical is not None:
        basis = "empirical_learning_curve"
    else:
        basis = "extrapolated_power_law"

    recommendation = diagnosis["recommendation"]
    shortfall = (max(0, sufficient_n - n_known)
                 if sufficient_n is not None else None)
    reasons = list(diagnosis["reasons"])
    if recommendation == "abstain_insufficient_gold":
        schedule = "abstain_insufficient_gold"
    elif recommendation == "monitor":
        schedule = "monitor"
    elif sufficient_n is not None and n_known >= sufficient_n:
        schedule = "recalibrate_now"
        reasons.append(
            "recent known-gold %d >= sufficient_n %d (%s): "
            "refit the threshold on recent data now"
            % (n_known, sufficient_n, basis))
    else:
        schedule = "collect_more_labels"
        reasons.append(
            "recalibration is due but recent known-gold %d < "
            "sufficient_n %s (%s): label %s more recent cases "
            "first, or recalibrate on what exists and say the "
            "threshold is under-powered"
            % (n_known, sufficient_n, basis, shortfall))

    return {
        **_price_label(assumed),
        "ask_loss_model": ASK_LOSS_MODEL,
        "schedule": schedule,
        "diagnosis": diagnosis,
        "learning_curve": curve,
        "candidate_sizes": sizes,
        "tolerance_ask": tolerance_ask,
        "tolerance_delta": tolerance_delta,
        "n_repeats": n_repeats,
        "seed": seed,
        "target_delta_L_cross_fitted": target_delta,
        "empirical_sufficient_n": empirical,
        "extrapolated_sufficient_n": extrapolated,
        "analytic_floors": {
            "ask_rate_floor": ask_floor,
            "expected_errors_floor": error_floor,
            "binding_floor": analytic_floor,
        },
        "sufficient_n": sufficient_n,
        "sufficient_n_basis": basis,
        "recent_known_gold": n_known,
        "shortfall": shortfall,
        "reasons": reasons,
        "caveats": [
            "learning curve is in-window: it prices "
            "threshold-fitting noise on the recent level, "
            "not drift after the recent window",
            "analytic floors assume independent cases; "
            "clustered or duplicated cases need more",
            "sufficient_n is for the budget threshold at "
            "this ask_budget/tolerance; a cost-ratio "
            "threshold or tighter tolerance needs its own "
            "curve",
        ] + diagnosis["caveats"],
        "basis": diagnosis["basis"],
    }


def _matched_ask_delta(margins, wrong, ask_budget, cost_ratio):
    """delta_L asking exactly the lowest-margin ask_budget share."""
    n = len(margins)
    k = int(math.ceil(ask_budget * n))
    order = sorted(range(n), key=lambda i: (margins[i], i))
    asked = set(order[:k])
    loss = sum(1.0 if i in asked
               else (cost_ratio if wrong[i] else 0.0)
               for i in range(n))
    return loss / n - cost_ratio * sum(wrong) / n


def age_gradient_test(cases, gold, ages, half_life,
                      score_type="probabilities",
                      cost_ratio=None, ask_budget=0.10,
                      min_known_gold=200, min_errors=20,
                      min_correct=20, gradient_min=0.02,
                      alpha=0.05, n_permutations=200, seed=0,
                      illustrative_prices=False):
    """Does error rise with age *inside this window*, and does
    weighting at this half-life measurably help here?

    The test age_report cannot do: a between-period level shift
    also produces a youngest-vs-oldest bin gradient, and on the
    2026-12-22 real splits weighting on that signature hurt.
    Everything here is within one labelled window:

    - gradient: error in the oldest age quartile minus the
      youngest (rank-based quartiles; Newcombe 95% CI);
    - age spread: decay-weight ratio w(age_q25)/w(age_q75) --
      near 1, weighting is near-uniform shrinkage and cannot
      rank by age;
    - measured benefit: matched-ask delta_L diff (weighted -
      plain margins, exactly the lowest-margin ask_budget
      share asked) and AUROC diff, against n_permutations
      seeded age permutations. Permuted ages keep the same
      shrinkage distribution and destroy only the age-error
      link, so a benefit that permutations also produce is not
      age information.

    Margins are probability margins (inputs converted per
    score_type), because age weighting scales the probability
    margin exactly by w(age). The half-life is caller-chosen
    and never searched here: searching it on the same gold
    would overfit the gate.

    conditions / failed_conditions implement the frozen gate
    used by gated_age_weighted_cases: enough gold, spread
    >= 1.05, gradient >= gradient_min, matched-ask diff < 0
    with permutation p <= alpha. AUROC is reported, not gated
    on (AUROC gains need not land in the asked decile).

    Breaking (no silent prices): cost_ratio defaults to None;
    declare it, or pass illustrative_prices=True for the old
    cost_ratio=20, labelled illustrative_prices/prices_assumed
    in the result (and markdown/reasons where rendered).
    """
    _validate_score_type(score_type)
    half_life = _validate_half_life(half_life)
    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices, "age_gradient_test")
    ask_budget = _validate_unit_interval(ask_budget, "ask_budget")
    min_known_gold = _validate_positive_int(min_known_gold,
                                            "min_known_gold")
    min_errors = _validate_positive_int(min_errors, "min_errors",
                                        minimum=0)
    min_correct = _validate_positive_int(min_correct,
                                         "min_correct", minimum=0)
    gradient_min = _as_finite_float(gradient_min, "gradient_min")
    alpha = _as_finite_float(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    n_permutations = _validate_positive_int(
        n_permutations, "n_permutations", minimum=0)
    seed = _validate_seed(seed)
    cases = _validate_cases(cases)
    gold = list(gold)
    if len(gold) != len(cases):
        raise ValueError(
            "gold must align with cases (%d gold, %d cases)"
            % (len(gold), len(cases)))
    ages = _validate_ages(ages, len(cases))

    margins, wrong, known_ages = [], [], []
    for scores, g, age in zip(cases, gold, ages):
        values = _as_list(scores)
        gold_index = _normalise_gold(g, len(values))
        if gold_index is None:
            continue
        probs = to_probabilities(values, score_type)
        order = sorted(range(len(probs)),
                       key=lambda j: probs[j], reverse=True)
        margins.append(probs[order[0]] - probs[order[1]])
        wrong.append(gold_index == KNOWN_WRONG
                     or order[0] != gold_index)
        known_ages.append(age)
    n_known = len(margins)
    n_wrong = sum(wrong)
    n_correct = n_known - n_wrong
    weights = [0.5 ** (a / half_life) for a in known_ages]
    weighted_margins = [m * w for m, w in zip(margins, weights)]

    # Rank-based age quartiles (ties split by position; the
    # reported age ranges show what that means on tied ages).
    by_age = sorted(range(n_known),
                    key=lambda i: (known_ages[i], i))
    q = n_known // 4
    youngest = by_age[:q]
    oldest = by_age[n_known - q:] if q else []
    if q:
        young_wrong = sum(wrong[i] for i in youngest)
        old_wrong = sum(wrong[i] for i in oldest)
        gradient = old_wrong / q - young_wrong / q
        gradient_ci = _newcombe_ci(young_wrong, q, old_wrong, q)
        quartile_info = {
            "n_per_quartile": q,
            "youngest_age_range": [
                known_ages[youngest[0]], known_ages[youngest[-1]]],
            "oldest_age_range": [
                known_ages[oldest[0]], known_ages[oldest[-1]]],
            "error_youngest_quartile": young_wrong / q,
            "error_oldest_quartile": old_wrong / q,
        }
    else:
        gradient, gradient_ci = None, None
        quartile_info = {"n_per_quartile": 0}

    sorted_ages = sorted(known_ages)
    age_q25 = _quantile(sorted_ages, 0.25)
    age_q75 = _quantile(sorted_ages, 0.75)
    spread = (2.0 ** ((age_q75 - age_q25) / half_life)
              if age_q25 is not None else None)

    if n_known:
        plain_delta = _matched_ask_delta(
            margins, wrong, ask_budget, cost_ratio)
        weighted_delta = _matched_ask_delta(
            weighted_margins, wrong, ask_budget, cost_ratio)
        matched_diff = weighted_delta - plain_delta
        plain_auroc = _auroc_rows(
            [(m, not w) for m, w in zip(margins, wrong)])
        weighted_auroc = _auroc_rows(
            [(m, not w)
             for m, w in zip(weighted_margins, wrong)])
        auroc_diff = (weighted_auroc - plain_auroc
                      if plain_auroc is not None
                      and weighted_auroc is not None else None)
    else:
        plain_delta = weighted_delta = matched_diff = None
        plain_auroc = weighted_auroc = auroc_diff = None

    matched_p = auroc_p = None
    perm_matched, perm_auroc = [], []
    if n_known and n_permutations:
        rng = random.Random(seed)
        for _ in range(n_permutations):
            perm_weights = list(weights)
            rng.shuffle(perm_weights)
            perm_margins = [m * w for m, w in
                            zip(margins, perm_weights)]
            perm_matched.append(
                _matched_ask_delta(perm_margins, wrong,
                                   ask_budget, cost_ratio)
                - plain_delta)
            if auroc_diff is not None:
                perm_auroc.append(
                    _auroc_rows([(m, not w) for m, w in
                                 zip(perm_margins, wrong)])
                    - plain_auroc)
        matched_p = (1 + sum(1 for d in perm_matched
                             if d <= matched_diff)) \
            / (1 + n_permutations)
        if auroc_diff is not None:
            auroc_p = (1 + sum(1 for d in perm_auroc
                               if d >= auroc_diff)) \
                / (1 + n_permutations)

    conditions = {
        "enough_gold": bool(
            n_known >= min_known_gold
            and n_wrong >= min_errors
            and n_correct >= min_correct),
        "age_spread": bool(spread is not None
                           and spread >= 1.05),
        "within_window_gradient": bool(
            gradient is not None and gradient >= gradient_min),
        "measured_benefit": bool(
            matched_diff is not None and matched_diff < 0
            and matched_p is not None and matched_p <= alpha),
    }
    failed = [name for name, ok in conditions.items() if not ok]
    # Map condition names to the frozen abstention reasons.
    reason_names = {
        "enough_gold": "insufficient_gold",
        "age_spread": "insufficient_age_spread",
        "within_window_gradient": "no_within_window_gradient",
        "measured_benefit": "no_measured_benefit",
    }
    return {
        **_price_label(assumed),
        "ask_loss_model": ASK_LOSS_MODEL,
        "n": len(cases),
        "n_known_gold": n_known,
        "n_wrong": n_wrong,
        "n_correct": n_correct,
        "half_life": half_life,
        "ask_budget": ask_budget,
        "cost_ratio": cost_ratio,
        "score_type": score_type,
        "age_q25": age_q25,
        "age_q75": age_q75,
        "decay_weight_ratio_q25_over_q75": spread,
        "gradient_oldest_minus_youngest_quartile": gradient,
        "gradient_ci95": gradient_ci,
        "quartiles": quartile_info,
        "matched_ask_delta_L_plain": plain_delta,
        "matched_ask_delta_L_weighted": weighted_delta,
        "matched_ask_delta_L_diff_weighted_minus_plain":
            matched_diff,
        "matched_ask_permutation_p": matched_p,
        "permuted_matched_diff_mean": _mean(perm_matched),
        "auroc_plain": plain_auroc,
        "auroc_weighted": weighted_auroc,
        "auroc_diff_weighted_minus_plain": auroc_diff,
        "auroc_permutation_p": auroc_p,
        "permuted_auroc_diff_mean": _mean(perm_auroc),
        "n_permutations": n_permutations,
        "seed": seed,
        "alpha": alpha,
        "gradient_min": gradient_min,
        "conditions": conditions,
        "failed_conditions": [reason_names[name]
                              for name in failed],
        "gate_open": not failed,
        "caveats": [
            "within-window test on labelled cases: passing "
            "here does not prove the gradient persists into "
            "the next period; re-test as new gold arrives",
            "half-life is caller-chosen and was not searched; "
            "a different half-life is a different gate test",
            "matched-ask delta_L is a ranking comparison at "
            "exactly ask_budget asked, not a deployable "
            "threshold",
            _CAVEAT,
        ] + ([_assumed_sentence(assumed)] if assumed else []),
        "basis": ("within-window age gradient + age-permutation "
                  "benefit test; frozen gate in experiments/"
                  "revival-2026-12-22/staleness/PROTOCOL.md"),
    }


def gated_age_weighted_cases(cases, gold, ages, half_life,
                             score_type="probabilities",
                             cost_ratio=None, ask_budget=0.10,
                             min_known_gold=200, min_errors=20,
                             min_correct=20, gradient_min=0.02,
                             alpha=0.05, n_permutations=200,
                             seed=0,
                             illustrative_prices=False):
    """DEPRECATED (2026-12-30): abstained on every real split;
    drift_diagnosis/recalibration_plan is the module's job now.

    Age weighting only when the window itself says it helps.

    Runs age_gradient_test on the labelled window. If every
    frozen condition holds (enough gold, age spread, oldest-vs-
    youngest quartile error gradient >= gradient_min, and a
    permutation-significant matched-ask delta_L benefit at this
    half-life), returns decision="apply" and the
    age_weighted_cases probabilities. Otherwise
    decision="abstain", the unweighted probabilities (converted
    per score_type, original candidate order), and every failed
    condition named in failed_conditions / reasons. Abstaining
    is the default the real time splits earned: ungated
    weighting there cost AUROC -0.071 / -0.008.

    The gold window should be the calibration/deployment window
    the weighting will act on -- not a span across a known
    period shift, which would manufacture a gradient out of a
    level shift. Fit the gate on the returned cases and
    transform live cases the same way the decision says:
    weighted if apply (same half-life), plain if abstain.

    Breaking (no silent prices): cost_ratio defaults to None;
    declare it, or pass illustrative_prices=True for the old
    cost_ratio=20, labelled illustrative_prices/prices_assumed
    in the result (and markdown/reasons where rendered).
    """
    warnings.warn(
        "gated_age_weighted_cases is deprecated (2026-12-30): "
        "it abstained on every real time split. Use "
        "drift_diagnosis/recalibration_plan instead.",
        DeprecationWarning, stacklevel=2)
    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices,
        "gated_age_weighted_cases")
    test = age_gradient_test(
        cases, gold, ages, half_life, score_type=score_type,
        cost_ratio=None if assumed else cost_ratio,
        ask_budget=ask_budget,
        min_known_gold=min_known_gold, min_errors=min_errors,
        min_correct=min_correct, gradient_min=gradient_min,
        alpha=alpha, n_permutations=n_permutations, seed=seed,
        illustrative_prices=bool(assumed))
    cases = _validate_cases(cases)
    if test["gate_open"]:
        out_cases = _age_weighted_cases_impl(
            cases, ages, half_life, score_type=score_type)
        decision = "apply"
        reasons = [
            "within-window gradient %+.3f (oldest vs youngest "
            "age quartile), matched-ask delta_L diff %+.3f "
            "with permutation p=%.3f at half_life=%g: age "
            "weighting applied"
            % (test["gradient_oldest_minus_youngest_quartile"],
               test["matched_ask_delta_L_diff_weighted_minus_plain"],
               test["matched_ask_permutation_p"], half_life)]
    else:
        out_cases = [to_probabilities(_as_list(scores),
                                      score_type)
                     for scores in cases]
        decision = "abstain"
        reasons = []
        for failed in test["failed_conditions"]:
            if failed == "insufficient_gold":
                reasons.append(
                    "insufficient_gold: %d known-gold (%d wrong, "
                    "%d correct); need >= %d known, >= %d wrong, "
                    ">= %d correct"
                    % (test["n_known_gold"], test["n_wrong"],
                       test["n_correct"], min_known_gold,
                       min_errors, min_correct))
            elif failed == "insufficient_age_spread":
                reasons.append(
                    "insufficient_age_spread: decay-weight ratio "
                    "between age quartiles is %s (< 1.05); "
                    "weighting would shrink margins near-"
                    "uniformly and cannot rank by age"
                    % ("%.3f" % test[
                        "decay_weight_ratio_q25_over_q75"]
                       if test["decay_weight_ratio_q25_over_q75"]
                       is not None else "n/a"))
            elif failed == "no_within_window_gradient":
                reasons.append(
                    "no_within_window_gradient: oldest-quartile "
                    "error minus youngest is %s (< %.3f) inside "
                    "this window; a between-period level shift "
                    "is not an age gradient"
                    % ("%+.3f" % test[
                        "gradient_oldest_minus_youngest_quartile"]
                       if test[
                           "gradient_oldest_minus_youngest_quartile"]
                       is not None else "n/a", gradient_min))
            elif failed == "no_measured_benefit":
                reasons.append(
                    "no_measured_benefit: matched-ask delta_L "
                    "diff %s, permutation p=%s (need diff < 0 "
                    "and p <= %.3f); weighting does not "
                    "measurably help ranking in the asked "
                    "share here"
                    % ("%+.3f" % test[
                        "matched_ask_delta_L_diff_weighted_minus_plain"]
                       if test[
                           "matched_ask_delta_L_diff_weighted_minus_plain"]
                       is not None else "n/a",
                       "%.3f" % test["matched_ask_permutation_p"]
                       if test["matched_ask_permutation_p"]
                       is not None else "n/a (no permutations)",
                       alpha))
        reasons.append(
            "abstaining: cases returned unweighted; use plain "
            "recalibration (drift_diagnosis / "
            "recalibration_plan) for a level shift instead")
    if assumed:
        reasons.append(_assumed_sentence(assumed))
    return {
        **_price_label(assumed),
        "ask_loss_model": ASK_LOSS_MODEL,
        "decision": decision,
        "cases": out_cases,
        "half_life": half_life,
        "failed_conditions": test["failed_conditions"],
        "reasons": reasons,
        "gradient_test": test,
        "caveat": _CAVEAT,
    }


def _ks_statistic(values_a, values_b):
    """Two-sample Kolmogorov-Smirnov distance + asymptotic p."""
    a, b = sorted(values_a), sorted(values_b)
    if not a or not b:
        return None, None
    i = j = 0
    distance = 0.0
    while i < len(a) or j < len(b):
        if j == len(b) or (i < len(a) and a[i] <= b[j]):
            value = a[i]
        else:
            value = b[j]
        while i < len(a) and a[i] <= value:
            i += 1
        while j < len(b) and b[j] <= value:
            j += 1
        distance = max(distance,
                       abs(i / len(a) - j / len(b)))
    if distance == 0:
        return 0.0, 1.0
    n_eff = len(a) * len(b) / (len(a) + len(b))
    root = math.sqrt(n_eff)
    lam = (root + 0.12 + 0.11 / root) * distance
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * lam * lam)
        total += term if k % 2 else -term
        if term < 1e-12:
            break
    return distance, min(1.0, max(0.0, 2.0 * total))


def _two_proportion_p(k1, n1, k2, n2):
    """Two-sided z-test p for p2 vs p1 (pooled)."""
    if n1 == 0 or n2 == 0:
        return None
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0 if p1 == p2 else 0.0
    z = abs(p2 - p1) / se
    return math.erfc(z / math.sqrt(2.0))


def period_shift_alarm(reference_cases, current_cases,
                       score_type="probabilities",
                       ask_budget=0.10, threshold=None,
                       ks_alarm=0.10, ks_watch=0.05,
                       ask_alarm=0.05, ask_watch=0.03,
                       alpha=0.01, min_cases=100):
    """Unlabelled period-shift alarm from the score distribution.

    Compares reference-period cases with current cases, no gold
    anywhere: KS distance between margin distributions (plus
    top1/entropy KS, reported), mean differences, ask rate at
    the reference budget threshold (or caller threshold) in
    both periods, and top-choice label-mix total variation when
    every case has the same candidate count (reported, never a
    trigger -- label mix can shift benignly).

    Frozen rule: alarm when (KS_margin >= ks_alarm and KS
    p < alpha) or (|ask-rate difference| >= ask_alarm and
    two-proportion p < alpha); "watch" when KS_margin >=
    ks_watch or |ask difference| >= ask_watch; else
    "no_alarm". Effect sizes gate first: with thousands of
    cases a p-value alone fires on trivia. Below min_cases on
    either side, alarm=None / "abstain_insufficient_data" --
    no false reassurance from a tiny batch.

    Read it for what it is: score-distribution shift, not error
    shift. A confident-but-stale level shift with flat margins
    is invisible here (Amazon 2026-12-22: error 0.046 -> 0.068,
    mean margin 0.891 -> 0.888), and a margin shift can occur
    with flat error (case-mix change). An alarm says "label a
    recent audit window and run drift_diagnosis"; no alarm
    never says "no drift".
    """
    _validate_score_type(score_type)
    ask_budget = _validate_unit_interval(ask_budget, "ask_budget")
    ks_alarm = _as_finite_float(ks_alarm, "ks_alarm")
    ks_watch = _as_finite_float(ks_watch, "ks_watch")
    ask_alarm = _as_finite_float(ask_alarm, "ask_alarm")
    ask_watch = _as_finite_float(ask_watch, "ask_watch")
    if not 0 <= ks_watch <= ks_alarm <= 1:
        raise ValueError("need 0 <= ks_watch <= ks_alarm <= 1")
    if not 0 <= ask_watch <= ask_alarm <= 1:
        raise ValueError(
            "need 0 <= ask_watch <= ask_alarm <= 1")
    alpha = _as_finite_float(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    min_cases = _validate_positive_int(min_cases, "min_cases")
    if threshold is not None:
        threshold = _as_finite_float(threshold, "threshold")

    def rows_of(cases):
        out = []
        for scores in _validate_cases(cases):
            values = _as_list(scores)
            sig = signals(values, score_type)
            out.append({
                "margin": sig["margin"], "top1": sig["top1"],
                "entropy": sig["entropy"],
                "choice": sig["choice"],
                "n_candidates": len(values)})
        return out

    ref = rows_of(reference_cases)
    cur = rows_of(current_cases)
    if threshold is None:
        threshold = _budget_threshold_from_margins(
            [r["margin"] for r in ref], ask_budget)
        threshold_source = "reference ask_budget=%g quantile" \
            % ask_budget
    else:
        threshold_source = "caller threshold"

    ks_margin, ks_margin_p = _ks_statistic(
        [r["margin"] for r in ref], [r["margin"] for r in cur])
    ks_top1, ks_top1_p = _ks_statistic(
        [r["top1"] for r in ref], [r["top1"] for r in cur])
    ks_entropy, ks_entropy_p = _ks_statistic(
        [r["entropy"] for r in ref],
        [r["entropy"] for r in cur])

    ref_asked = sum(1 for r in ref if r["margin"] < threshold)
    cur_asked = sum(1 for r in cur if r["margin"] < threshold)
    ref_ask = ref_asked / len(ref)
    cur_ask = cur_asked / len(cur)
    ask_diff = cur_ask - ref_ask
    ask_p = _two_proportion_p(ref_asked, len(ref),
                              cur_asked, len(cur))

    widths = {r["n_candidates"] for r in ref + cur}
    if len(widths) == 1:
        width = widths.pop()

        def mix(rows):
            counts = [0] * width
            for r in rows:
                counts[r["choice"]] += 1
            return [c / len(rows) for c in counts]

        label_mix_tv = 0.5 * sum(
            abs(a - b) for a, b in zip(mix(ref), mix(cur)))
    else:
        label_mix_tv = None

    reasons = []
    if min(len(ref), len(cur)) < min_cases:
        alarm, level = None, "abstain_insufficient_data"
        reasons.append(
            "min(reference, current) n=%d < min_cases %d: "
            "distribution comparison would be noise; collect "
            "more current cases before reading an alarm either "
            "way" % (min(len(ref), len(cur)), min_cases))
    else:
        ks_fires = ks_margin >= ks_alarm \
            and ks_margin_p is not None and ks_margin_p < alpha
        ask_fires = abs(ask_diff) >= ask_alarm \
            and ask_p is not None and ask_p < alpha
        if ks_fires:
            reasons.append(
                "margin distribution shifted: KS=%.3f "
                "(>= %.3f), p=%.3g" % (ks_margin, ks_alarm,
                                       ks_margin_p))
        if ask_fires:
            reasons.append(
                "ask rate at the reference threshold moved "
                "%.3f -> %.3f (diff %+.3f, p=%.3g): the "
                "threshold now answers a different margin "
                "distribution" % (ref_ask, cur_ask, ask_diff,
                                  ask_p))
        if ks_fires or ask_fires:
            alarm, level = True, "alarm"
            reasons.append(
                "label a recent audit window and run "
                "drift_diagnosis / recalibration_plan; this "
                "alarm used no gold and cannot say whether "
                "error moved")
        elif ks_margin >= ks_watch \
                or abs(ask_diff) >= ask_watch:
            alarm, level = False, "watch"
            reasons.append(
                "score distribution moved below alarm size "
                "(KS_margin=%.3f, ask diff %+.3f): watch, "
                "and label an audit window if it persists"
                % (ks_margin, ask_diff))
        else:
            alarm, level = False, "no_alarm"
            reasons.append(
                "no material score-distribution shift "
                "(KS_margin=%.3f, ask diff %+.3f); this does "
                "not rule out a confident-but-stale error "
                "shift with flat margins"
                % (ks_margin, ask_diff))

    return {
        "alarm": alarm,
        "level": level,
        "reasons": reasons,
        "n_reference": len(ref),
        "n_current": len(cur),
        "score_type": score_type,
        "ask_budget": ask_budget,
        "threshold": (None if threshold == float("inf")
                      else threshold),
        "threshold_always_ask": threshold == float("inf"),
        "threshold_source": threshold_source,
        "ks_margin": ks_margin,
        "ks_margin_p": ks_margin_p,
        "ks_top1": ks_top1,
        "ks_top1_p": ks_top1_p,
        "ks_entropy": ks_entropy,
        "ks_entropy_p": ks_entropy_p,
        "mean_margin_reference": _mean(
            [r["margin"] for r in ref]),
        "mean_margin_current": _mean(
            [r["margin"] for r in cur]),
        "mean_margin_diff_current_minus_reference": (
            _mean([r["margin"] for r in cur])
            - _mean([r["margin"] for r in ref])),
        "mean_top1_diff_current_minus_reference": (
            _mean([r["top1"] for r in cur])
            - _mean([r["top1"] for r in ref])),
        "mean_entropy_diff_current_minus_reference": (
            _mean([r["entropy"] for r in cur])
            - _mean([r["entropy"] for r in ref])),
        "ask_rate_reference": ref_ask,
        "ask_rate_current": cur_ask,
        "ask_rate_diff_current_minus_reference": ask_diff,
        "ask_rate_diff_p": ask_p,
        "label_mix_total_variation": label_mix_tv,
        "caveats": [
            "unlabelled alarm: detects score-distribution "
            "shift, not error shift; a confident-but-stale "
            "level shift with flat margins is invisible here",
            "case-mix change (different users, topics, "
            "difficulty) shifts margins without any "
            "staleness; confirm with labelled audit gold "
            "(drift_diagnosis) before recalibrating",
            "no alarm is not evidence of no drift, "
            "especially below min_cases or when margins are "
            "saturated near 1",
        ],
        "basis": ("margin/score distribution comparison, no "
                  "gold; frozen effect-size gates in "
                  "experiments/revival-2026-12-22/staleness/"
                  "PROTOCOL.md"),
    }
