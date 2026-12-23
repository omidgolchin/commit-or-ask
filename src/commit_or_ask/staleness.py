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
import warnings

from .gate import (
    Gate,
    KNOWN_WRONG,
    _as_finite_float,
    _as_list,
    _auroc_rows,
    _normalise_gold,
    _normalise_labels,
    _validate_cost_ratio,
    _validate_score_type,
    _validate_unit_interval,
    fit_temperature,
    signals,
    to_probabilities,
)

_CAVEAT = (
    "age is a proxy for staleness, not a measurement; half_life "
    "is caller-chosen, not learned; a confident-but-stale case "
    "cannot be identified per case without gold")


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


def age_weighted_cases(cases, ages, half_life,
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
                   ask_budget, min_gold_per_bin):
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
    base = {"n_known_gold": n_known,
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
        gate = Gate(signal="margin", cost_ratio=cost_ratio,
                    score_type=score_type)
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
               ask_budget, budget["ask_rate"])),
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
               score_type="probabilities", cost_ratio=20.0,
               ask_budget=0.10, min_gold_per_bin=100):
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
    """
    _validate_score_type(score_type)
    cost_ratio = _validate_cost_ratio(cost_ratio)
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
                ask_budget, min_gold_per_bin) if n else {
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
            "Candidate defences: age_weighted_cases before the "
            "gate, per-age thresholds where bins have enough "
            "gold, or refreshing context past an age limit. "
            "Verify before weighting: a between-bin gradient "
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
            "where bins allow, and age weighting as a "
            "sensitivity check, are the candidate defences"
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
           report["age_mean"], report["score_type"]),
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
