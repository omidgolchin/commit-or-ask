"""Thin adapters to adjacent libraries: wrap, don't rebuild.

Each function here consumes the *output shape* of a mature
neighbouring library -- duck-typed, importing nothing -- and
hands this library's core decision what it needs:

- conformal prediction sets (MAPIE ``predict`` second output,
  crepes ``predict_set``) -> commit singleton / ask otherwise,
  priced and measured against gold when gold exists;
- conformal p-values (crepes ``predict_p``) -> gate cases;
- an external calibrator (netcal ``transform``, any
  ``transform(confidences)``) -> calibrated gate cases;
- drift-detector verdicts (alibi-detect ``predict`` dict,
  Evidently report dict) -> one normalised verdict naming the
  next step (recalibrate / keep watching);
- active-learning query indices (modAL ``query`` shape) from
  the label-next ranking, plus a modAL-shaped query strategy;
- explanation values (SHAP-style per-feature values) attached
  to review-queue rows for the human answering the ask.

Guarantees stay with the library that made them: a conformal
set's coverage is MAPIE's/crepes' claim under their assumptions;
this module only prices acting on the set. Nothing here imports
the wrapped library, and every adapter validates shape and
fails with the fix named rather than guessing.
"""

import math
import warnings
from dataclasses import dataclass

from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.gate import AdapterResult, KNOWN_WRONG

def _resolve_ratio(cost_ratio, illustrative_prices, door,
                   priced):
    """No silent prices: resolve cost_ratio only when a priced
    loss will actually be computed (gold present); an unpriced
    summary needs no declared price. A supplied ratio is always
    validated. Returns (cost_ratio_or_None, assumed)."""
    if not priced:
        if cost_ratio is not None:
            cost_ratio = _finite(cost_ratio, "cost_ratio")
            if cost_ratio <= 0:
                raise ValueError("cost_ratio must be positive")
        return cost_ratio, {}
    values, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0)},
        illustrative_prices=illustrative_prices, door=door)
    cost_ratio = _finite(values["cost_ratio"], "cost_ratio")
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    return cost_ratio, assumed


ASK_LOSS_MODEL = (
    "perfect-resolution: an ask costs 1 and fully resolves "
    "the case (answer_reliability=1.0); priced losses here "
    "charge no residual error cost on asks")

INTEROP_CAVEAT = (
    "Adapters consume other libraries' outputs duck-typed and "
    "import none of them. Coverage/calibration/drift claims "
    "belong to the producing library under its assumptions; "
    "commit-or-ask only prices and measures acting on them.")


def _tolist(x):
    return x.tolist() if hasattr(x, "tolist") else x


def _rows(x, name):
    x = _tolist(x)
    if isinstance(x, (str, bytes)) or not hasattr(x, "__iter__"):
        raise ValueError("%s must be a sequence of rows" % name)
    out = []
    for row in x:
        row = _tolist(row)
        if isinstance(row, (str, bytes)) or not hasattr(
                row, "__iter__"):
            raise ValueError(
                "%s rows must be sequences, got %r" % (name, row))
        out.append(list(row))
    if not out:
        raise ValueError("%s is empty" % name)
    return out


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError("%s must be a number, got %r"
                         % (name, value))
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r"
                         % (name, value))
    if not math.isfinite(out):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return out


def _gold_index(gold, labels):
    if gold is None or gold == KNOWN_WRONG:
        return gold
    if gold in labels:
        return labels.index(gold)
    if isinstance(gold, bool):
        raise ValueError("gold %r is not among labels %r"
                         % (gold, labels))
    try:
        idx = int(gold)
    except (TypeError, ValueError):
        raise ValueError("gold %r is not among labels %r"
                         % (gold, labels))
    if float(gold) != idx or not 0 <= idx < len(labels):
        raise ValueError("gold index %r out of range for %d labels"
                         % (gold, len(labels)))
    return idx


# -- conformal prediction sets --------------------------------------

@dataclass
class PredictionSetResult:
    """Commit/ask decisions read off prediction sets.

    rows: per case dicts (index, set labels, size, action
    commit/ask, choice label or None, reason). summary: ask
    rate and, when gold is given, empirical set coverage,
    wrong-singleton rate, and priced loss of the
    singleton-commit rule vs always-commit-top (needs scores
    for the top pick; without scores the baseline is
    always-commit-first-set-member, named as such).
    set_cases: SetCase-ready dicts for non-empty sets, for
    SetGate when scores are supplied.
    """
    rows: list
    summary: dict
    set_cases: list


def _set_members(row, labels, name):
    """One prediction set -> member indices.

    Accepts a boolean/0-1 membership row aligned with labels
    (MAPIE/crepes binary form) or a list of member labels or
    indices (crepes labels=True form). Ambiguity guard: a
    0/1 row whose length equals the label count is read as
    membership -- that is both libraries' binary contract.
    """
    row = list(row)
    if len(row) == len(labels) and all(
            isinstance(v, bool) or v in (0, 1, 0.0, 1.0)
            for v in row):
        return [i for i, v in enumerate(row) if v]
    members = []
    for v in row:
        idx = _gold_index(v, labels)
        if idx is None or idx == KNOWN_WRONG:
            raise ValueError("%s member %r is not a label" % (name, v))
        if idx not in members:
            members.append(idx)
    return members


def from_prediction_sets(sets, labels, scores=None, gold=None,
                         alpha_index=0, cost_ratio=None,
                         case_ids=None, groups=None,
                         illustrative_prices=False):
    """Price acting on conformal prediction sets.

    sets: MAPIE's second ``predict`` output, shape
    (n, n_classes, n_alphas) of booleans -- pass alpha_index
    for the alpha you chose; or crepes ``predict_set`` output:
    (n, n_classes) binary rows, or per-case member label lists
    (labels=True). labels: class labels in column order.
    scores: optional candidate scores per case (for the
    always-commit baseline and SetGate-ready set_cases).
    gold: optional true labels/indices.

    Rule priced: commit iff the set is a singleton; ask on
    empty (no label survives -- the model abstains) and on
    multi-member sets (the set itself is the clarification
    question). The conformal coverage guarantee, if any, is
    the producing library's; summary reports empirical
    coverage on your gold, never a guarantee.

    Breaking (no silent prices): cost_ratio defaults to None;
    with gold (a priced loss) declare it or pass
    illustrative_prices=True for the old cost_ratio=20,
    labelled illustrative_prices/prices_assumed in summary.
    Without gold nothing is priced and no price is required.
    """
    labels = list(labels)
    if len(labels) < 2:
        raise ValueError("need at least two labels")
    if len(set(map(repr, labels))) != len(labels):
        raise ValueError("duplicate labels %r" % (labels,))
    raw = _rows(sets, "sets")
    # MAPIE 3-D: rows are (n_classes, n_alphas) grids.
    if raw and raw[0] and isinstance(
            _tolist(raw[0][0]), (list, tuple)):
        grids = [_rows(r, "sets[%d]" % i) for i, r in enumerate(raw)]
        n_alpha = len(grids[0][0]) if grids[0] else 0
        if not 0 <= alpha_index < max(n_alpha, 1):
            raise ValueError(
                "alpha_index %r out of range: sets carry %d "
                "alpha level(s)" % (alpha_index, n_alpha))
        member_rows = []
        for i, grid in enumerate(grids):
            if len(grid) != len(labels):
                raise ValueError(
                    "sets[%d] has %d class rows for %d labels"
                    % (i, len(grid), len(labels)))
            member_rows.append([grid[c][alpha_index]
                                for c in range(len(labels))])
    else:
        if alpha_index != 0:
            warnings.warn(
                "alpha_index=%r ignored: sets are 2-D (one "
                "confidence level)" % (alpha_index,),
                UserWarning, stacklevel=2)
        member_rows = raw
    n = len(member_rows)
    score_rows = None
    if scores is not None:
        score_rows = _rows(scores, "scores")
        if len(score_rows) != n:
            raise ValueError("scores has %d rows for %d sets"
                             % (len(score_rows), n))
        for i, row in enumerate(score_rows):
            if len(row) != len(labels):
                raise ValueError(
                    "scores[%d] has %d entries for %d labels"
                    % (i, len(row), len(labels)))
            score_rows[i] = [_finite(v, "scores[%d]" % i)
                             for v in row]
    gold = list(gold) if gold is not None else [None] * n
    case_ids = (list(case_ids) if case_ids is not None
                else [None] * n)
    groups = list(groups) if groups is not None else [None] * n
    if not (len(gold) == len(case_ids) == len(groups) == n):
        raise ValueError("gold/case_ids/groups must align with "
                         "sets (%d)" % n)
    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices, "from_prediction_sets",
        priced=any(g is not None and g != KNOWN_WRONG
                   for g in gold))
    rows, set_cases = [], []
    asks = empty = multi = 0
    covered = gold_known = wrong_single = committed = 0
    loss_rule = loss_always = priced = 0.0
    for i in range(n):
        members = _set_members(member_rows[i], labels,
                               "sets[%d]" % i)
        g = _gold_index(gold[i], labels)
        if len(members) == 1:
            action, choice, reason = (
                "commit", members[0], "singleton set")
            committed += 1
        elif not members:
            action, choice, reason = (
                "ask", None, "empty set: no label survives")
            asks += 1
            empty += 1
        else:
            action, choice, reason = (
                "ask", None,
                "%d-member set: ask which" % len(members))
            asks += 1
            multi += 1
        if g is not None and g != KNOWN_WRONG:
            gold_known += 1
            covered += g in members
            if action == "commit":
                wrong_single += choice != g
            top = (max(range(len(labels)),
                       key=lambda c: score_rows[i][c])
                   if score_rows else
                   (members[0] if members else None))
            loss_rule += (1.0 if action == "ask"
                          else cost_ratio * (choice != g))
            if top is not None:
                loss_always += cost_ratio * (top != g)
                priced += 1
        rows.append({
            "index": i, "case_id": case_ids[i],
            "group": groups[i],
            "set": [labels[m] for m in members],
            "size": len(members), "action": action,
            "choice": labels[choice] if choice is not None else None,
            "reason": reason,
            "question": (" or ".join(str(labels[m])
                                     for m in members) + "?"
                         if len(members) > 1 else None),
        })
        if members and score_rows:
            set_cases.append({
                "scores": score_rows[i], "committed": tuple(members),
                "gold": g, "labels": list(labels),
                "case_id": case_ids[i], "group": groups[i]})
    summary = {
        **_price_label(assumed),
        "ask_loss_model": ASK_LOSS_MODEL,
        "n": n, "ask_rate": asks / n, "empty_rate": empty / n,
        "multi_rate": multi / n,
        "mean_set_size": sum(r["size"] for r in rows) / n,
        "caveat": INTEROP_CAVEAT,
    }
    if gold_known:
        summary.update({
            "gold_known": gold_known,
            "empirical_coverage": covered / gold_known,
            "wrong_singleton_rate": (
                wrong_single / committed if committed else None),
            "loss_singleton_rule": loss_rule / gold_known,
            "loss_always_commit": (
                loss_always / priced if priced else None),
            "baseline": ("always-commit top score" if score_rows
                         else "always-commit first set member"),
            "cost_ratio": cost_ratio,
        })
    return PredictionSetResult(rows, summary, set_cases)


def from_conformal_pvalues(pvalues, labels, gold=None,
                           groups=None, case_ids=None):
    """crepes ``predict_p`` output -> gate cases.

    P-values are higher-is-more-plausible candidate scores,
    not probabilities (they need not sum to 1): use
    Gate(score_type="scores"). Returns AdapterResult.
    """
    labels = list(labels)
    rows = _rows(pvalues, "pvalues")
    cases = []
    for i, row in enumerate(rows):
        if len(row) != len(labels):
            raise ValueError(
                "pvalues[%d] has %d entries for %d labels"
                % (i, len(row), len(labels)))
        values = [_finite(v, "pvalues[%d]" % i) for v in row]
        if any(v < 0 or v > 1 for v in values):
            raise ValueError(
                "pvalues[%d] outside [0, 1]: conformal p-values "
                "live there; scores that don't are not p-values"
                % i)
        cases.append(values)
    n = len(cases)
    gold = list(gold) if gold is not None else [None] * n
    groups = list(groups) if groups is not None else [None] * n
    if not (len(gold) == len(groups) == n):
        raise ValueError("gold/groups must align with pvalues")
    return AdapterResult(
        cases, [_gold_index(g, labels) for g in gold],
        [list(labels) for _ in cases], groups,
        case_ids=(list(case_ids) if case_ids is not None
                  else [None] * n))


# -- external calibration -------------------------------------------

def apply_calibrator(cases, calibrator, labels=None, gold=None,
                     groups=None, case_ids=None):
    """Run an external calibrator over candidate confidences.

    calibrator: anything with ``transform(confidences)``
    returning calibrated confidences of the same shape --
    netcal's scaling/binning methods are the reference shape.
    (scikit-learn's CalibratedClassifierCV calibrates from
    features, not confidences: use from_predict_proba on it.)
    Input cases are probability rows; output rows must stay
    probabilities -- a calibrator returning values outside
    [0, 1] or changing shape is an error, not silently fixed.
    Rows are renormalised only if they already nearly sum
    to 1 (within 0.05); otherwise warned, as truncated
    distributions inflate margin/top1.
    Returns AdapterResult for Gate(score_type="probabilities").
    """
    transform = getattr(calibrator, "transform", None)
    if transform is None:
        raise ValueError(
            "calibrator needs transform(confidences) (netcal "
            "shape); feature-based calibrators such as "
            "CalibratedClassifierCV go through from_predict_proba")
    rows = _rows(cases, "cases")
    width = len(rows[0])
    clean = []
    for i, row in enumerate(rows):
        if len(row) != width:
            raise ValueError("cases[%d] width %d != %d"
                             % (i, len(row), width))
        values = [_finite(v, "cases[%d]" % i) for v in row]
        if any(v < 0 or v > 1 for v in values):
            raise ValueError(
                "cases[%d] outside [0, 1]: calibrators consume "
                "confidences; convert logits first "
                "(to_probabilities)" % i)
        clean.append(values)
    out_rows = _rows(transform(clean), "calibrator output")
    if len(out_rows) != len(clean):
        raise ValueError(
            "calibrator returned %d rows for %d cases"
            % (len(out_rows), len(clean)))
    calibrated, off_sum = [], 0
    for i, row in enumerate(out_rows):
        if len(row) != width:
            raise ValueError(
                "calibrator row %d width %d != %d"
                % (i, len(row), width))
        values = [_finite(v, "calibrator row %d" % i) for v in row]
        if any(v < 0 or v > 1 for v in values):
            raise ValueError(
                "calibrator row %d outside [0, 1]; refusing to "
                "call these probabilities" % i)
        total = sum(values)
        if total <= 0:
            raise ValueError("calibrator row %d sums to 0" % i)
        if abs(total - 1.0) > 0.05:
            off_sum += 1
        calibrated.append([v / total for v in values])
    if off_sum:
        warnings.warn(
            "%d calibrated rows did not sum to 1 and were "
            "renormalised; margin/top1 read on the renormalised "
            "distribution" % off_sum, UserWarning, stacklevel=2)
    n = len(calibrated)
    labels = (list(labels) if labels is not None
              else list(range(width)))
    if len(labels) != width:
        raise ValueError("labels must match case width %d" % width)
    gold = list(gold) if gold is not None else [None] * n
    groups = list(groups) if groups is not None else [None] * n
    if not (len(gold) == len(groups) == n):
        raise ValueError("gold/groups must align with cases")
    return AdapterResult(
        calibrated, [_gold_index(g, labels) for g in gold],
        [list(labels) for _ in calibrated], groups,
        case_ids=(list(case_ids) if case_ids is not None
                  else [None] * n))


# -- drift verdicts ---------------------------------------------------

def _find_key(obj, keys, depth=0):
    if depth > 6:
        return None
    if isinstance(obj, dict):
        for key in keys:
            if key in obj:
                return obj[key]
        for value in obj.values():
            found = _find_key(value, keys, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            found = _find_key(value, keys, depth + 1)
            if found is not None:
                return found
    return None


def drift_verdict(result):
    """Normalise a drift detector's verdict; name the next step.

    Accepts alibi-detect's ``predict`` dict
    (``{"data": {"is_drift": 0/1, "p_val": ..., "threshold":
    ...}}``) and Evidently report dicts (``snapshot.dict()`` /
    ``as_dict()`` shapes carrying ``dataset_drift`` /
    ``drift_share`` / ``share_of_drifted_columns``), searched
    recursively because Evidently nests metrics by version.
    Returns {drifted, source, detail, next_step}: drifted
    means the gate's calibration population may no longer
    match production -- next step is recalibration on recent
    labelled data (recalibration_plan / age_report), not a
    threshold tweak. A dict with no recognisable verdict is
    an error naming what was looked for, never a silent
    "no drift".
    """
    if not isinstance(result, dict):
        raise ValueError(
            "drift result must be a dict (alibi-detect predict "
            "output or Evidently snapshot dict), got %r"
            % type(result).__name__)
    data = result.get("data")
    if isinstance(data, dict) and "is_drift" in data:
        drifted = bool(data["is_drift"])
        detail = {k: _tolist(data[k]) for k in
                  ("p_val", "threshold", "distance")
                  if k in data}
        source = "alibi-detect"
    else:
        flag = _find_key(result, ("dataset_drift",))
        share = _find_key(result, ("drift_share",
                                   "share_of_drifted_columns",
                                   "share_of_drifted_features"))
        if flag is None and share is None:
            raise ValueError(
                "no drift verdict found: looked for alibi-detect "
                "data.is_drift and Evidently dataset_drift / "
                "drift_share; pass the detector's predict dict "
                "or snapshot.dict()")
        drifted = bool(flag) if flag is not None else share > 0
        detail = {"dataset_drift": flag, "drift_share": share}
        source = "evidently"
    return {
        "drifted": drifted, "source": source, "detail": detail,
        "next_step": (
            "recalibrate the gate on recent labelled data "
            "(recalibration_plan for how much, age_report for "
            "whether error actually rose); until then treat "
            "thresholds as stale and prefer asking"
            if drifted else
            "keep watching; no recalibration indicated by "
            "this verdict alone"),
        "caveat": INTEROP_CAVEAT,
    }


# -- active learning --------------------------------------------------

def active_learning_indices(gate, cases, budget, labels=None):
    """Indices to label next, modAL ``query`` shape.

    Returns (indices, rows): indices into cases, most
    valuable first (rank_label_next: near the fitted
    threshold, where a label flips decisions), rows the
    ranking dicts. budget caps the batch. This is the
    commit/ask answer to "which labels buy the most
    threshold certainty", complementing modAL's uncertainty
    sampling, which ranks by model doubt alone.
    """
    from commit_or_ask.adapters import rank_label_next
    if isinstance(budget, bool) or int(budget) != budget \
            or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    rows = rank_label_next(gate, cases, labels=labels,
                           limit=int(budget))
    return [row["index"] for row in rows], rows


def modal_query_strategy(gate, score_fn):
    """A modAL-shaped query strategy backed by the gate.

    modAL calls ``strategy(classifier, X, n_instances=...)``
    and expects ``(indices, X[indices])``. score_fn(classifier,
    X) must return candidate-score rows for X (e.g. via
    classifier.predict_proba). The returned callable ranks by
    label-next value against the fitted gate instead of raw
    uncertainty. X is indexed duck-typed: list slicing or
    array fancy-indexing, whichever X supports.
    """
    def strategy(classifier, X, n_instances=1):
        cases = score_fn(classifier, X)
        indices, _rows_out = active_learning_indices(
            gate, cases, n_instances)
        try:
            picked = X[indices]
        except Exception:
            picked = [X[i] for i in indices]
        return indices, picked
    return strategy


# -- explanations on review rows --------------------------------------

def attach_explanations(rows, explanations, feature_names=None,
                        top=3):
    """Attach top explanation features to review-queue rows.

    explanations: per-row feature values -- SHAP-style arrays
    (one value per feature), dicts feature->value, or
    (feature, value) pairs -- aligned with rows by position,
    or a dict case_id -> values when rows carry case_id.
    Each row gains ``explanation``: top-|value| (feature,
    value) pairs, and ``explanation_text`` for the human
    answering the ask. Explanations never change the
    ranking or the decision; they are reviewer context, and
    their fidelity is the explaining library's claim.
    Returns new row dicts; inputs are not mutated.
    """
    rows = [dict(r) for r in rows]
    if isinstance(explanations, dict):
        aligned = []
        for row in rows:
            key = row.get("case_id")
            if key not in explanations:
                raise ValueError(
                    "no explanation for case_id %r" % (key,))
            aligned.append(explanations[key])
    else:
        aligned = list(explanations)
        if len(aligned) != len(rows):
            raise ValueError(
                "%d explanations for %d rows"
                % (len(aligned), len(rows)))
    for row, expl in zip(rows, aligned):
        expl = _tolist(expl)
        if isinstance(expl, dict):
            pairs = list(expl.items())
        elif expl and isinstance(_tolist(expl[0]), (list, tuple)):
            pairs = [(p[0], p[1]) for p in expl]
        else:
            names = (list(feature_names) if feature_names
                     is not None
                     else ["f%d" % i for i in range(len(expl))])
            if len(names) != len(expl):
                raise ValueError(
                    "feature_names has %d entries for %d values"
                    % (len(names), len(expl)))
            pairs = list(zip(names, expl))
        ranked = sorted(
            ((str(name), _finite(value, "explanation value"))
             for name, value in pairs),
            key=lambda p: -abs(p[1]))[:top]
        row["explanation"] = ranked
        row["explanation_text"] = ", ".join(
            "%s %+.3g" % pair for pair in ranked)
    return rows


# -- regression intervals, rejection masks, eval scores -------------

def from_prediction_intervals(intervals, threshold, estimates=None,
                              gold=None, cost_ratio=None,
                              case_ids=None,
                              illustrative_prices=False):
    """Price acting on regression prediction intervals.

    intervals: (lower, upper) per case -- MAPIE
    ``predict_interval``, crepes ``predict_int``, or any
    interval producer. threshold: the action boundary the
    estimate is compared against (accept if estimate >=
    threshold, say). Rule priced: commit when the whole
    interval sits one side of the threshold; ask when it
    straddles it -- width alone is not the signal, distance
    to the decision boundary is. estimates defaults to
    interval midpoints (named in summary). gold: optional
    true values; priced loss counts a wrong-side commit at
    cost_ratio, an ask at 1. Interval coverage remains the
    producing library's claim.

    Breaking (no silent prices): cost_ratio defaults to None;
    with gold declare it or pass illustrative_prices=True for
    the old cost_ratio=20, labelled in summary. Without gold
    nothing is priced and no price is required.
    """
    rows_in = _rows(intervals, "intervals")
    threshold = _finite(threshold, "threshold")
    n = len(rows_in)
    estimates = (list(estimates) if estimates is not None
                 else [None] * n)
    gold = list(gold) if gold is not None else [None] * n
    case_ids = (list(case_ids) if case_ids is not None
                else [None] * n)
    if not (len(estimates) == len(gold) == len(case_ids) == n):
        raise ValueError("estimates/gold/case_ids must align "
                         "with intervals")
    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices,
        "from_prediction_intervals",
        priced=any(g is not None for g in gold))
    rows, asks = [], 0
    covered = gold_known = wrong = committed = 0
    loss_rule = loss_always = 0.0
    for i, pair in enumerate(rows_in):
        if len(pair) != 2:
            raise ValueError(
                "intervals[%d] must be (lower, upper)" % i)
        lo = _finite(pair[0], "intervals[%d] lower" % i)
        hi = _finite(pair[1], "intervals[%d] upper" % i)
        if hi < lo:
            raise ValueError(
                "intervals[%d] upper below lower" % i)
        est = (_finite(estimates[i], "estimates[%d]" % i)
               if estimates[i] is not None else (lo + hi) / 2)
        if lo >= threshold:
            action, side = "commit", "above"
        elif hi < threshold:
            action, side = "commit", "below"
        else:
            action, side = "ask", None
            asks += 1
        if action == "commit":
            committed += 1
        if gold[i] is not None:
            g = _finite(gold[i], "gold[%d]" % i)
            gold_known += 1
            covered += lo <= g <= hi
            true_side = "above" if g >= threshold else "below"
            if action == "commit" and side != true_side:
                wrong += 1
            loss_rule += (1.0 if action == "ask" else
                          cost_ratio * (side != true_side))
            est_side = "above" if est >= threshold else "below"
            loss_always += cost_ratio * (est_side != true_side)
        rows.append({
            "index": i, "case_id": case_ids[i], "lower": lo,
            "upper": hi, "width": hi - lo, "estimate": est,
            "action": action, "side": side,
            "reason": ("interval straddles threshold"
                       if action == "ask" else
                       "interval wholly %s threshold" % side)})
    summary = {**_price_label(assumed),
               "ask_loss_model": ASK_LOSS_MODEL,
               "n": n, "ask_rate": asks / n,
               "mean_width": sum(r["width"] for r in rows) / n,
               "estimates": ("supplied" if estimates[0] is not None
                             or n == 0 else "interval midpoints"),
               "caveat": INTEROP_CAVEAT}
    if gold_known:
        summary.update({
            "gold_known": gold_known,
            "empirical_coverage": covered / gold_known,
            "wrong_commit_rate": (wrong / committed
                                  if committed else None),
            "loss_interval_rule": loss_rule / gold_known,
            "loss_always_commit_estimate":
                loss_always / gold_known,
            "cost_ratio": cost_ratio})
    return PredictionSetResult(rows, summary, [])


def from_rejection_mask(confidences, rejected, labels=None,
                        choices=None, gold=None, cost_ratio=None,
                        case_ids=None,
                        illustrative_prices=False):
    """Price a selective model's existing reject rule.

    confidences: per-case confidence (incerto
    ``return_confidence``, scikit-fallback acceptance scores,
    any selective head). rejected: boolean mask from their
    rule. choices/gold: predicted/true label or index.
    Returns rows + summary pricing their rule (ask on
    rejected, commit otherwise) against always-commit, so a
    coverage-constrained policy can be compared with the
    cost-priced gate on the same cases. Confidence is not
    assumed to be P(correct); it is carried for ranking.

    Breaking (no silent prices): cost_ratio defaults to None;
    with gold+choices (a priced loss) declare it or pass
    illustrative_prices=True for the old cost_ratio=20,
    labelled in summary. Unpriced calls need no price.
    """
    confidences = [_finite(c, "confidences")
                   for c in _tolist(confidences)]
    rejected = [bool(r) for r in _tolist(rejected)]
    n = len(confidences)
    if not n or len(rejected) != n:
        raise ValueError("confidences/rejected must align, "
                         "non-empty")
    choices = list(choices) if choices is not None else [None] * n
    gold = list(gold) if gold is not None else [None] * n
    case_ids = (list(case_ids) if case_ids is not None
                else [None] * n)
    if not (len(choices) == len(gold) == len(case_ids) == n):
        raise ValueError("choices/gold/case_ids must align")
    cost_ratio, assumed = _resolve_ratio(
        cost_ratio, illustrative_prices, "from_rejection_mask",
        priced=any(g is not None and c is not None
                   for g, c in zip(gold, choices)))
    rows, asks = [], 0
    known = wrong = committed = 0
    loss_rule = loss_always = 0.0
    for i in range(n):
        action = "ask" if rejected[i] else "commit"
        asks += rejected[i]
        committed += not rejected[i]
        if gold[i] is not None and choices[i] is not None:
            known += 1
            is_wrong = choices[i] != gold[i]
            wrong += is_wrong and not rejected[i]
            loss_rule += (1.0 if rejected[i]
                          else cost_ratio * is_wrong)
            loss_always += cost_ratio * is_wrong
        rows.append({
            "index": i, "case_id": case_ids[i],
            "confidence": confidences[i], "action": action,
            "choice": choices[i],
            "reason": ("rejected by selective rule"
                       if rejected[i] else "accepted")})
    summary = {**_price_label(assumed),
               "ask_loss_model": ASK_LOSS_MODEL,
               "n": n, "ask_rate": asks / n,
               "caveat": INTEROP_CAVEAT}
    if known:
        summary.update({
            "gold_known": known,
            "wrong_commit_rate": (wrong / committed
                                  if committed else None),
            "loss_reject_rule": loss_rule / known,
            "loss_always_commit": loss_always / known,
            "cost_ratio": cost_ratio})
    return PredictionSetResult(rows, summary, [])


def from_evaluation_scores(records, score, gold=None,
                           case_id=None, provenance=None):
    """LLM-eval score rows (Ragas/TruLens exports) -> cases.

    records: iterable of dicts (one evaluated response each).
    score: key holding the judge/metric score in [0, 1], or
    a list of keys for several metrics. gold: optional key
    (or per-record values via a list) with human accept/
    reject truth. Each case becomes a two-candidate problem
    (accept score vs 1-score) so the gate can price
    auto-accept vs human review -- but a judge score is NOT
    P(correct): calibrate the gate on human-labelled records
    before trusting its threshold, and pass provenance=
    (judge model/metric name) so reports can name it.
    Returns AdapterResult with labels ["accept", "reject"].
    """
    records = list(records)
    if not records:
        raise ValueError("records is empty")
    keys = [score] if isinstance(score, str) else list(score)
    cases, gold_out, case_ids = [], [], []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(
                "records[%d] must be a dict of eval fields" % i)
        values = []
        for key in keys:
            if key not in rec:
                raise ValueError(
                    "records[%d] missing score key %r" % (i, key))
            v = _finite(rec[key], "records[%d][%r]" % (i, key))
            if v < 0 or v > 1:
                raise ValueError(
                    "records[%d][%r]=%r outside [0, 1]; rescale "
                    "judge scores before pricing them"
                    % (i, key, v))
            values.append(v)
        s = sum(values) / len(values)
        cases.append([s, 1.0 - s])
        if gold is None:
            gold_out.append(None)
        elif isinstance(gold, str):
            g = rec.get(gold)
            gold_out.append(None if g is None
                            else 0 if g else 1)
        else:
            g = list(gold)[i]
            gold_out.append(None if g is None else 0 if g else 1)
        case_ids.append(rec.get(case_id) if case_id else None)
    if provenance is None:
        warnings.warn(
            "no provenance= given: name the judge/metric that "
            "produced these scores so reports can cite it; a "
            "judge score is not P(correct) until calibrated "
            "on human labels", UserWarning, stacklevel=2)
    result = AdapterResult(
        cases, gold_out, [["accept", "reject"]] * len(cases),
        [provenance] * len(cases), case_ids=case_ids)
    return result
