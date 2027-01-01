"""Assurance around the gate: certified ceilings, recalibration,
threshold-free ranking quality, and break-even sensitivity.

Why this module exists (literature review 2026-12-30,
experiments/lit-review-2026-12-30/): the core priced threshold
is old (Chow 1970) and the library's budget/ceiling doors are
calibration point estimates with no finite-sample guarantee.
The buildable value left is guarantee semantics and honest
sensitivity, not new doors:

- certified_threshold: Learn-then-Test style (Angelopoulos et
  al., arXiv:2110.01052). A pre-specified grid of thresholds is
  tested against a risk ceiling alpha; the certified set is
  returned and the cheapest-ask member chosen. Guarantee type
  is named on the result: high-probability (1-delta over the
  calibration draw), not expectation.
- crc_threshold: conformal risk control style (Angelopoulos
  et al., ICLR 2024, arXiv:2208.02814). Expectation ceiling
  for the monotone wrong-commit loss only. Total priced loss
  is NOT monotone in the threshold (asking more first helps,
  then hurts), so neither function certifies total loss or
  delta_L; asking for that is an error, not a silent
  approximation. Selective risk is a ratio, not the
  expectation of a bounded per-case loss, so CRC refuses it;
  Learn-then-Test handles it by conditioning on the committed
  count.
- recalibrate: Platt / beta / isotonic recalibrators raced
  against identity under cross-validation (do-no-harm: a
  recalibrator must beat doing nothing out-of-fold before it
  is chosen). Identity winning is a real outcome and is
  reported, not hidden.
- aurc_report: area under the risk-coverage curve and excess
  AURC over the oracle ordering -- the citable threshold-free
  summary of how well the signal ranks errors.
- sensitivity_curves / break_even_prices: where the gate
  stops paying, over ask cost (cost_ratio) and expert
  accuracy (answer_reliability). Curves refit the threshold
  at each price on calibration and measure on test;
  break_even_prices is the exact analytic crossing for one
  frozen deployed threshold.

Guarantee assumptions, stated on every result: calibration
and deployment cases i.i.d. from the same distribution (LTT)
or exchangeable (CRC), threshold grid fixed before seeing
calibration data. A grid chosen from the calibration
confidences voids the LTT statement; the default grid is
fixed in advance for signals on [0, 1].
"""

from __future__ import annotations

import math
import random

from ._core import _apply_platt_ab, _logit_clipped, _price_label
from ._core import _resolve_prices
from ._core import _sigmoid as _core_sigmoid
from .gate import (
    KNOWN_WRONG, _as_list, _auroc_rows, _best_threshold_rows,
    _ceiling_threshold, _check_aligned, _confidence_and_choice,
    _known_rows, _mean_loss, _normalise_gold, _validate_reliability,
    _validate_score_type, _validate_signal,
)

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Iterable, Sequence
    from .gate import Gate

ASSURANCE_CAVEAT = (
    "Certified ceilings hold only under their stated "
    "assumptions: calibration and deployment cases from the "
    "same distribution (i.i.d. for Learn-then-Test, "
    "exchangeable for conformal risk control), threshold grid "
    "fixed before seeing calibration data. The guarantee "
    "covers the named error metric only -- never total priced "
    "loss or delta_L, which are non-monotone in the "
    "threshold. Under distribution shift the certificate is "
    "void; recalibrate and re-certify."
)

_METRICS = ("selective_risk", "wrong_commit_rate")
_CORRECTIONS = ("auto", "fixed_sequence", "holm", "bonferroni")
_RECALIBRATORS = ("identity", "platt", "beta", "isotonic")


def _rows(cases, gold, signal, score_type):
    _validate_signal(signal)
    _validate_score_type(score_type)
    cases, gold = list(cases), list(gold)
    _check_aligned(("cases", cases), ("gold", gold))
    rows = []
    for scores, g in zip(cases, gold):
        values = _as_list(scores)
        conf, choice = _confidence_and_choice(
            values, signal, score_type)
        gold_index = _normalise_gold(g, len(values))
        if gold_index is None:
            rows.append((conf, None))
        else:
            rows.append((conf, gold_index != KNOWN_WRONG
                         and choice == gold_index))
    return _known_rows(rows, "calibration cases")


def _validate_alpha_delta(alpha, delta=None):
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1), got %r" % alpha)
    if delta is not None:
        delta = float(delta)
        if not math.isfinite(delta) or not 0.0 < delta < 1.0:
            raise ValueError(
                "delta must be in (0, 1), got %r" % delta)
    return alpha, delta


def _validate_metric(metric):
    if metric in ("total_loss", "delta_L", "loss", "priced_loss"):
        raise ValueError(
            "total priced loss cannot be certified this way: it "
            "is non-monotone in the threshold (asking more first "
            "helps, then hurts), so neither Learn-then-Test "
            "monotone testing nor conformal risk control "
            "applies to it. Certify an error component instead "
            "(metric='selective_risk' or 'wrong_commit_rate') "
            "and price the ask side separately with evaluate() "
            "/ sensitivity_curves().")
    if metric not in _METRICS:
        raise ValueError(
            "metric must be one of %s, got %r" % (_METRICS, metric))
    return metric


def _grid(thresholds, signal, score_type):
    if thresholds is None:
        if score_type == "scores" and signal != "entropy":
            raise ValueError(
                "score_type='scores' confidences are on the raw "
                "score scale, so there is no canonical fixed "
                "grid: pass thresholds=[...] chosen before "
                "seeing the calibration data (a grid derived "
                "from the calibration confidences voids the "
                "guarantee)")
        return [i / 100.0 for i in range(101)]
    grid = sorted({float(t) for t in thresholds})
    if not grid or any(not math.isfinite(t) for t in grid):
        raise ValueError(
            "thresholds must be a non-empty list of finite "
            "numbers, fixed before seeing calibration data")
    return grid


def _rates(rows, threshold):
    n = len(rows)
    committed = wrong = 0
    for conf, correct in rows:
        if conf >= threshold:
            committed += 1
            if not correct:
                wrong += 1
    return {
        "threshold": threshold,
        "n": n,
        "committed": committed,
        "wrong_commits": wrong,
        "ask_rate": 1.0 - committed / n,
        "coverage": committed / n,
        "wrong_commit_rate": wrong / n,
        "selective_risk": (wrong / committed) if committed else None,
    }


def _binom_cdf(k, n, p):
    """P(Binomial(n, p) <= k), stable for large n via log terms."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    logp, logq = math.log(p), math.log1p(-p)
    terms = []
    # Recurrence on log pmf avoids a lgamma per term.
    log_term = n * logq
    terms.append(log_term)
    ratio = logp - logq
    for i in range(1, k + 1):
        log_term += math.log(n - i + 1) - math.log(i) + ratio
        terms.append(log_term)
    top = max(terms)
    return min(1.0, math.exp(top)
               * sum(math.exp(t - top) for t in terms))


def _p_value(rates, metric, alpha):
    """Exact binomial p-value for H: true metric > alpha.

    wrong_commit_rate: wrong commits ~ Binomial(n, rate).
    selective_risk: conditional on the committed count m, wrong
    commits ~ Binomial(m, selective risk) because committed
    cases are i.i.d. from the conditional distribution; the
    conditional p-value is therefore also valid unconditionally.
    Observing few wrong commits is evidence against rate > alpha;
    the supremum over rate > alpha is approached at rate = alpha.
    """
    if metric == "wrong_commit_rate":
        return _binom_cdf(rates["wrong_commits"], rates["n"], alpha)
    m = rates["committed"]
    if m == 0:
        # No commits: selective risk is undefined, not 0.
        # Never certify an empty commit set as meeting a
        # selective-risk ceiling.
        return 1.0
    return _binom_cdf(rates["wrong_commits"], m, alpha)


def _insurance(rows, metric, alpha, chosen):
    """Extra ask rate certification costs vs the point ceiling."""
    point = _ceiling_threshold(rows, alpha, metric)
    point_rates = _rates(rows, point)
    out = {
        "point_estimate_threshold": point,
        "point_estimate_ask_rate": point_rates["ask_rate"],
        "insurance_extra_ask_rate": None,
    }
    if chosen is not None:
        out["insurance_extra_ask_rate"] = (
            chosen["ask_rate"] - point_rates["ask_rate"])
    return out


def certified_threshold(
    cases: Iterable[Any],
    gold: Iterable[Any],
    alpha: float = 0.02,
    delta: float = 0.10,
    metric: str = "selective_risk",
    signal: str = "margin",
    score_type: str = "logits",
    thresholds: Iterable[Any] | None = None,
    correction: str = "auto",
) -> dict[str, Any]:
    """Certify thresholds against a risk ceiling, LTT style.

    Tests H_lambda: true `metric` at threshold lambda exceeds
    alpha, over a threshold grid fixed before calibration
    (default 0.00..1.00 by 0.01 for signals on [0, 1]; pass
    thresholds= for raw-score signals or a finer grid -- the
    grid must not be derived from these calibration cases).
    Exact binomial p-values; multiple-testing correction
    controls the family-wise error rate at delta, so with
    probability at least 1-delta over the calibration draw,
    every certified threshold truly meets the ceiling, and
    therefore so does the chosen cheapest-ask (lowest ask
    rate) certified threshold.

    correction="auto": fixed-sequence testing from the most
    conservative threshold down for wrong_commit_rate (risk
    and p-value are monotone in the threshold there, so this
    is exact and powerful); Holm for selective_risk (its
    p-value is not monotone -- a high threshold commits too
    few cases to certify, a lower one may certify easily).
    "bonferroni" is also available.

    Returns a dict: certified thresholds with per-threshold
    calibration rates and p-values, chosen (cheapest-ask
    certified, or None with only_always_ask=True when nothing
    certifies -- asking everything meets wrong_commit_rate
    trivially and has no selective risk, but that is a
    fallback, not a certificate), the point-estimate ceiling
    threshold and the insurance extra ask rate certification
    costs, and the named guarantee with its assumptions.
    """
    metric = _validate_metric(metric)
    alpha, delta = _validate_alpha_delta(alpha, delta)
    if correction not in _CORRECTIONS:
        raise ValueError("correction must be one of %s, got %r"
                         % (_CORRECTIONS, correction))
    if correction == "auto":
        correction = ("fixed_sequence"
                      if metric == "wrong_commit_rate" else "holm")
    rows = _rows(cases, gold, signal, score_type)
    grid = _grid(thresholds, signal, score_type)
    tested = []
    for thr in grid:
        rates = _rates(rows, thr)
        rates["p_value"] = _p_value(rates, metric, alpha)
        rates["certified"] = False
        tested.append(rates)
    if correction == "fixed_sequence":
        for rates in sorted(tested, key=lambda r: -r["threshold"]):
            if rates["p_value"] <= delta:
                rates["certified"] = True
            else:
                break
    elif correction == "bonferroni":
        for rates in tested:
            rates["certified"] = (
                rates["p_value"] <= delta / len(tested))
    else:  # holm
        ordered = sorted(tested, key=lambda r: r["p_value"])
        m = len(ordered)
        for i, rates in enumerate(ordered):
            if rates["p_value"] <= delta / (m - i):
                rates["certified"] = True
            else:
                break
    certified = [r for r in tested if r["certified"]]
    chosen = (min(certified, key=lambda r: r["ask_rate"])
              if certified else None)
    result = {
        "method": "learn_then_test",
        "metric": metric,
        "alpha": alpha,
        "delta": delta,
        "correction": correction,
        "signal": signal,
        "score_type": score_type,
        "n_calibration": len(rows),
        "grid_size": len(grid),
        "certified": certified,
        "chosen": chosen,
        "chosen_threshold": (chosen["threshold"]
                             if chosen else None),
        "only_always_ask": chosen is None,
        "chosen_asks_everything": bool(
            chosen and chosen["ask_rate"] >= 1.0),
        "guarantee": {
            "type": "high_probability",
            "statement": (
                "With probability at least %.3g over the "
                "calibration draw, the true %s of every "
                "certified threshold (hence the chosen one) is "
                "<= alpha=%.3g." % (1.0 - delta, metric, alpha)),
            "assumptions": (
                "calibration and deployment cases i.i.d. from "
                "the same distribution; alpha, delta, metric, "
                "threshold grid and testing order fixed before "
                "seeing calibration data; gold labels correct"),
            "does_not_cover": (
                "total priced loss / delta_L (non-monotone in "
                "the threshold), ask rate, conditional/"
                "subgroup risk, distribution shift"),
        },
        "caveat": ASSURANCE_CAVEAT,
    }
    result.update(_insurance(rows, metric, alpha, chosen))
    if chosen is None:
        result["fallback"] = (
            "no grid threshold certified at alpha=%g, "
            "delta=%g with n=%d: collect more calibration "
            "cases, relax alpha/delta, or ask always "
            "(threshold inf meets wrong_commit_rate trivially "
            "and commits nothing, so selective risk is "
            "undefined -- a fallback, not a certificate)"
            % (alpha, delta, len(rows)))
    return result


def crc_threshold(
    cases: Iterable[Any],
    gold: Iterable[Any],
    alpha: float = 0.01,
    metric: str = "wrong_commit_rate",
    signal: str = "margin",
    score_type: str = "logits",
    thresholds: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Conformal-risk-control expectation ceiling.

    Chooses the smallest grid threshold whose corrected
    empirical wrong-commit rate satisfies
        n/(n+1) * empirical + 1/(n+1) <= alpha
    (bounded loss in [0, 1], monotone non-increasing in the
    threshold). Under exchangeability of calibration and
    deployment cases, the expected wrong-commit rate of the
    chosen threshold is at most alpha -- an expectation over
    both draws, weaker per-deployment than the
    high-probability Learn-then-Test statement and labelled
    as such. Restricting to a grid only moves the threshold
    up (or to always-ask), which cannot increase the loss.

    metric must be "wrong_commit_rate": selective risk is a
    ratio, not the expectation of a bounded per-case loss,
    and total priced loss is non-monotone; both are refused
    with reasons rather than approximated.
    """
    if metric == "selective_risk":
        raise ValueError(
            "conformal risk control needs the expectation of a "
            "bounded per-case loss monotone in the threshold; "
            "selective risk is a ratio over the random "
            "committed set, not such a loss. Use "
            "certified_threshold (Learn-then-Test) for "
            "selective_risk, or crc_threshold with "
            "metric='wrong_commit_rate'.")
    metric = _validate_metric(metric)
    alpha, _ = _validate_alpha_delta(alpha)
    rows = _rows(cases, gold, signal, score_type)
    grid = _grid(thresholds, signal, score_type)
    n = len(rows)
    chosen = None
    for thr in grid:  # ascending: first satisfying is cheapest-ask
        rates = _rates(rows, thr)
        corrected = (n / (n + 1.0)) * rates["wrong_commit_rate"] \
            + 1.0 / (n + 1.0)
        rates["crc_corrected_rate"] = corrected
        if corrected <= alpha:
            chosen = rates
            break
    result = {
        "method": "conformal_risk_control",
        "metric": metric,
        "alpha": alpha,
        "signal": signal,
        "score_type": score_type,
        "n_calibration": n,
        "grid_size": len(grid),
        "chosen": chosen,
        "chosen_threshold": (chosen["threshold"]
                             if chosen else float("inf")),
        "only_always_ask": chosen is None,
        "guarantee": {
            "type": "expectation",
            "statement": (
                "Expected wrong_commit_rate of the chosen "
                "threshold <= alpha=%.3g, expectation over "
                "the calibration and deployment draws "
                "together. This is not a per-deployment "
                "high-probability statement; a single "
                "calibration draw can land above alpha." % alpha),
            "assumptions": (
                "calibration and deployment cases exchangeable; "
                "alpha, metric and threshold grid fixed before "
                "seeing calibration data; "
                "loss bounded in [0, 1] and monotone "
                "non-increasing in the threshold (true for "
                "wrong-commit, false for total priced loss)"),
            "does_not_cover": (
                "selective risk, total priced loss / delta_L, "
                "ask rate, conditional/subgroup risk, "
                "distribution shift"),
        },
        "caveat": ASSURANCE_CAVEAT,
    }
    result.update(_insurance(rows, metric, alpha, chosen))
    if chosen is None:
        result["fallback"] = (
            "no grid threshold satisfies the corrected bound "
            "at alpha=%g with n=%d (the 1/(n+1) correction "
            "alone is %.4g): chosen_threshold is inf "
            "(always ask, wrong-commit rate 0); collect more "
            "calibration cases or relax alpha"
            % (alpha, n, 1.0 / (n + 1.0)))
    return result


# -- recalibrators -----------------------------------------------------

def _validate_probs_gold(probs, gold):
    probs = [float(p) for p in probs]
    gold = list(gold)
    _check_aligned(("probs", probs), ("gold", gold))
    out_gold = []
    for g in gold:
        if isinstance(g, bool):
            out_gold.append(1 if g else 0)
        elif isinstance(g, (int, float)) and g in (0, 1):
            out_gold.append(int(g))
        else:
            raise ValueError(
                "gold must be 0/1 (or bool) correctness, got %r"
                % (g,))
    for p in probs:
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(
                "probabilities must be finite and in [0, 1], "
                "got %r" % p)
    if not probs:
        raise ValueError("no cases")
    return probs, out_gold


def _clip(p, eps=1e-6):
    return min(max(p, eps), 1.0 - eps)


def _sigmoid(z):
    return _core_sigmoid(z)


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting (small systems)."""
    n = len(vector)
    aug = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-14:
            aug[piv][col] = 1e-14
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col]:
                factor = aug[r][col]
                aug[r] = [v - factor * w
                          for v, w in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def _fit_logistic(features, gold, ridge=1e-6):
    """Newton logistic regression; features rows include intercept."""
    d = len(features[0])
    coef = [0.0] * d
    for _ in range(100):
        grad = [ridge * c for c in coef]
        hess = [[ridge if i == j else 0.0 for j in range(d)]
                for i in range(d)]
        for x, y in zip(features, gold):
            p = _sigmoid(sum(c * v for c, v in zip(coef, x)))
            w = max(p * (1.0 - p), 1e-12)
            for i in range(d):
                grad[i] += (p - y) * x[i]
                for j in range(d):
                    hess[i][j] += w * x[i] * x[j]
        step = _solve(hess, grad)
        coef = [c - s for c, s in zip(coef, step)]
        if max(abs(s) for s in step) < 1e-10:
            break
    return coef


def _logloss(probs, gold):
    return -sum(y * math.log(_clip(p, 1e-15))
                + (1 - y) * math.log(_clip(1.0 - p, 1e-15))
                for p, y in zip(probs, gold)) / len(gold)


def _fit_recalibrator(method, probs, gold):
    if method == "identity":
        return {}
    if method == "platt":
        feats = [[_logit_clipped(p), 1.0] for p in probs]
        a, b = _fit_logistic(feats, gold)
        if a < 0.0:  # monotone constraint: constant recalibration
            a, b = _fit_logistic([[0.0, 1.0]] * len(probs), gold)
            a = 0.0
        return {"a": a, "b": b}
    if method == "beta":
        # Kull et al. beta calibration:
        # logit(p_cal) = a*ln(p) - b*ln(1-p) + c, a,b >= 0
        # for monotonicity. Convex in (a,b,c); enumerate the
        # active set for violated constraints.
        base = [[math.log(_clip(p)), -math.log(1.0 - _clip(p)), 1.0]
                for p in probs]
        best = None
        for free in ((0, 1), (0,), (1,), ()):
            feats = [[row[i] if i in free else 0.0 for i in (0, 1)]
                     + [1.0] for row in base]
            coef = _fit_logistic(feats, gold)
            if coef[0] < -1e-9 or coef[1] < -1e-9:
                continue
            coef = [max(coef[0], 0.0), max(coef[1], 0.0), coef[2]]
            fitted = [_sigmoid(sum(c * v for c, v in zip(coef, row)))
                      for row in base]
            loss = _logloss(fitted, gold)
            if best is None or loss < best[0]:
                best = (loss, coef)
        a, b, c = best[1]
        return {"a": a, "b": b, "c": c}
    if method == "isotonic":
        # Pool-adjacent-violators on probs sorted ascending.
        # Pool tied probabilities first: PAVA on individual
        # points is order-dependent at tied x (saturated
        # scores tie exactly, e.g. at 1.0), and apply() would
        # return whichever tied block came first.
        pooled = {}
        for p, y in zip(probs, gold):
            block = pooled.setdefault(p, [p, 0.0, 0.0])
            block[1] += 1.0
            block[2] += float(y)
        blocks = []  # [x_max, weight, positives]
        for p in sorted(pooled):
            blocks.append(pooled[p][:])
            while len(blocks) >= 2:
                prev, cur = blocks[-2], blocks[-1]
                if prev[2] / prev[1] <= cur[2] / cur[1]:
                    break
                blocks[-2:] = [[cur[0], prev[1] + cur[1],
                                prev[2] + cur[2]]]
        return {"blocks": [[x, pos / w] for x, w, pos in blocks]}
    raise ValueError("unknown recalibrator %r" % (method,))


def apply_recalibrator(probs: Iterable[Any], recalibrator: Any) -> list[float]:
    """Apply a recalibrate() result (or {method, params}) to probs."""
    method = recalibrator["method"]
    params = recalibrator.get("params", {})
    out = []
    for p in probs:
        p = float(p)
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(
                "probabilities must be finite and in [0, 1], "
                "got %r" % p)
        if method == "identity":
            out.append(p)
        elif method == "platt":
            out.append(_apply_platt_ab(
                [p], params["a"], params["b"])[0])
        elif method == "beta":
            z = (params["a"] * math.log(_clip(p))
                 - params["b"] * math.log(1.0 - _clip(p))
                 + params["c"])
            out.append(_sigmoid(z))
        elif method == "isotonic":
            value = params["blocks"][-1][1]
            for x_max, block_value in params["blocks"]:
                if p <= x_max:
                    value = block_value
                    break
            out.append(value)
        else:
            raise ValueError("unknown recalibrator %r" % (method,))
    return out


def _ece(probs, gold, bins=10):
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [(p, y) for p, y in zip(probs, gold)
                   if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if members:
            total += len(members) / len(gold) * abs(
                sum(p for p, _ in members) / len(members)
                - sum(y for _, y in members) / len(members))
    return total


def recalibrate(
    probs: Sequence[Any],
    gold: Sequence[Any],
    methods: Iterable[Any] | None = _RECALIBRATORS,
    n_folds: int = 5,
    seed: int = 0,
    min_improvement: float = 1e-4,
) -> dict[str, Any]:
    """Race recalibrators against identity, do-no-harm.

    probs: top-candidate probabilities (or any binary
    probability); gold: 1 if the top candidate was correct.
    Fit on calibration cases the base model did not train on.

    Identity, Platt (logistic on logit(p)), beta (Kull et al.:
    logit(p_cal) = a ln p - b ln(1-p) + c, a,b >= 0) and
    isotonic (PAVA) are raced by stratified K-fold
    cross-validated log-loss (Brier and ECE reported too).
    The winner must beat identity out-of-fold by more than
    min_improvement or identity is chosen: recalibration that
    cannot beat doing nothing on held-out folds is not
    applied. The chosen method is refit on all cases.

    Do-no-harm here is a cross-validated estimate, not a
    guarantee: on a shifted deployment set even the winner
    can hurt, which is why identity's scores stay in the
    result. Returns {method, params, cv: per-method
    {logloss, brier, ece}, n, positives, chosen_because}.
    Apply with apply_recalibrator.
    """
    if not math.isfinite(min_improvement) \
            or min_improvement < 0:
        raise ValueError(
            "min_improvement must be a finite number >= 0, "
            "got %r" % (min_improvement,))
    probs, gold = _validate_probs_gold(probs, gold)
    methods = tuple(methods)
    unknown = [m for m in methods if m not in _RECALIBRATORS]
    if unknown or not methods:
        raise ValueError("methods must be drawn from %s, got %r"
                         % (_RECALIBRATORS, methods))
    if "identity" not in methods:
        methods = ("identity",) + methods  # do-no-harm needs it
    positives = sum(gold)
    negatives = len(gold) - positives
    if positives == 0 or negatives == 0:
        raise ValueError(
            "recalibrate needs both correct and wrong cases")
    n_folds = int(n_folds)
    if n_folds < 2 or n_folds > min(positives, negatives):
        raise ValueError(
            "n_folds must be between 2 and the smaller class "
            "count (%d), got %r" % (min(positives, negatives),
                                    n_folds))
    rng = random.Random(seed)
    folds = [[] for _ in range(n_folds)]
    for cls in (0, 1):
        idx = [i for i, y in enumerate(gold) if y == cls]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % n_folds].append(i)
    cv = {}
    for method in methods:
        oof = [None] * len(probs)
        for fold in folds:
            held = set(fold)
            train_p = [probs[i] for i in range(len(probs))
                       if i not in held]
            train_y = [gold[i] for i in range(len(probs))
                       if i not in held]
            params = _fit_recalibrator(method, train_p, train_y)
            fitted = apply_recalibrator(
                [probs[i] for i in fold],
                {"method": method, "params": params})
            for i, value in zip(fold, fitted):
                oof[i] = value
        cv[method] = {
            "logloss": _logloss(oof, gold),
            "brier": sum((p - y) ** 2
                         for p, y in zip(oof, gold)) / len(gold),
            "ece": _ece(oof, gold),
        }
    best = min(methods, key=lambda m: cv[m]["logloss"])
    improvement = cv["identity"]["logloss"] - cv[best]["logloss"]
    if best == "identity" or improvement <= min_improvement:
        chosen = "identity"
        because = (
            "no recalibrator beat identity out-of-fold by more "
            "than %g log-loss (best %s improved %.4g): doing "
            "nothing is the do-no-harm choice"
            % (min_improvement, best, improvement))
    else:
        chosen = best
        because = (
            "%s beat identity out-of-fold log-loss by %.4g "
            "(%.4g vs %.4g)" % (best, improvement,
                                cv[best]["logloss"],
                                cv["identity"]["logloss"]))
    return {
        "method": chosen,
        "params": _fit_recalibrator(chosen, probs, gold),
        "cv": cv,
        "n": len(probs),
        "positives": positives,
        "n_folds": n_folds,
        "chosen_because": because,
        "caveat": (
            "cross-validated do-no-harm is an estimate, not a "
            "guarantee; recalibration fitted on calibration "
            "data can still hurt under shift. Identity's CV "
            "scores are reported so the comparison stays "
            "auditable."),
    }


# -- AURC --------------------------------------------------------------

def aurc_report(
    gate: "Gate", cases: Iterable[Any], gold: Iterable[Any]
) -> dict[str, Any]:
    """Area under the risk-coverage curve for a gate's signal.

    Cases ordered most-confident first; selective risk at
    coverage i/n is errors among the i most confident over i.
    AURC is the mean of selective risk over i = 1..n, with
    tied confidences averaged over random tie-breaking (the
    expected curve, not an artefact of sort order). Lower is
    better. excess_aurc subtracts the oracle ordering (all
    correct cases first), so it isolates ranking quality from
    the base error rate; aurc_random = error rate is the
    no-information reference. Threshold-free: complements
    delta_L at a chosen price, does not replace it.
    """
    rows = _rows(cases, gold, gate.signal, gate.score_type)
    n = len(rows)
    ordered = sorted(rows, key=lambda r: -r[0])
    total = 0.0
    errors_before = 0
    seen = 0
    i = 0
    while i < n:
        j = i
        group_errors = 0
        while j < n and ordered[j][0] == ordered[i][0]:
            if not ordered[j][1]:
                group_errors += 1
            j += 1
        size = j - i
        for k in range(1, size + 1):
            expected_errors = errors_before \
                + group_errors * k / size
            total += expected_errors / (seen + k)
        errors_before += group_errors
        seen += size
        i = j
    aurc = total / n
    n_wrong = sum(1 for _, c in rows if not c)
    error_rate = n_wrong / n
    oracle_total = 0.0
    for pos in range(1, n + 1):
        oracle_errors = max(0, pos - (n - n_wrong))
        oracle_total += oracle_errors / pos
    oracle = oracle_total / n
    return {
        "aurc": aurc,
        "oracle_aurc": oracle,
        "excess_aurc": aurc - oracle,
        "aurc_random": error_rate,
        "error_rate": error_rate,
        "auroc": _auroc_rows(rows),
        "n": n,
        "signal": gate.signal,
        "definition": (
            "mean selective risk over coverage i/n, "
            "most-confident first, ties averaged over random "
            "tie-breaking; excess over oracle ordering"),
    }


# -- sensitivity / break-even ------------------------------------------

def _crossings(xs, ys, log_x=False):
    """x values where y crosses zero, interpolated between grid pts.

    Zero plateaus are common (a refit gate that always commits
    has delta_L exactly 0). Convention: a sign change across
    a plateau is reported at the plateau's first grid point
    (where delta_L first reaches 0); a leading zero plateau
    followed by negative values breaks even at its last point
    (the gate starts paying after it); a leading plateau
    followed by positive values is not a crossing; a trailing
    plateau after non-zero values is a crossing at its first
    point.
    """
    out = []
    prev = None          # (x, y) last non-zero point
    pending_zero = None  # first zero after prev
    last_zero = None
    for x, y in zip(xs, ys):
        if y == 0.0:
            if pending_zero is None:
                pending_zero = x
            last_zero = x
            continue
        if prev is None:
            if y < 0 and last_zero is not None:
                out.append(last_zero)
        elif prev[1] * y < 0:
            if pending_zero is not None:
                out.append(pending_zero)
            elif log_x:
                lx = math.log(prev[0]) + \
                    (math.log(x) - math.log(prev[0])) \
                    * (0.0 - prev[1]) / (y - prev[1])
                out.append(math.exp(lx))
            else:
                out.append(prev[0] + (x - prev[0])
                           * (0.0 - prev[1]) / (y - prev[1]))
        prev = (x, y)
        pending_zero = None
        last_zero = None
    if prev is not None and pending_zero is not None:
        out.append(pending_zero)
    return out


def sensitivity_curves(
    calibration_cases: Iterable[Any],
    calibration_gold: Iterable[Any],
    test_cases: Iterable[Any],
    test_gold: Iterable[Any],
    signal: str = "margin",
    score_type: str = "logits",
    cost_ratios: Iterable[Any] | None = None,
    reliabilities: Any = (1.0, 0.95, 0.9, 0.8, 0.6, 0.4),
    illustrative_prices: bool = False,
) -> dict[str, Any]:
    """Where does the gate stop paying? Refit curves over price
    and expert accuracy.

    For each (cost_ratio, answer_reliability) cell the
    threshold is refit on calibration at that price and
    delta_L measured on test. Break-even crossings are
    interpolated between grid points (log scale for cost
    ratio): per reliability, the cost ratios where delta_L
    crosses zero; per cost ratio, the reliabilities where it
    crosses. Empty crossings with pays_everywhere /
    pays_nowhere flags say the grid does not bracket a
    break-even -- widen the grid rather than extrapolating.

    This is the refit view (best threshold at each price).
    For one frozen deployed threshold the crossing is exact
    and analytic: break_even_prices.

    Breaking (no silent prices): cost_ratios defaults to
    None; declare the price grid, or pass
    illustrative_prices=True for the old grid
    (1, 2, 5, 10, 20, 50, 100, 200), labelled
    illustrative_prices/prices_assumed in the result.
    """
    values, assumed = _resolve_prices(
        {"cost_ratios": (cost_ratios,
                         (1, 2, 5, 10, 20, 50, 100, 200))},
        illustrative_prices=illustrative_prices,
        door="sensitivity_curves")
    cost_ratios = values["cost_ratios"]
    cal_rows = _rows(calibration_cases, calibration_gold,
                     signal, score_type)
    test_rows = _rows(test_cases, test_gold, signal, score_type)
    ratios = sorted({float(r) for r in cost_ratios})
    rels = sorted({float(p) for p in reliabilities})
    if not ratios or any(not math.isfinite(r) or r <= 0
                         for r in ratios):
        raise ValueError("cost_ratios must be positive numbers")
    if not rels:
        raise ValueError("reliabilities must be non-empty")
    for p in rels:
        _validate_reliability(p)
    error_rate = sum(1 for _, c in test_rows if not c) / len(test_rows)
    grid = {}
    for p in rels:
        for r in ratios:
            thr = _best_threshold_rows(cal_rows, r, p)
            rates = _rates(test_rows, thr)
            loss = _mean_loss(test_rows, thr, r, p)
            grid[(r, p)] = {
                "cost_ratio": r,
                "answer_reliability": p,
                "threshold": thr,
                "delta_L": loss - error_rate * r,
                "gate_loss": loss,
                "always_commit_loss": error_rate * r,
                "ask_rate": rates["ask_rate"],
                "wrong_commit_rate": rates["wrong_commit_rate"],
                "selective_risk": rates["selective_risk"],
            }
    by_reliability = {}
    for p in rels:
        ys = [grid[(r, p)]["delta_L"] for r in ratios]
        by_reliability[p] = {
            "delta_L": dict(zip(ratios, ys)),
            "break_even_cost_ratios": _crossings(
                ratios, ys, log_x=True),
            "pays_everywhere_on_grid": all(y < 0 for y in ys),
            "pays_nowhere_on_grid": all(y > 0 for y in ys),
        }
    by_cost_ratio = {}
    for r in ratios:
        ys = [grid[(r, p)]["delta_L"] for p in rels]
        by_cost_ratio[r] = {
            "delta_L": dict(zip(rels, ys)),
            "break_even_reliabilities": _crossings(rels, ys),
            "pays_everywhere_on_grid": all(y < 0 for y in ys),
            "pays_nowhere_on_grid": all(y > 0 for y in ys),
        }
    return {
        **_price_label(assumed),
        "signal": signal,
        "score_type": score_type,
        "n_calibration": len(cal_rows),
        "n_test": len(test_rows),
        "test_error_rate": error_rate,
        "grid": [grid[(r, p)] for p in rels for r in ratios],
        "by_reliability": by_reliability,
        "by_cost_ratio": by_cost_ratio,
        "basis": (
            "threshold refit on calibration at each price, "
            "delta_L on test; crossings interpolated between "
            "grid points (log cost ratio), never extrapolated"),
    }


def break_even_prices(
    gate: "Gate",
    cases: Iterable[Any],
    gold: Iterable[Any],
    cost_ratio: float | None = None,
    threshold_name: str | None = None,
    illustrative_prices: bool = False,
) -> dict[str, Any]:
    """Exact break-even price/reliability for a frozen threshold.

    With ask rate a, wrong-commit rate w and base error rate
    e on the given cases, delta_L(r, p) for the deployed
    threshold is a + r*(a*(1-p) + w - e): linear in both the
    cost ratio r and reliability p, so crossings are exact,
    not grid-interpolated. The gate pays for r above
    break_even_cost_ratio (when avoided errors exceed the
    reliability leak; otherwise it pays at no price) and for
    p above break_even_reliability at the gate's price.
    Rates are measured on `cases` -- pass held-out cases for
    an honest number; on calibration cases this is in-sample.

    No silent prices: with no explicit cost_ratio the price
    is the gate's and inherits its illustrative_prices/
    prices_assumed label in the result and reading; an
    explicit cost_ratio is caller-declared and clears only
    the cost_ratio label -- an assumed answer_reliability
    (or any other assumed price) still in force stays
    labelled. illustrative_prices=True with no cost_ratio
    marks the inherited gate price assumed.
    """
    if threshold_name is not None and cost_ratio is not None:
        raise ValueError(
            "pass either cost_ratio or threshold_name, not both")
    if threshold_name is not None:
        if threshold_name not in gate.named_thresholds:
            raise RuntimeError(
                "gate has no threshold named %r; fitted names: %s"
                % (threshold_name,
                   sorted(gate.named_thresholds) or "none"))
        threshold = gate.named_thresholds[threshold_name]
        ratio = gate.cost_ratio
    else:
        ratio = gate.cost_ratio if cost_ratio is None \
            else float(cost_ratio)
        if ratio not in gate.thresholds:
            raise RuntimeError(
                "gate is not fitted for cost_ratio=%s; fitted "
                "ratios: %s" % (ratio,
                                sorted(gate.thresholds) or "none"))
        threshold = gate.thresholds[ratio]
    assumed = dict(gate._assumed()) \
        if hasattr(gate, "_assumed") else dict(
            getattr(gate, "prices_assumed", None) or {})
    if cost_ratio is not None:
        assumed.pop("cost_ratio", None)
    elif illustrative_prices:
        assumed.setdefault("cost_ratio", ratio)
    rows = _rows(cases, gold, gate.signal, gate.score_type)
    rates = _rates(rows, threshold)
    a, w = rates["ask_rate"], rates["wrong_commit_rate"]
    e = sum(1 for _, c in rows if not c) / len(rows)
    p = gate.answer_reliability
    avoided = e - w
    denom = avoided - a * (1.0 - p)
    if a == 0.0:
        break_r, pays_r = None, "never asks: delta_L is 0 at "\
            "every price"
    elif denom > 0:
        break_r = a / denom
        pays_r = "pays for cost_ratio above %.4g" % break_r
    else:
        break_r, pays_r = None, (
            "pays at no cost ratio: avoided errors %.4g do not "
            "exceed the reliability leak a*(1-p)=%.4g"
            % (avoided, a * (1.0 - p)))
    if a == 0.0:
        break_p, pays_p = None, pays_r
    else:
        break_p = (a / ratio + a + w - e) / a
        if break_p < 0.0:
            pays_p = "pays even at reliability 0 at this price"
        elif break_p == 0.0:
            pays_p = ("breaks even at reliability 0, pays "
                      "above it, at this price")
        elif break_p >= 1.0:
            pays_p = ("pays at no reliability <= 1 at cost "
                      "ratio %g" % ratio)
        else:
            pays_p = ("pays for answer_reliability above %.4g "
                      "at cost ratio %g" % (break_p, ratio))
    if assumed:
        label = (" [illustrative prices assumed (%s), not "
                 "caller-declared]"
                 % ", ".join(
                     "%s=%g" % (name, value)
                     if isinstance(value, (int, float))
                     and not isinstance(value, bool)
                     else "%s=%r" % (name, value)
                     for name, value in assumed.items()))
        pays_r += label
        pays_p += label
    return {
        **_price_label(assumed),
        "threshold": threshold,
        "cost_ratio": ratio,
        "answer_reliability": p,
        "ask_rate": a,
        "wrong_commit_rate": w,
        "error_rate": e,
        "delta_L": a + ratio * (a * (1.0 - p) + w - e),
        "break_even_cost_ratio": break_r,
        "break_even_reliability": break_p,
        "reading": {"cost_ratio": pays_r, "reliability": pays_p},
        "basis": (
            "exact linear crossing for the frozen threshold; "
            "rates measured on the cases passed in"),
    }
