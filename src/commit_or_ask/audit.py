"""Audit an incumbent threshold on a scalar decision log.

The field study behind this module (2026-12-30, 24 public repos)
found the same shape everywhere: a system logs one confidence-like
score per case, a hand-set constant decides commit vs review
(75/60, 0.8, 0.5, 0.6 ...), the review queue is recency- or
uncertainty-ordered, and nobody prices the constant. Threshold
*finding* is occupied (traffic-share calibration, cascade search,
conformal targets); what was missing is an offline audit of the
constant already in production, in the user's own cost units,
with a refusal when the score cannot earn a gate at all.

Input is the log those systems already produce -- one row per
case::

    id,score,correct[,route,error_cost,ask_cost]
    t-101,0.93,1,commit,20,1
    t-102,0.41,0,review,20,1

``score`` is confidence-like: higher means more commit-worthy
(0-1, or 0-100 verbalised confidence, normalised and reported).
``correct`` is whether committing the top pick would have been
right (1/0, true/false, correct/wrong; blank = unknown, excluded
from pricing, never counted wrong). ``route`` is what the
incumbent actually did, when logged. Per-row ``error_cost`` /
``ask_cost`` override the scalar prices, so a queue where one
wrong commit costs 100 and another costs 2 is priced as such.

The audit splits known-correctness rows calibration/test (seeded;
whole groups held out when a group column with >= 2 groups is
present), fits the priced threshold on calibration only, and
measures on test: incumbent constant vs priced threshold vs
always-commit vs always-ask vs random asking at the priced ask
rate, with a paired bootstrap interval for priced-minus-incumbent
loss. It also reports the score-discrimination verdict (earned /
abstain), an expected-loss-ordered review queue, and a random
assurance sample of the committed band for overturn tracking.

Honesty rules: if discrimination abstains, the recommendation is
to not price a gate from this score -- the priced threshold is
still shown as a descriptive number, labelled as such. Expected
loss in the queue uses an error-rate estimate binned from
calibration rows; it orders the queue, it is not a per-case
probability guarantee. Nothing here changes serving behaviour:
audit first, offline, zero risk -- then decide.

Ask loss model: unresolved-wrong, per row -- ask_loss = ask_cost + (1 - answer_reliability) * error_cost. Unified table: docs/reliability.md.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random

from ._core import _bootstrap_mean_ci, _price_label, _resolve_prices
from .gate import (
    DISCRIMINATION_MIN_AUROC,
    _as_finite_float,
    _auroc_rows,
    _decode_log_bytes,
    _format_number,
    _is_missing,
    _validate_reliability,
    _validate_unit_interval,
)

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Iterable

AUDIT_CAVEAT = (
    "offline audit of logged decisions: the priced threshold is "
    "fitted on a calibration split and measured held-out, but the "
    "log itself may be selection-biased (only reviewed cases "
    "labelled, sub-threshold cases silently committed) -- "
    "correctness known only for reviewed cases cannot price the "
    "committed band; use the assurance sample for that")

_ID_KEYS = ("id", "case_id", "case")
_SCORE_KEYS = ("score", "confidence", "conf", "similarity",
               "prob", "probability", "p_correct")
_CORRECT_KEYS = ("correct", "is_correct", "was_correct",
                 "label_correct", "top_correct")
_ROUTE_KEYS = ("route", "action", "decision", "disposition")
_GROUP_KEYS = ("group", "batch", "model", "segment")
_ERROR_COST_KEYS = ("error_cost", "cost_wrong", "wrong_cost",
                    "cost_error")
_ASK_COST_KEYS = ("ask_cost", "review_cost", "cost_ask",
                  "cost_review")

_TRUE_WORDS = {"1", "true", "yes", "y", "correct", "right"}
_FALSE_WORDS = {"0", "false", "no", "n", "wrong", "incorrect"}


def _first(record, keys):
    for key in keys:
        if key in record and not _is_missing(record[key]):
            return record[key]
    return None


def _parse_correct(value, where):
    if _is_missing(value):
        return None
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return bool(value)
    if isinstance(value, (int, float)) or hasattr(value, "__float__") \
            and not isinstance(value, str):
        number = _as_finite_float(value, "correct in %s" % where)
        if number in (0.0, 1.0):
            return bool(number)
        raise ValueError(
            "correct in %s must be 0/1, true/false or "
            "correct/wrong, got %r" % (where, value))
    word = str(value).strip().lower()
    if word in ("1.0", "0.0"):
        return word == "1.0"
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    if word in ("", "unknown", "none", "nan", "null", "?"):
        return None
    raise ValueError(
        "correct in %s must be 0/1, true/false or correct/wrong, "
        "got %r" % (where, value))


def _records_from_source(source):
    """(records, description) from path / frame-like / row dicts."""
    if isinstance(source, (str, os.PathLike)):
        path = str(source)
        with open(path, "rb") as handle:
            text = _decode_log_bytes(handle.read(), "scalar log")
        if path.lower().endswith((".jsonl", ".ndjson")):
            records = []
            for line_no, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except ValueError as exc:
                        raise ValueError(
                            "line %d: invalid JSON (%s)"
                            % (line_no, exc))
            return records, "JSONL scalar log"
        if path.lower().endswith(".json"):
            data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("rows", data.get("records"))
            if not isinstance(data, list):
                raise ValueError(
                    "JSON scalar log must be a list of row objects")
            return data, "JSON scalar log"
        return list(csv.DictReader(text.splitlines())), \
            "CSV scalar log"
    if hasattr(source, "to_dict"):
        try:
            return list(source.to_dict("records")), "table"
        except Exception:
            pass
    if hasattr(source, "columns") and hasattr(source, "__getitem__"):
        columns = list(source.columns)
        cols = {name: list(source[name]) for name in columns}
        return [{name: cols[name][i] for name in columns}
                for i in range(len(cols[columns[0]]))], "table"
    return list(source), "row dicts"


def from_scalar_log(source: Any, score_scale: Any = None) -> dict[str, Any]:
    """Parse a one-row-per-case decision log into audit rows.

    source: CSV/JSONL/JSON path, DataFrame-like table, or iterable
    of row dicts. Recognised columns (first present wins):
    id/case_id, score/confidence/conf/similarity/prob,
    correct/is_correct/was_correct (or prediction vs gold /
    true_label), route/action/decision, group/batch/model,
    error_cost, ask_cost. Unknown correctness (blank/None) stays
    unknown -- excluded from pricing, never counted wrong.

    Scores above 1 up to 100 are read as 0-100 verbalised
    confidence and normalised to 0-1; the detected scale is
    reported on the result (``score_scale``) and incumbent
    thresholds passed to audit_scalar_log are read on the same
    scale. Pass score_scale= explicitly to override (e.g. 100.0,
    or 1.0 to refuse normalisation). Scores outside
    [0, score_scale] are errors.

    Returns a dict: rows (normalised dicts), n, n_known,
    n_unknown, score_scale, source description, caveat.
    """
    if isinstance(source, dict) and "rows" not in source:
        source = [source]
    records, description = _records_from_source(source)
    records = [{str(k).strip().lower(): v for k, v in r.items()}
               if isinstance(r, dict) else r for r in records]
    if not records:
        raise ValueError("scalar log contains no rows")
    raw = []
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                "row %d: scalar log rows must be objects/dicts, "
                "got %r" % (i, type(record).__name__))
        score = _first(record, _SCORE_KEYS)
        if score is None:
            raise ValueError(
                "row %d: no score column (looked for %s; have %s)"
                % (i, "/".join(_SCORE_KEYS),
                   ", ".join(sorted(str(k) for k in record))))
        correct_value = _first(record, _CORRECT_KEYS)
        if correct_value is None:
            prediction = _first(
                record, ("prediction", "predicted", "label",
                         "choice", "top_label"))
            gold = _first(record, ("gold", "true_label",
                                   "label_true", "answer"))
            if prediction is not None and gold is not None:
                correct_value = str(prediction) == str(gold)
        raw.append({
            "index": i,
            "id": _first(record, _ID_KEYS),
            "score_raw": _as_finite_float(
                score, "score in row %d" % i),
            "correct": _parse_correct(correct_value, "row %d" % i),
            "route": _first(record, _ROUTE_KEYS),
            "group": _first(record, _GROUP_KEYS),
            "error_cost": _first(record, _ERROR_COST_KEYS),
            "ask_cost": _first(record, _ASK_COST_KEYS),
            "context": record.get("context"),
        })
    scores = [row["score_raw"] for row in raw]
    if score_scale is None:
        top = max(scores)
        if top <= 1.0:
            score_scale = 1.0
        elif top <= 100.0:
            score_scale = 100.0
        else:
            raise ValueError(
                "scores reach %g; pass score_scale= naming the "
                "scale they live on (1.0 for probabilities, "
                "100.0 for verbalised percent)" % top)
    score_scale = _as_finite_float(score_scale, "score_scale")
    if score_scale <= 0:
        raise ValueError("score_scale must be positive")
    if score_scale == 100.0 and any(
            0.0 < row["score_raw"] <= 1.0 for row in raw) and any(
            row["score_raw"] > 1.0 for row in raw):
        import warnings as _warnings
        _warnings.warn(
            "mixed score scales: some scores <= 1 and some > 1; "
            "all read on the 0-100 scale, so a 0.9 becomes "
            "0.009 -- if 0.9 meant 90%%, rescale the log first",
            UserWarning, stacklevel=2)
    rows = []
    for row in raw:
        if not 0.0 <= row["score_raw"] <= score_scale:
            raise ValueError(
                "row %d: score %g outside [0, %g]"
                % (row["index"], row["score_raw"], score_scale))
        rows.append({
            "index": row["index"],
            "id": row["id"] if row["id"] is not None
                  else row["index"],
            "score": row["score_raw"] / score_scale,
            "score_raw": row["score_raw"],
            "correct": row["correct"],
            "route": row["route"],
            "group": row["group"],
            "error_cost": (None if row["error_cost"] is None else
                           _as_finite_float(
                               row["error_cost"],
                               "error_cost in row %d" % row["index"])),
            "ask_cost": (None if row["ask_cost"] is None else
                         _as_finite_float(
                             row["ask_cost"],
                             "ask_cost in row %d" % row["index"])),
            "context": row["context"],
        })
        for name in ("error_cost", "ask_cost"):
            value = rows[-1][name]
            if value is not None and value < 0:
                raise ValueError(
                    "row %d: %s must be >= 0" % (row["index"], name))
    known = sum(1 for row in rows if row["correct"] is not None)
    return {
        "rows": rows,
        "n": len(rows),
        "n_known": known,
        "n_unknown": len(rows) - known,
        "score_scale": score_scale,
        "source": description,
        "caveat": AUDIT_CAVEAT,
    }


# -- pricing -----------------------------------------------------------------


def _validate_prices(cost_ratio, error_cost, ask_cost):
    cost_ratio = _as_finite_float(cost_ratio, "cost_ratio")
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    for name, value in (("error_cost", error_cost),
                        ("ask_cost", ask_cost)):
        if value is not None:
            value = _as_finite_float(value, name)
            if value < 0:
                raise ValueError("%s must be >= 0" % name)
    return cost_ratio


def _assumed_text(assumed):
    return ", ".join(
        "%s=%g" % (name, value)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        else "%s=%r" % (name, value)
        for name, value in (assumed or {}).items())


def _resolve_audit_prices(cost_ratio, error_cost, ask_cost,
                          illustrative_prices, door, rows=None,
                          answer_reliability=None):
    """No silent prices for the audit doors.

    Returns (cost_ratio_or_None, assumed, answer_reliability,
    error_fill, ask_fill): the fills price a row whose own
    error_cost/ask_cost is missing and no scalar covers it.

    answer_reliability has no silent default: declare it, or
    pass illustrative_prices=True for the old 1.0, recorded in
    assumed. Prices: both sides declared (error_cost +
    ask_cost scalars, per-row values covering every row, or a
    scalar covering one side plus per-row values covering the
    other) needs no cost_ratio. With no per-row/scalar price
    declared at all, cost_ratio is the declared price (error
    costs cost_ratio, ask costs 1), or illustrative 20.
    Partial mixing -- some per-row/scalar price declared but a
    side (or some rows of a side) missing -- never fills the
    missing side silently, not even from an explicit
    cost_ratio: mixing real per-row units with a normalised
    ask=1 / error=cost_ratio invents a unit conversion. It
    raises unless illustrative_prices=True, in which case the
    missing side fills with the old defaults (ask_cost=1;
    error_cost=cost_ratio when declared, else 20), recorded
    in assumed under the filled side's name.
    """
    for name, value in (("error_cost", error_cost),
                        ("ask_cost", ask_cost)):
        if value is not None:
            checked = _as_finite_float(value, name)
            if checked < 0:
                raise ValueError("%s must be >= 0" % name)
    if cost_ratio is not None:
        cost_ratio = _validate_prices(cost_ratio, None, None)
    if answer_reliability is not None:
        answer_reliability = _validate_reliability(
            answer_reliability)
    rows = list(rows) if rows is not None else None

    def row_values(key):
        if rows is None:
            return []
        return [row.get(key) if isinstance(row, dict) else None
                for row in rows]

    def covered(scalar, key):
        if scalar is not None:
            return True
        if rows is None:
            return False
        return all(value is not None
                   for value in row_values(key))

    err_covered = covered(error_cost, "error_cost")
    ask_covered = covered(ask_cost, "ask_cost")
    any_declared = (
        error_cost is not None or ask_cost is not None
        or any(value is not None
               for value in row_values("error_cost"))
        or any(value is not None
               for value in row_values("ask_cost")))
    specs = {}
    if answer_reliability is None:
        specs["answer_reliability"] = (None, 1.0)
    if err_covered and ask_covered:
        if cost_ratio is None and error_cost is not None \
                and ask_cost is not None:
            err, ask = float(error_cost), float(ask_cost)
            cost_ratio = (err / ask if ask > 0
                          else float("inf") if err > 0 else None)
        values, assumed = _resolve_prices(
            specs, illustrative_prices=illustrative_prices,
            door=door)
        reliability = (values["answer_reliability"]
                       if answer_reliability is None
                       else answer_reliability)
        return cost_ratio, assumed, reliability, None, None
    if not any_declared:
        # The pure cost_ratio door: ratio declared (or
        # illustrative 20), ask normalised to 1 by definition.
        specs["cost_ratio"] = (cost_ratio, 20.0)
        values, assumed = _resolve_prices(
            specs, illustrative_prices=illustrative_prices,
            door=door)
        reliability = (values["answer_reliability"]
                       if answer_reliability is None
                       else answer_reliability)
        ratio = values["cost_ratio"]
        return ratio, assumed, reliability, float(ratio), 1.0
    # Partial per-row/scalar mixing: fill only the missing
    # side(s), only as labelled illustrative prices.
    error_fill = ask_fill = None
    if not err_covered:
        error_fill = (float(cost_ratio)
                      if cost_ratio is not None else 20.0)
        specs["error_cost"] = (None, error_fill)
    if not ask_covered:
        ask_fill = 1.0
        specs["ask_cost"] = (None, ask_fill)
    values, assumed = _resolve_prices(
        specs, illustrative_prices=illustrative_prices,
        door=door)
    reliability = (values["answer_reliability"]
                   if answer_reliability is None
                   else answer_reliability)
    return cost_ratio, assumed, reliability, error_fill, ask_fill


def _priced_rows(rows, cost_ratio, error_cost, ask_cost,
                 answer_reliability, error_fill=None,
                 ask_fill=None):
    """Attach effective per-row prices; known rows only."""
    out = []
    for row in rows:
        if row["correct"] is None:
            continue
        err = row["error_cost"]
        if err is None:
            err = error_cost if error_cost is not None \
                else error_fill
        ask = row["ask_cost"]
        if ask is None:
            ask = ask_cost if ask_cost is not None else ask_fill
        out.append(dict(row, error_cost=float(err),
                        ask_cost=float(ask),
                        ask_loss=float(ask) + (1.0
                                               - answer_reliability)
                        * float(err)))
    return out


def _loss_at(rows, threshold):
    """Mean loss, ask rate, wrong-commit rate at a threshold.

    Commit when score >= threshold, ask below it -- the incumbent
    constant's own semantics, so the comparison is like for like.
    """
    if not rows:
        return None
    total = asks = wrong = 0
    for row in rows:
        if row["score"] < threshold:
            total += row["ask_loss"]
            asks += 1
        elif not row["correct"]:
            total += row["error_cost"]
            wrong += 1
    n = len(rows)
    committed = n - asks
    return {
        "threshold": threshold,
        "mean_loss": total / n,
        "ask_rate": asks / n,
        "asks_per_100": 100.0 * asks / n,
        "wrong_commit_rate": wrong / n,
        "wrong_commits_per_100": 100.0 * wrong / n,
        "selective_risk": (wrong / committed if committed
                           else None),
        "committed": committed,
    }


def _best_threshold(rows):
    """Loss-minimising threshold, O(n log n) prefix sweep.

    Candidates: every observed score (a tied group commits
    together), just below the minimum (always commit), inf
    (always ask). Ties go to the lower threshold: fewer asks for
    the same loss. Per-row costs make this a weighted sweep --
    the constant-cost Gate sweep is the special case.
    """
    ordered = sorted(rows, key=lambda r: r["score"])
    n = len(ordered)
    # Start always-commit: every wrong row pays its error cost.
    total = sum(r["error_cost"] for r in ordered
                if not r["correct"])
    best_threshold = ordered[0]["score"] - 1e-9
    best_loss = total / n
    i = 0
    while i < n:
        score = ordered[i]["score"]
        # Candidate = score: rows below ask, this group commits.
        loss = total / n
        if loss < best_loss - 1e-12:
            best_threshold, best_loss = score, loss
        # Move this tied group from commit to ask.
        while i < n and ordered[i]["score"] == score:
            row = ordered[i]
            total += row["ask_loss"]
            if not row["correct"]:
                total -= row["error_cost"]
            i += 1
    # Candidate inf: everybody asks.
    if total / n < best_loss - 1e-12:
        best_threshold = float("inf")
        best_loss = total / n
    return best_threshold, best_loss


def _row_loss(row, threshold):
    if row["score"] < threshold:
        return row["ask_loss"]
    return 0.0 if row["correct"] else row["error_cost"]


def _paired_bootstrap_ci(deltas, n_boot, seed):
    """Paired bootstrap CI via the shared core (aggregated at
    large n; seeded endpoints may move within Monte Carlo error
    vs the old per-draw loop, point estimates never do)."""
    ci = _bootstrap_mean_ci(deltas, n_boot, seed)
    return list(ci) if ci is not None else None


def _threshold_text(threshold):
    if threshold == float("inf"):
        return "always-ask"
    if threshold == float("-inf"):
        return "always-commit"
    return "%.4g" % threshold


def _discrimination(rows, min_auroc, min_each):
    pairs = [(row["score"], row["correct"]) for row in rows]
    value = _auroc_rows(pairs)
    n_wrong = sum(1 for row in rows if not row["correct"])
    n_right = len(rows) - n_wrong
    reasons = []
    if n_wrong < min_each or n_right < min_each:
        reasons.append(
            "too few labelled cases to judge discrimination: "
            "%d wrong, %d correct, need at least %d each"
            % (n_wrong, n_right, min_each))
    if value is None:
        reasons.append("AUROC undefined (single-class correctness)")
    elif value < min_auroc:
        reasons.append(
            "score AUROC %.3f below prerequisite %.2f (0.5 is "
            "chance): this score does not separate right from "
            "wrong well enough to price asks from it"
            % (value, min_auroc))
    confident_error = None
    if rows:
        ordered = sorted(rows, key=lambda r: r["score"],
                         reverse=True)
        k = max(1, len(ordered) // 4)
        confident_error = (sum(1 for r in ordered[:k]
                               if not r["correct"]) / k)
    return {
        "verdict": "abstain" if reasons else "earned",
        "auroc": value,
        "min_auroc": min_auroc,
        "n_known": len(rows),
        "n_wrong": n_wrong,
        "n_correct": n_right,
        "error_rate": (n_wrong / len(rows) if rows else None),
        "error_rate_most_confident_quartile": confident_error,
        "reasons": reasons,
    }


def _error_rate_estimator(calibration_rows, bins=10):
    """Binned empirical P(wrong | score) from calibration rows.

    Equal-count bins over calibration scores, Laplace-smoothed,
    monotone-enforced by pooling adjacent violators on the
    bin error rates (higher score must not mean higher estimated
    error -- sampling noise aside). Returns (estimate, basis):
    estimate(score) -> p_error. This orders a queue; it is not
    a calibrated per-case probability guarantee.
    """
    if not calibration_rows:
        return (lambda score: 0.5), "no calibration rows; 0.5"
    ordered = sorted(calibration_rows, key=lambda r: r["score"])
    n = len(ordered)
    overall = (sum(1 for r in ordered if not r["correct"]) + 1.0) \
        / (n + 2.0)
    if n < 50:
        return (lambda score: overall), \
            "overall calibration error rate (n=%d too small to bin)" % n
    bin_count = min(bins, max(2, n // 25))
    edges, rates = [], []
    for b in range(bin_count):
        chunk = ordered[b * n // bin_count:(b + 1) * n // bin_count]
        if not chunk:
            continue
        edges.append(chunk[-1]["score"])
        rates.append((sum(1 for r in chunk if not r["correct"])
                      + 1.0) / (len(chunk) + 2.0))
    # Pool adjacent violators: rates must be non-increasing in
    # score. Weighted by bin size via repeated averaging is
    # overkill here; simple isotonic sweep on rates.
    pooled = []
    for rate in rates:
        pooled.append([rate, 1])
        while len(pooled) >= 2 and pooled[-2][0] < pooled[-1][0]:
            top = pooled.pop()
            prev = pooled.pop()
            merged = (prev[0] * prev[1] + top[0] * top[1]) \
                / (prev[1] + top[1])
            pooled.append([merged, prev[1] + top[1]])
    flat = []
    for rate, count in pooled:
        flat.extend([rate] * count)

    def estimate(score):
        for edge, rate in zip(edges, flat):
            if score <= edge:
                return rate
        return flat[-1]

    return estimate, ("binned empirical error rate, %d bins over "
                      "%d calibration rows, isotonic-pooled"
                      % (len(edges), n))


def expected_loss_queue(
    rows: Iterable[Any],
    calibration_rows: Iterable[Any] | None = None,
    limit: int | None = 50,
    cost_ratio: float | None = None,
    error_cost: float | None = None,
    ask_cost: float | None = None,
    answer_reliability: float | None = None,
    threshold: Any = None,
    illustrative_prices: bool = False,
) -> list[dict[str, Any]]:
    """Order review candidates by expected loss avoided.

    rows: audit rows (from from_scalar_log) or triage/review rows
    carrying confidence/top1_prob plus optional error_cost /
    ask_cost / id / case_id. The ordering key is

        expected_loss_avoided = p_error_est * error_cost
                                - ask_loss

    -- what reviewing this case is expected to save, in cost
    units -- not uncertainty alone: a 0.99-confidence threat with
    error_cost 100 outranks a 0.81 borderline case with
    error_cost 2, which recency/uncertainty queues get backwards.
    p_error_est comes from calibration_rows (known-correctness
    audit rows) binned by score when given; otherwise the proxy
    1 - score, labelled uncalibrated on every row.

    threshold, if given, restricts the queue to rows below it
    (the priced gate's ask set); without it every row is a
    candidate. limit caps the queue (None = all). Rows with
    non-positive expected saving are kept but ranked last and
    flagged pays=False -- reviewing them costs more than it is
    expected to save at these prices.

    Breaking (no silent prices): cost_ratio and
    answer_reliability default to None. Declare cost_ratio
    (with no per-row/scalar prices), or error_cost + ask_cost,
    or per-row error_cost/ask_cost on every row, and declare
    answer_reliability; otherwise pass
    illustrative_prices=True for the old cost_ratio=20 /
    answer_reliability=1.0, labelled
    illustrative_prices/prices_assumed on every returned row
    and in its caveat. Partial per-row/scalar mixing (one
    side declared, the other missing on some or all rows)
    fills the missing side only as a labelled illustrative
    price (ask_cost=1; error_cost=cost_ratio or 20), never
    silently from an explicit cost_ratio.
    """
    rows = list(rows)
    (cost_ratio, assumed, answer_reliability, error_fill,
     ask_fill) = _resolve_audit_prices(
        cost_ratio, error_cost, ask_cost, illustrative_prices,
        "expected_loss_queue", rows=rows,
        answer_reliability=answer_reliability)
    if threshold is not None and threshold not in (
            float("inf"), float("-inf")):
        threshold = _as_finite_float(threshold, "threshold")
    if limit is not None and (not isinstance(limit, int)
                              or isinstance(limit, bool)
                              or limit < 0):
        raise ValueError("limit must be a non-negative int or None")
    normalised = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("queue rows must be dicts, got %r"
                             % type(row).__name__)
        score = row.get("score")
        if score is None:
            score = row.get("confidence", row.get("top1_prob"))
        if score is None:
            raise ValueError(
                "row %d carries no score/confidence to order by" % i)
        score = _as_finite_float(score, "score in queue row %d" % i)
        if not 0.0 <= score <= 1.0:
            raise ValueError(
                "queue row %d: score %g outside [0, 1]; "
                "normalise percent-scale scores first "
                "(from_scalar_log does)" % (i, score))
        err = row.get("error_cost")
        if err is None:
            err = error_cost if error_cost is not None \
                else error_fill
        ask = row.get("ask_cost")
        if ask is None:
            ask = ask_cost if ask_cost is not None else ask_fill
        for _name, _value in (("error_cost", err),
                              ("ask_cost", ask)):
            _value = _as_finite_float(
                _value, "%s in queue row %d" % (_name, i))
            if _value < 0:
                raise ValueError(
                    "queue row %d: %s must be >= 0" % (i, _name))
        normalised.append({
            "index": row.get("index", i),
            "id": row.get("id", row.get("case_id", i)),
            "score": score,
            "correct": row.get("correct"),
            "route": row.get("route"),
            "group": row.get("group"),
            "error_cost": float(err),
            "ask_cost": float(ask),
            "ask_loss": float(ask)
            + (1.0 - answer_reliability) * float(err),
            "answer_reliability": answer_reliability,
            "context": row.get("context"),
            "label": row.get("label"),
            "question": row.get("question"),
        })
    if calibration_rows:
        known = []
        for r in calibration_rows:
            if r.get("correct") is None:
                continue
            score = r.get("score", r.get("confidence",
                                         r.get("top1_prob")))
            if score is None:
                raise ValueError(
                    "calibration rows need score/confidence")
            known.append(dict(r, score=_as_finite_float(
                score, "calibration score")))
        estimate, basis = _error_rate_estimator(known)
    else:
        estimate = lambda score: min(1.0, max(0.0, 1.0 - score))  # noqa: E731
        basis = ("uncalibrated proxy 1 - score; pass "
                 "calibration_rows for an empirical error rate")
    queue = []
    for row in normalised:
        if threshold is not None and row["score"] >= threshold:
            continue
        p_error = estimate(row["score"])
        avoided = p_error * row["error_cost"] - row["ask_loss"]
        queue.append(dict(
            row, p_error_est=p_error,
            expected_loss_avoided=avoided,
            pays=avoided > 0,
            ordering="expected_loss",
            **_price_label(assumed),
            caveat=("expected loss avoided at stated prices; "
                    "p_error_est basis: " + basis
                    + ("; illustrative prices assumed (%s), "
                       "not caller-declared"
                       % _assumed_text(assumed)
                       if assumed else ""))))
    # One queue underneath: spine priced_queue with this
    # door's ask_loss model carried per row, so ordering is
    # exact under audit's unresolved-wrong pricing. Ties keep
    # score/index order via pre-sort.
    queue.sort(key=lambda r: (r["score"], r["index"]))
    from .spine import review_queue as _spine_queue
    by_pos = {pos: row for pos, row in enumerate(queue)}
    queued = _spine_queue(
        [{"id": pos,
          "expected_loss": row["p_error_est"]
          * row["error_cost"],
          "ask_cost": row["ask_cost"],
          "ask_loss": row["ask_loss"]}
         for pos, row in enumerate(queue)],
        capacity_cases=limit, audit_share=0.0,
        review_reliability=answer_reliability,
        default_minutes=1.0)
    queue = [by_pos[i] for i in queued["selected_ids"]]
    for rank, row in enumerate(queue, start=1):
        row["rank"] = rank
    return queue


def assurance_sample(
    rows: Iterable[Any], threshold: float, n: int = 50, seed: int = 0
) -> list[dict[str, Any]]:
    """Random sample of the committed band, for overturn checks.

    rows: audit rows; threshold: the commit cut (score >=
    threshold commits). Returns up to n rows chosen uniformly at
    random (seeded) from the committed band, marked
    slice="assurance". Labelling only reviewed/uncertain cases
    teaches nothing about the band nobody looks at -- sub-
    threshold detections silently committed absent, unscreened
    tails implicitly excluded. This sample is how the committed
    band gets measured: label it, then track_overturns().
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a non-negative int")
    if threshold not in (float("inf"), float("-inf")):
        threshold = _as_finite_float(threshold, "threshold")
    committed = [dict(row, slice="assurance") for row in rows
                 if row.get("score") is not None
                 and row["score"] >= threshold]
    rng = random.Random(seed)
    if len(committed) <= n:
        return committed
    return rng.sample(committed, n)


def _wilson_interval(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n
                         + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def track_overturns(
    sample: Any, outcomes: Any, alpha: float | None = None
) -> dict[str, Any]:
    """Overturn rate of an assurance sample, with interval.

    sample: rows from assurance_sample (or any committed-band
    rows with id/score). outcomes: dict id -> correct (bool /
    0/1 / correct/wrong; an overturn is correct=False, the
    committed pick should not have committed), or a list aligned
    with sample. Unknown/missing outcomes are excluded and
    counted, never treated as fine.

    alpha, if given, is the tolerated overturn rate: verdict
    "within" when the Wilson interval's upper bound is <= alpha,
    "exceeds" when the lower bound is > alpha, else
    "inconclusive" -- label more of the band. Also breaks the
    rate down by score quartile of the sample, so a band that is
    safe at 0.99 and rotten at 0.76 is visible.
    """
    sample = list(sample)
    if isinstance(outcomes, dict):
        ids = [row.get("id", row.get("index")) for row in sample]
        if len(set(map(repr, ids))) != len(ids):
            raise ValueError(
                "duplicate ids in assurance sample; dict outcomes "
                "would silently reuse one outcome -- pass a list "
                "aligned with the sample instead")
        values = [outcomes.get(i) for i in ids]
    else:
        values = list(outcomes)
        if len(values) != len(sample):
            raise ValueError(
                "outcomes must align with sample (%d vs %d)"
                % (len(values), len(sample)))
    labelled = []
    unknown = 0
    for row, value in zip(sample, values):
        correct = _parse_correct(value, "outcome")
        if correct is None:
            unknown += 1
        else:
            labelled.append((row, correct))
    overturns = sum(1 for _, correct in labelled if not correct)
    n = len(labelled)
    interval = _wilson_interval(overturns, n)
    verdict = None
    if alpha is not None:
        alpha = _validate_unit_interval(alpha, "alpha")
        if interval is None:
            verdict = "inconclusive"
        elif interval[1] <= alpha:
            verdict = "within"
        elif interval[0] > alpha:
            verdict = "exceeds"
        else:
            verdict = "inconclusive"
    by_quartile = []
    if labelled:
        ordered = sorted(labelled,
                         key=lambda pair: pair[0].get("score", 0.0))
        quartile_no = 0
        for q in range(4):
            chunk = ordered[q * n // 4:(q + 1) * n // 4]
            if not chunk:
                continue
            quartile_no += 1
            bad = sum(1 for _, correct in chunk if not correct)
            by_quartile.append({
                "quartile": quartile_no,
                "score_range": [chunk[0][0].get("score"),
                                chunk[-1][0].get("score")],
                "n": len(chunk),
                "overturns": bad,
                "overturn_rate": bad / len(chunk),
            })
    return {
        "n_sample": len(sample),
        "n_labelled": n,
        "n_unknown": unknown,
        "overturns": overturns,
        "overturn_rate": (overturns / n if n else None),
        "wilson_95": interval,
        "alpha": alpha,
        "verdict": verdict,
        "by_score_quartile": by_quartile,
        "note": ("overturn = committed pick was wrong on "
                 "labelling; unknown outcomes excluded, not "
                 "counted as fine"),
    }


# -- the audit -----------------------------------------------------------------


def audit_scalar_log(
    source: Any,
    incumbent_threshold: float | None = None,
    cost_ratio: float | None = None,
    error_cost: float | None = None,
    ask_cost: float | None = None,
    answer_reliability: float | None = None,
    budget: float | None = None,
    split: float = 0.5,
    seed: int = 0,
    n_boot: int = 1000,
    queue_limit: int = 50,
    assurance_n: int = 50,
    score_scale: Any = None,
    min_auroc: float | None = None,
    min_each: Any = 30,
    illustrative_prices: bool = False,
) -> dict[str, Any]:
    """Audit an incumbent constant against a priced threshold.

    source: scalar log (see from_scalar_log) or its result dict.
    incumbent_threshold: the constant in production, on the
    log's own scale (75 for 0-100 verbalised confidence, 0.8 for
    a probability cut); commit when score >= it. Without it, the
    audit still prices a threshold and compares against
    always-commit/always-ask/random, and says the incumbent
    comparison is missing.
    Prices: per-row error_cost/ask_cost win; else error_cost /
    ask_cost scalars; else cost_ratio (one wrong commit costs
    cost_ratio asks, ask = 1). answer_reliability < 1 charges
    asks the residual error cost, as elsewhere in the library.
    Breaking (no silent prices): cost_ratio and
    answer_reliability default to None -- declare cost_ratio
    (with no per-row/scalar prices), or error_cost + ask_cost,
    or per-row prices on every row, and declare
    answer_reliability; otherwise pass
    illustrative_prices=True for the old cost_ratio=20 /
    answer_reliability=1.0, labelled
    illustrative_prices/prices_assumed in the result, its
    prices dict, queue rows, recommendation and markdown.
    Partial per-row/scalar mixing fills the missing side only
    as a labelled illustrative price, never silently.
    budget: also fit a quantile threshold asking at most this
    share of calibration rows (ties can undershoot the share),
    priced on test.

    Known-correctness rows split calibration/test (seeded shuffle,
    or whole groups held out when >= 2 groups present -- named in
    the result). Fewer than 40 known rows: no split is honest, so
    the threshold is fitted and read on the same rows and every
    number is labelled in-sample/exploratory.

    Returns a dict: discrimination verdict, priced threshold,
    test-set loss table (incumbent / priced / budget /
    always-commit / always-ask / random-matched), paired
    bootstrap CI for priced-minus-incumbent, expected-loss
    queue, assurance sample of the committed band, and a
    recommendation -- which is a refusal when discrimination
    abstains, however good the descriptive threshold looks.
    """
    if answer_reliability is not None:
        answer_reliability = _validate_reliability(
            answer_reliability)
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) \
            or n_boot < 0:
        raise ValueError("n_boot must be a non-negative int")
    if min_auroc is None:
        min_auroc = DISCRIMINATION_MIN_AUROC
    min_auroc = _validate_unit_interval(min_auroc, "min_auroc")
    if budget is not None:
        budget = _validate_unit_interval(budget, "budget")
    if not 0.0 < split < 1.0:
        raise ValueError("split must be in (0, 1)")
    if isinstance(source, dict) and "rows" in source:
        if score_scale is not None and float(score_scale) != \
                float(source.get("score_scale", 1.0)):
            raise ValueError(
                "score_scale=%g conflicts with parsed log scale "
                "%g; re-parse the log instead"
                % (score_scale, source.get("score_scale", 1.0)))
        parsed = source
    else:
        parsed = from_scalar_log(source, score_scale=score_scale)
    rows = parsed["rows"]
    n_known = sum(1 for row in rows if row["correct"] is not None)
    if n_known < 10:
        raise ValueError(
            "only %d rows with known correctness; an audit needs "
            "labelled outcomes -- label a review queue plus a "
            "random assurance slice of the committed band first"
            % n_known)
    (cost_ratio, assumed, answer_reliability, error_fill,
     ask_fill) = _resolve_audit_prices(
        cost_ratio, error_cost, ask_cost, illustrative_prices,
        "audit_scalar_log", rows=rows,
        answer_reliability=answer_reliability)
    scale = parsed["score_scale"]
    incumbent = None
    if incumbent_threshold is not None:
        incumbent = _as_finite_float(incumbent_threshold,
                                     "incumbent_threshold") / scale
        if not 0.0 <= incumbent <= 1.0:
            raise ValueError(
                "incumbent_threshold %g is outside the log's "
                "score scale [0, %g]; a scale mix-up (75 on a "
                "0-1 log, or 0.75 on a 0-100 log) would audit "
                "an always-ask/always-commit constant"
                % (incumbent_threshold, scale))
    known = _priced_rows(rows, cost_ratio, error_cost, ask_cost,
                         answer_reliability,
                         error_fill=error_fill, ask_fill=ask_fill)
    if len(known) < 10:
        raise ValueError(
            "only %d rows with known correctness; an audit needs "
            "labelled outcomes -- label a review queue plus a "
            "random assurance slice of the committed band first"
            % len(known))
    in_sample = len(known) < 40
    groups = [row["group"] for row in known]
    distinct_groups = sorted({g for g in groups if g is not None},
                             key=str)
    if in_sample:
        calibration = test = known
        split_desc = ("in-sample (only %d known rows; threshold "
                      "fitted and read on the same rows -- "
                      "exploratory, not held-out)" % len(known))
    elif len(distinct_groups) >= 2 and all(
            g is not None for g in groups):
        from .adapters import _describe_grouped_split, grouped_split
        parts = grouped_split(
            [[row["score"], 1.0 - row["score"]] for row in known],
            [int(row["correct"]) for row in known], groups,
            calibration_share=split, seed=seed)
        cal_idx = set(parts["calibration"]["indices"])
        calibration = [known[i] for i in sorted(cal_idx)]
        test = [known[i] for i in range(len(known))
                if i not in cal_idx]
        split_desc = (
            "grouped split, whole groups held out, achieved "
            "calibration share %.2f (requested %.2f). %s"
            % (parts["calibration_share"], split,
               _describe_grouped_split(parts)))
    else:
        order = list(range(len(known)))
        random.Random(seed).shuffle(order)
        cut = max(1, min(len(known) - 1,
                         int(split * len(known))))
        calibration = [known[i] for i in sorted(order[:cut])]
        test = [known[i] for i in sorted(order[cut:])]
        split_desc = "seeded shuffle split, seed %d" % seed
        if distinct_groups:
            split_desc += (
                "; WARNING: group column present but incomplete "
                "(%d of %d rows grouped), so whole-group holdout "
                "was not possible and group leakage may inflate "
                "held-out numbers"
                % (sum(1 for g in groups if g is not None),
                   len(groups)))

    discrimination = _discrimination(calibration, min_auroc,
                                     min_each)
    priced_threshold, calibration_loss = _best_threshold(calibration)
    table = {"priced": _loss_at(test, priced_threshold)}
    if incumbent is not None:
        table["incumbent"] = _loss_at(test, incumbent)
    table["always_commit"] = _loss_at(test, float("-inf"))
    table["always_ask"] = _loss_at(test, float("inf"))
    # Random asking at the priced ask rate: expected loss of
    # asking a uniformly random share q of test rows.
    q = table["priced"]["ask_rate"]
    random_loss = sum(
        q * row["ask_loss"]
        + (1 - q) * (0.0 if row["correct"] else row["error_cost"])
        for row in test) / len(test)
    table["random_matched"] = {
        "threshold": None, "mean_loss": random_loss,
        "ask_rate": q, "asks_per_100": 100.0 * q,
        "wrong_commit_rate": None, "wrong_commits_per_100": None,
        "selective_risk": None, "committed": None,
    }
    if budget is not None:
        ordered = sorted(calibration, key=lambda r: r["score"])
        k = int(budget * len(ordered))
        budget_threshold = (ordered[k]["score"] if k < len(ordered)
                            else float("inf"))
        table["budget"] = _loss_at(test, budget_threshold)
        table["budget"]["budget"] = budget

    diff = None
    if incumbent is not None:
        deltas = [_row_loss(row, priced_threshold)
                  - _row_loss(row, incumbent) for row in test]
        diff = {
            "priced_minus_incumbent_mean_loss":
                sum(deltas) / len(deltas),
            "bootstrap_95": _paired_bootstrap_ci(
                deltas, n_boot, seed),
            "n_boot": n_boot,
            "reading": ("negative: priced threshold loses less "
                        "than the incumbent constant on held-out "
                        "rows at stated prices"
                        if not in_sample else
                        "negative: priced threshold loses less "
                        "in-sample (fitted here -- optimistic)"),
        }

    unknown_rows = [row for row in rows
                    if row["correct"] is None]
    if unknown_rows:
        queue_candidates = [
            dict(row,
                 error_cost=float(
                     row["error_cost"] if row["error_cost"]
                     is not None else
                     (error_cost if error_cost is not None
                      else error_fill)),
                 ask_cost=float(
                     row["ask_cost"] if row["ask_cost"] is not None
                     else (ask_cost if ask_cost is not None
                           else ask_fill)))
            for row in unknown_rows]
        queue_basis = ("unknown-correctness rows: the queue to "
                       "work and label")
        sample_candidates = unknown_rows
        sample_basis = ("unknown-correctness committed-band "
                        "rows: label these for overturns")
    else:
        queue_candidates = test
        queue_basis = ("held-out test rows (every row already "
                       "labelled; queue shown descriptively)")
        sample_candidates = test
        sample_basis = ("held-out committed-band rows (already "
                        "labelled; sample shown descriptively)")
    queue = expected_loss_queue(
        queue_candidates, calibration_rows=calibration,
        limit=queue_limit,
        cost_ratio=(None if assumed else
                    cost_ratio if cost_ratio is not None
                    and math.isfinite(cost_ratio) else None),
        error_cost=error_cost, ask_cost=ask_cost,
        answer_reliability=answer_reliability,
        threshold=priced_threshold,
        illustrative_prices=bool(assumed))
    if assumed:
        for queue_row in queue:
            queue_row.update(_price_label(assumed))
            if "illustrative prices assumed" not in \
                    queue_row.get("caveat", ""):
                queue_row["caveat"] = (
                    queue_row.get("caveat", "")
                    + "; illustrative prices assumed (%s), "
                      "not caller-declared"
                    % _assumed_text(assumed))
    sample = assurance_sample(sample_candidates, priced_threshold,
                              n=assurance_n, seed=seed)

    if discrimination["verdict"] == "abstain":
        recommendation = (
            "do not price a gate from this score yet: "
            + "; ".join(discrimination["reasons"])
            + ". The priced threshold below is descriptive only. "
            "Label more cases (queue + assurance sample), or "
            "find a score that separates right from wrong.")
    elif incumbent is None:
        recommendation = (
            "score earns a gate (AUROC %.3f); priced threshold "
            "%.4g asks %.1f/100 at mean loss %.4g vs always-commit "
            "%.4g. Pass incumbent_threshold= to audit the "
            "constant you run today."
            % (discrimination["auroc"], priced_threshold,
               table["priced"]["asks_per_100"],
               table["priced"]["mean_loss"],
               table["always_commit"]["mean_loss"]))
    else:
        saving = -diff["priced_minus_incumbent_mean_loss"]
        ci = diff["bootstrap_95"]
        where = ("in-sample rows (exploratory)" if in_sample
                 else "held-out rows")
        ci_note = ""
        if ci and ci[0] <= 0 <= ci[1]:
            ci_note = (" The interval includes zero: the "
                       "advantage is a point estimate, not "
                       "established.")
        ci_text = (" (95%% CI for the saving %.4g to %.4g)"
                   % (-ci[1], -ci[0])) if ci else ""
        if saving > 0:
            recommendation = (
                "priced threshold %s beats incumbent %.4g by "
                "%.4g mean loss per case%s on %s;%s "
                "asks %.1f/100 vs incumbent %.1f/100, wrong "
                "commits %.2f/100 vs %.2f/100. Shadow it before "
                "replacing the constant."
                % (_threshold_text(priced_threshold), incumbent,
                   saving, ci_text, where, ci_note,
                   table["priced"]["asks_per_100"],
                   table["incumbent"]["asks_per_100"],
                   table["priced"]["wrong_commits_per_100"],
                   table["incumbent"]["wrong_commits_per_100"]))
        else:
            recommendation = (
                "incumbent %.4g is not beaten by the priced "
                "threshold %s at these prices (difference "
                "%.4g mean loss per case%s); keep the constant, "
                "or re-price -- the audit's value here is the "
                "measurement, the queue order, and the assurance "
                "sample."
                % (incumbent, _threshold_text(priced_threshold),
                   -saving, ci_text))

    if assumed:
        recommendation += (
            " Prices are illustrative (assumed %s), not "
            "caller-declared; re-price with your own costs "
            "before acting on this verdict."
            % _assumed_text(assumed))

    return {
        **_price_label(assumed),
        "n": parsed["n"],
        "n_known": len(known),
        "n_unknown": parsed["n_unknown"],
        "n_calibration": len(calibration),
        "n_test": len(test),
        "in_sample": in_sample,
        "split": split_desc,
        "score_scale": scale,
        "prices": {
            **_price_label(assumed),
            "cost_ratio": (float(cost_ratio)
                           if cost_ratio is not None else None),
            "error_cost": error_cost,
            "ask_cost": ask_cost,
            "answer_reliability": answer_reliability,
            "per_row_costs": any(
                row["error_cost"] is not None
                or row["ask_cost"] is not None for row in rows),
        },
        "discrimination": discrimination,
        "incumbent_threshold": incumbent,
        "priced_threshold": priced_threshold,
        "calibration_mean_loss": calibration_loss,
        "table": table,
        "difference": diff,
        "queue": queue,
        "queue_basis": queue_basis,
        "assurance_sample": sample,
        "assurance_basis": sample_basis,
        "recommendation": recommendation,
        "caveat": AUDIT_CAVEAT,
    }


def markdown_audit_report(
    result: dict[str, Any], title: str = "Threshold audit"
) -> str:
    """Render audit_scalar_log() as a markdown one-pager.

    The header always states the prices in force -- cost_ratio
    and answer_reliability, each marked explicit
    (caller-declared) or illustrative (assumed) -- so a reader
    never has to guess whether a priced verdict used their
    prices or the illustrative fills.
    """
    disc = result["discrimination"]
    prices = result.get("prices") or {}
    assumed = (result.get("prices_assumed")
               or prices.get("prices_assumed") or {})

    def _status(name):
        return "illustrative" if name in assumed else "explicit"

    cost_ratio = prices.get("cost_ratio")
    if cost_ratio is not None:
        cost_text = "cost_ratio=%g (%s)" % (
            cost_ratio, _status("cost_ratio"))
    else:
        # Per-row/scalar error/ask prices: no single ratio was
        # declared; say so, and whether either side was filled
        # illustratively.
        filled = [name for name in ("error_cost", "ask_cost")
                  if name in assumed]
        cost_text = (
            "cost_ratio not declared (per-row/scalar "
            "error_cost/ask_cost prices%s)"
            % (("; illustrative fill: %s" % ", ".join(filled))
               if filled else ", explicit"))
    reliability = prices.get("answer_reliability")
    reliability_text = (
        "answer_reliability=%g (%s)"
        % (reliability, _status("answer_reliability"))
        if reliability is not None
        else "answer_reliability not stated")
    lines = ["# %s" % title, "",
             "Rows: %d (%d known correctness, %d unknown "
             "excluded). Calibration %d / test %d. Split: %s. "
             "Score scale: %g."
             % (result["n"], result["n_known"],
                result["n_unknown"], result["n_calibration"],
                result["n_test"], result["split"],
                result["score_scale"]),
             "",
             "Prices: %s; %s." % (cost_text, reliability_text),
             "",
             "## Recommendation", "", result["recommendation"],
             ""]
    if result.get("prices_assumed"):
        lines += ["**Illustrative prices:** assumed %s -- "
                  "every priced verdict in this report uses "
                  "assumed, not caller-declared, prices."
                  % _assumed_text(result["prices_assumed"]), ""]
    lines += [
             "## Does the score separate right from wrong?", "",
             "Verdict: **%s**. AUROC %s (0.5 is chance, "
             "prerequisite %.2f). Error rate %.1f%%; in the most "
             "confident quartile %.1f%%."
             % (disc["verdict"],
                ("%.3f" % disc["auroc"]) if disc["auroc"]
                is not None else "undefined",
                disc["min_auroc"],
                100.0 * (disc["error_rate"] or 0.0),
                100.0 * (disc[
                    "error_rate_most_confident_quartile"] or 0.0))]
    for reason in disc["reasons"]:
        lines.append("- %s" % reason)
    lines += ["", "## Loss table (test rows, stated prices)", "",
              "| policy | threshold | mean loss | asks/100 | "
              "wrong commits/100 | selective risk |",
              "|---|---|---|---|---|---|"]
    labels = [("incumbent", "incumbent constant"),
              ("priced", "priced threshold"),
              ("budget", "budget threshold"),
              ("always_commit", "always commit"),
              ("always_ask", "always ask"),
              ("random_matched", "random asking, matched rate")]
    thresholds = [result["table"][key]["threshold"]
                  for key, _ in labels
                  if key in result["table"]
                  and result["table"][key]["threshold"] is not None
                  and math.isfinite(
                      result["table"][key]["threshold"])]
    for key, label in labels:
        if key not in result["table"]:
            continue
        entry = result["table"][key]
        threshold = entry["threshold"]
        if threshold is None:
            shown = "--"
        elif math.isinf(threshold):
            shown = "always ask" if threshold > 0 else "always commit"
        else:
            shown = _format_number(threshold, thresholds)
        lines.append(
            "| %s | %s | %.4g | %.1f | %s | %s |" % (
                label, shown, entry["mean_loss"],
                entry["asks_per_100"],
                ("%.2f" % entry["wrong_commits_per_100"])
                if entry["wrong_commits_per_100"] is not None
                else "--",
                ("%.3f" % entry["selective_risk"])
                if entry["selective_risk"] is not None else "--"))
    if result["difference"]:
        diff = result["difference"]
        lines += ["", "Priced minus incumbent mean loss: %.4g%s. %s."
                  % (diff["priced_minus_incumbent_mean_loss"],
                     (" (bootstrap 95%% CI %.4g to %.4g)"
                      % tuple(diff["bootstrap_95"]))
                     if diff["bootstrap_95"] else "",
                     diff["reading"])]
    if result["queue"]:
        lines += ["", "## Review queue (expected loss avoided, "
                  "highest first)", "",
                  "| rank | id | score | p(error) est | error "
                  "cost | expected saving |",
                  "|---|---|---|---|---|---|"]
        for row in result["queue"][:20]:
            lines.append(
                "| %d | %s | %.4g | %.3f | %.4g | %.4g |"
                % (row["rank"], row["id"], row["score"],
                   row["p_error_est"], row["error_cost"],
                   row["expected_loss_avoided"]))
        if len(result["queue"]) > 20:
            lines.append("")
            lines.append("(%d queue rows total; first 20 shown.)"
                         % len(result["queue"]))
    lines += ["", "Queue basis: %s." % result.get(
                  "queue_basis", "test rows"),
              "Assurance sample: %d committed-band rows drawn "
              "at random (seeded); %s. See track_overturns()."
              % (len(result["assurance_sample"]),
                 result.get("assurance_basis", "")),
              "", "## Limits", "", "- " + result["caveat"],
              "- Prices are stated, not measured: change "
              "error_cost/ask_cost and the priced threshold moves.",
              "- Queue p(error) is a binned calibration estimate "
              "for ordering, not a per-case guarantee."]
    if result["in_sample"]:
        lines.append(
            "- In-sample: too few known rows to split; every "
            "number above is fitted and read on the same rows.")
    return "\n".join(lines) + "\n"


def threshold_decision_record(
    result: Any,
    owner: str | None = None,
    date: str | None = None,
    version: str | None = None,
    notes: Any = None,
) -> str:
    """Governance decision record for a threshold, as markdown.

    result: an audit_scalar_log() dict, or a fitted Gate (its
    signal/prices/thresholds and fit_info discrimination verdict
    are recorded; pass notes= for the evaluation summary).
    The record states what was decided, at what prices, on what
    evidence, with what assurance -- the artefact a reviewer or
    regulator asks for and a magic constant cannot produce.
    date/version are recorded only when passed; nothing is
    invented. Returns markdown; write it where your governance
    records live.
    """
    if isinstance(result, dict) and "table" in result:
        disc = result["discrimination"]
        lines = ["# Threshold decision record", ""]
        if owner:
            lines.append("- Owner: %s" % owner)
        if date:
            lines.append("- Date: %s" % date)
        if version:
            lines.append("- Library version: %s" % version)
        lines += [
            "- Decision: %s" % result["recommendation"],
            "- Incumbent threshold: %s"
            % ("%.4g (score scale %g)"
               % (result["incumbent_threshold"]
                  * result["score_scale"], result["score_scale"])
               if result["incumbent_threshold"] is not None
               else "not stated"),
            "- Priced threshold: %s (normalised score; %s on "
            "the log's scale)"
            % (_threshold_text(result["priced_threshold"]),
               _threshold_text(result["priced_threshold"]
                               * result["score_scale"])
               if result["priced_threshold"] != float("inf")
               else "always-ask"),
            "- Prices: cost ratio %s, error cost %s, ask cost "
            "%s, answer reliability %.2f, per-row costs %s%s"
            % (("%g" % result["prices"]["cost_ratio"])
               if result["prices"].get("cost_ratio") is not None
               else "not declared (per-row/scalar prices)",
               result["prices"]["error_cost"],
               result["prices"]["ask_cost"],
               result["prices"]["answer_reliability"],
               "yes" if result["prices"]["per_row_costs"]
               else "no",
               ("; ILLUSTRATIVE prices assumed (%s), not "
                "caller-declared"
                % _assumed_text(result["prices_assumed"]))
               if result.get("prices_assumed") else ""),
            "- Evidence: %d known rows, calibration %d / test "
            "%d, %s" % (result["n_known"],
                        result["n_calibration"], result["n_test"],
                        result["split"]),
            "- Discrimination: %s, AUROC %s, most-confident-"
            "quartile error %s"
            % (disc["verdict"],
               ("%.3f" % disc["auroc"]) if disc["auroc"]
               is not None else "undefined",
               ("%.1f%%" % (100.0 * disc[
                   "error_rate_most_confident_quartile"]))
               if disc["error_rate_most_confident_quartile"]
               is not None else "n/a"),
            "- Assurance: %d committed-band rows sampled for "
            "overturn labelling (track_overturns)"
            % len(result["assurance_sample"]),
            "- Caveat: %s" % result["caveat"],
        ]
        if notes:
            lines += ["", notes]
        return "\n".join(lines) + "\n"
    # Fitted Gate path, duck-typed to avoid importing Gate here
    # beyond what gate.py already gives us.
    gate = result
    if not hasattr(gate, "thresholds") or not gate.thresholds:
        raise ValueError(
            "decision record needs an audit_scalar_log() result "
            "or a fitted Gate")
    lines = ["# Threshold decision record", ""]
    if owner:
        lines.append("- Owner: %s" % owner)
    if date:
        lines.append("- Date: %s" % date)
    if version:
        lines.append("- Library version: %s" % version)
    lines += [
        "- Signal: %s (score type %s)" % (gate.signal,
                                          gate.score_type),
        "- Prices: cost ratio %g (one wrong commit = %g asks), "
        "answer reliability %.2f%s"
        % (gate.cost_ratio, gate.cost_ratio,
           gate.answer_reliability,
           ("; ILLUSTRATIVE prices assumed (%s), not "
            "caller-declared"
            % _assumed_text(gate._assumed() if hasattr(gate, "_assumed") else gate.prices_assumed))
           if (gate._assumed() if hasattr(gate, "_assumed") else getattr(gate, "prices_assumed", None)) else ""),
        "- Thresholds: " + ", ".join(
            "%s=%s" % (name, ("%.4g" % value)
                       if math.isfinite(value) else "always ask")
            for name, value in sorted(gate.thresholds.items())),
    ]
    fit_info = getattr(gate, "fit_info", None) or {}
    disc = fit_info.get("discrimination")
    if disc:
        lines.append(
            "- Discrimination: %s, AUROC %s"
            % (disc.get("verdict"),
               ("%.3f" % disc["auroc"]) if disc.get("auroc")
               is not None else "undefined"))
    for note in getattr(gate, "warnings", []) or []:
        lines.append("- Warning: %s" % note["message"])
    if notes:
        lines += ["", notes]
    return "\n".join(lines) + "\n"
