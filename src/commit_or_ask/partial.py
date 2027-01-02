"""Partial use: value before gold, thresholds, or pipeline change.

The full job -- fit a priced gate on calibration gold, evaluate it
held-out -- is not where everyone starts. Many systems have logged
scores and no labels, or labels and no permission to change live
behaviour, or a review team and no agreed price for asking. This
module serves those partial jobs without pretending they are the
full one:

- triage(): rank cases most-uncertain first. No gold, no threshold,
  no commit/ask classification -- just "look at these first".
- flag_cases(): attach a flag, change nothing. The flag is either
  below a confidence value the caller states, or in the least
  confident share of this batch (a relative cut, labelled as such;
  it is not a calibrated error rate).
- review_queue() / export_review_queue(): the ranked queue as a
  file a human can work through (CSV/JSONL/markdown).
- uncertainty_curve(): threshold-free quantiles -- what confidence
  cut corresponds to flagging 5/10/20% of cases, before anyone
  commits to a threshold or a price.
- quick_report(): one call from raw scores / a CSV / JSONL path to
  a markdown report. With enough gold it does the full split-fit-
  evaluate; without, it reports triage and says what labels would
  unlock. It never fabricates a delta_L without gold.
- wrap_predict(): drop-in wrapper around an existing predict
  function. Returns exactly what predict returned; logs scores,
  signals and an optional flag to a list, callable, or CSV/JSONL
  file in the shapes the adapters already read back.

Honesty rules, enforced in wording everywhere below: a no-gold
ranking orders cases by a signal; it does not estimate error
probability, and whether the signal predicts errors on your system
is unknown until some cases are labelled. A share-based flag is a
workload dial, not a risk statement.

Ask loss model: none priced here (ranking/flagging only). Unified table: docs/reliability.md.
"""

from __future__ import annotations

import csv
import functools
import heapq
import json
import math
import operator
import os
import random
import warnings

from .adapters import (
    _describe_grouped_split,
    from_dataframe,
    from_jsonl,
    from_topk,
    grouped_split,
)
from .gate import (
    Gate,
    _as_finite_float,
    _as_list,
    _format_number,
    _normalise_labels,
    _validate_signal,
    _validate_score_type,
    _validate_unit_interval,
    _confidence_and_choice,
    _signals_and_probs,
    check_scores,
    read_logged_scores,
)
from ._core import _price_label, _resolve_prices
from .report import build_report

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from os import PathLike
    from typing import Any, Callable, Iterable

_DEFAULT_SHARES = (0.05, 0.10, 0.20, 0.30, 0.50)


# -- shared row building -----------------------------------------------------


def _validate_limit(limit, name="limit"):
    if limit is None:
        return None
    if isinstance(limit, bool) or type(limit).__name__ == "bool_":
        raise ValueError("%s must be a non-negative integer or None"
                         % name)
    try:
        out = operator.index(limit)
    except TypeError:
        as_float = _as_finite_float(limit, name)
        if as_float != int(as_float):
            raise ValueError("%s must be a non-negative integer "
                             "or None" % name)
        out = int(as_float)
    if out < 0:
        raise ValueError("%s must be >= 0, got %d" % (name, out))
    return out


def _aligned(cases, labels, groups, case_ids, contexts=None):
    cases = list(cases)
    if not cases:
        raise ValueError("need at least one case")
    n = len(cases)
    # Labels: flat shared list broadcast, or per-case lists.
    labels = _normalise_labels(labels, cases)
    out = {}
    for name, values in (("groups", groups),
                         ("case_ids", case_ids),
                         ("contexts", contexts)):
        if values is None:
            out[name] = [None] * n
        elif isinstance(values, (str, bytes)):
            raise ValueError(
                "%s must be one entry per case (%d entries), "
                "not a single string" % (name, n))
        else:
            values = list(values)
            if len(values) != n:
                raise ValueError("%s must align with cases "
                                 "(%d vs %d)" % (name, len(values), n))
            out[name] = values
    return (cases, labels, out["groups"], out["case_ids"],
            out["contexts"])


def _row(index, scores, labels, group, case_id, signal, score_type,
         context=None):
    values = _as_list(scores)
    if labels is not None and len(labels) != len(values):
        raise ValueError("labels for case %d must align with scores "
                         "(%d labels, %d scores)"
                         % (index, len(labels), len(values)))
    sig, probs = _signals_and_probs(values, score_type)
    order = sorted(range(len(probs)), key=lambda i: probs[i],
                   reverse=True)
    top, runner = order[0], order[1]
    # Question names the top two by raw score (clarification_
    # question's convention; can differ from prob order only
    # when probability clipping ties negatives at zero).
    raw_order = sorted(range(len(values)),
                       key=lambda i: values[i], reverse=True)
    q_top, q_runner = raw_order[0], raw_order[1]
    if signal == "margin":
        conf = sig["margin"]
    elif signal == "top1":
        conf = sig["top1"]
    else:
        conf = 1.0 - sig["entropy"]

    def label_of(i):
        return labels[i] if labels is not None else i

    return {
        "index": index,
        "case_id": case_id,
        "group": group,
        "choice": top,
        "label": label_of(top),
        "runner_up": runner,
        "runner_up_label": label_of(runner),
        "confidence": conf,
        "margin": sig["margin"],
        "top1": sig["top1"],
        "entropy": sig["entropy"],
        "top1_prob": probs[top],
        "runner_up_prob": probs[runner],
        "question": "%s or %s?" % (
            labels[q_top] if labels is not None
            else "candidate %d" % q_top,
            labels[q_runner] if labels is not None
            else "candidate %d" % q_runner),
        "signal": signal,
        "score_type": score_type,
        "caveat": ("signal rank only -- not an error probability; "
                   "unvalidated until labelled cases show the "
                   "signal predicts errors here"),
        "scores": values,
        "labels": list(labels) if labels is not None else None,
        # Reviewer payload (claim text, ticket body, ...): what a
        # human needs to judge the question. Carried through
        # exports; the library never reads it.
        "context": context,
    }


def _rows(cases, labels, groups, case_ids, signal, score_type,
          contexts=None):
    _validate_signal(signal)
    _validate_score_type(score_type)
    cases, labels, groups, case_ids, contexts = _aligned(
        cases, labels, groups, case_ids, contexts)
    return [_row(i, scores, labels[i], groups[i], case_ids[i],
                 signal, score_type, context=contexts[i])
            for i, scores in enumerate(cases)]


def _confidences(cases, labels, signal, score_type):
    """Signal confidence per case, validating scores/labels.

    The cheap pass behind limit/share triage and audit
    selection: ranking 100k cases to keep 50 used to build
    100k full row dicts (question strings, label copies) and
    throw 99,950 away. Validation is identical to _row's --
    bad scores or misaligned labels anywhere still error.
    """
    confidences = []
    for index, scores in enumerate(cases):
        values = _as_list(scores)
        case_labels = labels[index]
        if case_labels is not None \
                and len(case_labels) != len(values):
            raise ValueError(
                "labels for case %d must align with scores "
                "(%d labels, %d scores)"
                % (index, len(case_labels), len(values)))
        confidences.append(_confidence_and_choice(
            values, signal, score_type)[0])
    return confidences


def _ranked(rows):
    """Most uncertain first; stable on ties (original order)."""
    ranked = sorted(rows, key=lambda r: (r["confidence"],
                                         r["index"]))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked


# -- (a) no-gold triage -------------------------------------------------------


def triage(
    cases: Iterable[Any],
    labels: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
    signal: str = "margin",
    score_type: str = "logits",
    limit: int | None = None,
    share: float | None = None,
    contexts: Iterable[Any] | None = None,
) -> list[dict[str, Any]]:
    """Rank cases most-uncertain first. No gold needed, none used.

    labels: flat shared list (one per candidate, broadcast to
    every case) or per-case label lists. contexts: optional
    per-case reviewer payload (text/dict), carried on rows and
    into exports, never read by the library.
    Returns row dicts (rank, index, case_id, group, choice/label,
    runner_up, confidence, margin/top1/entropy, top-two question,
    scores, context) sorted by ascending confidence. limit caps
    the rows;
    share (0-1) keeps the least confident share of cases
    (ceil(share * n)); pass at most one.

    This is a ranking, not a verdict: it says where the signal
    looks weakest, not which cases are wrong. Whether low
    confidence predicts errors here is unknown until some ranked
    cases are labelled -- which is exactly what the ranking is
    for.
    """
    limit = _validate_limit(limit)
    if share is not None:
        share = _validate_unit_interval(share, "share")
        if limit is not None:
            raise ValueError("pass limit or share, not both")
    if limit is None and share is None:
        return _ranked(_rows(cases, labels, groups, case_ids,
                             signal, score_type,
                             contexts=contexts))
    _validate_signal(signal)
    _validate_score_type(score_type)
    cases, labels, groups, case_ids, contexts = _aligned(
        cases, labels, groups, case_ids, contexts)
    if share is not None:
        limit = math.ceil(share * len(cases))
    confidences = _confidences(cases, labels, signal, score_type)
    # Most uncertain first, stable on ties (original order) --
    # same ordering _ranked gives the full row list.
    chosen = heapq.nsmallest(
        min(limit, len(cases)), range(len(cases)),
        key=lambda i: (confidences[i], i))
    rows = []
    for rank, i in enumerate(chosen, start=1):
        row = _row(i, cases[i], labels[i], groups[i],
                   case_ids[i], signal, score_type,
                   context=contexts[i])
        row["rank"] = rank
        rows.append(row)
    return rows


# -- (b) flag-only -------------------------------------------------------------


def flag_cases(
    cases: Iterable[Any],
    labels: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
    signal: str = "margin",
    score_type: str = "logits",
    below: float | None = None,
    share: float | None = None,
    contexts: Iterable[Any] | None = None,
) -> list[dict[str, Any]]:
    """Attach a confidence flag to every case; decide nothing.

    Rows come back in original order with flag (bool), plus the
    basis stated on every row so a flag can never be misread
    downstream:
    - below=X: flag when confidence < X (a cut the caller owns;
      same comparison a gate would make, without the gate).
    - share=0.2: flag the least confident ~20% of this batch.
      Ties at the boundary are all flagged, so the flagged share
      can exceed the request; flagged_share reports what actually
      happened. This is a relative workload dial -- in a batch of
      easy cases it still flags 20%, and it says nothing about
      error rates.
    One of below/share is required: there is no default flag
    share, because a default cut is still a threshold -- it just
    has plausible deniability. Stating the share is stating the
    workload you are choosing.
    """
    if below is not None and share is not None:
        raise ValueError("pass below or share, not both")
    if below is None and share is None:
        raise ValueError(
            "state the flag cut: below=<confidence> or "
            "share=<workload share, e.g. 0.2>; there is no "
            "default, because a default threshold is still a "
            "threshold")
    rows = _rows(cases, labels, groups, case_ids, signal,
                 score_type, contexts=contexts)
    if below is not None:
        threshold = _as_finite_float(below, "below")
        basis = ("confidence < %g (caller-stated cut; not "
                 "calibrated on gold)" % threshold)
        for row in rows:
            row["flag"] = row["confidence"] < threshold
    else:
        share = _validate_unit_interval(share, "share")
        if share == 0:
            threshold = None
            for row in rows:
                row["flag"] = False
        else:
            ordered = sorted(r["confidence"] for r in rows)
            k = max(1, math.ceil(share * len(rows)))
            threshold = ordered[k - 1]
            for row in rows:
                row["flag"] = row["confidence"] <= threshold
        basis = ("least confident share of this batch "
                 "(requested %.3g, ties included; relative cut, "
                 "not an error rate)" % share)
    flagged = sum(1 for r in rows if r["flag"])
    for row in rows:
        row["flag_basis"] = basis
        row["flag_threshold"] = threshold
        row["flagged_share"] = flagged / len(rows)
    return rows


# -- (c) review queue -----------------------------------------------------------


_QUEUE_FIELDS = ("rank", "index", "case_id", "group", "label",
                 "runner_up_label", "confidence", "margin", "top1",
                 "entropy", "top1_prob", "runner_up_prob",
                 "question", "slice", "signal", "score_type",
                 "ordering", "p_error_est", "error_cost",
                 "ask_cost", "expected_loss_avoided",
                 "illustrative_prices", "prices_assumed",
                 "caveat", "context")


def review_queue(
    cases: Iterable[Any],
    labels: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
    signal: str = "margin",
    score_type: str = "logits",
    limit: int | None = None,
    share: float | None = None,
    out: Any = None,
    audit: int = 0,
    seed: int = 0,
    contexts: Iterable[Any] | None = None,
    order: str = "uncertainty",
    error_costs: Iterable[float] | None = None,
    ask_cost: float | None = None,
    cost_ratio: float | None = None,
    illustrative_prices: bool = False,
) -> Any:
    """The most uncertain cases, ready for a human to work through.

    Same ranking as triage(); defaults to the 50 most uncertain
    (or all, if fewer). With out=path, also writes the queue via
    export_review_queue (format from the suffix: .csv/.jsonl/.md)
    and still returns the rows.

    order="expected_loss" ranks by expected loss avoided,
    (1 - top1_prob) * error_cost - ask_cost, instead of
    uncertainty alone: a confident case whose error costs 100
    outranks a borderline case whose error costs 2 -- the order
    recency/uncertainty queues get backwards. error_costs is a
    per-case list or scalar (cost_ratio per case when
    error_costs is not given); ask_cost is the per-review price
    in the same units. The p_error here is the uncalibrated
    proxy 1 - top1_prob, labelled on every row; for an
    empirical binned estimate from labelled calibration rows
    use audit.expected_loss_queue.

    Breaking (no silent prices): for order="expected_loss",
    ask_cost defaults to None and must be declared even when
    error_costs is supplied; cost_ratio defaults to None and
    must be declared when error_costs is not supplied. Pass
    illustrative_prices=True for the old ask_cost=1 /
    cost_ratio=20, labelled illustrative_prices/prices_assumed
    on every row and in its caveat. order="uncertainty" is
    unpriced and needs no price.

    labels: flat shared list or per-case lists. case_ids: one
    per case, carried into exports so rows join back to source
    cases. contexts: optional per-case payload for the human
    reviewer (the claim/evidence, ticket text, image path --
    whatever answering the question requires); included in
    CSV/JSONL/markdown exports. Without it the queue asks
    "REFUTES or NOT ENOUGH INFO?" with nothing to judge.

    audit=N appends N randomly chosen cases from outside the
    queue, marked slice="audit" (queue rows are slice="uncertain").
    Labelling only the most uncertain cases teaches the gate
    about suspicion, not the population: a calibration set built
    solely from this queue is unrepresentative and will distort
    the threshold. The audit slice is the random stratum that
    keeps later calibration honest -- use it.
    """
    audit = _validate_limit(audit, "audit")
    limit = _validate_limit(limit)
    if limit is not None and share is not None:
        raise ValueError("pass limit or share, not both")
    if order not in ("uncertainty", "expected_loss"):
        raise ValueError(
            "order must be 'uncertainty' or 'expected_loss', "
            "got %r" % (order,))
    if limit is None and share is None:
        limit = 50
    assumed = {}
    if order == "expected_loss":
        if error_costs is not None:
            # Validate declared prices before resolving missing
            # ones, so a NaN error_cost is reported as such.
            if isinstance(error_costs, (int, float)) or not hasattr(
                    error_costs, "__iter__"):
                declared = [error_costs]
            else:
                error_costs = list(error_costs)
                declared = error_costs
            for c in declared:
                try:
                    value = float(c)
                except (TypeError, ValueError):
                    value = float("nan")
                if isinstance(c, bool) or not math.isfinite(value) \
                        or value < 0:
                    raise ValueError(
                        "error_costs and ask_cost must be finite "
                        "and >= 0")
        specs = {"ask_cost": (ask_cost, 1.0)}
        if error_costs is None:
            specs["cost_ratio"] = (cost_ratio, 20.0)
        values, assumed = _resolve_prices(
            specs, illustrative_prices=illustrative_prices,
            door="review_queue")
        ask_cost = values["ask_cost"]
        if error_costs is None:
            cost_ratio = values["cost_ratio"]
            if float(cost_ratio) <= 0:
                raise ValueError("cost_ratio must be positive")
        all_rows = triage(cases, labels=labels, groups=groups,
                          case_ids=case_ids, signal=signal,
                          score_type=score_type,
                          contexts=contexts)
        n = len(all_rows)
        if error_costs is None:
            costs = [float(cost_ratio)] * n
        elif isinstance(error_costs, (int, float)):
            costs = [float(error_costs)] * n
        else:
            costs = [float(c) for c in error_costs]
            if len(costs) != n:
                raise ValueError(
                    "error_costs must align with cases (%d vs %d)"
                    % (len(costs), n))
        ask_cost = _as_finite_float(ask_cost, "ask_cost")
        if ask_cost < 0 or any(
                not math.isfinite(c) or c < 0 for c in costs):
            raise ValueError(
                "error_costs and ask_cost must be finite and >= 0")
        for row in all_rows:
            row["ordering"] = "expected_loss"
            row["p_error_est"] = 1.0 - row["top1_prob"]
            row["error_cost"] = costs[row["index"]]
            row["ask_cost"] = ask_cost
            row["expected_loss_avoided"] = (
                row["p_error_est"] * row["error_cost"] - ask_cost)
            row.update(_price_label(assumed))
            row["caveat"] = (
                "expected-loss order with uncalibrated "
                "p_error proxy 1 - top1_prob; prices stated, "
                "not measured; ask_loss_model: "
                "perfect-resolution (review reliability 1.0, "
                "an ask fully resolves)"
                + ("; illustrative prices assumed (%s), not "
                   "caller-declared"
                   % ", ".join("%s=%g" % item
                               for item in assumed.items())
                   if assumed else ""))
        keep = limit
        if share is not None:
            share = _validate_unit_interval(share, "share")
            keep = math.ceil(share * n)
        # One queue underneath: spine priced_queue orders by
        # expected loss avoided per reviewer minute (minutes
        # unrecorded here, so per case); ties keep triage
        # (confidence) order, as before.
        from .spine import review_queue as _spine_queue
        by_index = {r["index"]: r for r in all_rows}
        queued = _spine_queue(
            [{"id": r["index"],
              "expected_loss": r["p_error_est"] * r["error_cost"],
              "ask_cost": ask_cost} for r in all_rows],
            capacity_cases=keep, audit_share=0.0,
            review_reliability=1.0, default_minutes=1.0)
        rows = [by_index[i] for i in queued["selected_ids"]]
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
    else:
        rows = triage(cases, labels=labels, groups=groups,
                      case_ids=case_ids, signal=signal,
                      score_type=score_type, limit=limit,
                      share=share, contexts=contexts)
        for row in rows:
            row["ordering"] = "uncertainty"
    for row in rows:
        row.setdefault("illustrative_prices", bool(assumed))
        row.setdefault("prices_assumed", dict(assumed))
        row["slice"] = "uncertain"
    if audit:
        # Audit pool in ranked order (the sample depends on pool
        # order, so keep it), but build rows only for the picks:
        # this used to triage() the whole batch a second time.
        _validate_signal(signal)
        _validate_score_type(score_type)
        aligned = _aligned(cases, labels, groups, case_ids,
                           contexts)
        cases_a, labels_a, groups_a, case_ids_a, contexts_a = aligned
        confidences = _confidences(cases_a, labels_a, signal,
                                   score_type)
        ranked_indices = sorted(
            range(len(cases_a)),
            key=lambda i: (confidences[i], i))
        rank_of = {i: rank + 1
                   for rank, i in enumerate(ranked_indices)}
        chosen = {r["index"] for r in rows}
        pool = [i for i in ranked_indices if i not in chosen]
        rng = random.Random(seed)
        for i in rng.sample(pool, min(audit, len(pool))):
            row = _row(i, cases_a[i], labels_a[i], groups_a[i],
                       case_ids_a[i], signal, score_type,
                       context=contexts_a[i])
            row["rank"] = rank_of[i]
            row["slice"] = "audit"
            row.update(_price_label(assumed))
            rows.append(row)
    if out is not None:
        export_review_queue(rows, out)
    return rows


def export_review_queue(
    rows: Iterable[Any], path: str | PathLike[str], format: str | None = None
) -> Any:
    """Write triage/review rows to CSV, JSONL, or markdown.

    Format from `format` ("csv"/"jsonl"/"md") or the path suffix.
    CSV/JSONL carry the queue fields (including case_id and the
    reviewer context payload) plus scores/labels so the file
    can be labelled and fed back; markdown is the readable
    table for a meeting, with a context column when any row
    carries one. Confidences print with enough digits that
    distinct values never render identically. Returns the path
    written.
    """
    rows = list(rows)
    if format is None:
        suffix = os.path.splitext(str(path))[1].lower()
        format = {".csv": "csv", ".jsonl": "jsonl",
                  ".ndjson": "jsonl", ".md": "md",
                  ".markdown": "md"}.get(suffix)
        if format is None:
            raise ValueError(
                "cannot infer queue format from %r; use a .csv, "
                ".jsonl or .md path, or pass format=" % str(path))
    if format not in ("csv", "jsonl", "md"):
        raise ValueError("format must be 'csv', 'jsonl' or 'md', "
                         "got %r" % (format,))
    if format == "csv":
        fields = list(_QUEUE_FIELDS) + ["scores", "labels"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields,
                                    extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                flat = dict(row)
                flat["scores"] = json.dumps(row.get("scores"))
                flat["labels"] = json.dumps(row.get("labels"))
                flat["prices_assumed"] = json.dumps(
                    row.get("prices_assumed") or {})
                context = row.get("context")
                flat["context"] = (
                    context if context is None
                    or isinstance(context, str)
                    else json.dumps(context, default=str))
                writer.writerow(flat)
    elif format == "jsonl":
        with open(path, "w", encoding="utf-8",
                  newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(
                    {k: row.get(k) for k in
                     list(_QUEUE_FIELDS) + ["scores", "labels"]},
                    default=str) + "\n")
    else:
        def esc(value):
            return (str(value).replace("|", "\\|")
                    .replace("\n", " "))
        has_context = any(row.get("context") is not None
                          for row in rows)
        confidences = [row.get("confidence") for row in rows]
        expected = any(row.get("ordering") == "expected_loss"
                       for row in rows)
        lines = ["# Review queue (%s)" % (
                     "expected loss avoided first" if expected
                     else "most uncertain first"),
                 "",
                 ("Ranked by expected loss avoided at stated "
                  "prices with an uncalibrated p_error proxy; "
                  "see caveat per row."
                  + (" Illustrative prices assumed (%s), not "
                     "caller-declared."
                     % ", ".join(
                         "%s=%g" % item for item in next(
                             (r["prices_assumed"] for r in rows
                              if r.get("prices_assumed")),
                             {}).items())
                     if any(r.get("prices_assumed")
                            for r in rows) else "")
                  if expected else
                  "Ranked by signal confidence only -- no gold "
                  "was used, so this orders suspicion, it does "
                  "not identify errors."),
                 "",
                 "| rank | case | top pick | runner-up | "
                 "confidence | question |%s"
                 % (" context |" if has_context else ""),
                 "|---|---|---|---|---|---|%s"
                 % ("---|" if has_context else "")]
        for row in rows:
            case = row.get("case_id")
            if case is None:
                case = row.get("index")
            context = row.get("context")
            if context is not None and not isinstance(context, str):
                context = json.dumps(context, default=str)
            lines.append(
                "| %s | %s | %s | %s | %s | %s |%s" % (
                    row.get("rank"), esc(case), esc(row.get("label")),
                    esc(row.get("runner_up_label")),
                    _format_number(row.get("confidence"),
                                   confidences),
                    esc(row.get("question")),
                    (" %s |" % esc(context)
                     if has_context else "")))
        with open(path, "w", encoding="utf-8",
                  newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
    return path


# -- (f) threshold-free curve ----------------------------------------------------


def uncertainty_curve(
    cases: Iterable[Any],
    signal: str = "margin",
    score_type: str = "logits",
    shares: Any = _DEFAULT_SHARES,
) -> dict[str, Any]:
    """What flagging each share of cases would mean, threshold-free.

    No gold, no price, no chosen cut: for each share, the
    confidence threshold that flags that share (ties included, so
    flagged_share may exceed the request), the mean confidence of
    flagged vs unflagged cases, plus confidence quantiles for the
    batch. This is the object to take to the meeting where the
    budget/price gets decided; it cannot say what flagging buys
    in errors prevented -- that needs gold (evaluate()).
    """
    rows = _rows(cases, None, None, None, signal, score_type)
    confs = sorted(r["confidence"] for r in rows)
    n = len(confs)

    def quantile(q):
        # Nearest-rank; stated so numbers are reproducible by hand.
        return confs[min(n - 1, max(0, math.ceil(q * n) - 1))]

    points = []
    for share in shares:
        share = _validate_unit_interval(share, "shares entry")
        if share == 0:
            points.append({"share": 0.0, "threshold": None,
                           "flagged": 0, "flagged_share": 0.0,
                           "mean_confidence_flagged": None,
                           "mean_confidence_unflagged":
                               sum(confs) / n})
            continue
        threshold = quantile(share)
        flagged = [c for c in confs if c <= threshold]
        unflagged = [c for c in confs if c > threshold]
        points.append({
            "share": share,
            "threshold": threshold,
            "flagged": len(flagged),
            "flagged_share": len(flagged) / n,
            "mean_confidence_flagged":
                sum(flagged) / len(flagged),
            "mean_confidence_unflagged":
                (sum(unflagged) / len(unflagged)
                 if unflagged else None),
        })
    return {
        "n": n,
        "signal": signal,
        "score_type": score_type,
        "quantiles": {q: quantile(q)
                      for q in (0.05, 0.10, 0.25, 0.50, 0.75,
                                0.90, 0.95)},
        "points": points,
        "note": ("threshold-free and gold-free: thresholds are "
                 "confidence cuts for workload shares, not "
                 "calibrated error rates"),
    }


# -- (d) one-liner entry ----------------------------------------------------------


def _is_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)) or \
        type(value).__name__ in ("float64", "float32", "int64",
                                "int32")


def _coerce_source(source, gold, labels, groups, case_ids=None):
    """Raw input -> (cases, gold, labels, groups, case_ids, desc).

    Labels are normalised here (flat shared list broadcast to
    per-case, per-case lists validated) so a flat labels list
    is never silently ignored or misaligned downstream; an
    invalid shape errors with both shapes named. case_ids come
    from the source (CSV/JSONL/table/adapter result) unless
    explicitly passed.

    Accepts: a .csv/.jsonl path; an adapter tuple
    (cases, gold, labels, groups); a list of score lists; top-k
    logs (pairs / {label: score} dicts / candidate dicts); a
    long-format table (list of row dicts or DataFrame-like).
    Explicit gold/labels/groups arguments override/coexist where
    the source does not carry them.
    """
    if isinstance(source, (str, os.PathLike)):
        path = str(source)
        if path.lower().endswith((".jsonl", ".ndjson")):
            result = from_jsonl(path)
            desc = "JSONL log"
        else:
            result = read_logged_scores(path)
            desc = "logged-scores CSV"
        cases = result.cases
        return (cases,
                list(gold) if gold is not None else result.gold,
                _normalise_labels(
                    labels if labels is not None else result.labels,
                    cases),
                list(groups) if groups is not None
                else result.groups,
                list(case_ids) if case_ids is not None
                else result.case_ids,
                desc)
    if isinstance(source, tuple) and len(source) == 4:
        cases, src_gold, src_labels, src_groups = source
        cases = list(cases)
        src_case_ids = getattr(source, "case_ids", None)
        return (cases,
                list(gold) if gold is not None else list(src_gold),
                _normalise_labels(
                    labels if labels is not None else src_labels,
                    cases),
                list(groups) if groups is not None
                else list(src_groups),
                list(case_ids) if case_ids is not None
                else (list(src_case_ids)
                      if src_case_ids is not None
                      else [None] * len(cases)),
                "adapter tuple")
    items = list(source)
    if not items:
        raise ValueError("source contains no cases")
    first = items[0]
    # Long-format table: row dicts with case/candidate/score keys,
    # or a DataFrame-like object (handled before list() would fail
    # -- list(df) gives column names, so check the original first).
    if isinstance(first, dict) and {"case_id", "candidate",
                                    "score"} <= set(first):
        result = from_dataframe(items)
        cases = result.cases
        return (cases,
                list(gold) if gold is not None else result.gold,
                _normalise_labels(
                    labels if labels is not None else result.labels,
                    cases),
                list(groups) if groups is not None
                else result.groups,
                list(case_ids) if case_ids is not None
                else result.case_ids,
                "long-format table")
    # Score lists (or numpy rows): first case is numbers.
    first_case = first.tolist() if hasattr(first, "tolist") else first
    if isinstance(first_case, (list, tuple)) and first_case \
            and _is_number(first_case[0]):
        cases = [list(c.tolist()) if hasattr(c, "tolist")
                 else list(c) for c in items]
        n = len(cases)
        return (cases,
                list(gold) if gold is not None else [None] * n,
                _normalise_labels(labels, cases),
                list(groups) if groups is not None else [None] * n,
                list(case_ids) if case_ids is not None
                else [None] * n,
                "score lists")
    # Anything else shaped like top-k logs.
    with warnings.catch_warnings():
        # Truncation warning is real; quick_report surfaces it in
        # the report text instead of stderr, so capture here.
        warnings.simplefilter("ignore")
        result = from_topk(items, gold=gold, groups=groups,
                           warn_truncation=False)
    cases = result.cases
    return (cases, result.gold,
            _normalise_labels(
                labels if labels is not None else result.labels,
                cases),
            result.groups,
            list(case_ids) if case_ids is not None
            else result.case_ids,
            "top-k logs (candidate lists may be "
            "truncated; signals renormalised over the "
            "logged subset)")


def _known(gold_entry):
    return gold_entry is not None and not (
        isinstance(gold_entry, float) and math.isnan(gold_entry))


def quick_report(
    source: Any,
    gold: Iterable[Any] | None = None,
    labels: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    signal: str = "margin",
    score_type: str = "logits",
    cost_ratio: float | None = None,
    budget: float | None = None,
    split: Any = 0.5,
    seed: int = 0,
    n_boot: int = 1000,
    top_k: int | None = None,
    out: Any = None,
    case_ids: Iterable[Any] | None = None,
    contexts: Iterable[Any] | None = None,
    illustrative_prices: bool = False,
    answer_reliability: float | None = None,
) -> str:
    """One call from raw scores to a markdown report.

    source: CSV/JSONL path, list of score lists, top-k logs,
    long-format table, or an adapter tuple. gold/labels/groups
    may be passed alongside raw score lists. labels: flat shared
    list (broadcast, validated -- never silently ignored) or
    per-case lists. case_ids/contexts: per-case identity and
    reviewer payload, carried into the no-gold queue table.

    Grouped-split warning: when groups exist the split holds
    whole groups out (group is the split unit, not a reporting
    stratum); the report header warns about this loudly and
    names the groups on each side.

    With enough known gold (>= 10 known cases and both split
    halves labelled) this does the full discipline for you:
    grouped split when groups exist, else seeded shuffle;
    threshold fitted on calibration only; report measured on the
    held-out half (build_report). Without enough gold it does
    NOT invent a delta_L: it reports the no-gold triage picture
    (confidence quantiles, flag-share thresholds, most uncertain
    cases) and states what labelling would unlock.

    Returns the markdown; out=path also writes it.

    Breaking (no silent prices): cost_ratio and
    answer_reliability default to None. The priced
    (with-gold) report requires both declared, or
    illustrative_prices=True for the old cost_ratio=20 /
    answer_reliability=1.0, labelled illustrative in the
    report header and on the fitted gate. The no-gold
    triage report is unpriced and needs no price.
    """
    if answer_reliability is not None:
        answer_reliability = _validate_unit_interval(
            answer_reliability, "answer_reliability")
    if hasattr(source, "to_dict") or hasattr(source, "columns"):
        source = from_dataframe(source)
    cases, gold, labels, groups, case_ids, desc = _coerce_source(
        source, gold, labels, groups, case_ids=case_ids)
    if contexts is not None:
        contexts = list(contexts)
        if len(contexts) != len(cases):
            raise ValueError("contexts must align with cases "
                             "(%d vs %d)"
                             % (len(contexts), len(cases)))
    n = len(cases)
    known = sum(1 for g in gold if _known(g))
    if known >= 10 and n >= 20:
        text = _quick_report_with_gold(
            cases, gold, labels, groups, desc, signal, score_type,
            cost_ratio, budget, split, seed, n_boot, top_k,
            case_ids=case_ids, contexts=contexts,
            answer_reliability=answer_reliability,
            illustrative_prices=illustrative_prices)
    else:
        text = _quick_report_no_gold(
            cases, gold, labels, groups, desc, signal, score_type,
            known, budget, top_k, case_ids=case_ids,
            contexts=contexts)
    if out is not None:
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return text


def _quick_report_with_gold(cases, gold, labels, groups, desc,
                            signal, score_type, cost_ratio, budget,
                            split, seed, n_boot, top_k,
                            case_ids=None, contexts=None,
                            answer_reliability=None,
                            illustrative_prices=False):
    if groups and any(g is not None for g in groups) \
            and len(set(groups)) >= 2:
        parts = grouped_split(cases, gold, groups,
                              calibration_share=split, seed=seed,
                              labels=labels, case_ids=case_ids)
        cal, test = parts["calibration"], parts["test"]
        split_desc = ("grouped split (no group on both sides), "
                      "achieved calibration share %.2f. %s"
                      % (parts["calibration_share"],
                         _describe_grouped_split(parts)))
    else:
        order = list(range(len(cases)))
        random.Random(seed).shuffle(order)
        cut = max(1, min(len(cases) - 1,
                         int(split * len(cases))))
        cal_idx, test_idx = sorted(order[:cut]), sorted(order[cut:])

        def side(idx):
            return {"cases": [cases[i] for i in idx],
                    "gold": [gold[i] for i in idx],
                    "groups": [groups[i] for i in idx]}
        cal, test = side(cal_idx), side(test_idx)
        split_desc = "seeded shuffle split, seed %d" % seed
    if not any(_known(g) for g in cal["gold"]) \
            or not any(_known(g) for g in test["gold"]):
        # Gold concentrated on one side: fall back honestly.
        known = sum(1 for g in gold if _known(g))
        return _quick_report_no_gold(
            cases, gold, labels, groups, desc, signal, score_type,
            known, budget, top_k, case_ids=case_ids,
            contexts=contexts,
            reason="known gold fell entirely on one side of the "
                   "split, so no held-out estimate is possible")
    values, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0),
         "answer_reliability": (answer_reliability, 1.0)},
        illustrative_prices=illustrative_prices,
        door="quick_report")
    cost_ratio = values["cost_ratio"]
    answer_reliability = values["answer_reliability"]
    gate = Gate(signal=signal,
                cost_ratio=(None if "cost_ratio" in assumed
                            else cost_ratio),
                score_type=score_type, top_k=top_k,
                answer_reliability=(
                    None if "answer_reliability" in assumed
                    else answer_reliability),
                illustrative_prices=bool(assumed))
    fit_kwargs = {"cost_ratios": sorted({5.0, 20.0, 100.0,
                                         float(cost_ratio)})}
    threshold_names = None
    if budget is not None:
        fit_kwargs["ask_budget"] = budget
        threshold_names = ["ask_budget=%g" % budget]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal["cases"], cal["gold"], **fit_kwargs)
    context = [
        "Input: %s, %d cases (%d with known gold). "
        "Calibration: %d; test: %d. Split: %s."
        % (desc, len(cases), sum(1 for g in gold if _known(g)),
           len(cal["cases"]), len(test["cases"]), split_desc),
        "Signal: %s. Score type: %s. Thresholds fitted on "
        "calibration only; rates measured on test."
        % (signal, score_type),
        "Doors: cost ratio %g%s (reference grid 5/20/100 "
        "shown)%s. Answer reliability %g%s."
        % (cost_ratio,
           " (ILLUSTRATIVE price assumed, not caller-declared)"
           if "cost_ratio" in assumed else "",
           ("; ask budget %g" % budget) if budget is not None
           else "",
           answer_reliability,
           " (ILLUSTRATIVE price assumed, not caller-declared)"
           if "answer_reliability" in assumed else ""),
    ]
    shared_labels = None
    if labels and labels[0] is not None and all(
            entry == labels[0] for entry in labels):
        shared_labels = labels[0]
    if shared_labels:
        shown = [str(label) for label in shared_labels[:12]]
        if len(shared_labels) > 12:
            shown.append("... (+%d more)"
                         % (len(shared_labels) - 12))
        context.append("Candidates: %s." % ", ".join(shown))
    known_total = sum(1 for g in gold if _known(g))
    if known_total < 100:
        context.append(
            "Exploratory: only %d known-gold cases. Intervals "
            "are wide, the threshold itself is noisy (bootstrap "
            "holds it fixed), and this report is a demonstration "
            "of the measurement, not a priced verdict to deploy "
            "on. Label more cases -- a review queue plus a "
            "random audit slice, not uncertain cases alone."
            % known_total)
    # Degeneracy warnings are called out in the report body;
    # repeating them in the header would double-report.
    context += ["warning: %s" % note["message"]
                for note in gate.warnings
                if not note["code"].startswith(
                    "priced_threshold_")]
    test_groups = test["groups"]
    if not any(g is not None for g in test_groups):
        test_groups = None
    return build_report(
        gate, test["cases"], test["gold"],
        cost_ratios=tuple(fit_kwargs["cost_ratios"]),
        groups=test_groups, threshold_names=threshold_names,
        n_boot=n_boot, seed=seed, context=context,
        illustrative_prices=bool(assumed))


def _quick_report_no_gold(cases, gold, labels, groups, desc,
                          signal, score_type, known, budget, top_k,
                          reason=None, case_ids=None,
                          contexts=None):
    curve = uncertainty_curve(cases, signal=signal,
                              score_type=score_type)
    queue = review_queue(cases, labels=labels, groups=groups,
                         case_ids=case_ids, contexts=contexts,
                         signal=signal, score_type=score_type,
                         limit=20)
    notes = check_scores(cases, None, score_type, signal,
                         top_k=top_k)
    lines = [
        "# Triage report (no gold -- ranking only)",
        "",
        "Input: %s, %d cases, %d with known gold. Signal: %s. "
        "Score type: %s." % (desc, len(cases), known, signal,
                             score_type),
    ]
    if reason:
        lines += ["", "Why no priced report: %s." % reason]
    elif known:
        lines += ["", "Why no priced report: %d known-gold cases "
                      "are too few to split calibration/test and "
                      "estimate delta_L honestly (need at least "
                      "10 known among 20+ cases). Labelling the "
                      "queue below is the fastest way there."
                      % known]
    else:
        lines += ["", "Why no priced report: no gold labels, so "
                      "whether asking pays -- and whether this "
                      "signal predicts errors at all -- is "
                      "unknown. This report ranks suspicion; it "
                      "does not identify errors."]
    if budget is not None:
        lines += ["", "Note: budget=%g was requested but cannot "
                      "be priced without gold; the flag-share "
                      "table below shows the confidence cut that "
                      "share would imply." % budget]
    lines += ["", "## If you flagged a share of cases", "",
              "| flag share | confidence cut | flagged | "
              "mean confidence flagged | unflagged |",
              "|---|---|---|---|---|"]
    cuts = [point["threshold"] for point in curve["points"]]
    for point in curve["points"]:
        lines.append(
            "| %.0f%% | %s | %d (%.1f%%) | %s | %s |" % (
                100 * point["share"],
                _format_number(point["threshold"], cuts),
                point["flagged"], 100 * point["flagged_share"],
                _format_number(point["mean_confidence_flagged"]),
                _format_number(
                    point["mean_confidence_unflagged"])))
    quantile_values = list(curve["quantiles"].values())
    has_context = any(row.get("context") is not None
                      for row in queue)
    confidences = [row["confidence"] for row in queue]
    lines += ["", "Confidence quantiles: " + ", ".join(
        "%d%%=%s" % (100 * q,
                     _format_number(v, quantile_values))
        for q, v in sorted(curve["quantiles"].items())) + ".",
        "", "## Most uncertain cases (review these first)", "",
        "| rank | case | top pick | runner-up | confidence | "
        "question |%s" % (" context |" if has_context else ""),
        "|---|---|---|---|---|---|%s"
        % ("---|" if has_context else "")]
    for row in queue:
        case = row.get("case_id")
        if case is None:
            case = row["index"]
        context = row.get("context")
        if context is not None and not isinstance(context, str):
            context = json.dumps(context, default=str)

        def esc(value):
            return (str(value).replace("|", "\\|")
                    .replace("\n", " "))

        lines.append("| %d | %s | %s | %s | %s | %s |%s" % (
            row["rank"], esc(case), esc(row["label"]),
            esc(row["runner_up_label"]),
            _format_number(row["confidence"], confidences),
            esc(row["question"]),
            (" %s |" % esc(context) if has_context else "")))
    lines += ["", "## Next step", "",
              "Label some of the queue (review_queue(out=..., "
              "audit=N) adds a random audit slice -- labelling "
              "only uncertain cases makes calibration "
              "unrepresentative), then re-run: with gold, "
              "this same call fits a priced threshold on a "
              "calibration split and measures delta_L held-out, "
              "with a random-asking control.", "",
              "## Limits", "",
              "- Ranking only: low confidence is suspicion, not "
              "an error probability; the signal may not predict "
              "errors on this system.",
              "- Flag shares are workload dials, not risk "
              "statements; an easy batch still has a least-"
              "confident 10%.",
              "- Top-k truncated candidate lists distort every "
              "signal (renormalisation); compare only at the "
              "same k."]
    lines += ["- warning: %s" % note["message"] for note in notes]
    return "\n".join(lines) + "\n"


# -- (e) drop-in wrapper ------------------------------------------------------------


def _extract_scores(result, labels):
    """(scores, labels) from common predict return shapes."""
    if isinstance(result, dict):
        if "scores" in result:
            scores = result["scores"]
            labs = result.get("labels", labels)
            return _as_list(scores), \
                (list(labs) if labs is not None else None)
        for key in ("candidates", "topk", "top_k", "options"):
            if key in result:
                return _extract_scores(result[key], labels)
        # {label: score}
        pairs = list(result.items())
        return _as_list([s for _, s in pairs]), \
            [label for label, _ in pairs]
    values = result.tolist() if hasattr(result, "tolist") else result
    if isinstance(values, (list, tuple)) and values:
        if _is_number(values[0]):
            return _as_list(values), \
                (list(labels) if labels is not None else None)
        # (choice, scores) or (scores, labels)
        if len(values) == 2:
            a, b = values
            a_list = a.tolist() if hasattr(a, "tolist") else a
            b_list = b.tolist() if hasattr(b, "tolist") else b
            if isinstance(b_list, (list, tuple)) and b_list \
                    and _is_number(b_list[0]):
                # (choice, scores): keep the choice as the top
                # candidate's label when no label list is known.
                if labels is not None:
                    return _as_list(b_list), list(labels)
                scores = _as_list(b_list)
                labs = [None] * len(scores)
                if isinstance(a, str):
                    labs[max(range(len(scores)),
                             key=lambda i: scores[i])] = a
                    return scores, labs
                return scores, None
            if isinstance(a_list, (list, tuple)) and a_list \
                    and _is_number(a_list[0]):
                labs = b_list if isinstance(b_list, (list, tuple)) \
                    else labels
                return _as_list(a_list), \
                    (list(labs) if labs is not None else None)
        # [(label, score), ...] or candidate dicts
        pairs = []
        for item in values:
            if isinstance(item, dict):
                label = item.get("label", item.get(
                    "candidate", item.get("name")))
                score = item.get("score", item.get(
                    "prob", item.get("logit")))
                if label is None or score is None:
                    raise ValueError("candidate dicts need label "
                                     "and score keys")
                pairs.append((label, score))
            else:
                label, score = item
                pairs.append((label, score))
        return _as_list([s for _, s in pairs]), \
            [label for label, _ in pairs]
    raise ValueError(
        "cannot find candidate scores in predict() return of type "
        "%s; return scores, (choice, scores), {label: score}, "
        "[(label, score), ...] or {'scores': ..., 'labels': ...}"
        % type(result).__name__)


def wrap_predict(
    predict: Callable[..., Any],
    sink: Any = None,
    labels: Iterable[Any] | None = None,
    score_type: str = "logits",
    signal: str = "margin",
    flag_below: float | None = None,
    gate: "Gate | None" = None,
    strict: bool = False,
    case_id_prefix: str = "case",
    keep_records: bool = True,
) -> Any:
    """Wrap a predict function: log scores, change nothing.

    The wrapper returns exactly what predict returns (same object),
    so it drops into an existing pipeline at the predict call site:

        predict = wrap_predict(predict, sink="scores.jsonl",
                               labels=candidate_names)

    sink: a list (records appended), a callable(record), or a
    path -- .jsonl (one {case_id, scores, labels} per line, the
    shape from_jsonl reads) or .csv (long format, the shape
    read_logged_scores reads; gold left blank for later labelling).
    With sink=None records accumulate on wrapper.records.

    Each record: case_id, scores, labels, choice/label, runner-up,
    confidence/margin/top1/entropy, question, and flag -- from a
    fitted gate (flag = would ask; behaviour unchanged), else
    flag_below, else None (no flag invented). Records and
    summary() carry the gate's illustrative_prices/
    prices_assumed label (False/{} with no gate or a fully
    declared gate), so a shadow flag priced on assumed
    prices is never read as caller-priced.

    keep_records=False with a file/callable sink stops the
    wrapper retaining every record in memory (summary counts
    still accumulate); use it for long-running services, and
    rotate sink files yourself -- appends are not concurrency-
    or rotation-managed, and logged scores/labels may be
    sensitive in your domain.

    Logging must not break the pipeline it observes: extraction or
    sink errors warn and count on wrapper.log_errors instead of
    raising, unless strict=True. predict's own exceptions always
    propagate (and are not logged as cases).
    """
    _validate_signal(signal)
    _validate_score_type(score_type)
    if gate is not None and flag_below is not None:
        raise ValueError("pass gate or flag_below, not both")
    if flag_below is not None:
        flag_below = _as_finite_float(flag_below, "flag_below")
    sink_path = None
    if isinstance(sink, (str, os.PathLike)):
        sink_path = str(sink)
        if not sink_path.lower().endswith(
                (".jsonl", ".ndjson", ".csv")):
            raise ValueError("sink path must end .jsonl or .csv, "
                             "got %r" % sink_path)
    records = sink if isinstance(sink, list) else []
    gate_assumed = dict(gate._assumed()) \
        if gate is not None and hasattr(gate, "_assumed") \
        else dict(getattr(gate, "prices_assumed", None) or {}) \
        if gate is not None else {}

    @functools.wraps(predict)
    def wrapper(*args, **kwargs):
        result = predict(*args, **kwargs)
        try:
            scores, labs = _extract_scores(result, labels)
            if labs is not None and len(labs) != len(scores):
                raise ValueError("labels must align with scores "
                                 "(%d vs %d)"
                                 % (len(labs), len(scores)))
            row = _row(len(records) + wrapper._seen_unlogged,
                       scores, labs, None,
                       "%s-%d" % (case_id_prefix,
                                  wrapper._counter + 1),
                       signal, score_type)
            if gate is not None:
                decision = gate.decide(scores, labels=labs)
                row["flag"] = decision.action == "ask"
                row["flag_basis"] = ("fitted gate would ask "
                                     "(shadow; behaviour "
                                     "unchanged)")
                row["flag_threshold"] = decision.threshold
            elif flag_below is not None:
                row["flag"] = row["confidence"] < flag_below
                row["flag_basis"] = ("confidence < %g "
                                     "(caller-stated cut)"
                                     % flag_below)
                row["flag_threshold"] = flag_below
            else:
                row["flag"] = None
                row["flag_basis"] = None
                row["flag_threshold"] = None
            # Refresh from the gate each call: prices declared
            # after wrapping stop being assumed.
            assumed = dict(gate._assumed()) \
                if gate is not None and hasattr(gate, "_assumed") \
                else dict(getattr(gate, "prices_assumed", None)
                          or {}) if gate is not None else {}
            row.update(_price_label(assumed))
            wrapper.prices_assumed = assumed
            wrapper.illustrative_prices = bool(assumed)
            wrapper._counter += 1
            wrapper._flagged += 1 if row.get("flag") else 0
            wrapper._conf_sum += row["confidence"]
            if sink_path is not None:
                _append_sink(sink_path, row)
            elif callable(sink):
                sink(row)
            if keep_records or isinstance(sink, list) \
                    or sink is None:
                records.append(row)
        except Exception as exc:
            wrapper.log_errors += 1
            wrapper._seen_unlogged += 1
            if strict:
                raise
            warnings.warn(
                "wrap_predict: could not log a case (%s); the "
                "predict result was returned unchanged"
                % exc, UserWarning, stacklevel=2)
        return result

    wrapper.records = records
    wrapper.prices_assumed = dict(gate_assumed)
    wrapper.illustrative_prices = bool(gate_assumed)
    wrapper.log_errors = 0
    wrapper._counter = 0
    wrapper._seen_unlogged = 0
    wrapper._flagged = 0
    wrapper._conf_sum = 0.0

    def log():
        return list(records)

    def summary():
        n = wrapper._counter
        assumed = dict(gate._assumed()) \
            if gate is not None and hasattr(gate, "_assumed") \
            else dict(getattr(gate, "prices_assumed", None) or {}) \
            if gate is not None else {}
        return {
            **_price_label(assumed),
            "n_logged": n,
            "log_errors": wrapper.log_errors,
            "mean_confidence": (wrapper._conf_sum / n
                                if n else None),
            "flagged": wrapper._flagged,
            "flagged_share": (wrapper._flagged / n
                              if n else None),
        }

    wrapper.log = log
    wrapper.summary = summary
    return wrapper


def _append_sink(path, row):
    if path.lower().endswith(".csv"):
        new = not os.path.exists(path) \
            or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if new:
                writer.writerow(["case_id", "candidate", "score",
                                 "gold", "group"])
            labs = [label if label is not None else i
                    for i, label in enumerate(
                        row["labels"]
                        or [None] * len(row["scores"]))]
            for label, score in zip(labs, row["scores"]):
                writer.writerow([row["case_id"], label, score,
                                 "", ""])
    else:
        with open(path, "a", encoding="utf-8",
                  newline="\n") as fh:
            fh.write(json.dumps({
                "case_id": row["case_id"],
                "scores": row["scores"],
                "labels": row["labels"],
                "illustrative_prices": bool(
                    row.get("prices_assumed")),
                "prices_assumed": row.get("prices_assumed")
                or {},
            }, default=str) + "\n")
