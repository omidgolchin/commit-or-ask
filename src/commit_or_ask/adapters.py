"""Adapters: get messy logged data into gate shape without reshaping
it by hand first.

Every adapter returns the same tuple as read_logged_scores():
(cases, gold, labels, groups) -- score lists, gold per case
(candidate index, None for unknown, KNOWN_WRONG for known-wrong),
candidate labels per case, group id per case. The result also
carries .case_ids (one per case, None where the source had no
identity) so queues/exports join back to source cases instead
of row order; unpacking the 4-tuple keeps working.

No pandas or scikit-learn imports: dataframe and estimator adapters
are duck-typed, so they work with those libraries when present and
cost nothing when absent.
"""

from __future__ import annotations

import bisect
import json
import math
import operator
import os
import random
import warnings

from ._core import _price_label, _resolve_prices
from .gate import (
    KNOWN_WRONG,
    _decode_log_bytes,
    AdapterResult,
    Gate,
    _as_finite_float,
    _is_missing,
    _normalise_labels,
    _validate_cost_ratio,
    _validate_reliability,
    clarification_question,
    confidence,
    evaluate,
)

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Iterable

_TOPK_WARNING = (
    "top-k truncated candidate lists: signals are computed after "
    "renormalising over the logged subset, so margin/top1 are "
    "inflated relative to the full distribution and entropy "
    "understates uncertainty -- no signal survives truncation "
    "unchanged. Fit and deploy at the same k, and pass top_k to "
    "Gate/fit so the distortion is on record. "
    "(warn_truncation=False silences this.)")


def _aligned_optional(values, n, name):
    if values is None:
        return [None] * n
    values = list(values)
    if len(values) != n:
        raise ValueError("%s must align with cases (%d vs %d)"
                         % (name, len(values), n))
    return values


def _gold_index(gold, labels, missing="known_wrong"):
    """Map a gold label/index/marker to the library convention.

    Missing gold (None, blank, NaN -- as pandas produces for empty
    cells) is unknown, never silently wrong. Integral floats (1.0)
    and duck-typed integers (numpy int64, via __index__) are
    accepted as indices, range-checked against the candidate list.
    A gold label absent from the candidate list means the correct
    candidate was not logged (top-k truncation): with
    missing="known_wrong" the top pick is then known wrong, which
    is usable partial gold. With missing="error" (predict_proba,
    where classes_ is the complete label set) an absent gold label
    is label corruption and raises instead.
    """
    if _is_missing(gold):
        return None
    if isinstance(gold, str) and gold in (KNOWN_WRONG, "!wrong"):
        return KNOWN_WRONG
    if isinstance(gold, bool) or type(gold).__name__ == "bool_":
        raise ValueError("gold must be a label, index, None or 'wrong', "
                         "got %r" % (gold,))
    # Index gold: int, numpy integer, or integral float.
    index = None
    try:
        index = operator.index(gold)
    except TypeError:
        if isinstance(gold, float) or hasattr(gold, "__float__") \
                and not isinstance(gold, str):
            try:
                as_float = float(gold)
            except (TypeError, ValueError):
                as_float = None
            if as_float is not None and math.isfinite(as_float):
                if as_float != int(as_float):
                    raise ValueError(
                        "gold index must be a whole number, got %r"
                        % (gold,))
                index = int(as_float)
    if index is not None:
        # A numeric gold that is also a label (labels [10, 20],
        # gold 20) means the label; only fall back to index when
        # the value is not among the labels.
        if gold in labels:
            return labels.index(gold)
        if not 0 <= index < len(labels):
            raise ValueError(
                "gold index %d out of range for %d candidates"
                % (index, len(labels)))
        return index
    if gold in labels:
        return labels.index(gold)
    if missing == "error":
        raise ValueError(
            "gold label %r is not among the candidate labels %r; "
            "with a complete label set this is label corruption, "
            "not truncation" % (gold, labels))
    return KNOWN_WRONG


def _check_duplicate_labels(labels, context):
    seen = set()
    for label in labels:
        try:
            duplicate = label in seen
        except TypeError:
            continue  # unhashable label: leave to downstream checks
        if duplicate:
            raise ValueError(
                "duplicate candidate label %r in %s; gold labels "
                "would be ambiguous" % (label, context))
        seen.add(label)


def _finite_scores(scores, context):
    out = []
    for score in scores:
        value = _as_finite_float(score, "score in %s" % context)
        out.append(value)
    return out


def _pairs(case):
    """One case as (label, score) pairs, from common log shapes."""
    if isinstance(case, dict):
        # {"wrench": 2.4, "hammer": 0.3}
        return list(case.items())
    pairs = []
    for item in case:
        if isinstance(item, dict):
            label = item.get("label", item.get("candidate",
                                               item.get("name")))
            score = item.get("score", item.get("prob",
                                               item.get("logit")))
            if label is None or score is None:
                raise ValueError(
                    "candidate dicts need label/candidate and "
                    "score/prob/logit keys, got %r" % (item,))
            pairs.append((label, score))
        else:
            label, score = item
            pairs.append((label, score))
    return pairs


def from_topk(
    topk_cases: Iterable[Any],
    gold: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    warn_truncation: bool = True,
    complete: bool = False,
    case_ids: Iterable[Any] | None = None,
) -> AdapterResult:
    """Adapt top-k logs: per case, (label, score) pairs.

    topk_cases: iterable of cases; each case is a list of
    (label, score) pairs, a list of {"label":..., "score":...}
    dicts, or a {label: score} dict. Order need not be sorted.
    gold: per case, the correct label, its index (integral floats
    and numpy integers accepted), None/NaN (unknown), or "wrong"
    (top pick known wrong). A gold label absent from the logged
    candidates becomes KNOWN_WRONG: correct answer not in the
    top-k means the top pick was wrong. Duplicate candidate labels
    within a case are an error (gold would be ambiguous).

    Truncation warning: margin/top1/entropy are all computed after
    renormalising over the logged subset, so margin/top1 are
    inflated and entropy understates uncertainty relative to the
    full candidate set -- no signal survives truncation unchanged.
    A UserWarning states this on each call unless
    warn_truncation=False, or complete=True when the lists are
    in fact the complete candidate set (a 3-class classifier's
    full output adapted here is not truncated, and warning
    about distortion that does not apply trains users to ignore
    the warning where it matters). case_ids: one per case,
    carried on the result's .case_ids.
    """
    topk_cases = list(topk_cases)
    gold = list(gold) if gold is not None else [None] * len(topk_cases)
    groups = (list(groups) if groups is not None
              else [None] * len(topk_cases))
    if not (len(topk_cases) == len(gold) == len(groups)):
        raise ValueError("topk_cases, gold and groups must align "
                         "(%d, %d, %d)" % (len(topk_cases), len(gold),
                                            len(groups)))
    cases, gold_out, labels = [], [], []
    for i, (case, g) in enumerate(zip(topk_cases, gold)):
        pairs = _pairs(case)
        if len(pairs) < 2:
            raise ValueError("case %d: need at least two candidates"
                             % i)
        case_labels = [label for label, _ in pairs]
        _check_duplicate_labels(case_labels, "case %d" % i)
        labels.append(case_labels)
        cases.append(_finite_scores(
            [score for _, score in pairs], "case %d" % i))
        gold_out.append(_gold_index(g, case_labels))
    if warn_truncation and not complete:
        warnings.warn(_TOPK_WARNING, UserWarning, stacklevel=2)
    return AdapterResult(
        cases, gold_out, labels, groups,
        case_ids=_aligned_optional(case_ids, len(cases),
                                   "case_ids"))


def from_jsonl(source: Any, warn_truncation: bool = True) -> AdapterResult:
    """Adapt JSON-lines logs, one case per line.

    source: a path (str or os.PathLike), an open file, or an
    iterable of lines/dicts. UTF-8 BOMs are tolerated; UTF-16/32
    is decoded from its BOM and non-UTF-8 bytes fall back to
    Windows-1252 with a warning (see read_logged_scores).
    Flexible
    keys per line, any of:
        {"candidates": [{"label": "wrench", "score": 2.4}, ...],
         "gold": "wrench", "group": "shift-a"}
        {"topk": [["wrench", 2.4], ["hammer", 0.3]], "answer": ...}
        {"scores": [2.4, 0.3], "labels": ["wrench", "hammer"],
         "correct": "wrench"}
        {"candidates": {"wrench": 2.4, "hammer": 0.3}, ...}
    Gold may be under gold/answer/correct/label_true, as a label,
    an index, null (unknown) or "!wrong"; a gold label absent from
    the candidates becomes KNOWN_WRONG. Group under group/batch.
    Case identity under case_id/id is carried on .case_ids.
    Lines using a topk/top_k key trigger the truncation warning
    (see from_topk) unless warn_truncation=False. Malformed lines
    raise ValueError naming the line number.
    """
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as handle:
            lines = _decode_log_bytes(
                handle.read(), "JSONL log").splitlines()
    elif hasattr(source, "read"):
        content = source.read()
        if isinstance(content, bytes):
            content = _decode_log_bytes(content, "JSONL log")
        lines = content.splitlines()
    else:
        lines = list(source)

    records = []
    for line_no, line in enumerate(lines, start=1):
        if isinstance(line, dict):
            records.append((line_no, line))
        elif isinstance(line, bytes):
            line = _decode_log_bytes(line, "JSONL line")
            if line.strip():
                records.append((line_no, _parse_json_line(line,
                                                           line_no)))
        elif str(line).strip():
            records.append((line_no, _parse_json_line(
                str(line).lstrip("\ufeff"), line_no)))

    cases, gold, labels, groups, case_ids = [], [], [], [], []
    saw_topk = False
    for line_no, record in records:
        if not isinstance(record, dict):
            raise ValueError("line %d: each JSONL line must be an "
                             "object" % line_no)
        raw_gold = None
        for key in ("gold", "answer", "correct", "label_true",
                    "true_label"):
            if key in record:
                raw_gold = record[key]
                break
        group = record.get("group", record.get("batch"))
        if _is_missing(group):
            group = None
        case_id = record.get("case_id", record.get("id"))
        if _is_missing(case_id):
            case_id = None
        if "scores" in record:
            scores = _finite_scores(record["scores"],
                                    "line %d" % line_no)
            case_labels = list(record.get(
                "labels", record.get("candidates",
                                     range(len(scores)))))
            if len(case_labels) != len(scores):
                raise ValueError("line %d: labels and scores must "
                                 "align" % line_no)
        else:
            raw = None
            for key in ("candidates", "topk", "top_k", "options"):
                if key in record:
                    raw = record[key]
                    if key in ("topk", "top_k"):
                        saw_topk = True
                    break
            if raw is None:
                raise ValueError(
                    "line %d: needs candidates/topk or scores, got "
                    "keys %s" % (line_no, sorted(record)))
            try:
                pairs = _pairs(raw)
            except (ValueError, TypeError) as exc:
                raise ValueError("line %d: %s" % (line_no, exc))
            case_labels = [label for label, _ in pairs]
            scores = _finite_scores(
                [score for _, score in pairs], "line %d" % line_no)
        if len(scores) < 2:
            raise ValueError("line %d: need at least two candidates"
                             % line_no)
        _check_duplicate_labels(case_labels, "line %d" % line_no)
        cases.append(scores)
        labels.append(case_labels)
        try:
            gold.append(_gold_index(raw_gold, case_labels))
        except ValueError as exc:
            raise ValueError("line %d: %s" % (line_no, exc))
        groups.append(group)
        case_ids.append(case_id)
    if saw_topk and warn_truncation:
        warnings.warn(_TOPK_WARNING, UserWarning, stacklevel=2)
    return AdapterResult(cases, gold, labels, groups,
                         case_ids=case_ids)


def _parse_json_line(line, line_no):
    try:
        return json.loads(line)
    except ValueError as exc:
        raise ValueError("line %d: invalid JSON (%s)"
                         % (line_no, exc))


def _records_from_frame(frame):
    # pandas DataFrame, duck-typed; also plain list-of-dicts.
    if hasattr(frame, "to_dict"):
        try:
            return frame.to_dict("records")
        except Exception:
            pass
    if hasattr(frame, "columns") and hasattr(frame, "__getitem__"):
        columns = list(frame.columns)
        cols = {name: list(frame[name]) for name in columns}
        return [{name: cols[name][i] for name in columns}
                for i in range(len(cols[columns[0]]))]
    return list(frame)


def from_dataframe(
    frame: Any,
    case: str = "case_id",
    candidate: str = "candidate",
    score: str = "score",
    gold: str = "gold",
    group: str = "group",
) -> AdapterResult:
    """Adapt a long-format table: one row per candidate.

    Columns (rename via the arguments): case id, candidate label,
    score, gold label/marker (optional column), group (optional).
    Works with a pandas DataFrame without importing pandas, with
    anything exposing to_dict("records") or columns + __getitem__,
    and with a plain list of row dicts.

    The case column's values are carried on .case_ids.
    Missing gold/group cells (None, blank, NaN) are ignored row by
    row, so a NaN on one row cannot erase a label recorded on
    another; conflicting gold/group values within a case and
    duplicate candidates within a case are errors. A gold label
    absent from the case's candidates becomes KNOWN_WRONG.
    """
    records = _records_from_frame(frame)
    by_case, order = {}, []
    for row_no, row in enumerate(records):
        for column in (case, candidate, score):
            if column not in row:
                raise ValueError(
                    "row %d: missing column %r (have %s)"
                    % (row_no, column, sorted(row, key=str)))
        case_id = row[case]
        if _is_missing(case_id):
            raise ValueError("row %d: missing case id" % row_no)
        if case_id not in by_case:
            by_case[case_id] = {"labels": [], "scores": [],
                                "gold": None, "group": None}
            order.append(case_id)
        entry = by_case[case_id]
        if row[candidate] in entry["labels"]:
            raise ValueError(
                "row %d: duplicate candidate %r in case %r"
                % (row_no, row[candidate], case_id))
        entry["labels"].append(row[candidate])
        entry["scores"].append(_as_finite_float(
            row[score], "score at row %d" % row_no))
        for key, column in (("gold", gold), ("group", group)):
            if column in row and not _is_missing(row[column]):
                value = row[column]
                if entry[key] is not None and entry[key] != value:
                    raise ValueError(
                        "row %d: conflicting %s for case %r: %r vs %r"
                        % (row_no, key, case_id, entry[key], value))
                entry[key] = value

    cases, gold_out, labels, groups = [], [], [], []
    for case_id in order:
        entry = by_case[case_id]
        if len(entry["scores"]) < 2:
            raise ValueError("case %r has fewer than two candidates"
                             % (case_id,))
        cases.append(entry["scores"])
        labels.append(entry["labels"])
        groups.append(entry["group"])
        gold_out.append(_gold_index(entry["gold"], entry["labels"]))
    return AdapterResult(cases, gold_out, labels, groups,
                         case_ids=order)


def from_predict_proba(
    estimator: Any,
    X: Any,
    labels: Iterable[Any] | None = None,
    gold: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
) -> AdapterResult:
    """Adapt a scikit-learn-style estimator, duck-typed.

    Calls estimator.predict_proba(X); labels default to
    estimator.classes_ when present, else candidate indices.
    gold: true labels or indices per row (None/NaN entries =
    unknown; integral floats and numpy integers accepted).
    Because classes_ is the complete label set, a gold label not
    among the labels is an error (label corruption), not
    known-wrong partial gold. Duplicate labels, rows whose length
    differs from the label count, and negative/non-finite
    probabilities are errors; rows not summing to 1 warn, because
    renormalisation inflates margin/top1.
    Scores are probabilities: use Gate(score_type="probabilities").
    No scikit-learn import happens here.
    """
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("estimator needs a predict_proba method")
    proba = estimator.predict_proba(X)
    if hasattr(proba, "tolist"):
        proba = proba.tolist()
    rows = [list(row) for row in proba]
    if not rows:
        raise ValueError("predict_proba returned no rows")
    if labels is None:
        classes = getattr(estimator, "classes_", None)
        if classes is not None:
            labels = (classes.tolist() if hasattr(classes, "tolist")
                      else list(classes))
        else:
            labels = list(range(len(rows[0])))
    labels = list(labels)
    if len(labels) < 2:
        raise ValueError("need at least two candidate labels")
    _check_duplicate_labels(labels, "predict_proba labels")
    gold = list(gold) if gold is not None else [None] * len(rows)
    groups = (list(groups) if groups is not None
              else [None] * len(rows))
    if not (len(rows) == len(gold) == len(groups)):
        raise ValueError("X rows, gold and groups must align "
                         "(%d, %d, %d)" % (len(rows), len(gold),
                                            len(groups)))
    cases = []
    off_sum = 0
    for i, row in enumerate(rows):
        if len(row) != len(labels):
            raise ValueError(
                "predict_proba row %d has %d entries for %d labels"
                % (i, len(row), len(labels)))
        values = _finite_scores(row, "predict_proba row %d" % i)
        if any(v < 0 for v in values):
            raise ValueError(
                "predict_proba row %d contains negative "
                "probabilities" % i)
        if abs(sum(values) - 1.0) > 0.05:
            off_sum += 1
        cases.append(values)
    if off_sum:
        warnings.warn(
            "%d predict_proba rows do not sum to 1; renormalising "
            "them inflates margin/top1 relative to the full "
            "distribution (truncated probabilities?)" % off_sum,
            UserWarning, stacklevel=2)
    gold_out = [_gold_index(g, labels, missing="error") for g in gold]
    return AdapterResult(
        cases, gold_out, [list(labels) for _ in rows], groups,
        case_ids=_aligned_optional(case_ids, len(rows),
                                   "case_ids"))


# -- grouped split ---------------------------------------------------------


def grouped_split(
    cases: Iterable[Any],
    gold: Iterable[Any],
    groups: Iterable[Any],
    calibration_share: float = 0.5,
    seed: int = 0,
    labels: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Split calibration/test by whole groups: no group leakage.

    Cases sharing a group (instruction family, shift, site,
    paraphrases of one prompt) land entirely on one side, so the
    threshold is never calibrated on near-duplicates of test cases.
    Groups are shuffled with seed and assigned greedily (then
    locally improved by single-group adds/removals/swaps) toward
    calibration_share of cases; the achieved share is reported.
    Whole groups cannot always hit the share exactly -- read
    calibration_share in the result, not the requested value.

    Warning on semantics: group is the split unit, not a
    reporting stratum. Passing a label-like column (topic,
    length bucket, intent family) holds whole subpopulations
    out -- calibration and test become different populations.
    The result names the groups on each side
    (calibration_groups/test_groups) so that is visible, and
    CLI/quick_report state it in the report header.

    labels: flat shared list or per-case lists. case_ids: one
    per case, carried to each side. Returns
    {"calibration": {...}, "test": {...},
     "calibration_share": achieved, "calibration_groups": [...],
     "test_groups": [...]} where each side holds
    cases/gold/groups (and labels/case_ids, if given) plus
    source indices. Runs in O(n + G log G) per improvement
    round for G groups; the previous swap search was O(G^2)
    per round with list-membership scans and took seconds at
    n=1,000 mostly-unique groups.
    """
    cases, gold, groups = list(cases), list(gold), list(groups)
    if not (len(cases) == len(gold) == len(groups)) or not cases:
        raise ValueError("cases, gold and groups must align, non-empty")
    calibration_share = _as_finite_float(calibration_share,
                                         "calibration_share")
    if not 0.0 < calibration_share < 1.0:
        raise ValueError("calibration_share must be in (0, 1)")
    if labels is not None:
        labels = _normalise_labels(labels, cases)
    case_ids = _aligned_optional(case_ids, len(cases), "case_ids") \
        if case_ids is not None else None

    by_group = {}
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    if len(by_group) < 2:
        raise ValueError(
            "need at least two groups to split by group; with one "
            "group there is no leak-free split")
    group_ids = list(by_group)
    random.Random(seed).shuffle(group_ids)

    target = calibration_share * len(cases)
    sizes = {g: len(by_group[g]) for g in group_ids}
    # Greedy by closeness: take a group when it moves the
    # calibration count closer to the target (overshooting a
    # little beats undershooting a lot), never taking every case.
    cal_set = set()
    cal_n = 0
    for group in group_ids:
        if cal_n + sizes[group] >= len(cases):
            continue
        if abs(cal_n + sizes[group] - target) < abs(cal_n - target) \
                or cal_n == 0:
            cal_set.add(group)
            cal_n += sizes[group]
    if not cal_set or cal_n == len(cases):
        # One giant group dominates: smallest group becomes test.
        smallest = min(group_ids, key=lambda g: sizes[g])
        cal_set = set(g for g in group_ids if g != smallest)
        cal_n = sum(sizes[g] for g in cal_set)
    # Local improvement: best single-group add/remove/swap that
    # moves the achieved share closer to the target, keeping both
    # sides non-empty. Deterministic given the seeded order.
    # Swaps are found by size, not by enumerating pairs: a swap
    # changes cal_n by (size_in - size_out), so for each out
    # group only in-groups with size near (target - cal_n +
    # size_out) can be optimal -- bisect the sorted in-sizes.
    while True:
        current = abs(cal_n - target)
        if current < 1e-9:
            break
        best = None  # (new_diff, kind, first, second)

        def consider(new_n, kind, first, second=None):
            nonlocal best
            if 0 < new_n < len(cases):
                diff = abs(new_n - target)
                if best is None or diff < best[0] - 1e-12:
                    best = (diff, kind, first, second)

        test_groups = [g for g in group_ids if g not in cal_set]
        for group in test_groups:
            consider(cal_n + sizes[group], "add", group)
        if len(cal_set) > 1:
            for group in group_ids:
                if group in cal_set:
                    consider(cal_n - sizes[group], "remove", group)
        if test_groups and cal_set:
            in_by_size = sorted(test_groups,
                                key=lambda g: sizes[g])
            in_sizes = [sizes[g] for g in in_by_size]
            needed = target - cal_n  # ideal size_in - size_out
            for out_group in group_ids:
                if out_group not in cal_set:
                    continue
                ideal_in = needed + sizes[out_group]
                pos = bisect.bisect_left(in_sizes, ideal_in)
                for candidate in (pos - 1, pos, pos + 1):
                    if 0 <= candidate < len(in_by_size):
                        in_group = in_by_size[candidate]
                        consider(cal_n - sizes[out_group]
                                 + sizes[in_group],
                                 "swap", out_group, in_group)
        if best is None or best[0] >= current - 1e-9:
            break
        _, kind, first, second = best
        if kind == "remove":
            cal_set.discard(first)
            cal_n -= sizes[first]
        elif kind == "add":
            cal_set.add(first)
            cal_n += sizes[first]
        else:
            cal_set.discard(first)
            cal_set.add(second)
            cal_n += sizes[second] - sizes[first]
    cal_idx = [i for group in group_ids if group in cal_set
               for i in by_group[group]]
    cal_index_set = set(cal_idx)
    test_idx = [i for i in range(len(cases))
                if i not in cal_index_set]

    def side(indices):
        ordered = sorted(indices)
        out = {
            "indices": ordered,
            "cases": [cases[i] for i in ordered],
            "gold": [gold[i] for i in ordered],
            "groups": [groups[i] for i in ordered],
        }
        if labels is not None:
            out["labels"] = [labels[i] for i in ordered]
        if case_ids is not None:
            out["case_ids"] = [case_ids[i] for i in ordered]
        return out

    return {
        "calibration": side(cal_idx),
        "test": side(test_idx),
        "calibration_share": len(cal_idx) / len(cases),
        "calibration_groups": sorted(
            (g for g in group_ids if g in cal_set), key=str),
        "test_groups": sorted(
            (g for g in group_ids if g not in cal_set), key=str),
    }


def _describe_grouped_split(parts):
    """Loud header text for a grouped split: warning + group names.

    group is the split unit, not a reporting stratum -- the
    trap is a label-like group column (topic, length bucket)
    silently holding whole subpopulations out. Naming the
    groups on each side makes that visible in the report a
    reader forwards.
    """
    def names(groups):
        shown = [str(g) for g in groups[:12]]
        if len(groups) > 12:
            shown.append("... (+%d more)" % (len(groups) - 12))
        return ", ".join(shown)

    cal_groups = parts["calibration_groups"]
    test_groups = parts["test_groups"]
    text = (
        "WARNING: group is the split unit, not a reporting "
        "stratum: whole groups are held out, so calibration "
        "and test contain different groups. Calibration "
        "groups (%d): %s. Test groups (%d): %s."
        % (len(cal_groups), names(cal_groups),
           len(test_groups), names(test_groups)))
    if len(cal_groups) + len(test_groups) <= 10:
        text += (
            " Only %d groups in total: if group is a label or "
            "stratum (topic, length bucket, family) rather "
            "than a batch/cluster id, calibration and test are "
            "different subpopulations and the rates below "
            "measure that shift, not ordinary held-out "
            "performance." % (len(cal_groups) + len(test_groups)))
    return text


# -- which cases to label next ----------------------------------------------


def rank_label_next(
    gate: "Gate",
    cases: Iterable[Any],
    labels: Iterable[Any] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Rank unlabelled cases by calibration information value.

    Heuristic, stated plainly: a label teaches the threshold most
    when the case sits near the fitted threshold, where the
    commit/ask decision actually flips. Value is
    1 / (1 + |confidence - threshold| / scale), scale being the
    spread (IQR-ish, via sorted confidences) of the batch, so
    value is 1 at the threshold and decays away from it. With an
    unfitted gate, cases are ranked by lowest confidence instead
    (most unsure first) and value is 1 - confidence.

    Returns dicts sorted most valuable first: index, confidence,
    distance_to_threshold (None if unfitted), value, and the
    clarification question when labels are given. limit, if given,
    must be a non-negative integer (0 returns []).
    """
    if limit is not None:
        if isinstance(limit, bool) or type(limit).__name__ == "bool_":
            raise ValueError("limit must be a non-negative integer "
                             "or None")
        try:
            limit = operator.index(limit)
        except TypeError:
            raise ValueError("limit must be a non-negative integer "
                             "or None")
        if limit < 0:
            raise ValueError("limit must be a non-negative integer "
                             "or None, got %d" % limit)
    cases = list(cases)
    if labels is not None:
        # Flat shared labels broadcast; per-case lists as before.
        labels = _normalise_labels(labels, cases)
        if all(entry is None for entry in labels):
            labels = None
    if not cases:
        return []
    confs = [confidence(scores, gate.signal, gate.score_type)
             for scores in cases]
    threshold = gate.threshold
    if threshold is None or threshold == float("inf"):
        ranked = sorted(range(len(cases)), key=lambda i: confs[i])
        out = [{
            "index": i,
            "confidence": confs[i],
            "distance_to_threshold": None,
            "value": 1.0 - confs[i],
        } for i in ranked]
    else:
        ordered = sorted(confs)
        q1 = ordered[len(ordered) // 4]
        q3 = ordered[(3 * len(ordered)) // 4]
        scale = max(q3 - q1, 1e-9)
        out = [{
            "index": i,
            "confidence": confs[i],
            "distance_to_threshold": abs(confs[i] - threshold),
            "value": 1.0 / (1.0 + abs(confs[i] - threshold) / scale),
        } for i in range(len(cases))]
        out.sort(key=lambda row: row["value"], reverse=True)
    if labels is not None:
        for row in out:
            row["question"] = clarification_question(
                cases[row["index"]], labels[row["index"]],
                gate.score_type)["question"]
    return out[:limit] if limit is not None else out


# -- cost worksheet -----------------------------------------------------------


def cost_worksheet(
    wrong_commit_minutes: float,
    ask_minutes: float,
    gate: Gate | None = None,
    cases: Iterable[Any] | None = None,
    gold: Iterable[Any] | None = None,
    ratios: Iterable[Any] | None = None,
    answer_reliability: float | None = None,
    illustrative_prices: bool = False,
) -> dict[str, Any]:
    """Translate minutes into a cost ratio, with sensitivity.

    "A wrong pick costs about 4 minutes of rework; a question
    costs about 20 seconds" is how the price is actually known.
    cost_ratio = wrong_commit_minutes / ask_minutes.

    With calibration cases+gold (and optionally a gate to copy
    signal/score_type/reliability from), also returns a
    sensitivity table across ratios (default: the derived ratio
    scaled by 0.25/0.5/1/2/4): threshold, asks and wrong commits
    per 100 on the calibration data at each price, so the
    consequence of mispricing by 2x is visible before committing.
    The passed gate is not mutated.

    Breaking (no silent prices): with cases+gold the priced
    table needs an answer_reliability -- declared here, or
    carried by the passed gate, or illustrative_prices=True
    for the old 1.0. The output echoes answer_reliability,
    illustrative_prices and prices_assumed (also on each
    sensitivity row); without cases+gold nothing is priced
    and no reliability is required.
    """
    wrong_commit_minutes = _as_finite_float(wrong_commit_minutes,
                                            "wrong_commit_minutes")
    ask_minutes = _as_finite_float(ask_minutes, "ask_minutes")
    if wrong_commit_minutes <= 0 or ask_minutes <= 0:
        raise ValueError("minutes must be positive")
    if (cases is None) != (gold is None):
        raise ValueError("cases and gold must be given together "
                         "for the sensitivity table")
    ratio = wrong_commit_minutes / ask_minutes
    if answer_reliability is not None:
        answer_reliability = _validate_reliability(
            answer_reliability)
    assumed = {}
    reliability = answer_reliability
    if reliability is None and gate is not None:
        reliability = gate.answer_reliability
        if "answer_reliability" in (
                getattr(gate, "prices_assumed", None) or {}):
            assumed = {"answer_reliability": reliability}
    out = {
        **_price_label(assumed),
        "answer_reliability": reliability,
        "wrong_commit_minutes": float(wrong_commit_minutes),
        "ask_minutes": float(ask_minutes),
        "cost_ratio": ratio,
        "reading": "one wrong commit costs as much as %.1f asks"
                   % ratio,
        "sensitivity": None,
    }
    if cases is not None and gold is not None:
        grid = ratios or [ratio * f for f in (0.25, 0.5, 1.0, 2.0, 4.0)]
        grid = sorted(set(_validate_cost_ratio(r, "ratios entry")
                          for r in grid))
        if not grid:
            raise ValueError("ratios must be non-empty")
        if reliability is None:
            values, assumed = _resolve_prices(
                {"answer_reliability": (None, 1.0)},
                illustrative_prices=illustrative_prices,
                door="cost_worksheet")
            reliability = values["answer_reliability"]
            out.update(_price_label(assumed))
            out["answer_reliability"] = reliability
        fitted = Gate(
            signal=gate.signal if gate is not None else "margin",
            cost_ratio=ratio,
            score_type=(gate.score_type if gate is not None
                        else "logits"),
            answer_reliability=(
                None if "answer_reliability" in assumed
                else reliability),
            illustrative_prices=bool(assumed))
        fitted.fit(cases, gold, cost_ratios=grid)
        result = evaluate(fitted, cases, gold, cost_ratios=grid,
                          n_boot=0)
        out["sensitivity"] = [{
            **_price_label(assumed),
            "answer_reliability": reliability,
            "cost_ratio": r,
            "threshold": result["by_cost_ratio"][r]["threshold"],
            "asks_per_100": result["by_cost_ratio"][r]["asks_per_100"],
            "wrong_commits_per_100":
                result["by_cost_ratio"][r]["wrong_commits_per_100"],
            "delta_L": result["by_cost_ratio"][r]["delta_L"],
        } for r in grid]
        out["sensitivity_note"] = (
            "calibration data, threshold fitted and read on the "
            "same cases: use for price sensitivity, not as a "
            "held-out estimate")
    return out


# -- Hugging Face / framework label-score shapes ---------------------------


def _label_score_pair(item):
    """(label, score) from a dict or dataclass-like object."""
    if isinstance(item, dict):
        label = item.get("label", item.get("candidate",
                                           item.get("name")))
        score = item.get("score", item.get("prob",
                                           item.get("logit")))
        if label is None or score is None:
            raise ValueError(
                "label/score dicts need label and score keys, "
                "got %r" % (item,))
        return label, score
    label = getattr(item, "label", None)
    score = getattr(item, "score", None)
    if label is not None and score is not None:
        return label, score
    label, score = item  # (label, score) pair; raises if not
    return label, score


def _is_label_score_item(item):
    if isinstance(item, dict):
        return ("label" in item or "candidate" in item) and \
            any(k in item for k in ("score", "prob", "logit"))
    return getattr(item, "label", None) is not None and \
        getattr(item, "score", None) is not None


def _one_label_score_case(case, classes, index):
    """One case -> (labels, scores, collapsed_flag)."""
    # {"labels": [...], "scores": [...]} parallel arrays.
    if isinstance(case, dict) and "labels" in case \
            and "scores" in case:
        labels = list(case["labels"])
        scores = list(case["scores"])
        if len(labels) != len(scores):
            raise ValueError(
                "case %d: labels and scores must align (%d vs %d)"
                % (index, len(labels), len(scores)))
        return labels, scores, False
    # {label: score}
    if isinstance(case, dict):
        pairs = list(case.items())
        return [p[0] for p in pairs], [p[1] for p in pairs], False
    values = case.tolist() if hasattr(case, "tolist") else case
    if isinstance(values, (list, tuple)):
        if values and _is_label_score_item(values[0]):
            pairs = [_label_score_pair(item) for item in values]
            return [p[0] for p in pairs], [p[1] for p in pairs], False
        if values and isinstance(values[0], (list, tuple)) \
                and len(values[0]) == 2 \
                and isinstance(values[0][1], (int, float)) \
                and not isinstance(values[0][1], bool):
            pairs = [(item[0], item[1]) for item in values]
            return [p[0] for p in pairs], [p[1] for p in pairs], False
        # Bare probability/score vector: class order is external
        # knowledge; without it the numbers are unlabelled and
        # gold cannot be mapped. Refuse rather than guess.
        if values and all(
                isinstance(v, (int, float))
                and not isinstance(v, bool) for v in values):
            if isinstance(classes, (str, bytes)):
                raise ValueError(
                    "classes must be a list of labels, not a "
                    "string")
            if classes is None:
                raise ValueError(
                    "case %d is a bare score vector; pass "
                    "classes=[...] naming the class order "
                    "(e.g. estimator.classes_) -- without it "
                    "scores cannot be joined to labels or gold"
                    % index)
            if len(values) != len(classes):
                raise ValueError(
                    "case %d has %d scores for %d classes"
                    % (index, len(values), len(classes)))
            return list(classes), list(values), False
    # Collapsed (label, confidence): the runner-up is gone.
    if isinstance(values, (list, tuple)) and len(values) == 2 \
            and isinstance(values[1], (int, float)):
        label, confidence_value = values
        if not 0.0 <= float(confidence_value) <= 1.0:
            raise ValueError(
                "case %d: collapsed (label, confidence) has "
                "confidence %g outside [0, 1]; a percent-scale "
                "confidence must be rescaled by the caller, "
                "not fabricated into a negative runner-up"
                % (index, confidence_value))
        return [label, "__other__"], \
            [float(confidence_value),
             1.0 - float(confidence_value)], True
    raise ValueError(
        "case %d: unrecognised label/score shape %r; expected "
        "[{label, score}, ...], dataclass-like label/score "
        "objects, {labels, scores}, {label: score}, a bare "
        "vector with classes=, or a collapsed (label, confidence)"
        % (index, type(case).__name__))


def from_label_scores(
    output: Any,
    gold: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
    classes: Iterable[Any] | None = None,
    warn_truncation: bool = True,
    complete: bool = False,
) -> AdapterResult:
    """Adapt framework label/score output, duck-typed, zero imports.

    The shapes Hugging Face pipelines and friends actually return
    (field study 2026-12-30: three incompatible shapes, top-1-only
    default destroying the margin):

    - ``[{"label": "spam", "score": 0.93}, ...]`` per case
      (a bare list of these is read as one case, as a pipeline
      returns for one input; a list of such lists is a batch)
    - dataclass-like objects with ``.label`` / ``.score``
    - ``{"labels": [...], "scores": [...]}`` parallel arrays
    - ``{label: score}`` dicts and ``(label, score)`` pair lists
    - bare probability vectors, only with ``classes=[...]``
      naming the order (refused without: unlabelled numbers
      cannot join to gold)
    - collapsed ``(label, confidence)`` tuples, accepted with a
      loud warning: the runner-up was destroyed upstream, margin
      is fabricated as confidence vs 1-confidence, and only a
      top1 reading is honest. Prefer re-running with top_k=None
      / return_all_scores so the full distribution survives.

    gold/groups/case_ids align per case as in from_topk; a gold
    label absent from a case becomes KNOWN_WRONG. Unless
    complete=True, the top-k truncation warning fires: pipeline
    top_k lists are renormalised subsets. Scores are usually
    probabilities: use Gate(score_type="probabilities").
    """
    # Single-case detection: pipeline output for one input.
    single = False
    if isinstance(output, dict):
        single = True
        batch = [output]
    else:
        items = list(output)
        if not items:
            raise ValueError("no cases in label/score output")
        if _is_label_score_item(items[0]):
            single = True
            batch = [items]
        elif isinstance(items[0], (int, float)) \
                and not isinstance(items[0], bool):
            single = True
            batch = [items]
        elif isinstance(output, tuple) and len(output) == 2 \
                and isinstance(output[1], (int, float)) \
                and not isinstance(output[0], (list, tuple, dict)):
            single = True
            batch = [output]
        else:
            batch = items
    if single and gold is not None \
            and not isinstance(gold, (list, tuple)):
        gold = [gold]
    gold = list(gold) if gold is not None else [None] * len(batch)
    groups = (list(groups) if groups is not None
              else [None] * len(batch))
    if not (len(batch) == len(gold) == len(groups)):
        raise ValueError(
            "cases, gold and groups must align (%d, %d, %d)"
            % (len(batch), len(gold), len(groups)))
    cases, gold_out, labels = [], [], []
    collapsed = 0
    for i, case in enumerate(batch):
        case_labels, scores, was_collapsed = _one_label_score_case(
            case, classes, i)
        collapsed += 1 if was_collapsed else 0
        if len(scores) < 2:
            raise ValueError(
                "case %d: need at least two candidates; a "
                "top-1-only output has no margin to gate on -- "
                "re-run the pipeline with top_k=None" % i)
        _check_duplicate_labels(case_labels, "case %d" % i)
        labels.append(case_labels)
        cases.append(_finite_scores(scores, "case %d" % i))
        gold_out.append(_gold_index(gold[i], case_labels))
    if collapsed:
        warnings.warn(
            "%d case(s) arrived collapsed to (label, confidence): "
            "the runner-up score was destroyed upstream, so "
            "margin here is confidence vs a fabricated "
            "1-confidence 'other'. Only top1 is an honest signal "
            "on such rows; re-run with full scores if you can."
            % collapsed, UserWarning, stacklevel=2)
    if warn_truncation and not complete \
            and collapsed < len(batch):
        warnings.warn(_TOPK_WARNING, UserWarning, stacklevel=2)
    return AdapterResult(
        cases, gold_out, labels, groups,
        case_ids=_aligned_optional(case_ids, len(cases),
                                   "case_ids"))


def from_proba(
    proba: Any,
    classes: Iterable[Any] | None = None,
    gold: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    case_ids: Iterable[Any] | None = None,
) -> AdapterResult:
    """Adapt bare probability rows; class order is required.

    proba: rows of probabilities (list or array-like with
    tolist). classes: the label order, e.g. estimator.classes_ --
    required, because a bare vector without its class order
    cannot be joined to gold and guessing the order silently
    corrupts every label. Rows not summing to 1 warn
    (renormalisation inflates margin/top1); negative or
    non-finite entries and gold labels outside classes error.
    Scores are probabilities: Gate(score_type="probabilities").
    """
    if classes is None:
        raise ValueError(
            "from_proba needs classes=[...] naming the class "
            "order (e.g. estimator.classes_); bare probability "
            "rows without it cannot be joined to labels or gold")
    if isinstance(classes, (str, bytes)):
        raise ValueError(
            "classes must be a list of labels, not a string")
    classes = (classes.tolist() if hasattr(classes, "tolist")
               else list(classes))
    if len(classes) < 2:
        raise ValueError("need at least two classes")
    _check_duplicate_labels(classes, "classes")
    rows = proba.tolist() if hasattr(proba, "tolist") else proba
    rows = list(rows)
    if rows and isinstance(rows[0], (int, float)):
        raise ValueError(
            "proba looks like one flat row; pass [[...]] rows, "
            "one per case")
    rows = [list(row.tolist() if hasattr(row, "tolist") else row)
            for row in rows]
    if not rows:
        raise ValueError("proba contains no rows")
    gold = list(gold) if gold is not None else [None] * len(rows)
    groups = (list(groups) if groups is not None
              else [None] * len(rows))
    if not (len(rows) == len(gold) == len(groups)):
        raise ValueError("proba, gold and groups must align "
                         "(%d, %d, %d)"
                         % (len(rows), len(gold), len(groups)))
    cases = []
    off_sum = 0
    for i, row in enumerate(rows):
        if len(row) != len(classes):
            raise ValueError(
                "proba row %d has %d entries for %d classes"
                % (i, len(row), len(classes)))
        values = _finite_scores(row, "proba row %d" % i)
        if any(v < 0 for v in values):
            raise ValueError(
                "proba row %d contains negative probabilities" % i)
        if abs(sum(values) - 1.0) > 0.05:
            off_sum += 1
        cases.append(values)
    if off_sum:
        warnings.warn(
            "%d proba rows do not sum to 1; renormalising them "
            "inflates margin/top1 relative to the full "
            "distribution (truncated probabilities?)" % off_sum,
            UserWarning, stacklevel=2)
    gold_out = [_gold_index(g, classes, missing="error")
                for g in gold]
    return AdapterResult(
        cases, gold_out, [list(classes) for _ in rows], groups,
        case_ids=_aligned_optional(case_ids, len(rows),
                                   "case_ids"))
