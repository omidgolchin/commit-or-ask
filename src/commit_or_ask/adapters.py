"""Adapters: get messy logged data into gate shape without reshaping
it by hand first.

Every adapter returns the same tuple as read_logged_scores():
(cases, gold, labels, groups) -- score lists, gold per case
(candidate index, None for unknown, KNOWN_WRONG for known-wrong),
candidate labels per case, group id per case.

No pandas or scikit-learn imports: dataframe and estimator adapters
are duck-typed, so they work with those libraries when present and
cost nothing when absent.
"""

import json
import math
import operator
import os
import random
import warnings

from .gate import (
    KNOWN_WRONG,
    Gate,
    _as_finite_float,
    _is_missing,
    _validate_cost_ratio,
    _validate_reliability,
    clarification_question,
    confidence,
    evaluate,
)

_TOPK_WARNING = (
    "top-k truncated candidate lists: signals are computed after "
    "renormalising over the logged subset, so margin/top1 are "
    "inflated relative to the full distribution and entropy "
    "understates uncertainty -- no signal survives truncation "
    "unchanged. Fit and deploy at the same k, and pass top_k to "
    "Gate/fit so the distortion is on record. "
    "(warn_truncation=False silences this.)")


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


def from_topk(topk_cases, gold=None, groups=None, warn_truncation=True):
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
    warn_truncation=False (use that only when the lists are in
    fact complete, or the warning is already on record).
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
    if warn_truncation:
        warnings.warn(_TOPK_WARNING, UserWarning, stacklevel=2)
    return cases, gold_out, labels, groups


def from_jsonl(source, warn_truncation=True):
    """Adapt JSON-lines logs, one case per line.

    source: a path (str or os.PathLike), an open file, or an
    iterable of lines/dicts. UTF-8 BOMs are tolerated. Flexible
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
    Lines using a topk/top_k key trigger the truncation warning
    (see from_topk) unless warn_truncation=False. Malformed lines
    raise ValueError naming the line number.
    """
    if isinstance(source, (str, os.PathLike)):
        with open(source, encoding="utf-8-sig") as handle:
            lines = handle.read().splitlines()
    elif hasattr(source, "read"):
        content = source.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8-sig")
        lines = content.splitlines()
    else:
        lines = list(source)

    records = []
    for line_no, line in enumerate(lines, start=1):
        if isinstance(line, dict):
            records.append((line_no, line))
        elif isinstance(line, bytes):
            line = line.decode("utf-8-sig")
            if line.strip():
                records.append((line_no, _parse_json_line(line,
                                                           line_no)))
        elif str(line).strip():
            records.append((line_no, _parse_json_line(
                str(line).lstrip("\ufeff"), line_no)))

    cases, gold, labels, groups = [], [], [], []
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
    if saw_topk and warn_truncation:
        warnings.warn(_TOPK_WARNING, UserWarning, stacklevel=2)
    return cases, gold, labels, groups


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


def from_dataframe(frame, case="case_id", candidate="candidate",
                   score="score", gold="gold", group="group"):
    """Adapt a long-format table: one row per candidate.

    Columns (rename via the arguments): case id, candidate label,
    score, gold label/marker (optional column), group (optional).
    Works with a pandas DataFrame without importing pandas, with
    anything exposing to_dict("records") or columns + __getitem__,
    and with a plain list of row dicts.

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
    return cases, gold_out, labels, groups


def from_predict_proba(estimator, X, labels=None, gold=None,
                       groups=None):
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
    return cases, gold_out, [list(labels) for _ in rows], groups


# -- grouped split ---------------------------------------------------------


def grouped_split(cases, gold, groups, calibration_share=0.5, seed=0,
                  labels=None):
    """Split calibration/test by whole groups: no group leakage.

    Cases sharing a group (instruction family, shift, site,
    paraphrases of one prompt) land entirely on one side, so the
    threshold is never calibrated on near-duplicates of test cases.
    Groups are shuffled with seed and assigned greedily (then
    locally improved by single-group adds/removals/swaps) toward
    calibration_share of cases; the achieved share is reported.
    Whole groups cannot always hit the share exactly -- read
    calibration_share in the result, not the requested value.
    Returns {"calibration": {...}, "test": {...},
             "calibration_share": achieved} where each side holds
    cases/gold/groups (and labels, if given) plus source indices.
    """
    cases, gold, groups = list(cases), list(gold), list(groups)
    if not (len(cases) == len(gold) == len(groups)) or not cases:
        raise ValueError("cases, gold and groups must align, non-empty")
    calibration_share = _as_finite_float(calibration_share,
                                         "calibration_share")
    if not 0.0 < calibration_share < 1.0:
        raise ValueError("calibration_share must be in (0, 1)")
    if labels is not None:
        labels = list(labels)
        if len(labels) != len(cases):
            raise ValueError("labels must align with cases")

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
    cal_groups = []
    cal_n = 0
    for group in group_ids:
        if cal_n + sizes[group] >= len(cases):
            continue
        if abs(cal_n + sizes[group] - target) < abs(cal_n - target) \
                or cal_n == 0:
            cal_groups.append(group)
            cal_n += sizes[group]
    if not cal_groups or cal_n == len(cases):
        # One giant group dominates: smallest group becomes test.
        smallest = min(group_ids, key=lambda g: sizes[g])
        cal_groups = [g for g in group_ids if g != smallest]
        cal_n = sum(sizes[g] for g in cal_groups)
    # Local improvement: single-group adds, removals and swaps
    # that move the achieved share closer to the target, keeping
    # both sides non-empty. Deterministic given the seeded order.
    improved = True
    while improved:
        improved = False
        current = abs(cal_n - target)
        moves = []
        for group in group_ids:
            if group in cal_groups:
                if len(cal_groups) > 1:
                    moves.append((abs(cal_n - sizes[group] - target),
                                  ("remove", group, None)))
            elif cal_n + sizes[group] < len(cases):
                moves.append((abs(cal_n + sizes[group] - target),
                              ("add", group, None)))
        for out_group in list(cal_groups):
            for in_group in group_ids:
                if in_group in cal_groups:
                    continue
                new_n = cal_n - sizes[out_group] + sizes[in_group]
                if 0 < new_n < len(cases):
                    moves.append((abs(new_n - target),
                                  ("swap", out_group, in_group)))
        moves.sort(key=lambda move: move[0])
        if moves and moves[0][0] < current - 1e-9:
            _, (kind, first, second) = moves[0]
            if kind == "remove":
                cal_groups.remove(first)
                cal_n -= sizes[first]
            elif kind == "add":
                cal_groups.append(first)
                cal_n += sizes[first]
            else:
                cal_groups.remove(first)
                cal_groups.append(second)
                cal_n += sizes[second] - sizes[first]
            improved = True
    cal_idx = [i for group in cal_groups for i in by_group[group]]
    cal_set = set(cal_idx)
    test_idx = [i for i in range(len(cases)) if i not in cal_set]

    def side(indices):
        out = {
            "indices": sorted(indices),
            "cases": [cases[i] for i in sorted(indices)],
            "gold": [gold[i] for i in sorted(indices)],
            "groups": [groups[i] for i in sorted(indices)],
        }
        if labels is not None:
            out["labels"] = [labels[i] for i in sorted(indices)]
        return out

    return {
        "calibration": side(cal_idx),
        "test": side(test_idx),
        "calibration_share": len(cal_idx) / len(cases),
    }


# -- which cases to label next ----------------------------------------------


def rank_label_next(gate, cases, labels=None, limit=None):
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
        labels = list(labels)
        if len(labels) != len(cases):
            raise ValueError("labels must align with cases "
                             "(%d labels, %d cases)"
                             % (len(labels), len(cases)))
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


def cost_worksheet(wrong_commit_minutes, ask_minutes, gate=None,
                   cases=None, gold=None, ratios=None,
                   answer_reliability=None):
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
    out = {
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
        base = gate or Gate()
        reliability = (base.answer_reliability
                       if answer_reliability is None
                       else _validate_reliability(answer_reliability))
        fitted = Gate(signal=base.signal, cost_ratio=ratio,
                      score_type=base.score_type,
                      answer_reliability=reliability)
        fitted.fit(cases, gold, cost_ratios=grid)
        result = evaluate(fitted, cases, gold, cost_ratios=grid,
                          n_boot=0)
        out["sensitivity"] = [{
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
