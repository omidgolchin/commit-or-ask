"""Anomaly flags: gamed / templated score patterns, detection only.

The gate prices uncertainty: low margin means ask. This module
looks at the opposite tail -- cases that look *too* certain, or
too similar to other cases, in ways that gaming, templating, or a
broken logging pipeline produce:

- margin / top1 above a high quantile of a reference distribution
  (a boosted winner, or a batch easier than anything the reference
  ever produced);
- exact/rounded duplicate score vectors, and near-duplicates by
  cosine in normalised probability space (copied cases, with or
  without jitter);
- repeated identical patterns: the same ranked candidate order
  with the same rounded probability vector, again and again
  (a template stamping out cases).

Every output is labelled what it is: detection-only suspicion for
human review. A flag is not proof of gaming, not evidence of an
adversarial input, and not a security incident; this module is
not a security control and must not be sold as one. Legitimate
causes are common -- saturated models whose margin is ~1 on easy
cases, genuinely repeated inputs, a reference set harder than the
batch being scored. Conversely, a gamer who boosts just under the
reference quantile and jitters every copy evades these flags by
construction. Unflagged means "nothing here tripped these three
checks", never "clean".

The intended workflow is triage: flagged cases rank first for a
human to look at (triage_anomalies), ahead of merely uncertain
cases, because a gamed certain case is exactly the one the gate
would commit without asking.
"""

import bisect
import math
import operator
import warnings
from collections import defaultdict

from .gate import (
    _as_finite_float,
    _as_list,
    _normalise_labels,
    _signals_and_probs,
    _validate_score_type,
)

ANOMALY_CAVEAT = (
    "detection-only suspicion for human review; not proof of "
    "gaming, adversarial input, or a security incident, and not "
    "a security control")

ANOMALY_KINDS = (
    "margin_above_reference_quantile",
    "top1_above_reference_quantile",
    "exact_duplicate_vector",
    "near_duplicate_vector",
    "repeated_pattern",
)

# Coarse bucket width in probability units for near-duplicate
# candidate generation, combined with the top and runner-up
# candidate identities. One grid: a pair crossing a cell boundary
# (or swapping runner-up with third place under jitter) can miss
# each other -- approximate recall, stated wherever the bound is
# stated. The exact-duplicate hash has no such miss.
_BUCKET_WIDTH = 0.1
_PEER_SAMPLE = 5
# Dense aligned vectors (C-speed dot products) up to this many
# distinct candidates in the batch; beyond it, sparse dicts.
_DENSE_UNIVERSE_MAX = 160
_EPS = 1e-15


def _validate_int(value, name, minimum, maximum=None):
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        raise ValueError("%s must be an integer, got %r"
                         % (name, value))
    try:
        out = operator.index(value)
    except TypeError:
        as_float = _as_finite_float(value, name)
        if as_float != int(as_float):
            raise ValueError("%s must be an integer, got %r"
                             % (name, value))
        out = int(as_float)
    if out < minimum or (maximum is not None and out > maximum):
        raise ValueError(
            "%s must be in [%d, %s], got %r"
            % (name, minimum,
               maximum if maximum is not None else "inf", value))
    return out


def _label_token(label):
    """Hashable, namespace-tagged token for a candidate label."""
    try:
        hash(label)
        return ("label", label)
    except TypeError:
        return ("label", repr(label))


def _quantile(sorted_vals, q):
    """Empirical quantile: smallest value with >= q of the mass
    at or below it (index ceil(q*n)-1). Flagging strictly above
    this cut costs about (1-q) of clean held-out cases per signal
    when the reference is representative and ties are rare."""
    idx = min(len(sorted_vals) - 1,
              max(0, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def _percentile(sorted_vals, value):
    """Share of reference values <= value."""
    return bisect.bisect_right(sorted_vals, value) / len(sorted_vals)


def _perfect_values(values, probs, ranked, score_type):
    """(margin value, top1 value) in unsaturated units.

    Probability-space margin/top1 saturate at float 1.0 once the
    logit gap passes ~36, so a reference quantile of them can be
    exactly 1.0 and nothing can ever exceed it -- the check dies
    precisely on the saturated systems where boosting hides.
    Log-space values keep the tail comparable: for logits, the
    top-runner gap and the log-odds of top vs rest; for
    probabilities, the log ratio top/runner and log-odds, clipped
    (p=1 in the input has already lost the tail); for raw scores,
    the raw margin/top1, which do not saturate.
    """
    top, runner = ranked[0], ranked[1]
    if score_type == "scores":
        return values[top] - values[runner], values[top]
    if score_type == "probabilities":
        p_top = min(max(probs[top], _EPS), 1.0 - _EPS)
        p_runner = max(probs[runner], _EPS)
        return (math.log(p_top) - math.log(p_runner),
                math.log(p_top) - math.log(1.0 - p_top))
    others = [values[i] for i in ranked[1:]]
    rest_max = others[0]
    logsumexp_rest = rest_max + math.log(
        sum(math.exp(v - rest_max) for v in others))
    return (values[top] - values[runner],
            values[top] - logsumexp_rest)


_PERFECT_UNITS = {
    "logits": "logit gap (top-runner) / log-odds (top vs rest)",
    "probabilities": "log ratio (top/runner) / log-odds "
                     "(top vs rest), clipped",
    "scores": "raw margin / raw top score",
}


def _centred_log_vector(values, probs, score_type):
    """Centred log-space vector entries, one per candidate.

    Cosine in probability space calls every saturated case with
    the same winner a near-duplicate ([1, 0, ...] resembles
    [1, 0, ...]); identity lives in the tail logits. Centring
    removes the per-case offset (logit shift / score shift), so
    a copy shifted by a constant still matches.
    """
    if score_type == "probabilities":
        entries = [math.log(max(p, 1e-12)) for p in probs]
    else:
        entries = list(values)
    mean = sum(entries) / len(entries)
    return [v - mean for v in entries]


def _fmt(value):
    return "%.6g" % value


class _Case(object):
    __slots__ = ("index", "values", "labels", "tokens", "probs",
                 "margin", "top1", "choice", "runner_up",
                 "top1_prob", "margin_prob", "perfect_margin",
                 "perfect_top1", "vec", "norm", "mask",
                 "exact_key", "pattern_key")

    def __init__(self, index, values, labels, score_type,
                 duplicate_decimals, pattern_decimals, order_cache):
        self.index = index
        self.values = values
        self.labels = labels
        if labels is not None:
            self.tokens = tuple(_label_token(lab) for lab in labels)
        else:
            self.tokens = tuple(("index", i)
                                for i in range(len(values)))
        sig, probs = _signals_and_probs(values, score_type)
        self.probs = probs
        self.margin = sig["margin"]
        self.top1 = sig["top1"]
        self.choice = sig["choice"]
        ranked = sorted(range(len(probs)),
                        key=lambda i: (-probs[i], i))
        self.runner_up = ranked[1]
        self.top1_prob = probs[ranked[0]]
        self.margin_prob = probs[ranked[0]] - probs[ranked[1]]
        self.perfect_margin, self.perfect_top1 = _perfect_values(
            values, probs, ranked, score_type)
        # Centred log-space vector over candidate tokens, for
        # cosine. Missing candidates (top-k truncation, differing
        # label sets) are imputed at the centre (0), which
        # penalises differing candidate sets; an exact copy
        # shares its set and is unaffected. Stored as a dict
        # here; anomaly_flags densifies when the candidate
        # universe is moderate.
        centred = _centred_log_vector(values, probs, score_type)
        self.vec = dict(zip(self.tokens, centred))
        self.norm = math.sqrt(sum(v * v for v in centred))
        self.mask = None
        # Exact/rounded hash of the raw vector, label-aligned so
        # candidate order in the log does not matter. The sorted
        # token order is cached per token tuple (flat-label
        # batches reuse one order).
        order = order_cache.get(self.tokens)
        if order is None:
            order = sorted(range(len(values)),
                           key=lambda i: repr(self.tokens[i]))
            order_cache[self.tokens] = order
        self.exact_key = tuple(
            (self.tokens[i],
             round(values[i], duplicate_decimals) + 0.0)
            for i in order)
        self.pattern_key = (
            tuple(self.tokens[i] for i in ranked),
            tuple(round(probs[i], pattern_decimals) + 0.0
                  for i in ranked),
        )


def anomaly_flags(cases, labels=None, reference_cases=None,
                  case_ids=None, score_type="logits",
                  quantile=0.995, min_reference=50,
                  duplicate_decimals=6,
                  near_duplicate_cosine=0.999,
                  pattern_decimals=3, min_pattern_count=3,
                  max_representatives=8):
    """Flag suspiciously perfect / duplicated / repeated cases.

    cases: score lists (lists, tuples, numpy arrays), one per
    case, >= 2 candidates each. labels: flat shared candidate
    labels or per-case label lists (the shapes used everywhere in
    this library); with labels, vectors are aligned by candidate
    identity, so top-k logs with per-case candidate sets compare
    correctly. Without labels, vectors compare positionally and
    only same-length cases can match.

    reference_cases: score lists from a trusted / earlier /
    calibration batch. Margin and top1 are flagged when strictly
    above the `quantile` quantile of the reference distribution,
    compared in unsaturated units (logit gap / log-odds for
    logits, log ratio / log-odds for probabilities, raw values
    for scores) because probability-space margin saturates at
    float 1.0 and a saturated reference quantile of 1.0 can never
    be exceeded; the units are stated on every flag and in
    summary["reference"]["perfect_units"]. Row margin/top1
    remain the gate's probability-space signals.
    (per candidate-count stratum when that stratum has at least
    min_reference cases, else pooled; the basis is stated on
    every flag). Without reference_cases the batch is its own
    reference: the perfect flags then mark roughly the top
    (1-quantile) tail of this batch by construction, and a batch
    that is gamed throughout raises its own cut and hides. Pass a
    reference you trust whenever one exists. If the usable
    reference is smaller than min_reference, the perfect check is
    skipped with a warning rather than run on noise; duplicate
    and pattern checks still run.

    Duplicate/pattern checks run within `cases` only (the
    reference supplies a distribution, not a watchlist).
    Exact duplicates hash the raw vector rounded to
    duplicate_decimals. Near-duplicates are cosine >=
    near_duplicate_cosine in centred log space (centred logits,
    centred log-probabilities, or centred raw scores), aligned
    by candidate, missing candidates imputed at the centre.
    Probability-space cosine is not used: saturated cases all
    have vector ~[1, 0, ...] and would flag each other en masse;
    identity lives in the tail logits. Candidate pairs come from
    coarse buckets (top candidate x runner-up x quantised
    top1/margin probability) and each case is compared only
    against up to max_representatives representatives per
    bucket, so cosine comparisons are bounded by
    max_representatives * n -- linear, not O(n^2), at 100k cases
    and beyond; the actual comparison count is in
    summary["diagnostics"]. The price is approximate recall: a
    near-duplicate pair that crosses bucket cells, swaps
    runner-up under jitter, or matches only a non-representative
    member of a full bucket can be missed. The exact hash misses
    nothing at its rounding. Repeated patterns share the full ranked candidate
    order and the ranked probability vector rounded to
    pattern_decimals, in a group of at least min_pattern_count.

    Returns {"rows": [...], "summary": {...}, "caveat": ...}.
    Rows are in original order; each carries flagged (bool),
    flags (list of {kind, reason, ...evidence}), reasons (the
    reason strings), margin/top1/choice/label, suspicion_score
    (a heuristic ranking number in [0, 1], not a probability of
    gaming), review_priority (1-based among flagged, else None),
    basis, and the caveat -- so a row copied into a queue or a
    spreadsheet cannot be misread as a verdict. Summary carries
    n, n_flagged, flag_rate, per-kind counts/rates, the reference
    description and cuts, parameters, diagnostics, warnings, and
    the caveat.
    """
    _validate_score_type(score_type)
    quantile = _as_finite_float(quantile, "quantile")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1), got %r"
                         % (quantile,))
    min_reference = _validate_int(min_reference, "min_reference", 2)
    duplicate_decimals = _validate_int(
        duplicate_decimals, "duplicate_decimals", 0, 12)
    pattern_decimals = _validate_int(
        pattern_decimals, "pattern_decimals", 0, 12)
    min_pattern_count = _validate_int(
        min_pattern_count, "min_pattern_count", 2)
    max_representatives = _validate_int(
        max_representatives, "max_representatives", 1)
    near_duplicate_cosine = _as_finite_float(
        near_duplicate_cosine, "near_duplicate_cosine")
    if not 0.0 < near_duplicate_cosine <= 1.0:
        raise ValueError(
            "near_duplicate_cosine must be in (0, 1], got %r"
            % (near_duplicate_cosine,))

    cases = list(cases)
    if not cases:
        raise ValueError("need at least one case")
    n = len(cases)
    labels = _normalise_labels(labels, cases)
    if case_ids is None:
        case_ids = [None] * n
    elif isinstance(case_ids, (str, bytes)):
        raise ValueError(
            "case_ids must be one entry per case (%d entries), "
            "not a single string" % n)
    else:
        case_ids = list(case_ids)
        if len(case_ids) != n:
            raise ValueError(
                "case_ids must align with cases (%d vs %d)"
                % (len(case_ids), n))

    order_cache = {}
    parsed = [_Case(i, _as_list(scores), labels[i], score_type,
                    duplicate_decimals, pattern_decimals,
                    order_cache)
              for i, scores in enumerate(cases)]

    warnings_list = []
    lengths = sorted(len(c.values) for c in parsed)
    median_candidates = lengths[len(lengths) // 2] if lengths else 0
    if median_candidates <= 4:
        message = (
            "small candidate sets (median %d candidates): the "
            "near-duplicate and repeated-pattern defaults "
            "saturate on clean data at 3-4 candidates (measured "
            "clean flag rates 29%% AG News / 81%% FEVER, "
            "2026-12-22 extension); raise near_duplicate_cosine "
            "/ min_pattern_count or read those kinds as "
            "geometry, not suspicion" % median_candidates)
        warnings_list.append(message)
        warnings.warn(message, UserWarning, stacklevel=2)
    # ---- reference distribution for the perfect check ----------
    if reference_cases is not None:
        reference_cases = list(reference_cases)
        if not reference_cases:
            raise ValueError(
                "reference_cases is empty; pass reference score "
                "lists or reference_cases=None to use the batch "
                "itself as its own reference")
        ref_values = [_as_list(s) for s in reference_cases]
        reference_source = "reference_cases"
    else:
        ref_values = [c.values for c in parsed]
        reference_source = "same batch (self-reference)"
        warnings_list.append(
            "no reference_cases: the batch is its own reference, "
            "so perfect-margin/top1 flags mark roughly the top "
            "%.3g tail of this batch by construction, and a "
            "batch gamed throughout raises its own cut and hides; "
            "pass a trusted reference when one exists"
            % (1.0 - quantile))
    ref_by_length = defaultdict(lambda: ([], []))
    pooled_margins, pooled_top1s = [], []
    if reference_cases is None:
        ref_perfect = [(len(c.values), c.perfect_margin,
                        c.perfect_top1) for c in parsed]
    else:
        ref_perfect = []
        for values in ref_values:
            _sig, probs = _signals_and_probs(values, score_type)
            ranked = sorted(range(len(probs)),
                            key=lambda i: (-probs[i], i))
            margin_value, top1_value = _perfect_values(
                values, probs, ranked, score_type)
            ref_perfect.append(
                (len(values), margin_value, top1_value))
    for length, margin_value, top1_value in ref_perfect:
        margins, top1s = ref_by_length[length]
        margins.append(margin_value)
        top1s.append(top1_value)
        pooled_margins.append(margin_value)
        pooled_top1s.append(top1_value)
    for margins, top1s in ref_by_length.values():
        margins.sort()
        top1s.sort()
    pooled_margins.sort()
    pooled_top1s.sort()

    # Cut per distinct case length: stratum if large enough, else
    # pooled, else skipped (stated, never silent).
    cuts = {}
    cut_rows = []
    perfect_skipped = False
    for length in sorted(set(len(c.values) for c in parsed)):
        margins, top1s = ref_by_length.get(length, ([], []))
        if len(margins) >= min_reference:
            basis = "reference stratum (%d candidates)" % length
            use_margins, use_top1s = margins, top1s
        elif len(pooled_margins) >= min_reference:
            basis = "pooled reference (stratum too small)"
            use_margins, use_top1s = pooled_margins, pooled_top1s
        else:
            basis = "skipped (reference too small)"
            use_margins = use_top1s = None
            perfect_skipped = True
        if use_margins is None:
            cuts[length] = None
            cut_rows.append({
                "n_candidates": length,
                "n_reference": len(pooled_margins),
                "margin_cut": None, "top1_cut": None,
                "basis": basis})
        else:
            margin_cut = _quantile(use_margins, quantile)
            top1_cut = _quantile(use_top1s, quantile)
            cuts[length] = (margin_cut, top1_cut,
                            use_margins, use_top1s, basis)
            cut_rows.append({
                "n_candidates": length,
                "n_reference": len(use_margins),
                "margin_cut": margin_cut, "top1_cut": top1_cut,
                "basis": basis})
    if perfect_skipped:
        message = (
            "perfect-margin/top1 check skipped: usable reference "
            "has %d cases, below min_reference=%d; a quantile "
            "from so few cases is noise. Duplicate and pattern "
            "checks still ran."
            % (len(pooled_margins), min_reference))
        warnings_list.append(message)
        warnings.warn(message, UserWarning, stacklevel=2)

    flags = [[] for _ in range(n)]
    suspicion = [0.0] * n

    def add_flag(i, flag, score):
        flags[i].append(flag)
        if score > suspicion[i]:
            suspicion[i] = score

    # ---- suspiciously perfect margin / top1 --------------------
    for case in parsed:
        cut = cuts[len(case.values)]
        if cut is None:
            continue
        margin_cut, top1_cut, ref_margins, ref_top1s, basis = cut
        for kind, value, cut_value, ref_vals, name in (
                ("margin_above_reference_quantile",
                 case.perfect_margin,
                 margin_cut, ref_margins, "margin"),
                ("top1_above_reference_quantile", case.perfect_top1,
                 top1_cut, ref_top1s, "top1")):
            if value > cut_value:
                pct = _percentile(ref_vals, value)
                add_flag(case.index, {
                    "kind": kind,
                    "reason": (
                        "%s %s (%s) is above the %s quantile "
                        "(%s) of the %s distribution (%d "
                        "reference cases, %s; empirical "
                        "percentile %s) -- suspiciously perfect "
                        "vs reference"
                        % (name, _fmt(value),
                           _PERFECT_UNITS[score_type],
                           _fmt(quantile),
                           _fmt(cut_value), reference_source,
                           len(ref_vals), basis, _fmt(pct))),
                    "value": value, "cut": cut_value,
                    "units": _PERFECT_UNITS[score_type],
                    "quantile": quantile,
                    "reference_percentile": pct,
                    "n_reference": len(ref_vals),
                    "reference_basis": basis,
                }, pct)

    # ---- exact / rounded duplicate vectors ---------------------
    exact_groups = defaultdict(list)
    for case in parsed:
        exact_groups[case.exact_key].append(case.index)
    dup_group_no = 0
    for key in sorted(exact_groups,
                      key=lambda k: exact_groups[k][0]):
        members = exact_groups[key]
        if len(members) < 2:
            continue
        dup_group_no += 1
        group_id = "dup-%d" % dup_group_no
        for i in members:
            peers = [j for j in members[:_PEER_SAMPLE + 1]
                     if j != i][:_PEER_SAMPLE]
            add_flag(i, {
                "kind": "exact_duplicate_vector",
                "reason": (
                    "score vector identical to %d other case(s) "
                    "after rounding to %d decimals (group %s, "
                    "size %d; e.g. case index %s) -- copied or "
                    "genuinely repeated input"
                    % (len(members) - 1, duplicate_decimals,
                       group_id, len(members),
                       ", ".join(str(j) for j in peers))),
                "group_id": group_id, "group_size": len(members),
                "peer_indices": peers,
                "duplicate_decimals": duplicate_decimals,
            }, 1.0)

    # ---- near-duplicate vectors (bucketed cosine) --------------
    # Densify centred vectors when the candidate universe is
    # moderate: tuple dot products via sum(map(mul, ...)) run at
    # C speed, dict intersection does not. Missing candidates
    # are 0 (the centre) in both representations.
    universe = {}
    for case in parsed:
        for token in case.tokens:
            if token not in universe:
                universe[token] = len(universe)
    dense = len(universe) <= _DENSE_UNIVERSE_MAX
    aligned_all = dense and all(
        len(case.tokens) == len(universe) for case in parsed)
    if dense:
        for case in parsed:
            vec = [0.0] * len(universe)
            mask = 0
            for token, value in case.vec.items():
                pos = universe[token]
                vec[pos] = value
                mask |= 1 << pos
            case.vec = tuple(vec)
            case.mask = mask
    buckets = {}
    comparisons = 0
    cap_hits = 0
    # Per case: [best_cosine, best_peer, distinct matched peers].
    # Peer identity is not stored per case (a popular
    # representative could accumulate O(n) peers); pairs are
    # counted once, when discovered.
    near = [[0.0, None, 0] for _ in range(n)]
    width = _BUCKET_WIDTH
    mul = operator.mul
    for case in parsed:
        bucket_key = (
            case.tokens[case.choice],
            case.tokens[case.runner_up],
            int(case.top1_prob / width),
            int(case.margin_prob / width))
        reps = buckets.setdefault(bucket_key, [])
        matched = False
        # Minimum shared candidates: a pair sharing only the
        # winner has no tail identity to compare.
        min_overlap = min(len(case.tokens),
                          max(2, (len(case.tokens) + 1) // 2))
        for rep_index in reps:
            rep = parsed[rep_index]
            if case.norm == 0.0 or rep.norm == 0.0:
                continue
            if dense:
                if not aligned_all:
                    overlap = bin(case.mask & rep.mask).count("1")
                    if overlap < min_overlap or overlap < min(
                            len(rep.tokens),
                            max(2, (len(rep.tokens) + 1) // 2)):
                        continue
                comparisons += 1
                cos = sum(map(mul, case.vec, rep.vec)) / (
                    case.norm * rep.norm)
            else:
                small, big = (case.vec, rep.vec) \
                    if len(case.vec) <= len(rep.vec) \
                    else (rep.vec, case.vec)
                dot = 0.0
                overlap = 0
                get = big.get
                for token, value in small.items():
                    other = get(token)
                    if other is not None:
                        overlap += 1
                        dot += value * other
                if overlap < min_overlap or overlap < min(
                        len(rep.tokens),
                        max(2, (len(rep.tokens) + 1) // 2)):
                    continue
                comparisons += 1
                cos = dot / (case.norm * rep.norm)
            if cos >= near_duplicate_cosine:
                matched = True
                near[case.index][2] += 1
                near[rep_index][2] += 1
                for a, b in ((case.index, rep_index),
                             (rep_index, case.index)):
                    entry = near[a]
                    if cos > entry[0]:
                        entry[0] = cos
                        entry[1] = b
        if not matched:
            if len(reps) < max_representatives:
                reps.append(case.index)
            else:
                cap_hits += 1
    for case in parsed:
        best_cos, best_peer, match_count = near[case.index]
        if best_peer is not None:
            add_flag(case.index, {
                "kind": "near_duplicate_vector",
                "reason": (
                    "centred log-space score vector "
                    "near-duplicate of case index %d (cosine "
                    "%s >= %s; %d near-duplicate match(es) "
                    "found) -- copied with jitter, or genuinely "
                    "near-identical inputs"
                    % (best_peer, _fmt(best_cos),
                       _fmt(near_duplicate_cosine), match_count)),
                "best_peer_index": best_peer,
                "best_cosine": best_cos,
                "match_count": match_count,
                "near_duplicate_cosine": near_duplicate_cosine,
            }, best_cos)

    # ---- repeated identical patterns ---------------------------
    pattern_groups = defaultdict(list)
    for case in parsed:
        pattern_groups[case.pattern_key].append(case.index)
    pattern_group_no = 0
    for key in sorted(pattern_groups,
                      key=lambda k: pattern_groups[k][0]):
        members = pattern_groups[key]
        if len(members) < min_pattern_count:
            continue
        pattern_group_no += 1
        group_id = "pattern-%d" % pattern_group_no
        score = len(members) / float(len(members)
                                     + min_pattern_count)
        for i in members:
            peers = [j for j in members[:_PEER_SAMPLE + 1]
                     if j != i][:_PEER_SAMPLE]
            add_flag(i, {
                "kind": "repeated_pattern",
                "reason": (
                    "same ranked candidate order and rounded "
                    "(%d decimals) probability pattern as %d "
                    "other case(s) (group %s, size %d; e.g. "
                    "case index %s) -- templated or genuinely "
                    "stereotyped cases"
                    % (pattern_decimals, len(members) - 1,
                       group_id, len(members),
                       ", ".join(str(j) for j in peers))),
                "group_id": group_id, "group_size": len(members),
                "peer_indices": peers,
                "pattern_decimals": pattern_decimals,
            }, score)

    # ---- rows, review priority, summary ------------------------
    kind_order = {kind: pos for pos, kind in enumerate(ANOMALY_KINDS)}
    for case_flags in flags:
        case_flags.sort(key=lambda f: kind_order[f["kind"]])
    flagged_indices = [i for i in range(n) if flags[i]]
    priority_order = sorted(
        flagged_indices,
        key=lambda i: (-len(flags[i]), -suspicion[i], i))
    review_priority = {i: rank + 1
                       for rank, i in enumerate(priority_order)}

    basis = ("anomaly flags vs %s; %s"
             % (reference_source, ANOMALY_CAVEAT))
    rows = []
    for case in parsed:
        i = case.index
        case_labels = case.labels
        rows.append({
            "index": i,
            "case_id": case_ids[i],
            "flagged": bool(flags[i]),
            "flags": flags[i],
            "kinds": [f["kind"] for f in flags[i]],
            "reasons": [f["reason"] for f in flags[i]],
            "choice": case.choice,
            "label": (case_labels[case.choice]
                      if case_labels is not None else case.choice),
            "runner_up": case.runner_up,
            "runner_up_label": (
                case_labels[case.runner_up]
                if case_labels is not None else case.runner_up),
            "margin": case.margin,
            "top1": case.top1,
            "suspicion_score": suspicion[i] if flags[i] else 0.0,
            "review_priority": review_priority.get(i),
            "basis": basis,
            "caveat": ANOMALY_CAVEAT,
        })

    by_kind = {}
    for kind in ANOMALY_KINDS:
        count = sum(1 for r in rows if kind in r["kinds"])
        by_kind[kind] = {"count": count, "rate": count / n}
    summary = {
        "n": n,
        "n_flagged": len(flagged_indices),
        "flag_rate": len(flagged_indices) / n,
        "by_kind": by_kind,
        "reference": {
            "source": reference_source,
            "n": len(ref_values),
            "quantile": quantile,
            "perfect_units": _PERFECT_UNITS[score_type],
            "cuts": cut_rows,
        },
        "parameters": {
            "score_type": score_type,
            "quantile": quantile,
            "min_reference": min_reference,
            "duplicate_decimals": duplicate_decimals,
            "near_duplicate_cosine": near_duplicate_cosine,
            "pattern_decimals": pattern_decimals,
            "min_pattern_count": min_pattern_count,
            "max_representatives": max_representatives,
        },
        "diagnostics": {
            "near_duplicate_comparisons": comparisons,
            "comparisons_per_case": comparisons / n,
            "comparison_bound_per_case": max_representatives,
            "buckets": len(buckets),
            "representative_cap_hits": cap_hits,
            "exact_duplicate_groups": dup_group_no,
            "repeated_pattern_groups": pattern_group_no,
        },
        "warnings": warnings_list,
        "basis": basis,
        "caveat": ANOMALY_CAVEAT,
    }
    return {"rows": rows, "summary": summary, "caveat": ANOMALY_CAVEAT}


def triage_anomalies(source, labels=None, reference_cases=None,
                     limit=None, include_unflagged=False, **kwargs):
    """Flagged cases first, ranked for human review.

    source is either an anomaly_flags() result dict, or score
    lists to flag first (labels / reference_cases / **kwargs pass
    through to anomaly_flags). Flagged rows come first, ordered by
    number of flag kinds, then suspicion_score, then original
    order -- a case tripping three checks outranks a case tripping
    one. With include_unflagged=True the unflagged rows follow,
    most uncertain (lowest margin) first, so one queue serves
    both reviews: suspicious-certain first, then uncertain.
    limit caps the returned rows. Every row carries its reasons
    and the detection-only caveat; the ranking orders suspicion,
    it does not establish that anything was gamed.
    """
    if isinstance(source, dict):
        if labels is not None or reference_cases is not None \
                or kwargs:
            raise ValueError(
                "source is an anomaly_flags result; labels / "
                "reference_cases / flag parameters do not apply "
                "to it -- pass score lists to flag new cases")
        if "rows" not in source:
            raise ValueError(
                "dict source must be an anomaly_flags result "
                "with a 'rows' list")
        rows = source["rows"]
    else:
        rows = anomaly_flags(
            source, labels=labels,
            reference_cases=reference_cases, **kwargs)["rows"]
    if limit is not None:
        limit = _validate_int(limit, "limit", 0)
    flagged = sorted(
        (r for r in rows if r["flagged"]),
        key=lambda r: (r["review_priority"]
                       if r["review_priority"] is not None
                       else len(rows) + r["index"]))
    if include_unflagged:
        rest = sorted((r for r in rows if not r["flagged"]),
                      key=lambda r: (r["margin"], r["index"]))
        flagged = flagged + rest
    return flagged[:limit] if limit is not None else flagged


def _escape_cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def markdown_anomaly_report(result, limit=50):
    """Markdown summary + flagged-case table from anomaly_flags.

    The detection-only caveat opens and closes the report, the
    summary states the flag rate and per-kind counts, and the
    table lists flagged cases in review-priority order (limit
    caps the table; the count of omitted flagged cases is
    stated). Reasons travel with each row. A report with no
    flagged cases says so -- and says that unflagged is not the
    same as clean.
    """
    if not isinstance(result, dict) \
            or "rows" not in result or "summary" not in result:
        raise ValueError(
            "markdown_anomaly_report needs an anomaly_flags "
            "result dict with 'rows' and 'summary'")
    if limit is not None:
        limit = _validate_int(limit, "limit", 0)
    summary = result["summary"]
    rows = result["rows"]
    caveat = result.get("caveat", ANOMALY_CAVEAT)
    lines = [
        "# Anomaly flags (detection only)",
        "",
        "> **Caveat:** %s. A flag ranks a case for human review; "
        "it does not establish that the case was gamed, and an "
        "unflagged case is not thereby clean." % caveat,
        "",
        "Flagged %d of %d cases (flag rate %.4f). Reference: %s "
        "(%d cases, quantile %s). Score type: %s."
        % (summary["n_flagged"], summary["n"],
           summary["flag_rate"], summary["reference"]["source"],
           summary["reference"]["n"],
           _fmt(summary["reference"]["quantile"]),
           summary["parameters"]["score_type"]),
        "",
        "| kind | count | rate |",
        "|---|---|---|",
    ]
    for kind in ANOMALY_KINDS:
        entry = summary["by_kind"][kind]
        lines.append("| %s | %d | %.4f |"
                     % (kind, entry["count"], entry["rate"]))
    for warning in summary.get("warnings", []):
        lines += ["", "Warning: %s" % warning]
    flagged = triage_anomalies(result)
    lines += ["", "## Flagged cases, review order", ""]
    if not flagged:
        lines.append(
            "No cases flagged. That means nothing tripped these "
            "checks at these parameters -- not that the batch is "
            "clean or ungamed.")
    else:
        shown = flagged[:limit] if limit is not None else flagged
        lines += [
            "| priority | index | case_id | label | margin | "
            "top1 | kinds | reasons |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in shown:
            lines.append(
                "| %s | %d | %s | %s | %s | %s | %s | %s |"
                % (row["review_priority"], row["index"],
                   _escape_cell(row["case_id"])
                   if row["case_id"] is not None else "",
                   _escape_cell(row["label"]),
                   _fmt(row["margin"]), _fmt(row["top1"]),
                   _escape_cell(", ".join(row["kinds"])),
                   _escape_cell("; ".join(row["reasons"]))))
        if len(shown) < len(flagged):
            lines += ["", "Table capped at %d of %d flagged "
                      "cases." % (len(shown), len(flagged))]
    lines += [
        "",
        "Near-duplicate search: %d cosine comparisons for %d "
        "cases (bound %d per case; bucketed representatives, not "
        "all pairs). Pairs crossing bucket cells or matching only "
        "a non-representative member can be missed."
        % (summary["diagnostics"]["near_duplicate_comparisons"],
           summary["n"],
           summary["diagnostics"]["comparison_bound_per_case"]),
        "",
        "> **Caveat, again:** %s." % caveat,
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "ANOMALY_CAVEAT",
    "ANOMALY_KINDS",
    "anomaly_flags",
    "markdown_anomaly_report",
    "triage_anomalies",
]
