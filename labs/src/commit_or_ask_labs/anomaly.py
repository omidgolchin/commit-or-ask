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

Candidate-count revival (2026-12-22): measured clean flag rates
were 81.3% at 3 candidates and 28.7% at 4, against 1.4% at ~9
and 0.8% at 10, driven by near-duplicate / repeated-pattern
geometry in 2-3 centred dimensions; the exact-duplicate hash
(100% detection everywhere) and the perfect-margin quantile
check transferred. So by default (small_candidate_policy="auto")
near-duplicate and repeated-pattern checks do not run on cases
with <= SMALL_CANDIDATE_MAX (4) candidates, exact-duplicate and
perfect checks still do, and the disabling is stated in the
summary, warnings, and markdown report -- never silent.
calibrate_anomaly_thresholds() chooses stricter near/pattern
thresholds on a user-supplied clean sample so the checks can be
re-enabled at low candidate count with evidence, and
near-duplicate candidate pairs come from sorted neighbourhoods
(cases next to each other in margin / direction order) rather
than first-come bucket representatives, which missed appended
copies in dense buckets (11.5-18% recall where copies were
directly cosine-near their originals).

Tier: experimental (detection-only suspicion; no ask loss of its own -- a gate fed by these flags prices the ask). Unified reliability table: docs/reliability.md.
"""

import bisect
import math
from array import array
import operator
import warnings
from collections import defaultdict

from commit_or_ask.gate import (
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

# Cases with at most this many candidates do not get
# near-duplicate / repeated-pattern checks under the default
# policy: measured clean saturation at 3-4 candidates, measured
# usable at ~9-10, 5-8 unmeasured (calibrate, do not assume).
SMALL_CANDIDATE_MAX = 4
SMALL_CANDIDATE_POLICIES = ("auto", "always", "never")

# Calibration grids: stricter than defaults only, never looser.
# Cosine steps shrink 1 - cosine; pattern steps first refine the
# rounding, then raise the group size. Each step is stricter
# than the last, so the first step meeting a clean-rate budget
# is the least strict one that does.
_CALIBRATION_COSINES = (0.999, 0.9995, 0.9999, 0.99995,
                        0.99999, 0.999999)
_CALIBRATION_PATTERN_PATH = ((3, 3), (4, 3), (5, 3), (6, 3),
                             (6, 5), (6, 10), (6, 20), (6, 50))
# Re-enabling checks at low candidate count on calibration
# evidence requires at least this many low-candidate clean cases.
_CALIBRATION_MIN_LOW = 100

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
    # Memory diet (2026-12-24): raw values and the full probs
    # list are not retained -- everything downstream needs only
    # n_candidates, ranked order, and probs in ranked order.
    # Token tuples and label lists are interned through the
    # shared caches: a flat-label batch used to retain a fresh
    # tuple of ("label", x) tuples and a fresh label list per
    # case. exact_key is one flat tuple, not a tuple of pairs.
    __slots__ = ("index", "n_candidates", "labels", "tokens",
                 "margin", "top1", "choice", "runner_up", "ranked",
                 "ranked_probs",
                 "top1_prob", "margin_prob", "perfect_margin",
                 "perfect_top1", "vec", "norm", "mask",
                 "unit_top", "unit_runner", "unit_third",
                 "exact_key", "pattern_key")

    def __init__(self, index, values, labels, score_type,
                 duplicate_decimals, pattern_decimals, caches):
        self.index = index
        self.n_candidates = len(values)
        if labels is not None:
            try:
                label_key = tuple(labels)
                hash(label_key)
            except TypeError:
                label_key = None
            if label_key is not None:
                shared = caches["labels"].get(label_key)
                if shared is None:
                    caches["labels"][label_key] = labels
                    shared = labels
                labels = shared
                token_key = ("labels", label_key)
            else:
                token_key = None
            self.labels = labels
            tokens = caches["tokens"].get(token_key) \
                if token_key is not None else None
            if tokens is None:
                tokens = tuple(_label_token(lab) for lab in labels)
                if token_key is not None:
                    caches["tokens"][token_key] = tokens
            self.tokens = tokens
        else:
            self.labels = None
            token_key = ("index", len(values))
            tokens = caches["tokens"].get(token_key)
            if tokens is None:
                tokens = tuple(("index", i)
                               for i in range(len(values)))
                caches["tokens"][token_key] = tokens
            self.tokens = tokens
        sig, probs = _signals_and_probs(values, score_type)
        self.margin = sig["margin"]
        self.top1 = sig["top1"]
        self.choice = sig["choice"]
        ranked = sorted(range(len(probs)),
                        key=lambda i: (-probs[i], i))
        self.ranked = tuple(ranked)
        self.ranked_probs = tuple(probs[i] for i in ranked)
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
        # universe is moderate and cases cover much of it.
        centred = _centred_log_vector(values, probs, score_type)
        self.vec = dict(zip(self.tokens, centred))
        self.norm = math.sqrt(sum(v * v for v in centred))
        self.mask = None
        # Centred unit-vector coordinates of winner / runner-up:
        # sorting keys for the runner-up-swap-tolerant
        # neighbourhood ordering. A jittered copy keeps both
        # coordinates almost unchanged even when probabilities
        # saturate at 1.0.
        if self.norm > 0.0:
            self.unit_top = centred[self.choice] / self.norm
            self.unit_runner = centred[self.runner_up] / self.norm
            self.unit_third = (centred[ranked[2]] / self.norm
                               if len(ranked) > 2 else 0.0)
        else:
            self.unit_top = 0.0
            self.unit_runner = 0.0
            self.unit_third = 0.0
        # Exact/rounded hash of the raw vector, label-aligned so
        # candidate order in the log does not matter. The sorted
        # token order is cached per token tuple (flat-label
        # batches reuse one order).
        order = caches["order"].get(self.tokens)
        if order is None:
            order = sorted(range(len(values)),
                           key=lambda i: repr(self.tokens[i]))
            caches["order"][self.tokens] = order
        flat = []
        for i in order:
            flat.append(self.tokens[i])
            flat.append(round(values[i], duplicate_decimals) + 0.0)
        self.exact_key = tuple(flat)
        ranked_key = (id(self.tokens), self.ranked)
        ranked_tokens = caches["ranked_tokens"].get(ranked_key)
        if ranked_tokens is None:
            ranked_tokens = tuple(self.tokens[i] for i in ranked)
            caches["ranked_tokens"][ranked_key] = ranked_tokens
        self.pattern_key = (
            ranked_tokens,
            tuple(round(p, pattern_decimals) + 0.0
                  for p in self.ranked_probs),
        )


def _case_caches():
    return {"order": {}, "tokens": {}, "labels": {},
            "ranked_tokens": {}}


def _near_pattern_eligible(case, policy):
    """Whether near-duplicate / pattern checks may flag a case."""
    if policy == "always":
        return True
    if policy == "never":
        return False
    return case.n_candidates > SMALL_CANDIDATE_MAX


def _prepare_vectors(parsed):
    """Densify centred vectors when the candidate universe is
    moderate and cases cover a good share of it: array('d')
    dot products via sum(map(mul, ...)) run at C speed, dict
    intersection does not. A top-k log over a 160-label
    universe (k << universe) stays sparse instead: densifying
    paid 160 slots per case for 6 real entries, in memory and
    in dot-product length. Missing candidates are 0 (the
    centre) in both representations. Returns
    (dense, aligned_all)."""
    universe = {}
    total_tokens = 0
    for case in parsed:
        total_tokens += len(case.tokens)
        for token in case.tokens:
            if token not in universe:
                universe[token] = len(universe)
    size = len(universe)
    mean_tokens = total_tokens / len(parsed) if parsed else 0
    dense = size <= _DENSE_UNIVERSE_MAX and (
        mean_tokens * 2 >= size)
    aligned_all = dense and all(
        len(case.tokens) == size for case in parsed)
    if dense:
        for case in parsed:
            vec = array("d", bytes(8 * size))
            mask = 0
            for token, value in case.vec.items():
                pos = universe[token]
                vec[pos] = value
                mask |= 1 << pos
            case.vec = vec
            case.mask = mask
    return dense, aligned_all


def _neighbour_windows(budget):
    """Split the per-case comparison budget between the sorted
    ordering (first, rounded up) and the partition tree."""
    if budget == 1:
        return (1, 0)
    return ((budget + 1) // 2, budget // 2)


def _partition_leaves(members, features, leaf_size):
    """Deterministic kd-style partition of case indices.

    Recursively split a group at the median of its widest-spread
    standardised feature until leaves hold at most leaf_size
    cases. A jittered copy's features are almost identical to
    its original's, so the pair shares a leaf unless a split
    threshold falls between them.
    """
    leaves = []
    stack = [list(members)]
    while stack:
        group = stack.pop()
        if len(group) <= leaf_size:
            leaves.append(group)
            continue
        first = features[group[0]]
        lo = list(first)
        hi = list(first)
        for i in group[1:]:
            row = features[i]
            for d, value in enumerate(row):
                if value < lo[d]:
                    lo[d] = value
                if value > hi[d]:
                    hi[d] = value
        dim = 0
        widest = -1.0
        for d in range(len(first)):
            if hi[d] - lo[d] > widest:
                widest = hi[d] - lo[d]
                dim = d
        group.sort(key=lambda i: (features[i][dim], i))
        mid = len(group) // 2
        stack.append(group[:mid])
        stack.append(group[mid:])
    return leaves


def _near_candidate_pairs(parsed, eligible, budget):
    """Candidate pairs for near-duplicates, bounded by budget.

    Two generators share the per-case comparison budget
    (max_representatives), because each covers the other's
    dense-group miss:

    - Sorted neighbourhood (half, rounded up): group by (top,
      runner-up) candidate, sort by perfect-margin then
      perfect-top1 in unsaturated units (saturated cases still
      order by their tail), pair each case with the next W
      cases. A jittered copy sorts next to its original when
      the margin ordering is informative.
    - Partition tree (half, rounded down): within each
      top-candidate group, kd-style partition over standardised
      features (perfect-margin, perfect-top1, centred
      unit-vector coordinates of winner / runner-up / third)
      into leaves of at most tree_budget + 1 cases, all pairs
      within a leaf. Multi-dimensional closeness finds the
      original when one-dimensional sorted rank is crowded out
      by a dense group with narrow sorting scalars -- the
      failure first-come bucket representatives had for
      appended copies, and sorted order alone retains in
      very dense groups.

    Pairs are deduplicated, so total pairs <= budget * n.
    A top-candidate swap under jitter groups the pair in
    neither generator and can still be missed, as can a pair
    separated by a partition threshold and beyond the sorted
    window; those misses are stated wherever recall is stated.

    Returns (pair_keys, diagnostics) with pair_keys a sorted
    list of unique i * n + j ints, i < j, n = len(parsed) --
    a list, not a set of up to ~8n ints, which was one of the
    largest retained structures at 100k cases; sorted order
    also makes best-peer tie-breaking deterministic.
    """
    n = len(parsed)
    window, tree_budget = _neighbour_windows(budget)
    groups1 = defaultdict(list)
    top_groups = defaultdict(list)
    for i in eligible:
        case = parsed[i]
        groups1[(case.tokens[case.choice],
                 case.tokens[case.runner_up])].append(i)
        top_groups[case.tokens[case.choice]].append(i)
    pairs = []
    append_pair = pairs.append

    def add_pair(i, j):
        append_pair(i * n + j if i < j else j * n + i)

    for members in groups1.values():
        members.sort(key=lambda i: (parsed[i].perfect_margin,
                                    parsed[i].perfect_top1, i))
        for pos, i in enumerate(members):
            for j in members[pos + 1:pos + 1 + window]:
                add_pair(i, j)
    leaf_size = tree_budget + 1 if tree_budget else 0
    if tree_budget and eligible:
        raw = [None] * n
        for i in eligible:
            case = parsed[i]
            raw[i] = (case.perfect_margin, case.perfect_top1,
                      case.unit_top, case.unit_runner,
                      case.unit_third)
        dims = len(raw[eligible[0]])
        # Robust standardisation (median / IQR, clipped): with
        # mean/sd, a near-constant feature turns jittered copies
        # into outliers that splits isolate from their
        # originals. A zero-IQR feature carries no ordering
        # information on clean cases and is dropped.
        centres = []
        scales = []
        for d in range(dims):
            vals = sorted(raw[i][d] for i in eligible)
            centres.append(_quantile(vals, 0.5))
            iqr = _quantile(vals, 0.75) - _quantile(vals, 0.25)
            scales.append(iqr / 1.349 if iqr > 0.0 else 0.0)
        features = [None] * n
        for i in eligible:
            features[i] = tuple(
                max(-6.0, min(6.0,
                              (raw[i][d] - centres[d])
                              / scales[d]))
                if scales[d] > 0.0 else 0.0
                for d in range(dims))
        del raw
        for members in top_groups.values():
            for leaf in _partition_leaves(members, features,
                                          leaf_size):
                for pos, i in enumerate(leaf):
                    for j in leaf[pos + 1:]:
                        add_pair(i, j)
    cap_hits = sum(len(members) for members in top_groups.values()
                   if len(members) - 1 > budget)
    diagnostics = {
        "buckets": len(groups1),
        "top_groups": len(top_groups),
        "representative_cap_hits": cap_hits,
        "neighbour_window_cap_hits": cap_hits,
        "neighbour_windows": [window, tree_budget],
        "partition_leaf_size": leaf_size,
        "near_duplicate_eligible_cases": len(eligible),
    }
    pairs.sort()
    unique = []
    previous = None
    for key in pairs:
        if key != previous:
            unique.append(key)
            previous = key
    return unique, diagnostics


def _pair_cosine(case, other, dense, aligned_all):
    """Centred log-space cosine, or None when the pair shares
    too few candidates to have a tail identity to compare."""
    if case.norm == 0.0 or other.norm == 0.0:
        return None
    min_overlap = min(len(case.tokens),
                      max(2, (len(case.tokens) + 1) // 2))
    min_overlap_other = min(len(other.tokens),
                            max(2, (len(other.tokens) + 1) // 2))
    if dense:
        if not aligned_all:
            overlap = bin(case.mask & other.mask).count("1")
            if overlap < min_overlap \
                    or overlap < min_overlap_other:
                return None
        dot = sum(map(operator.mul, case.vec, other.vec))
    else:
        small, big = (case.vec, other.vec) \
            if len(case.vec) <= len(other.vec) \
            else (other.vec, case.vec)
        dot = 0.0
        overlap = 0
        get = big.get
        for token, value in small.items():
            other_value = get(token)
            if other_value is not None:
                overlap += 1
                dot += value * other_value
        if overlap < min_overlap or overlap < min_overlap_other:
            return None
    return dot / (case.norm * other.norm)


def _wilson_interval(count, n, z=1.959964):
    """Wilson score interval for a binomial rate."""
    if n == 0:
        return (None, None)
    p = count / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n
                         + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def anomaly_flags(cases, labels=None, reference_cases=None,
                  case_ids=None, score_type="logits",
                  quantile=0.995, min_reference=50,
                  duplicate_decimals=6,
                  near_duplicate_cosine=0.999,
                  pattern_decimals=3, min_pattern_count=3,
                  max_representatives=8,
                  small_candidate_policy="auto"):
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
    duplicate_decimals and run at every candidate count.
    Near-duplicates are cosine >= near_duplicate_cosine in
    centred log space (centred logits, centred
    log-probabilities, or centred raw scores), aligned by
    candidate, missing candidates imputed at the centre.
    Probability-space cosine is not used: saturated cases all
    have vector ~[1, 0, ...] and would flag each other en masse;
    identity lives in the tail logits. Candidate pairs come
    from two generators sharing the comparison budget: a sorted
    neighbourhood (grouped by top/runner-up candidate, ordered
    by unsaturated margin/top1) and a deterministic partition
    tree within each top-candidate group over standardised
    margin/top1/unit-vector-coordinate features, so cosine
    comparisons are bounded by max_representatives * n --
    linear, not O(n^2), at 100k cases and beyond; the actual
    comparison count is in summary["diagnostics"]. Both exist
    to make an appended jittered copy meet its original inside
    a dense group, where first-come bucket representatives
    rarely included the original and one-dimensional sorted
    rank can be crowded out. The price is still approximate
    recall: a pair whose top candidate swaps under jitter,
    separated by a partition threshold and beyond the sorted
    window, or whose cosine itself falls below the threshold
    can be missed. The exact hash misses
    nothing at its rounding. Repeated patterns share the full
    ranked candidate order and the ranked probability vector
    rounded to pattern_decimals, in a group of at least
    min_pattern_count.

    small_candidate_policy: "auto" (default) disables the
    near-duplicate and repeated-pattern checks for cases with
    <= SMALL_CANDIDATE_MAX (4) candidates, where measured clean
    flag rates saturated (28.7% at 4 candidates, 81.3% at 3,
    vs 1.4% at ~9 and 0.8% at 10; 5-8 unmeasured, so not
    disabled and not claimed safe). Eligibility is per case: a
    pair/group is eligible only if every member has > 4
    candidates. Exact-duplicate and perfect checks still run.
    "always" runs near/pattern at every candidate count (use
    with calibrated thresholds -- see
    calibrate_anomaly_thresholds); "never" disables them for
    all cases. Whenever a check is disabled for any case the
    summary names it in summary["disabled_checks"], a warning
    is issued, and the markdown report states it.

    Returns {"rows": [...], "summary": {...}, "caveat": ...}.
    Rows are in original order; each carries flagged (bool),
    flags (list of {kind, reason, ...evidence}), reasons (the
    reason strings), margin/top1/choice/label, suspicion_score
    (a heuristic ranking number in [0, 1], not a probability of
    gaming), review_priority (1-based among flagged, else None),
    basis, and the caveat -- so a row copied into a queue or a
    spreadsheet cannot be misread as a verdict. Summary carries
    n, n_flagged, flag_rate, per-kind counts/rates, the reference
    description and cuts, parameters, candidate-count policy and
    any disabled checks, diagnostics, warnings, and the caveat.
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
    if small_candidate_policy not in SMALL_CANDIDATE_POLICIES:
        raise ValueError(
            "small_candidate_policy must be one of %r, got %r"
            % (SMALL_CANDIDATE_POLICIES, small_candidate_policy))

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

    caches = _case_caches()
    parsed = [_Case(i, _as_list(scores), labels[i], score_type,
                    duplicate_decimals, pattern_decimals,
                    caches)
              for i, scores in enumerate(cases)]
    del caches

    warnings_list = []
    length_counts = {}
    for c in parsed:
        length_counts[c.n_candidates] = \
            length_counts.get(c.n_candidates, 0) + 1
    median_candidates = 0
    seen_lengths = 0
    for length in sorted(length_counts):
        seen_lengths += length_counts[length]
        if seen_lengths > len(parsed) // 2:
            median_candidates = length
            break
    n_low_candidate = sum(
        count for length, count in length_counts.items()
        if length <= SMALL_CANDIDATE_MAX)
    eligible = [c.index for c in parsed
                if _near_pattern_eligible(
                    c, small_candidate_policy)]
    disabled_checks = []
    if small_candidate_policy == "never":
        n_affected = n
        reason = ("small_candidate_policy='never': near-duplicate "
                  "and repeated-pattern checks disabled for all "
                  "cases; exact-duplicate and perfect-margin/top1 "
                  "checks still run")
    elif small_candidate_policy == "auto" and n_low_candidate:
        n_affected = n_low_candidate
        reason = (
            "small candidate sets: near-duplicate and "
            "repeated-pattern checks auto-disabled for %d of %d "
            "cases with <= %d candidates, where the defaults "
            "saturate on clean data (measured clean flag rates "
            "28.7%% at 4 candidates / 81.3%% at 3, vs 1.4%% at "
            "~9 and 0.8%% at 10, 2026-12-22); exact-duplicate "
            "and perfect-margin/top1 checks still run on those "
            "cases. Re-enable with "
            "small_candidate_policy='always' only with "
            "thresholds calibrated on a clean sample "
            "(calibrate_anomaly_thresholds)"
            % (n_low_candidate, n, SMALL_CANDIDATE_MAX))
    else:
        n_affected = 0
        reason = None
    if n_affected:
        for kind in ("near_duplicate_vector", "repeated_pattern"):
            disabled_checks.append({
                "kind": kind,
                "policy": small_candidate_policy,
                "small_candidate_max": SMALL_CANDIDATE_MAX,
                "n_cases_affected": n_affected,
                "reason": reason,
            })
        warnings_list.append(reason)
        warnings.warn(reason, UserWarning, stacklevel=2)
    elif small_candidate_policy == "always" \
            and median_candidates <= SMALL_CANDIDATE_MAX:
        message = (
            "small candidate sets (median %d candidates) with "
            "small_candidate_policy='always': the near-duplicate "
            "and repeated-pattern defaults saturate on clean "
            "data at 3-4 candidates (measured clean flag rates "
            "28.7%% at 4 candidates / 81.3%% at 3, 2026-12-22); "
            "use thresholds calibrated on a clean sample "
            "(calibrate_anomaly_thresholds) or read those kinds "
            "as geometry, not suspicion" % median_candidates)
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
        ref_values = None  # self-reference; count is n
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
        ref_perfect = [(c.n_candidates, c.perfect_margin,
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
    for length in sorted(length_counts):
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
        cut = cuts[case.n_candidates]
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

    # Exact keys/grouping are dead weight from here on; drop
    # them before the near-duplicate structures allocate.
    del exact_groups
    for case in parsed:
        case.exact_key = None

    # ---- near-duplicate vectors (sorted neighbourhoods) ------
    dense, aligned_all = _prepare_vectors(parsed)
    pair_keys, near_diag = _near_candidate_pairs(
        parsed, eligible, max_representatives)
    comparisons = 0
    best_cosines = array("d", bytes(8 * n))
    best_peers = [None] * n
    match_counts = array("i", bytes(4 * n))
    for pair_key in pair_keys:
        i, j = divmod(pair_key, n)
        cos = _pair_cosine(parsed[i], parsed[j], dense,
                           aligned_all)
        if cos is None:
            continue
        comparisons += 1
        if cos >= near_duplicate_cosine:
            match_counts[i] += 1
            match_counts[j] += 1
            if cos > best_cosines[i]:
                best_cosines[i] = cos
                best_peers[i] = j
            if cos > best_cosines[j]:
                best_cosines[j] = cos
                best_peers[j] = i
    del pair_keys
    for case in parsed:
        best_cos = best_cosines[case.index]
        best_peer = best_peers[case.index]
        match_count = match_counts[case.index]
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

    # Vectors/tokens/rankings are done; only pattern_key and
    # the row fields survive into pattern grouping and rows.
    for case in parsed:
        case.vec = None
        case.mask = None
        case.tokens = None
        case.ranked = None
        case.ranked_probs = None

    # ---- repeated identical patterns ---------------------------
    pattern_groups = defaultdict(list)
    for i in eligible:
        pattern_groups[parsed[i].pattern_key].append(i)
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

    del pattern_groups
    for case in parsed:
        case.pattern_key = None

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

    kind_counts = {kind: 0 for kind in ANOMALY_KINDS}
    for case_flags in flags:
        for flag in case_flags:
            kind_counts[flag["kind"]] += 1
    by_kind = {kind: {"count": kind_counts[kind],
                      "rate": kind_counts[kind] / n}
               for kind in ANOMALY_KINDS}
    summary = {
        "n": n,
        "n_flagged": len(flagged_indices),
        "flag_rate": len(flagged_indices) / n,
        "by_kind": by_kind,
        "reference": {
            "source": reference_source,
            "n": len(ref_values) if ref_values is not None else n,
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
            "small_candidate_policy": small_candidate_policy,
            "small_candidate_max": SMALL_CANDIDATE_MAX,
        },
        "candidate_count_policy": {
            "policy": small_candidate_policy,
            "small_candidate_max": SMALL_CANDIDATE_MAX,
            "median_candidates": median_candidates,
            "n_cases_at_or_below_threshold": n_low_candidate,
            "n_near_pattern_eligible": len(eligible),
        },
        "disabled_checks": disabled_checks,
        "diagnostics": {
            "near_duplicate_comparisons": comparisons,
            "comparisons_per_case": comparisons / n,
            "comparison_bound_per_case": max_representatives,
            "buckets": near_diag["buckets"],
            "representative_cap_hits":
                near_diag["representative_cap_hits"],
            "neighbour_window_cap_hits":
                near_diag["neighbour_window_cap_hits"],
            "neighbour_windows": near_diag["neighbour_windows"],
            "top_groups": near_diag["top_groups"],
            "partition_leaf_size":
                near_diag["partition_leaf_size"],
            "near_duplicate_eligible_cases":
                near_diag["near_duplicate_eligible_cases"],
            "exact_duplicate_groups": dup_group_no,
            "repeated_pattern_groups": pattern_group_no,
        },
        "warnings": warnings_list,
        "basis": basis,
        "caveat": ANOMALY_CAVEAT,
    }
    return {"rows": rows, "summary": summary, "caveat": ANOMALY_CAVEAT}


def calibrate_anomaly_thresholds(clean_cases, labels=None,
                                 score_type="logits",
                                 target_rate=0.01,
                                 max_representatives=8):
    """Choose near-duplicate / pattern thresholds on a clean sample.

    clean_cases are score lists the caller asserts are clean
    (trusted / earlier / calibration batch, same shapes and
    labels conventions as anomaly_flags). If the sample contains
    gaming, calibration calibrates it away -- the result states
    this, because no threshold choice can tell a clean sample
    from a gamed one.

    target_rate is the budget for the union of near-duplicate +
    repeated-pattern clean flag rate, split evenly between the
    two kinds. The near-duplicate cosine is the least strict
    grid point (0.999, 0.9995, 0.9999, 0.99995, 0.99999,
    0.999999 -- never looser than the default) whose clean rate
    on this sample is <= target_rate / 2, measured with the same
    sorted-neighbourhood candidate pairs anomaly_flags uses, so
    the measured rate is the rate the detector would produce on
    this sample, approximate recall included. The pattern
    setting is the first step of a strictly tightening path --
    (pattern_decimals, min_pattern_count) (3,3), (4,3), (5,3),
    (6,3), (6,5), (6,10), (6,20), (6,50) -- meeting its budget.
    If no grid point / path step meets its budget, the strictest
    is returned with meets_target=False; widening the search
    until something passes would hide exactly the distributions
    where these checks cannot be made to work.

    The exact-duplicate clean rate is reported as a floor:
    exact hashing is kept by design and calibration cannot
    remove genuinely repeated vectors (coarse features can make
    that floor large). The perfect-margin quantile check is not
    calibrated here; it is already reference-quantile based.

    Returns a dict whose "parameters" can be passed straight to
    anomaly_flags (**parameters, plus labels/reference_cases).
    It recommends small_candidate_policy="always" only when the
    calibrated union rate meets target_rate on the whole sample
    AND on a low-candidate subset of at least 100 cases with
    <= SMALL_CANDIDATE_MAX candidates; otherwise "auto", with
    the calibrated thresholds still applying above the
    threshold. Rates are in-sample for threshold selection and
    therefore optimistic; the Wilson interval and warnings say
    how much room that leaves. Detection-only caveat applies:
    calibrated thresholds control review workload on clean data,
    they do not make flags proof of anything.
    """
    _validate_score_type(score_type)
    target_rate = _as_finite_float(target_rate, "target_rate")
    if not 0.0 < target_rate < 1.0:
        raise ValueError("target_rate must be in (0, 1), got %r"
                         % (target_rate,))
    max_representatives = _validate_int(
        max_representatives, "max_representatives", 1)
    clean_cases = list(clean_cases)
    if not clean_cases:
        raise ValueError("need at least one clean case")
    n = len(clean_cases)
    labels = _normalise_labels(labels, clean_cases)
    caches = _case_caches()
    parsed = [_Case(i, _as_list(scores), labels[i], score_type,
                    6, 3, caches)
              for i, scores in enumerate(clean_cases)]
    del caches
    kind_budget = target_rate / 2.0
    warnings_list = [
        "calibration trusts the caller's assertion that these "
        "%d cases are clean; gaming inside the sample is "
        "calibrated away, not detected" % n,
        "calibration rates are in-sample for threshold "
        "selection and optimistic; measure the flag rate on a "
        "held-out clean slice before trusting the thresholds",
    ]
    if n * target_rate < 10:
        warnings_list.append(
            "small calibration sample for this target: n=%d, "
            "target_rate=%s is %.3g cases, so the chosen "
            "thresholds rest on a handful of flags and the "
            "held-out rate can differ materially"
            % (n, _fmt(target_rate), n * target_rate))

    candidate_counts = {}
    for case in parsed:
        key = case.n_candidates
        candidate_counts[key] = candidate_counts.get(key, 0) + 1
    low_indices = [c.index for c in parsed
                   if c.n_candidates <= SMALL_CANDIDATE_MAX]

    # Exact-duplicate floor (kept by design, not calibrated).
    exact_groups = defaultdict(list)
    for case in parsed:
        exact_groups[case.exact_key].append(case.index)
    exact_flagged = [False] * n
    for members in exact_groups.values():
        if len(members) >= 2:
            for i in members:
                exact_flagged[i] = True
    exact_rate = sum(exact_flagged) / n
    if exact_rate > target_rate:
        warnings_list.append(
            "exact-duplicate clean rate %.4f on this sample "
            "already exceeds target_rate=%s: identical score "
            "vectors recur naturally here (coarse features / "
            "genuinely repeated inputs), exact hashing is kept "
            "by design, and no near/pattern threshold can bring "
            "the overall clean flag rate to target"
            % (exact_rate, _fmt(target_rate)))

    # Near-duplicate: best cosine per case over the same
    # candidate pairs the detector compares, then threshold it.
    dense, aligned_all = _prepare_vectors(parsed)
    pair_keys, near_diag = _near_candidate_pairs(
        parsed, list(range(n)), max_representatives)
    best_cosine = [None] * n
    comparisons = 0
    for pair_key in pair_keys:
        i, j = divmod(pair_key, n)
        cos = _pair_cosine(parsed[i], parsed[j], dense,
                           aligned_all)
        if cos is None:
            continue
        comparisons += 1
        for a in (i, j):
            if best_cosine[a] is None or cos > best_cosine[a]:
                best_cosine[a] = cos
    near_grid = []
    chosen_cosine = _CALIBRATION_COSINES[-1]
    near_meets = False
    for cosine in _CALIBRATION_COSINES:
        count = sum(1 for c in best_cosine
                    if c is not None and c >= cosine)
        near_grid.append({"near_duplicate_cosine": cosine,
                          "clean_count": count,
                          "clean_rate": count / n})
        if count / n <= kind_budget:
            chosen_cosine = cosine
            near_meets = True
            break
    near_flagged = [c is not None and c >= chosen_cosine
                    for c in best_cosine]
    near_rate = sum(near_flagged) / n

    # Repeated pattern: strictly tightening path, first step
    # meeting its budget wins.
    pattern_path = []
    chosen_decimals, chosen_min_count = _CALIBRATION_PATTERN_PATH[-1]
    pattern_meets = False
    pattern_flagged = [False] * n
    for decimals, min_count in _CALIBRATION_PATTERN_PATH:
        groups = defaultdict(list)
        for case in parsed:
            key = (
                tuple(case.tokens[i] for i in case.ranked),
                tuple(round(p, decimals) + 0.0
                      for p in case.ranked_probs),
            )
            groups[key].append(case.index)
        flagged = [False] * n
        for members in groups.values():
            if len(members) >= min_count:
                for i in members:
                    flagged[i] = True
        count = sum(flagged)
        pattern_path.append({
            "pattern_decimals": decimals,
            "min_pattern_count": min_count,
            "clean_count": count,
            "clean_rate": count / n,
        })
        chosen_decimals, chosen_min_count = decimals, min_count
        pattern_flagged = flagged
        if count / n <= kind_budget:
            pattern_meets = True
            break
    pattern_rate = sum(pattern_flagged) / n

    union_flagged = [a or b for a, b in zip(near_flagged,
                                            pattern_flagged)]
    union_count = sum(union_flagged)
    union_rate = union_count / n
    wilson_low, wilson_high = _wilson_interval(union_count, n)
    if low_indices:
        low_union_count = sum(union_flagged[i]
                              for i in low_indices)
        low_union_rate = low_union_count / len(low_indices)
    else:
        low_union_count = 0
        low_union_rate = None
    meets_target = bool(near_meets and pattern_meets
                        and union_rate <= target_rate)
    if not meets_target:
        warnings_list.append(
            "no grid point / path step met the per-kind budget "
            "%.4f on this sample (near-duplicate clean rate "
            "%.4f at cosine %s, repeated-pattern %.4f at "
            "decimals %d / min count %d, union %.4f vs target "
            "%s): the strictest tried thresholds are returned, "
            "and near/pattern checks should stay auto-disabled "
            "at low candidate count on this distribution"
            % (kind_budget, near_rate, _fmt(chosen_cosine),
               pattern_rate, chosen_decimals, chosen_min_count,
               union_rate, _fmt(target_rate)))
    recommend_always = bool(
        meets_target
        and len(low_indices) >= _CALIBRATION_MIN_LOW
        and low_union_rate is not None
        and low_union_rate <= target_rate)
    if meets_target and not recommend_always:
        warnings_list.append(
            "calibrated thresholds meet the target on this "
            "sample, but re-enabling near/pattern checks at "
            "<= %d candidates is not recommended from it: "
            "low-candidate cases in sample = %d (need >= %d) "
            "with low-candidate union rate %s vs target %s; "
            "policy stays 'auto'"
            % (SMALL_CANDIDATE_MAX, len(low_indices),
               _CALIBRATION_MIN_LOW,
               _fmt(low_union_rate)
               if low_union_rate is not None else "n/a",
               _fmt(target_rate)))
    recommended_policy = "always" if recommend_always else "auto"
    parameters = {
        "score_type": score_type,
        "near_duplicate_cosine": chosen_cosine,
        "pattern_decimals": chosen_decimals,
        "min_pattern_count": chosen_min_count,
        "max_representatives": max_representatives,
        "small_candidate_policy": recommended_policy,
    }
    return {
        "parameters": parameters,
        "recommended_policy": recommended_policy,
        "meets_target": meets_target,
        "target_rate": target_rate,
        "kind_budget": kind_budget,
        "n": n,
        "candidate_counts": candidate_counts,
        "n_low_candidate": len(low_indices),
        "small_candidate_max": SMALL_CANDIDATE_MAX,
        "chosen": {
            "near_duplicate_cosine": chosen_cosine,
            "near_duplicate_clean_rate": near_rate,
            "near_duplicate_meets_budget": near_meets,
            "pattern_decimals": chosen_decimals,
            "min_pattern_count": chosen_min_count,
            "repeated_pattern_clean_rate": pattern_rate,
            "repeated_pattern_meets_budget": pattern_meets,
            "union_clean_count": union_count,
            "union_clean_rate": union_rate,
            "union_wilson_95": [wilson_low, wilson_high],
            "low_candidate_union_clean_count": low_union_count,
            "low_candidate_union_clean_rate": low_union_rate,
        },
        "exact_duplicate_clean_rate": exact_rate,
        "near_grid_tried": near_grid,
        "pattern_path_tried": pattern_path,
        "diagnostics": {
            "near_duplicate_comparisons": comparisons,
            "comparisons_per_case": comparisons / n,
            "comparison_bound_per_case": max_representatives,
            "buckets": near_diag["buckets"],
            "neighbour_windows": near_diag["neighbour_windows"],
        },
        "warnings": warnings_list,
        "basis": ("thresholds calibrated on %d caller-asserted "
                  "clean cases to a near+pattern union target "
                  "of %s; %s"
                  % (n, _fmt(target_rate), ANOMALY_CAVEAT)),
        "caveat": ANOMALY_CAVEAT,
    }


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
    for disabled in summary.get("disabled_checks", []):
        lines += ["", "Disabled check: %s did not run for %d "
                  "case(s) (policy %s, threshold <= %d "
                  "candidates). %s"
                  % (disabled["kind"],
                     disabled["n_cases_affected"],
                     disabled["policy"],
                     disabled["small_candidate_max"],
                     disabled["reason"])]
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
        "cases (bound %d per case; sorted neighbourhood + "
        "partition tree, not all pairs). Pairs whose top "
        "candidate swaps under jitter, or separated by a "
        "partition threshold and beyond the sorted window, "
        "can be missed."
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
    "SMALL_CANDIDATE_MAX",
    "SMALL_CANDIDATE_POLICIES",
    "anomaly_flags",
    "calibrate_anomaly_thresholds",
    "markdown_anomaly_report",
    "triage_anomalies",
]
