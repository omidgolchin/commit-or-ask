"""Set-valued commits: the system commits a set, not one candidate.

Top-k shortlists, retrieved paragraph sets, multi-label tag sets
and plans (ordered step lists) are commits too, and they can be
wrong in ways a single pick cannot: a required member missing, a
false member included, or both. This module gates the set as a
whole -- commit the set, or ask -- with the same priced loss
model as the single-candidate gate (ask = 1, wrong set =
cost_ratio, answer_reliability as in Gate), fitted on calibration
cases and evaluated held-out against always-committing and a
random gate asking at the same rate.

The loss definition is explicit and chosen by the caller, because
"wrong set" means different things in different pipelines:

- loss="missing": wrong iff some gold member is not committed
  (gold is not a subset of the committed set). Extra members are
  free. The shortlist/retrieval shape: the set is a candidate
  pool a downstream step filters, so omissions are the failure.
- loss="any_false": wrong iff some committed member is not gold
  (committed is not a subset of gold). Missing gold is free.
  The tagging shape: false tags are acted on, omissions are
  tolerable or caught elsewhere.
- loss="exact": wrong iff the committed set differs from the
  gold set in either direction (order ignored).
- loss="exact_ordered": wrong iff the committed list differs
  from the gold list, order included. The plan shape, when step
  order itself is part of correctness; gold must then be given
  as an ordered list, not a set.

Loss is binary per case: a set missing three gold members costs
the same as one missing one member. Per-member partial-credit
losses are deliberately not modelled here; if each missing/false
member carries its own price, price that separately -- a binary
gate threshold fitted under one loss does not transfer to
another, and thresholds fitted under different loss modes are
not comparable even on the same cases.

Signals (confidence: larger = safer to commit the set). Which
one ranks wrong sets depends on the loss mode and the score
scale, and the measured answer (experiments/setvalued-2026-12-22)
is not the intuitive one, so read this before choosing:

- "coverage" (default): probability mass inside the set. Under
  a single-gold distribution reading, 1 - coverage
  (outside_mass) is the probability the gold sits outside the
  set -- the estimand itself under loss="missing"; for
  multi-gold sets it is a mass summary, not an expected count
  of missing gold (no independence model is assumed). It was
  the best budget-door signal on all three real primary arms
  (HotpotQA top-2, BANKING77 top-3, FEVER top-2). For
  score_type="scores" the mass comes from a softmax of raw
  scores and is scale-sensitive (like entropy in signals()),
  yet still won the budget door on HotpotQA cosines.
- "set_margin": weakest in-set member minus strongest excluded
  candidate -- the boundary the set was cut at. Negative when
  the committed set is not the top-k (a plan that includes a
  weak step while excluding a strong candidate), which is
  itself information. With no excluded candidate there is no
  boundary to measure and set_margin falls back to the weakest
  member value (has_excluded=False). Best AUROC on HotpotQA
  raw cosines (0.715) and the natural signal when boundary
  identity matters (exact/any_false, plans) -- but on saturated
  probability scales it inverts: when the top candidate takes
  ~all the mass, the weakest member and the boundary gap are
  ~0, and larger values mean a flatter distribution, i.e. a
  harder case (BANKING77 AUROC 0.152, FEVER 0.451, measured).
  fit() warns when the chosen signal ranks wrong sets
  backwards on calibration.
- "weakest": the weakest in-set member; the set is only as
  trustworthy as its least-supported member. Same saturation
  inversion as set_margin on probability scales.
- "mean_member": mean member value. On a probability scale
  with fixed set size this is coverage/k exactly -- the same
  ranking, not a separate signal; it only differs for raw
  scores or variable set sizes, where one strong member can
  hide a weak one.

Member values are probabilities for score_type="logits" /
"probabilities" and raw scores for score_type="scores", matching
signals() in gate.py. Duplicate members in a committed plan are
allowed (a repeated step); set signals and set losses read the
distinct members, exact_ordered reads the list as given, and
the decision preserves the original order.

Ask loss model: unresolved-wrong, as Gate. Unified table: docs/reliability.md.
"""

import heapq
import math
import operator
import warnings
from dataclasses import dataclass, field

from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.gate import (
    KNOWN_WRONG,
    _add_degeneracy,
    _ask_loss,
    _as_finite_float,
    _auroc_rows,
    _best_threshold_rows,
    _bootstrap_deltas,
    _bootstrap_mean_ci_from_units,
    _budget_threshold,
    _check_aligned,
    _known_rows,
    _normalise_labels,
    _sorted_groups,
    _summarise,
    _unit_aggregates,
    _validate_cost_ratio,
    _validate_n_boot,
    _validate_reliability,
    _validate_score_type,
    _validate_unit_interval,
)

SET_SIGNALS = ("set_margin", "weakest", "coverage", "mean_member")
SET_LOSSES = ("missing", "any_false", "exact", "exact_ordered")


def _validate_set_signal(signal):
    if signal not in SET_SIGNALS:
        raise ValueError("signal must be one of %s, got %r"
                         % (SET_SIGNALS, signal))
    return signal


def _validate_loss(loss):
    if loss not in SET_LOSSES:
        raise ValueError("loss must be one of %s, got %r"
                         % (SET_LOSSES, loss))
    return loss


def _validate_k(k):
    if k is None:
        return None
    if isinstance(k, bool) or type(k).__name__ == "bool_":
        raise ValueError("k must be a positive integer or None")
    try:
        out = operator.index(k)
    except TypeError:
        as_float = _as_finite_float(k, "k")
        if as_float != int(as_float):
            raise ValueError("k must be a positive integer or None")
        out = int(as_float)
    if out < 1:
        raise ValueError("k must be a positive integer or None, "
                         "got %r" % (k,))
    return out


def _values(scores):
    """Finite score list, >= 1 candidate (a 1-candidate set case
    is degenerate but well-defined, unlike a single-candidate
    gate case which needs a runner-up)."""
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    if isinstance(scores, (str, bytes)):
        raise ValueError("scores must be a list of numbers, got %r"
                         % (scores,))
    values = []
    append = values.append
    isfinite = math.isfinite
    for score in scores:
        if type(score) is float:
            if not isfinite(score):
                raise ValueError("scores must be finite numbers")
            append(score)
            continue
        if isinstance(score, bool) or type(score).__name__ == "bool_":
            raise ValueError("scores must be numbers, got %r"
                             % (score,))
        value = float(score)
        if not isfinite(value):
            raise ValueError("scores must be finite numbers")
        append(value)
    if not values:
        raise ValueError("need at least one candidate score per case")
    return values


def _probabilities(values, score_type):
    if score_type == "probabilities":
        clipped = [v if v > 0.0 else 0.0 for v in values]
        total = sum(clipped)
        if total <= 0:
            raise ValueError("probabilities must have a positive sum")
        return [v / total for v in clipped]
    top = max(values)
    weights = [math.exp(v - top) for v in values]
    total = sum(weights)
    return [w / total for w in weights]


def _label_key(label):
    try:
        hash(label)
        return label
    except TypeError:
        return repr(label)


def _member_indices(members, labels, n_candidates, what,
                    allow_outside=False):
    """Committed/gold members -> tuple of candidate indices.

    Members may be indices or, when labels are given, labels.
    A single index/label wraps to a one-member tuple; a string
    is one label, never a set of characters. With
    allow_outside, members outside the candidate labels return
    None for the whole tuple (partially observed gold; the
    caller decides what that means). Otherwise they are errors.
    """
    if members is None:
        return None
    if isinstance(members, (str, bytes)) or not hasattr(
            members, "__iter__"):
        members = [members]
    else:
        members = list(members)
    label_index = None
    if labels is not None:
        label_index = {}
        for i, lab in enumerate(labels):
            key = _label_key(lab)
            if key in label_index:
                raise ValueError(
                    "labels contains duplicate %r; member labels "
                    "would be ambiguous" % (lab,))
            label_index[key] = i
    out = []
    for member in members:
        if isinstance(member, bool) \
                or type(member).__name__ == "bool_":
            raise ValueError("%s members must be indices or labels, "
                             "got %r" % (what, member))
        index = None
        try:
            index = operator.index(member)
        except TypeError:
            index = None
        if index is not None:
            if not 0 <= index < n_candidates:
                if allow_outside:
                    return None
                raise ValueError(
                    "%s index %d out of range for %d candidates"
                    % (what, index, n_candidates))
            out.append(index)
            continue
        if label_index is None:
            raise ValueError(
                "%s member %r is not an index and no labels were "
                "given to map it; pass labels= or use indices"
                % (what, member))
        key = _label_key(member)
        if key not in label_index:
            if allow_outside:
                return None
            raise ValueError(
                "%s member %r is not among the candidate labels; "
                "a committed member with no score cannot be "
                "signalled -- score it or drop it from the set"
                % (what, member))
        out.append(label_index[key])
    return tuple(out)


def _normalise_gold_set(gold, labels, n_candidates):
    """Gold set -> tuple of indices, None (unknown), KNOWN_WRONG.

    Gold members outside the candidate labels (a gold paragraph
    outside a logged top-k, one gold tag never scored) collapse
    the case to KNOWN_WRONG: certainly wrong under missing and
    exact, and treated as wrong under any_false too, where the
    unobserved gold could in principle have covered the
    committed set -- conservative there, and the adapter warns
    when it happens so the collapse is not silent.
    """
    if gold is None:
        return None
    if isinstance(gold, str) and gold in (KNOWN_WRONG, "!wrong"):
        return KNOWN_WRONG
    if isinstance(gold, float) and math.isnan(gold):
        return None
    indices = _member_indices(gold, labels, n_candidates, "gold",
                              allow_outside=True)
    if indices is None:
        return KNOWN_WRONG
    return indices


def set_is_wrong(committed, gold, loss="missing"):
    """Is this committed set wrong under the declared loss mode?

    committed/gold: collections of members (indices or labels --
    anything hashable, compared as sets except exact_ordered,
    which compares the lists as given). gold=None returns None
    (unknown); gold=KNOWN_WRONG returns True (known wrong under
    the caller's loss mode, correct member unrecorded).

    missing: gold not a subset of committed. any_false:
    committed not a subset of gold. exact: sets differ.
    exact_ordered: lists differ. Empty sets follow the same
    rules (committing nothing is wrong under missing iff gold
    is non-empty, never wrong under any_false, and so on),
    though the gate itself requires a non-empty committed set
    to signal.
    """
    _validate_loss(loss)
    if gold is None:
        return None
    if isinstance(gold, str) and gold in (KNOWN_WRONG, "!wrong"):
        return True
    committed_list = [committed] if isinstance(
        committed, (str, bytes)) or not hasattr(
        committed, "__iter__") else list(committed)
    gold_list = [gold] if isinstance(gold, (str, bytes)) \
        or not hasattr(gold, "__iter__") else list(gold)
    if loss == "exact_ordered":
        return committed_list != gold_list
    committed_set = set(committed_list)
    gold_set = set(gold_list)
    if loss == "missing":
        return not gold_set <= committed_set
    if loss == "any_false":
        return not committed_set <= gold_set
    return committed_set != gold_set


def _top_k_indices(values, k):
    # Top-k caps at the candidate count: a retriever that
    # returned 2 paragraphs for a top-3 shortlist commits both.
    # The cap is visible in signals (size, has_excluded=False
    # when the set is every candidate) and fit_info mean size.
    if k < len(values) and len(values) > 64 and k * 4 < len(values):
        # Wide candidate list, small set: heap selection instead
        # of a full sort. Key (value, -index) descending is the
        # same order as sorting by (-value, index).
        return tuple(heapq.nlargest(
            k, range(len(values)),
            key=lambda i: (values[i], -i)))
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    return tuple(order[:k])


def set_signals(scores, committed=None, k=None, labels=None,
                score_type="logits"):
    """Set-level uncertainty signals for one case.

    committed: the set being committed, as indices or (with
    labels=) labels, in committed order. Or pass k= to commit
    the top-k by score (capped at the candidate count: a
    retriever returning fewer than k candidates commits all of
    them). One of the two is required: there is no default set
    size, because the set is the decision being gated.

    Returns a dict: size / distinct_size, committed (indices, as
    given), weakest_member / weakest_label / weakest (value),
    strongest_excluded / strongest_excluded_label /
    strongest_excluded_value (None when the set is every
    candidate), set_margin, coverage (probability mass in set),
    outside_mass, mean_member, has_excluded, and the four signal
    values under their signal names. Values are probabilities
    for logits/probabilities, raw scores for score_type=
    "scores" (coverage always a probability mass; for raw
    scores it is softmax mass and scale-sensitive).
    """
    _validate_score_type(score_type)
    values = _values(scores)
    if labels is not None and len(labels) != len(values):
        raise ValueError("labels must align with scores "
                         "(%d labels, %d scores)"
                         % (len(labels), len(values)))
    if committed is not None and k is not None:
        raise ValueError("pass committed or k, not both")
    if committed is None:
        k = _validate_k(k)
        if k is None:
            raise ValueError(
                "state the committed set: committed=[...] or "
                "k=<top-k size>; there is no default set")
        committed_idx = _top_k_indices(values, k)
    else:
        committed_idx = _member_indices(
            committed, labels, len(values), "committed")
    if not committed_idx:
        raise ValueError(
            "committed set is empty; there is nothing to signal "
            "-- an empty commit is an ask, not a set")
    probs = _probabilities(values, score_type)
    member_values = values if score_type == "scores" else probs
    committed_set = set(committed_idx)
    distinct = sorted(committed_set)
    weakest = min(distinct, key=lambda i: (member_values[i], i))
    excluded = [i for i in range(len(values))
                if i not in committed_set]
    strongest_excluded = None
    if excluded:
        strongest_excluded = max(
            excluded, key=lambda i: (member_values[i], -i))
        set_margin = (member_values[weakest]
                      - member_values[strongest_excluded])
    else:
        # No boundary: fall back to the weakest member (see the
        # module docstring); has_excluded=False says so.
        set_margin = member_values[weakest]
    coverage = sum(probs[i] for i in distinct)
    return {
        "committed": committed_idx,
        "size": len(committed_idx),
        "distinct_size": len(distinct),
        "n_candidates": len(values),
        "weakest_member": weakest,
        "weakest_label": (labels[weakest]
                          if labels is not None else None),
        "weakest": member_values[weakest],
        "strongest_excluded": strongest_excluded,
        "strongest_excluded_label": (
            labels[strongest_excluded]
            if labels is not None and strongest_excluded is not None
            else None),
        "strongest_excluded_value": (
            member_values[strongest_excluded]
            if strongest_excluded is not None else None),
        "has_excluded": strongest_excluded is not None,
        "set_margin": set_margin,
        "coverage": coverage,
        "outside_mass": 1.0 - coverage,
        "mean_member": (sum(member_values[i] for i in distinct)
                        / len(distinct)),
        "score_type": score_type,
        "basis": ("set boundary / member signals; larger is "
                  "safer to commit the set, none is a calibrated "
                  "probability that the set is right"),
    }


@dataclass
class SetCase:
    """One set-valued case: scores, committed set, gold set.

    scores: one score per candidate. committed: indices or
    (with labels=) labels, in committed order -- a plan keeps
    its order, duplicates allowed. gold: gold members as
    indices/labels, a single index/label, None (unknown,
    excluded from fitting/evaluation), or KNOWN_WRONG (the set
    is known wrong under the gate's loss mode but the gold set
    is unrecorded -- e.g. gold outside a logged top-k).
    Gold members outside the candidate labels collapse to
    KNOWN_WRONG (see _normalise_gold_set).
    """
    scores: list
    committed: tuple
    gold: object = None
    labels: list = None
    case_id: object = None
    group: object = None

    def __post_init__(self):
        self.scores = _values(self.scores)
        if self.labels is not None:
            self.labels = list(self.labels)
            if len(self.labels) != len(self.scores):
                raise ValueError(
                    "labels must align with scores (%d labels, "
                    "%d scores)"
                    % (len(self.labels), len(self.scores)))
        self.committed = _member_indices(
            self.committed, self.labels, len(self.scores),
            "committed")
        if not self.committed:
            raise ValueError(
                "committed set is empty; there is nothing to "
                "signal -- an empty commit is an ask, not a set")
        self.gold = _normalise_gold_set(
            self.gold, self.labels, len(self.scores))

    @property
    def committed_labels(self):
        if self.labels is None:
            return None
        return [self.labels[i] for i in self.committed]

    @property
    def gold_labels(self):
        if self.labels is None or not isinstance(self.gold, tuple):
            return None
        return [self.labels[i] for i in self.gold]


def from_ranked_sets(cases, gold_sets=None, labels=None, k=None,
                     committed_sets=None, groups=None,
                     case_ids=None):
    """Ranked scores + gold sets -> list[SetCase], gate-ready.

    cases: one score list per case. labels: flat shared list
    (one per candidate, broadcast) or per-case label lists, as
    elsewhere in the library. The committed set per case is
    committed_sets[i] (indices or labels, ordered -- plans and
    multi-label sets the system actually emitted) or, without
    it, the top-k by score (k is then required; capped at each
    case's candidate count). gold_sets:
    per case a gold set (indices or labels), a single
    index/label, None (unknown), or KNOWN_WRONG. Gold members
    outside the candidate labels collapse that case to
    KNOWN_WRONG with a warning (certainly wrong under
    missing/exact; conservative under any_false).
    """
    cases = list(cases)
    if not cases:
        raise ValueError("no cases: cases is empty")
    n = len(cases)
    for name, values in (("gold_sets", gold_sets),
                         ("committed_sets", committed_sets),
                         ("groups", groups),
                         ("case_ids", case_ids)):
        if values is not None and len(values) != n:
            raise ValueError("%s must align with cases (%d vs %d)"
                             % (name, len(values), n))
    if committed_sets is None:
        k = _validate_k(k)
        if k is None:
            raise ValueError(
                "state the committed sets: committed_sets=[...] "
                "or k=<top-k size>; there is no default set")
    elif k is not None:
        raise ValueError("pass committed_sets or k, not both")
    per_case_labels = _normalise_labels(labels, cases)
    out = []
    collapsed = 0
    for i, scores in enumerate(cases):
        values = _values(scores)
        case_labels = per_case_labels[i]
        if committed_sets is not None:
            committed = committed_sets[i]
        else:
            committed = _top_k_indices(values, k)
        gold = gold_sets[i] if gold_sets is not None else None
        case = SetCase(values, committed, gold=gold,
                       labels=case_labels,
                       case_id=(case_ids[i]
                                if case_ids is not None else None),
                       group=(groups[i]
                              if groups is not None else None))
        if case.gold == KNOWN_WRONG and not (
                isinstance(gold, str)
                and gold in (KNOWN_WRONG, "!wrong")):
            collapsed += 1
        out.append(case)
    if collapsed:
        warnings.warn(
            "%d case(s) had gold members outside the candidate "
            "labels and collapsed to known-wrong: certainly "
            "wrong under loss='missing'/'exact', conservative "
            "(possibly overstated) under loss='any_false'"
            % collapsed, UserWarning, stacklevel=2)
    return out


def _prepare_cases(cases, gold_sets=None, labels=None, k=None,
                   committed_sets=None, groups=None,
                   case_ids=None):
    """SetCase list from SetCases and/or plain score lists.

    Plain score lists need committed_sets or k (the caller's k,
    already resolved against any gate default). gold_sets /
    labels / groups / case_ids, when given, override what a
    SetCase carries; when omitted, the SetCase's own values
    stand.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("no cases: cases is empty")
    n = len(cases)
    for name, values in (("gold_sets", gold_sets),
                         ("committed_sets", committed_sets),
                         ("groups", groups),
                         ("case_ids", case_ids)):
        if values is not None and len(values) != n:
            raise ValueError("%s must align with cases (%d vs %d)"
                             % (name, len(values), n))
    plain = [c for c in cases if not isinstance(c, SetCase)]
    plain_labels = None
    if plain and labels is not None:
        # Flat-shared vs per-case disambiguation needs the plain
        # cases' shapes; per-case labels for a mixed list must
        # align with the full list, handled below.
        if len(plain) == n:
            plain_labels = _normalise_labels(labels, plain)
        else:
            try:
                plain_labels = _normalise_labels(labels, plain)
            except ValueError:
                plain_labels = None
    # Computed once: this used to run inside the per-case loop,
    # rescanning (and copying) the whole labels list per case --
    # O(n^2) on the normal per-case-labels shape (90x at 10k
    # cases, ~1000x at 100k).
    per_case_labels = _is_per_case_labels(labels, n) \
        if labels is not None else False
    out = []
    plain_pos = 0
    collapsed = 0
    for i, case in enumerate(cases):
        if isinstance(case, SetCase):
            if gold_sets is None and labels is None \
                    and case_ids is None and groups is None:
                # No overrides: the case already carries validated
                # scores/committed/gold; rebuilding it re-ran all
                # validation per call for an identical object.
                out.append(case)
                continue
            case_labels = case.labels
            if labels is not None:
                candidate = labels[i] if per_case_labels else labels
                if candidate is not None:
                    if len(candidate) != len(case.scores):
                        raise ValueError(
                            "labels for case %d must align with "
                            "scores (%d labels, %d scores)"
                            % (i, len(candidate), len(case.scores)))
                    case_labels = list(candidate)
            gold = gold_sets[i] if gold_sets is not None else case.gold
            # case.gold is already indices/None/KNOWN_WRONG;
            # an override may be labels, mapped by SetCase.
            rebuilt = SetCase(
                case.scores, case.committed, gold=gold,
                labels=case_labels,
                case_id=(case_ids[i] if case_ids is not None
                         else case.case_id),
                group=(groups[i] if groups is not None
                       else case.group))
            if gold_sets is not None \
                    and rebuilt.gold == KNOWN_WRONG \
                    and not (isinstance(gold, str)
                             and gold in (KNOWN_WRONG, "!wrong")):
                collapsed += 1
            out.append(rebuilt)
            continue
        values = _values(case)
        if labels is None:
            case_labels = None
        elif per_case_labels:
            entry = labels[i]
            case_labels = list(entry) if entry is not None else None
            if case_labels is not None \
                    and len(case_labels) != len(values):
                raise ValueError(
                    "labels for case %d must align with scores "
                    "(%d labels, %d scores)"
                    % (i, len(case_labels), len(values)))
        elif plain_labels is not None:
            case_labels = plain_labels[plain_pos]
        else:
            raise ValueError(
                "labels must be a flat shared list (one per "
                "candidate) or per-case label lists aligned "
                "with cases")
        plain_pos += 1
        if committed_sets is not None:
            committed = committed_sets[i]
        elif k is not None:
            committed = _top_k_indices(values, k)
        else:
            raise ValueError(
                "plain score lists need a committed set: pass "
                "SetCase objects, committed_sets=[...], or "
                "k=<top-k size> (on the gate or the call)")
        gold = gold_sets[i] if gold_sets is not None else None
        rebuilt = SetCase(
            values, committed, gold=gold, labels=case_labels,
            case_id=(case_ids[i] if case_ids is not None else None),
            group=(groups[i] if groups is not None else None))
        if rebuilt.gold == KNOWN_WRONG and not (
                isinstance(gold, str)
                and gold in (KNOWN_WRONG, "!wrong")):
            collapsed += 1
        out.append(rebuilt)
    if collapsed:
        warnings.warn(
            "%d case(s) had gold members outside the candidate "
            "labels and collapsed to known-wrong: certainly "
            "wrong under loss='missing'/'exact', conservative "
            "(possibly overstated) under loss='any_false'"
            % collapsed, UserWarning, stacklevel=2)
    return out


def _is_per_case_labels(labels, n_cases):
    if labels is None or isinstance(labels, (str, bytes)):
        return False
    if not hasattr(labels, "__len__"):
        labels = list(labels)
    if len(labels) != n_cases:
        return False
    return all(entry is None or hasattr(entry, "__len__")
               and not isinstance(entry, (str, bytes))
               for entry in labels) and any(
                   entry is not None for entry in labels)


@dataclass
class SetDecision:
    """Result of SetGate.decide: commit the set, or ask."""
    action: str             # "commit" or "ask"
    committed: tuple        # candidate indices, committed order
    confidence: float       # gate signal value for this case
    threshold: float        # threshold it was compared against
    signal: str
    loss: str
    committed_labels: list = None
    weakest_member: int = None
    weakest_label: object = None
    strongest_excluded: int = None
    strongest_excluded_label: object = None
    question: str = None    # what to ask, naming the boundary
    signals: dict = field(default_factory=dict)
    illustrative_prices: bool = False
    prices_assumed: dict = field(default_factory=dict)
    answer_reliability: float = None

    def as_decision(self):
        """Spine Decision; committed set in provenance."""
        from commit_or_ask.spine import as_decision
        return as_decision(
            self.action,
            choice=self.committed[0] if self.committed else None,
            confidence=self.confidence,
            threshold=self.threshold,
            label=(self.committed_labels[0]
                   if self.committed_labels else None),
            reason=self.question,
            guarantee="point_estimate", door="setvalued",
            committed=list(self.committed),
            committed_labels=self.committed_labels,
            signal=self.signal, loss=self.loss,
            answer_reliability=self.answer_reliability,
            illustrative_prices=self.illustrative_prices,
            prices_assumed=dict(self.prices_assumed))

    @property
    def decision(self):
        return self.as_decision()


def _question(sig, labels):
    def name(index):
        if labels is not None and index is not None:
            return str(labels[index])
        return "candidate %d" % index
    weakest = name(sig["weakest_member"])
    if sig["strongest_excluded"] is None:
        return ("Commit the whole set, or ask? Weakest member "
                "is %s and nothing was excluded." % weakest)
    return ("Is %s in the set, or should %s replace it?"
            % (weakest, name(sig["strongest_excluded"])))


class SetGate:
    """A priced threshold on one set signal, for set commits.

    Loss in ask units, exactly as Gate: ask = 1 (plus the
    answer_reliability charge 1 + (1-p)*cost_ratio per ask),
    committing a set that is wrong under the declared loss mode
    = cost_ratio, committing a right set = 0. Fit on calibration
    SetCases (from_ranked_sets builds them from ranked scores +
    gold sets, or pass plain score lists with k= / gold_sets=),
    evaluate held-out with evaluate_setvalued().

    k: default committed-set size when plain score lists are
    passed to fit/decide/evaluate (top-k by score). SetCases
    carry their own committed set and ignore it.

    Changing signal, loss, score_type, cost_ratio,
    answer_reliability or k after fit() invalidates the fitted
    thresholds; call fit() again.

    No silent prices (breaking change): cost_ratio and
    answer_reliability have no defaults -- a reliability of 1.0
    (asking always resolves the set) is a price-like assumption,
    not a fact. Pass both explicitly, or pass
    illustrative_prices=True to use the labelled illustrative
    cost_ratio=20 / answer_reliability=1.0; assumed values are
    recorded on self.prices_assumed / self.illustrative_prices
    and labelled in fit_info, evaluate_setvalued() results and
    SetDecision / Decision provenance, which also echo the
    answer_reliability in force either way.
    """

    _INVALIDATING = ("signal", "loss", "score_type", "cost_ratio",
                     "answer_reliability", "k")

    def __init__(self, signal="coverage", cost_ratio=None,
                 loss="missing", score_type="logits",
                 answer_reliability=None, k=None,
                 illustrative_prices=False):
        prices, assumed = _resolve_prices(
            {"cost_ratio": (cost_ratio, 20.0),
             "answer_reliability": (answer_reliability, 1.0)},
            illustrative_prices=illustrative_prices, door="SetGate")
        self.thresholds = {}
        self.threshold = None
        self.named_thresholds = {}
        self.threshold_info = {}
        self.fit_info = {}
        self.warnings = []
        self.signal = signal
        self.cost_ratio = prices["cost_ratio"]
        self.loss = loss
        self.score_type = score_type
        self.answer_reliability = prices["answer_reliability"]
        self.k = k
        self.prices_assumed = assumed
        self.illustrative_prices = bool(assumed)
        self._illustrative_opt_in = bool(illustrative_prices)

    def __setattr__(self, name, value):
        if name in self._INVALIDATING:
            if name == "signal":
                value = _validate_set_signal(value)
            elif name == "loss":
                value = _validate_loss(value)
            elif name == "score_type":
                value = _validate_score_type(value)
            elif name == "cost_ratio":
                value = _validate_cost_ratio(value)
            elif name == "answer_reliability":
                value = _validate_reliability(value)
            elif name == "k":
                value = _validate_k(value)
            sentinel = object()
            old = self.__dict__.get(name, sentinel)
            super().__setattr__(name, value)
            if old is not sentinel and old != value and self.thresholds:
                self._clear_fitted()
            assumed = self.__dict__.get("prices_assumed")
            if assumed and name in assumed:
                # Explicit assignment declares that price; it is
                # no longer an assumed illustrative one.
                assumed = dict(assumed)
                del assumed[name]
                super().__setattr__("prices_assumed", assumed)
                super().__setattr__("illustrative_prices",
                                    bool(assumed))
        else:
            super().__setattr__(name, value)

    def _clear_fitted(self):
        self.thresholds = {}
        self.threshold = None
        self.named_thresholds = {}
        self.threshold_info = {}
        self.fit_info = {}

    def _confidence(self, case):
        sig = set_signals(case.scores, committed=case.committed,
                          labels=case.labels,
                          score_type=self.score_type)
        return sig[self.signal], sig

    def _row(self, case):
        """(confidence, correct-or-None) for threshold machinery."""
        confidence, _sig = self._confidence(case)
        wrong = set_is_wrong(case.committed, case.gold, self.loss)
        return confidence, (None if wrong is None else not wrong)

    def fit(self, cases, gold_sets=None, labels=None, k=None,
            committed_sets=None, cost_ratios=None,
            ask_budget=None):
        """Pick thresholds on calibration set cases. Two doors:

        price:  cost_ratios grid (primary cost_ratio always
                included); threshold minimises expected loss at
                that price, wrong set = cost_ratio asks.
        budget: ask_budget=0.10 fits the threshold asking on at
                most 10% of calibration cases, stored as
                "ask_budget=0.1" (%g formatting) and priced at
                the primary cost_ratio in evaluation.

        cases: SetCases, or plain score lists with k= (or the
        gate's k) / committed_sets= and gold_sets=. Unknown-gold
        cases are excluded; known-wrong cases count. A price
        door that degenerates on calibration (always-ask /
        always-commit) is flagged in threshold_info and warned:
        at a high wrong-set rate and cost_ratio=20, asking
        everything is often cheapest and delta_L then prices
        always-asking, not signal quality -- the budget door is
        usually the deployable one. Ties at the threshold all
        commit, so a budget can undershoot; threshold_info
        reports the achieved ask rate and undershoot.
        Refit replaces all thresholds; a failed fit leaves the
        gate unfitted.
        """
        self._clear_fitted()
        self.warnings = []
        prepared = _prepare_cases(
            cases, gold_sets=gold_sets, labels=labels,
            k=_validate_k(k) if k is not None else self.k,
            committed_sets=committed_sets)
        ratios = {_validate_cost_ratio(r, "cost_ratios entry")
                  for r in (cost_ratios or [])}
        ratios.add(self.cost_ratio)
        if ask_budget is not None:
            ask_budget = _validate_unit_interval(ask_budget,
                                                 "ask_budget")
        all_rows = [self._row(case) for case in prepared]
        rows = _known_rows(all_rows, "calibration cases")
        error_rate = sum(1 for _, c in rows if not c) / len(rows)
        known_gold = [c for c in prepared
                      if isinstance(c.gold, tuple)]
        self.fit_info = {
            "n": len(prepared),
            "n_known": len(rows),
            "n_unknown_excluded": len(prepared) - len(rows),
            "n_known_wrong": sum(
                1 for c in prepared if c.gold == KNOWN_WRONG),
            "wrong_set_rate_calibration": error_rate,
            "mean_set_size": (sum(len(set(c.committed))
                                  for c in prepared)
                              / len(prepared)),
            "mean_gold_size": (sum(len(set(c.gold))
                                   for c in known_gold)
                               / len(known_gold)
                               if known_gold else None),
            "signal": self.signal,
            "loss": self.loss,
            "score_type": self.score_type,
            "cost_ratio": self.cost_ratio,
            "answer_reliability": self.answer_reliability,
            "k": self.k,
            **_price_label(getattr(self, "prices_assumed", {})),
        }
        calibration_auroc = _auroc_rows(rows)
        self.fit_info["calibration_auroc"] = calibration_auroc
        if calibration_auroc is not None \
                and calibration_auroc < 0.5:
            message = (
                "signal %r ranks wrong sets backwards on "
                "calibration (AUROC %.3f < 0.5): low confidence "
                "cases are the right sets. This happens with "
                "set_margin/weakest on saturated probability "
                "scales, where larger boundary values mean a "
                "flatter distribution. Try signal='coverage' "
                "(mass in set), especially under loss='missing', "
                "or check the score scale before trusting any "
                "threshold fitted here."
                % (self.signal, calibration_auroc))
            self.warnings.append({
                "level": "warning",
                "code": "signal_inverted_on_calibration",
                "message": message})
            warnings.warn(message, UserWarning, stacklevel=2)
        groups = _sorted_groups(rows)
        for ratio in sorted(ratios):
            threshold = _best_threshold_rows(
                rows, ratio, self.answer_reliability, groups=groups)
            self.thresholds[ratio] = threshold
            info = _summarise(rows, threshold, ratio, error_rate,
                              self.answer_reliability)
            info.update({
                "kind": "price",
                "cost_ratio": ratio,
                "target": None,
                "only_always_ask": threshold == float("inf"),
                "achieved_ask_rate": info["ask_rate"],
                "achieved_selective_risk": info["selective_risk"],
                "achieved_wrong_commit_rate":
                    info["wrong_commit_rate"],
                "wrong_sets_per_100":
                    info["wrong_commits_per_100"],
                "priced_at_cost_ratio": ratio,
                "loss": self.loss,
                "signal": self.signal,
                "answer_reliability": self.answer_reliability,
                **_price_label(
                    getattr(self, "prices_assumed", {})),
            })
            _add_degeneracy(info, "cost ratio %g" % ratio,
                            "calibration")
            self.threshold_info["cost_ratio=%g" % ratio] = info
            if info["degeneracy"]:
                note = {
                    "level": "warning",
                    "code": ("priced_threshold_always_ask"
                             if info["always_ask"] else
                             "priced_threshold_always_commit"),
                    "message": info["degeneracy"],
                }
                self.warnings.append(note)
                warnings.warn(note["message"], UserWarning,
                              stacklevel=2)
        self.threshold = self.thresholds[self.cost_ratio]
        if ask_budget is not None:
            name = "ask_budget=%g" % ask_budget
            threshold = _budget_threshold(rows, ask_budget,
                                          groups=groups)
            self.named_thresholds[name] = threshold
            info = _summarise(rows, threshold, self.cost_ratio,
                              error_rate, self.answer_reliability)
            info.update({
                "kind": "ask_budget",
                "target": ask_budget,
                "feasible": info["ask_rate"] <= ask_budget + 1e-12,
                "only_always_ask": threshold == float("inf"),
                "achieved_ask_rate": info["ask_rate"],
                "achieved_selective_risk": info["selective_risk"],
                "achieved_wrong_commit_rate":
                    info["wrong_commit_rate"],
                "wrong_sets_per_100":
                    info["wrong_commits_per_100"],
                "priced_at_cost_ratio": self.cost_ratio,
                "budget_undershoot": ask_budget - info["ask_rate"],
                "loss": self.loss,
                "signal": self.signal,
                "answer_reliability": self.answer_reliability,
                **_price_label(
                    getattr(self, "prices_assumed", {})),
            })
            _add_degeneracy(info, name, "calibration")
            self.threshold_info[name] = info
        return self

    def _threshold_for(self, cost_ratio, threshold_name):
        if threshold_name is not None and cost_ratio is not None:
            raise ValueError(
                "pass either cost_ratio or threshold_name, not both")
        if threshold_name is not None:
            if threshold_name not in self.named_thresholds:
                raise RuntimeError(
                    "gate has no threshold named %r; fit it first "
                    "with ask_budget=... (names use %%g formatting, "
                    "e.g. 'ask_budget=0.1'); fitted names: %s"
                    % (threshold_name,
                       sorted(self.named_thresholds) or "none"))
            return self.named_thresholds[threshold_name]
        ratio = (self.cost_ratio if cost_ratio is None
                 else _validate_cost_ratio(cost_ratio))
        if ratio not in self.thresholds:
            raise RuntimeError(
                "gate is not fitted for cost_ratio=%s; call fit() "
                "first (thresholds come from calibration data, not "
                "test data); fitted ratios: %s"
                % (ratio, sorted(self.thresholds) or "none"))
        return self.thresholds[ratio]

    def decide(self, case, committed=None, labels=None, k=None,
               cost_ratio=None, threshold_name=None):
        """Commit the set or ask, for one case; returns SetDecision.

        case: a SetCase, or a score list with committed= / k=
        (or the gate's k) and optional labels=. The decision
        names the boundary -- weakest member vs strongest
        excluded -- and carries a clarification question for the
        ask branch.
        """
        threshold = self._threshold_for(cost_ratio, threshold_name)
        if isinstance(case, SetCase):
            if committed is not None or k is not None:
                raise ValueError(
                    "a SetCase already carries its committed set; "
                    "pass committed=/k= only with plain scores")
            prepared = _prepare_cases([case], labels=labels)[0] \
                if labels is not None else case
        else:
            prepared = _prepare_cases(
                [case], labels=labels,
                k=_validate_k(k) if k is not None else self.k,
                committed_sets=([committed]
                                if committed is not None else None))[0]
        confidence, sig = self._confidence(prepared)
        return SetDecision(
            action="commit" if confidence >= threshold else "ask",
            committed=prepared.committed,
            confidence=confidence,
            threshold=threshold,
            signal=self.signal,
            loss=self.loss,
            committed_labels=prepared.committed_labels,
            weakest_member=sig["weakest_member"],
            weakest_label=sig["weakest_label"],
            strongest_excluded=sig["strongest_excluded"],
            strongest_excluded_label=sig["strongest_excluded_label"],
            question=_question(sig, prepared.labels),
            signals=sig,
            answer_reliability=self.answer_reliability,
            **_price_label(getattr(self, "prices_assumed", {})))

    def decide_many(self, cases, gold_sets=None, labels=None,
                    k=None, committed_sets=None, cost_ratio=None,
                    threshold_name=None):
        """Commit or ask for each case; returns SetDecisions."""
        threshold = self._threshold_for(cost_ratio, threshold_name)
        prepared = _prepare_cases(
            cases, gold_sets=gold_sets, labels=labels,
            k=_validate_k(k) if k is not None else self.k,
            committed_sets=committed_sets)
        out = []
        for case in prepared:
            confidence, sig = self._confidence(case)
            out.append(SetDecision(
                action=("commit" if confidence >= threshold
                        else "ask"),
                committed=case.committed,
                confidence=confidence,
                threshold=threshold,
                signal=self.signal,
                loss=self.loss,
                committed_labels=case.committed_labels,
                weakest_member=sig["weakest_member"],
                weakest_label=sig["weakest_label"],
                strongest_excluded=sig["strongest_excluded"],
                strongest_excluded_label=(
                    sig["strongest_excluded_label"]),
                question=_question(sig, case.labels),
                signals=sig,
                answer_reliability=self.answer_reliability,
                **_price_label(
                    getattr(self, "prices_assumed", {}))))
        return out

    def flag(self, case, committed=None, labels=None, k=None,
             cost_ratio=None, threshold_name=None):
        """Flag-only: would this set ask? Change nothing.

        Same fitted threshold as decide(), returned as a flag
        dict for logging/review pipelines. The flag means "below
        the calibrated cut", nothing more; it is not a
        wrong-set probability.
        """
        decision = self.decide(
            case, committed=committed, labels=labels, k=k,
            cost_ratio=cost_ratio, threshold_name=threshold_name)
        return {
            "flag": decision.action == "ask",
            "confidence": decision.confidence,
            "threshold": decision.threshold,
            "committed": decision.committed,
            "committed_labels": decision.committed_labels,
            "weakest_member": decision.weakest_member,
            "weakest_label": decision.weakest_label,
            "strongest_excluded": decision.strongest_excluded,
            "strongest_excluded_label":
                decision.strongest_excluded_label,
            "question": decision.question,
            "signal": self.signal,
            "loss": self.loss,
            "flag_basis": "below the fitted set-gate threshold "
                          "(flag only; no action taken)",
            "answer_reliability": self.answer_reliability,
            **_price_label(getattr(self, "prices_assumed", {})),
        }


def _random_deltas(rows, threshold, cost_ratio, answer_reliability):
    """Per-case gate loss minus expected random-gate loss.

    The random gate asks independently at the gate's achieved
    ask rate on these cases, so it dodges wrong sets only in
    proportion to how often it asks. The achieved rate is
    treated as fixed in the bootstrap interval.
    """
    ask = _ask_loss(cost_ratio, answer_reliability)
    ask_rate = sum(1 for conf, _ in rows
                   if conf < threshold) / len(rows)
    out = []
    for conf, correct in rows:
        gate_loss = ask if conf < threshold else (
            0.0 if correct else cost_ratio)
        random_loss = ask_rate * ask + (1 - ask_rate) * (
            0.0 if correct else cost_ratio)
        out.append(gate_loss - random_loss)
    return out


def evaluate_setvalued(gate, cases, gold_sets=None, labels=None,
                       k=None, committed_sets=None,
                       cost_ratios=None, threshold_names=None,
                       groups=None, n_boot=1000, seed=0,
                       answer_reliability=None,
                       reliability_sensitivity=(1.0, 0.9, 0.8)):
    """Evaluate a fitted SetGate on held-out set cases.

    Primary estimand per door:
        delta_L = expected loss with the gate
                  - expected loss always committing the set,
    threshold frozen from calibration, wrong set priced at the
    door's cost_ratio under the gate's loss mode. Negative is
    good. Also delta_L_vs_random against a random gate asking
    at the same achieved rate (the negative control: a signal
    carrying no information should not beat it), both with
    bootstrap percentile CIs (threshold and achieved ask rate
    held fixed; groups= resamples whole groups, defaulting to
    the cases' own groups when they carry them).

    Every row: threshold, gate/always-commit/always-ask/random
    losses, delta_L + CI, delta_L_vs_random + CI, ask_rate,
    asks_per_100, coverage, selective_risk (wrong sets among
    committed), wrong_sets_per_100 (wrong sets committed per
    100 cases; wrong_commits_per_100 is the same number under
    the single-candidate name), degeneracy flags. Top level:
    n / n_unknown_excluded / n_known_wrong, always-commit
    wrong-set rate, signal AUROC vs wrong-set outcome, mean
    set/gold sizes, and -- over cases with a recorded gold set
    -- mean missing gold members, mean false members and the
    exact-set rate under always-commit, so the binary loss can
    be read against how wrong the sets actually are.
    reliability_sensitivity re-prices the primary door at the
    stated answer reliabilities (point estimates), as in
    evaluate(); () or None disables.
    """
    prepared = _prepare_cases(
        cases, gold_sets=gold_sets, labels=labels,
        k=_validate_k(k) if k is not None else gate.k,
        committed_sets=committed_sets, groups=groups)
    n_boot = _validate_n_boot(n_boot)
    if cost_ratios is None:
        cost_ratios = sorted(gate.thresholds)
    ratios = [_validate_cost_ratio(r, "cost_ratios entry")
              for r in (cost_ratios or [])]
    if not ratios and not threshold_names:
        if not gate.thresholds and not gate.named_thresholds:
            raise RuntimeError("gate is not fitted; call fit() on "
                               "calibration data first")
        raise ValueError("pass at least one cost ratio or "
                         "threshold name to evaluate")
    reliability = (gate.answer_reliability
                   if answer_reliability is None
                   else _validate_reliability(answer_reliability))
    all_rows = [gate._row(case) for case in prepared]
    rows = _known_rows(all_rows, "test cases")
    if groups is None and any(c.group is not None
                              for c in prepared):
        groups = [c.group for c in prepared]
    if groups is not None:
        groups = [g for g, (_, correct) in zip(groups, all_rows)
                  if correct is not None]
    error_rate = sum(1 for _, c in rows if not c) / len(rows)
    n_groups = len(set(groups)) if groups is not None else None
    single_group_fallback = groups is not None and n_groups < 2

    jobs = []  # (summary, threshold, ratio)
    results = {}
    for ratio in ratios:
        if ratio not in gate.thresholds:
            raise RuntimeError(
                "gate is not fitted for cost_ratio=%s; fit it on "
                "calibration data with that ratio in the grid; "
                "fitted ratios: %s"
                % (ratio, sorted(gate.thresholds) or "none"))
        threshold = gate.thresholds[ratio]
        summary = _summarise(rows, threshold, ratio, error_rate,
                             reliability)
        _add_degeneracy(summary, "cost ratio %g" % ratio, "test")
        jobs.append((summary, threshold, ratio))
        results[ratio] = summary
    by_threshold = {}
    for name in threshold_names or []:
        if name not in gate.named_thresholds:
            raise RuntimeError(
                "gate has no threshold named %r; fit it first; "
                "fitted names: %s"
                % (name, sorted(gate.named_thresholds) or "none"))
        threshold = gate.named_thresholds[name]
        summary = _summarise(rows, threshold, gate.cost_ratio,
                             error_rate, reliability)
        _add_degeneracy(summary, name, "test")
        summary["priced_at_cost_ratio"] = gate.cost_ratio
        info = gate.threshold_info.get(name, {})
        summary["target_kind"] = info.get("kind")
        summary["target"] = info.get("target")
        jobs.append((summary, threshold, gate.cost_ratio))
        by_threshold[name] = summary

    cis = _bootstrap_deltas(rows, jobs, groups, n_boot, seed,
                            reliability)
    for (summary, threshold, ratio), ci in zip(jobs, cis):
        summary["delta_L_ci"] = ci
        summary["wrong_sets_per_100"] = \
            summary["wrong_commits_per_100"]
        summary["wrong_set_commit_rate"] = \
            summary["wrong_commit_rate"]
        summary["delta_L_vs_random"] = (
            summary["gate_loss"] - summary["random_gate_loss"])
        if n_boot == 0:
            summary["delta_L_vs_random_ci"] = None
        else:
            deltas = _random_deltas(rows, threshold, ratio,
                                    reliability)
            sums, counts = _unit_aggregates(deltas, groups)
            summary["delta_L_vs_random_ci"] = \
                _bootstrap_mean_ci_from_units(
                    sums, counts, n_boot, seed)
        summary["loss"] = gate.loss
        summary["signal"] = gate.signal
        summary["answer_reliability"] = reliability
        summary.update(_price_label(
            getattr(gate, "prices_assumed", {})))

    sensitivity = []
    if reliability_sensitivity:
        seen = []
        for value in reliability_sensitivity:
            value = _validate_reliability(
                value, "reliability_sensitivity entry")
            if value not in seen:
                seen.append(value)
        primary = gate.thresholds.get(gate.cost_ratio)
        if primary is not None:
            for value in seen:
                row = _summarise(rows, primary, gate.cost_ratio,
                                 error_rate, value)
                sensitivity.append({
                    "answer_reliability": value,
                    "cost_ratio": gate.cost_ratio,
                    "threshold": primary,
                    "delta_L": row["delta_L"],
                    "gate_loss": row["gate_loss"],
                    "always_commit_loss":
                        row["always_commit_loss"],
                    "ask_rate": row["ask_rate"],
                    "asks_per_100": row["asks_per_100"],
                    "wrong_sets_per_100":
                        row["wrong_commits_per_100"],
                    **_price_label(
                        getattr(gate, "prices_assumed", {})),
                })

    recorded = [c for c in prepared if isinstance(c.gold, tuple)]
    diagnostics = {
        "mean_set_size": (sum(len(set(c.committed))
                              for c in prepared) / len(prepared)),
        "mean_gold_size": (sum(len(set(c.gold)) for c in recorded)
                           / len(recorded) if recorded else None),
        "mean_missing_gold": (
            sum(len(set(c.gold) - set(c.committed))
                for c in recorded) / len(recorded)
            if recorded else None),
        "mean_false_members": (
            sum(len(set(c.committed) - set(c.gold))
                for c in recorded) / len(recorded)
            if recorded else None),
        "exact_set_rate": (
            sum(1 for c in recorded
                if set(c.committed) == set(c.gold))
            / len(recorded) if recorded else None),
        "n_recorded_gold": len(recorded),
    }
    return {
        "n": len(rows),
        "n_total": len(prepared),
        "n_unknown_excluded": len(prepared) - len(rows),
        "n_known_wrong": sum(1 for c in prepared
                             if c.gold == KNOWN_WRONG),
        "wrong_set_rate_always_commit": error_rate,
        "error_rate_always_commit": error_rate,
        "auroc": _auroc_rows(rows),
        "answer_reliability": reliability,
        "signal": gate.signal,
        "loss": gate.loss,
        "score_type": gate.score_type,
        "primary_cost_ratio": gate.cost_ratio,
        "bootstrap": {
            "n_boot": n_boot,
            "unit": ("group" if groups is not None
                     and not single_group_fallback else "case"),
            "n_groups": n_groups,
            "single_group_fallback": single_group_fallback,
        },
        "set_diagnostics": diagnostics,
        "by_cost_ratio": results,
        "by_threshold": by_threshold,
        "reliability_sensitivity": sensitivity,
        **_price_label(getattr(gate, "prices_assumed", {})),
    }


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
            raise ValueError("limit must be a non-negative integer "
                             "or None")
        out = int(as_float)
    if out < 0:
        raise ValueError("limit must be >= 0, got %d" % out)
    return out


def triage_setvalued(cases, labels=None, k=None,
                     committed_sets=None, signal="coverage",
                     score_type="logits", limit=None, share=None,
                     case_ids=None, groups=None, contexts=None):
    """Rank committed sets most-uncertain first. No gold needed.

    The set-valued partial-use mode, mirroring triage(): cases
    are SetCases or plain score lists with committed_sets= / k=;
    rows come back sorted by ascending signal confidence (the
    sets whose boundary looks weakest first), each naming the
    committed set, its weakest member, the strongest excluded
    candidate and the boundary question, plus every set signal
    so the ranking can be re-cut without recomputing. limit caps
    the rows; share (0-1) keeps the least confident share
    (ceil(share * n)); pass at most one. contexts: per-case
    reviewer payload carried on rows, never read.

    This is a ranking, not a verdict: it says where the set
    signal looks weakest, not which sets are wrong, and under
    which loss mode they would be wrong is the caller's
    declaration to make when some ranked cases get labelled.
    Whether low confidence predicts wrong sets here is unknown
    until then -- which is what the ranking is for.
    """
    _validate_set_signal(signal)
    _validate_score_type(score_type)
    limit = _validate_limit(limit)
    if share is not None:
        share = _validate_unit_interval(share, "share")
        if limit is not None:
            raise ValueError("pass limit or share, not both")
    prepared = _prepare_cases(
        cases, labels=labels, k=_validate_k(k),
        committed_sets=committed_sets, groups=groups,
        case_ids=case_ids)
    n = len(prepared)
    if contexts is not None:
        contexts = list(contexts)
        if len(contexts) != n:
            raise ValueError("contexts must align with cases "
                             "(%d vs %d)" % (len(contexts), n))
    rows = []
    for i, case in enumerate(prepared):
        sig = set_signals(case.scores, committed=case.committed,
                          labels=case.labels,
                          score_type=score_type)
        rows.append({
            "index": i,
            "case_id": case.case_id,
            "group": case.group,
            "committed": case.committed,
            "committed_labels": case.committed_labels,
            "confidence": sig[signal],
            "signal": signal,
            "score_type": score_type,
            "set_margin": sig["set_margin"],
            "weakest": sig["weakest"],
            "coverage": sig["coverage"],
            "outside_mass": sig["outside_mass"],
            "mean_member": sig["mean_member"],
            "size": sig["size"],
            "distinct_size": sig["distinct_size"],
            "weakest_member": sig["weakest_member"],
            "weakest_label": sig["weakest_label"],
            "strongest_excluded": sig["strongest_excluded"],
            "strongest_excluded_label":
                sig["strongest_excluded_label"],
            "question": _question(sig, case.labels),
            "caveat": ("set-signal rank only -- not a wrong-set "
                       "probability; unvalidated until labelled "
                       "cases show the signal predicts wrong "
                       "sets here, under a declared loss mode"),
            "scores": list(case.scores),
            "labels": (list(case.labels)
                       if case.labels is not None else None),
            "context": (contexts[i]
                        if contexts is not None else None),
        })
    rows.sort(key=lambda r: (r["confidence"], r["index"]))
    if share is not None:
        limit = math.ceil(share * n)
    if limit is not None:
        rows = rows[:limit]
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows
