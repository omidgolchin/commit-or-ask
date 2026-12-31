"""The coherent spine: one case, one decision, one queue.

The library grew door by door -- priced gate, audit, cascade,
action, inspection, queue policy -- and each door invented its
own case shape, decision record, threshold sweep and queue
ordering. The doors stay (their APIs are contracts, tests pin
them); this module is the shared spine underneath them:

- :class:`Case` -- the one case schema: ``id``, ``candidates``,
  ``scores``, ``gold``, ``group``, per-case ``error_cost`` /
  ``ask_cost``, and ``route`` (which door/pipeline produced it).
  Adapters (:func:`cases_from_rows`,
  :func:`cases_from_adapter_result`,
  :func:`cases_from_candidate_log`) fold the existing log
  shapes -- scalar audit logs, candidate logs, AdapterResult
  tuples -- into it without guessing what the source did not
  record.
- :class:`Decision` -- the one decision record every door
  returns or wraps: ``action`` in commit/ask/stop/escalate,
  ``reason``, ``price`` (what the action costs, in the caller's
  units), ``guarantee`` (named guarantee type or None -- a
  point estimate is labelled as one), and ``provenance``
  (which door, which threshold, which version). ``Gate.decide``
  returns this type; action/cascade/regression/set-valued
  doors expose ``.decision`` /
  ``as_decision()`` wrappers so one downstream consumer --
  logging, queueing, overturn tracking -- reads every door.
- :func:`threshold_sweep` / :func:`best_threshold` -- the one
  priced threshold sweep, per-case costs included. The core
  Gate's uniform-price fit is the special case
  error_cost=cost_ratio, ask_cost=1.
- :func:`calibration_race` -- the one recalibrator race
  (identity must be beaten by ``min_improvement`` or identity
  wins), delegating to the assurance implementation.
- :class:`EarnedBar` / :func:`earned_verdict` -- the one
  earned-or-abstain bar, every threshold a named parameter.
  Doors keep their own defaults (they were measured per door);
  they now state them in one vocabulary.
- :func:`review_queue` -- the one queue: expected loss avoided
  per reviewer minute, capacity in minutes and/or cases, a
  random audit slice reserved and separated. The partial,
  audit and teams queues re-point here behind their existing
  signatures.
- Persistence: :func:`gate_to_dict` / :func:`gate_from_dict`
  (also ``Gate.to_dict`` / ``Gate.from_dict``) serialise a
  fitted gate -- thresholds, calibration settings, costs,
  library version -- to plain JSON-able data, so a threshold
  fitted offline is the threshold served live. Shadow-to-live
  recipe: docs/spine.md.

Nothing here imports a door module at module level except
lazily inside functions, so ``spine`` can sit under ``gate``
without a cycle.
"""

import json
import math
import random
from dataclasses import dataclass, field

from ._core import _as_finite_float, _is_missing, _price_label
from ._core import _resolve_prices, _validate_price
from ._core import _validate_reliability

ACTIONS = ("commit", "ask", "stop", "escalate")
DECISION_ACTIONS = ACTIONS

# Gold sentinel, same string the gate uses: top candidate known
# wrong, correct candidate not recorded.
KNOWN_WRONG = "wrong"


def _validate_action(action):
    if action not in ACTIONS:
        raise ValueError("action must be one of %s, got %r"
                         % (ACTIONS, action))
    return action


# ---------------------------------------------------------------- case

@dataclass
class Case:
    """One case in the one schema every door can read.

    candidates/scores align by position; gold is a candidate
    index, a candidate label (normalised to its index), None
    (unknown -- never counted wrong), or "wrong" (top candidate
    known wrong). error_cost/ask_cost are per-case prices in
    the caller's units; None means "use the door's price".
    route names the pipeline/door that produced the case.
    metadata carries source fields the schema does not name,
    verbatim, so folding a log into Case loses nothing.
    """

    id: object = None
    candidates: tuple = ()
    scores: tuple = ()
    gold: object = None
    group: object = None
    error_cost: object = None
    ask_cost: object = None
    route: object = None  # incumbent logged route, not a recommendation
    score_type: object = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.candidates = tuple(self.candidates or ())
        scores = []
        for score in self.scores or ():
            scores.append(_as_finite_float(score, "score"))
        self.scores = tuple(scores)
        if self.candidates and len(self.candidates) != len(self.scores):
            raise ValueError(
                "candidates and scores must align (%d candidates, "
                "%d scores)" % (len(self.candidates),
                                len(self.scores)))
        if self.error_cost is not None:
            self.error_cost = _validate_price(self.error_cost,
                                              "error_cost")
        if self.ask_cost is not None:
            self.ask_cost = _validate_price(self.ask_cost,
                                            "ask_cost")
        self.metadata = dict(self.metadata or {})
        self.gold = self._normalise_gold(self.gold)

    def _normalise_gold(self, gold):
        if _is_missing(gold):
            return None
        if isinstance(gold, str) and gold in (KNOWN_WRONG, "!wrong"):
            return KNOWN_WRONG
        if isinstance(gold, bool):
            raise ValueError("gold must be an index, a candidate "
                             "label, None or 'wrong', got %r"
                             % (gold,))
        if isinstance(gold, int) or (
                isinstance(gold, float) and gold == int(gold)):
            index = int(gold)
            if index < 0 or (self.scores
                             and index >= len(self.scores)):
                raise ValueError(
                    "gold index %d out of range for %d candidates"
                    % (index, len(self.scores)))
            return index
        if self.candidates and gold in self.candidates:
            return self.candidates.index(gold)
        if self.candidates:
            # Gold absent from a truncated candidate list: top
            # pick is known wrong, label kept in metadata --
            # the adapters' truncation rule, stated not silent.
            self.metadata.setdefault("gold_label_absent", gold)
            return KNOWN_WRONG
        raise ValueError(
            "gold %r is neither a candidate index nor one of "
            "the candidates %r" % (gold, self.candidates))

    @property
    def choice(self):
        """Index of the top-scoring candidate (earliest on ties)."""
        if not self.scores:
            return None
        return max(range(len(self.scores)),
                   key=lambda i: self.scores[i])

    @property
    def label(self):
        choice = self.choice
        if choice is None or not self.candidates:
            return None
        return self.candidates[choice]

    @property
    def correct(self):
        """True/False for known gold, None for unknown."""
        if self.gold is None or self.choice is None:
            return None
        if self.gold == KNOWN_WRONG:
            return False
        return self.choice == self.gold

    @property
    def cost_ratio(self):
        """error_cost / ask_cost, or None if either is unpriced."""
        if self.error_cost is None or not self.ask_cost:
            return None
        return self.error_cost / self.ask_cost

    def to_dict(self):
        return {
            "id": self.id,
            "candidates": list(self.candidates),
            "scores": list(self.scores),
            "gold": self.gold,
            "group": self.group,
            "error_cost": self.error_cost,
            "ask_cost": self.ask_cost,
            "route": self.route,
            "score_type": self.score_type,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            id=data.get("id"),
            candidates=tuple(data.get("candidates") or ()),
            scores=tuple(data.get("scores") or ()),
            gold=data.get("gold"),
            group=data.get("group"),
            error_cost=data.get("error_cost"),
            ask_cost=data.get("ask_cost"),
            route=data.get("route"),
            score_type=data.get("score_type"),
            metadata=dict(data.get("metadata") or {}),
        )


def _first(row, keys):
    for key in keys:
        if key in row and not _is_missing(row[key]):
            return row[key]
    return None


def _parse_correct(value):
    """Correctness vocabulary, validated: bool, 0/1, or a
    named string. Anything else is an error, never a guess."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ("1", "true", "yes", "correct"):
            return True
        if word in ("0", "false", "no", "wrong", "incorrect"):
            return False
    raise ValueError("correct must be bool, 0/1, or "
                     "true/false/yes/no/correct/wrong, got %r"
                     % (value,))


def case_from_row(row, route=None):
    """One log row (dict) -> Case, across the existing shapes.

    Recognised, in order: candidate/score lists
    (``candidates``+``scores`` or ``labels``+``scores``);
    a scalar audit row (``score`` + ``correct``: folded to a
    two-candidate case whose top score is the logged
    confidence, gold from correctness -- the candidate set the
    source threw away is not invented, metadata says so);
    a top-k row (``topk``/``candidates`` list of
    {label, score} dicts or pairs).
    Unknown fields land in metadata verbatim.
    """
    if isinstance(row, Case):
        return row
    if not isinstance(row, dict):
        raise ValueError("case row must be a dict or Case, got %r"
                         % (row,))
    known = {"id", "case_id", "candidates", "labels", "scores",
             "gold", "correct", "group", "error_cost",
             "ask_cost", "route", "score", "topk", "confidence",
             "score_type"}
    metadata = {k: v for k, v in row.items() if k not in known}
    case_id = _first(row, ("id", "case_id"))
    group = row.get("group")
    error_cost = row.get("error_cost")
    ask_cost = row.get("ask_cost")
    route = route if route is not None else row.get("route")
    gold = row.get("gold")
    score_type = row.get("score_type")

    candidates = _first(row, ("candidates", "labels"))
    scores = row.get("scores")
    topk = row.get("topk")
    if topk is not None and scores is None:
        cand, sc = [], []
        for entry in topk:
            if isinstance(entry, dict):
                cand.append(_first(entry, ("label", "candidate",
                                           "name")))
                sc.append(_first(entry, ("score", "confidence",
                                         "prob")))
            else:
                label, score = entry
                cand.append(label)
                sc.append(score)
        candidates, scores = cand, sc
    if scores is not None:
        if candidates is None:
            candidates = list(range(len(scores)))
        if gold is None and row.get("correct") is not None:
            correct = _parse_correct(row["correct"])
            top = max(range(len(scores)),
                      key=lambda i: scores[i])
            gold = top if correct else KNOWN_WRONG
        for unused in ("score", "confidence", "topk"):
            if row.get(unused) is not None:
                metadata.setdefault(unused, row[unused])
        return Case(id=case_id, candidates=tuple(candidates),
                    scores=tuple(scores), gold=gold, group=group,
                    error_cost=error_cost, ask_cost=ask_cost,
                    route=route, score_type=score_type,
                    metadata=metadata)

    score = _first(row, ("score", "confidence"))
    if score is not None:
        score = _as_finite_float(score, "score")
        if score < 0.0:
            raise ValueError("scalar score %r is negative; "
                             "expected [0, 1] or [0, 100]"
                             % (score,))
        if score > 1.0:  # 0-100 verbalised scale, as audit reads
            if score > 100.0:
                raise ValueError("scalar score %r is neither "
                                 "[0, 1] nor [0, 100]" % (score,))
            score = score / 100.0
            metadata["score_scale"] = "0-100 normalised to [0, 1]"
        correct = row.get("correct")
        if gold is None and correct is not None:
            gold = 0 if _parse_correct(correct) else KNOWN_WRONG
        metadata["scalar_log"] = (
            "candidate set not recorded by source; folded to "
            "top-vs-rest, margin is not recoverable")
        return Case(id=case_id, candidates=("top", "rest"),
                    scores=(score, 1.0 - score), gold=gold,
                    group=group, error_cost=error_cost,
                    ask_cost=ask_cost, route=route,
                    metadata=metadata)
    raise ValueError(
        "case row needs scores (+candidates/labels), topk, or a "
        "scalar score; got keys %s" % sorted(row))


def cases_from_rows(rows, route=None):
    """Existing log rows -> list[Case] (see case_from_row)."""
    return [case_from_row(row, route=route) for row in rows]


def cases_from_adapter_result(result, route=None):
    """AdapterResult (cases, gold, labels, groups, .case_ids)
    -> list[Case]. Per-case labels or one shared label list."""
    cases, gold, labels, groups = result
    case_ids = getattr(result, "case_ids", [None] * len(cases))
    out = []
    for i, scores in enumerate(cases):
        if labels is None:
            cand = tuple(range(len(scores)))
        elif labels and isinstance(labels[0], (list, tuple)):
            cand = tuple(labels[i]) if labels[i] else tuple(
                range(len(scores)))
        else:
            cand = tuple(labels)
        out.append(Case(
            id=case_ids[i] if i < len(case_ids) else None,
            candidates=cand, scores=tuple(scores),
            gold=gold[i] if gold is not None else None,
            group=groups[i] if groups is not None else None,
            route=route))
    return out


def cases_from_candidate_log(source, route=None):
    """Candidate-log rows/path (teams schema) -> list[Case].
    Per-case error/ask costs, route and score_type are
    preserved when present on dict rows (the teams reader
    itself drops them; paths therefore cannot carry them)."""
    from .teams import from_candidate_log
    parsed = from_candidate_log(source)
    extras = {}
    if isinstance(source, (list, tuple)):
        for row in source:
            if isinstance(row, dict):
                extras.setdefault(row.get("case_id"), row)
    out = []
    for i, scores in enumerate(parsed["cases"]):
        extra = extras.get(parsed["case_ids"][i], {})
        out.append(Case(
            id=parsed["case_ids"][i],
            candidates=tuple(parsed["labels"][i]),
            scores=tuple(scores),
            gold=parsed["gold"][i],
            group=parsed["groups"][i],
            error_cost=extra.get("error_cost"),
            ask_cost=extra.get("ask_cost"),
            route=route if route is not None
            else extra.get("route"),
            score_type=extra.get("score_type")))
    return out


def cases_to_arrays(cases):
    """list[Case] -> (score lists, gold, labels, groups, ids),
    the tuple shape the existing doors already accept."""
    cases = [case_from_row(c) for c in cases]
    return ([list(c.scores) for c in cases],
            [c.gold for c in cases],
            [list(c.candidates) for c in cases],
            [c.group for c in cases],
            [c.id for c in cases])


# ------------------------------------------------------------ decision

@dataclass
class Decision:
    """The one decision record every door returns or wraps.

    action: commit / ask / stop / escalate.
    choice/confidence/threshold/label: the gate fields, kept
    first so existing positional construction and attribute
    reads are unchanged.
    reason: why, in words a log reader can act on.
    price: what taking this action costs, in the caller's
    units (ask price for ask, expected error price for commit
    when known, None when the door does not price it -- never
    invented).
    guarantee: named guarantee type ("point_estimate",
    "learn_then_test", "conformal_risk_control", ...) or None.
    provenance: dict naming door, threshold basis, version.
    case_id: joins the decision back to its Case.
    """

    action: str
    choice: object = None
    confidence: object = None
    threshold: object = None
    label: object = None
    reason: object = None
    price: object = None
    guarantee: object = None
    provenance: dict = field(default_factory=dict)
    case_id: object = None
    route: object = None      # commit/review/defer/stop/abstain
    signal: object = None     # what confidence means + direction
    group: object = None
    question: object = None
    caveat: object = None
    expected_losses: object = None
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        _validate_action(self.action)
        if self.provenance is None:
            self.provenance = {}
        if self.detail is None:
            self.detail = {}
        if self.route is None:
            self.route = {"commit": "commit", "ask": "review",
                          "stop": "stop",
                          "escalate": "defer"}[self.action]

    @property
    def auto_commit(self):
        return self.action == "commit"

    def to_dict(self):
        return {
            "action": self.action,
            "choice": self.choice,
            "confidence": self.confidence,
            "threshold": self.threshold,
            "label": self.label,
            "reason": self.reason,
            "price": self.price,
            "guarantee": self.guarantee,
            "provenance": dict(self.provenance),
            "case_id": self.case_id,
            "route": self.route,
            "signal": self.signal,
            "group": self.group,
            "question": self.question,
            "caveat": self.caveat,
            "expected_losses": self.expected_losses,
            "detail": dict(self.detail),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: data.get(k) for k in (
            "action", "choice", "confidence", "threshold",
            "label", "reason", "price", "guarantee",
            "provenance", "case_id", "route", "signal",
            "group", "question", "caveat", "expected_losses",
            "detail")})


def as_decision(action, *, choice=None, confidence=None,
                threshold=None, label=None, reason=None,
                price=None, guarantee=None, door=None,
                case_id=None, signal=None, group=None,
                question=None, caveat=None,
                expected_losses=None, detail=None,
                **provenance):
    """Wrap a door's native result fields in the one Decision."""
    prov = dict(provenance)
    if door is not None:
        prov.setdefault("door", door)
    return Decision(action=action, choice=choice,
                    confidence=confidence, threshold=threshold,
                    label=label, reason=reason, price=price,
                    guarantee=guarantee, provenance=prov,
                    case_id=case_id, signal=signal, group=group,
                    question=question, caveat=caveat,
                    expected_losses=expected_losses,
                    detail=detail or {})


# ------------------------------------------------- threshold sweep

def _priced_rows(confidences, correct, error_costs, ask_costs,
                 illustrative_prices=False,
                 door="threshold_sweep",
                 answer_reliability=None):
    """(rows, assumed, reliability): no silent prices -- a
    missing error_costs/ask_costs (None, or None entries on
    known-gold rows) and a missing answer_reliability must
    be declared or illustrative (old defaults error 20 /
    ask 1 / reliability 1.0, recorded in assumed)."""
    confidences = list(confidences)
    correct = list(correct)
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("confidences and correct must be "
                         "non-empty and aligned")
    known = [ok is not None for ok in correct]

    def missing(costs):
        if costs is None:
            return any(known)
        if isinstance(costs, (int, float)):
            return False
        costs = list(costs)
        if len(costs) != len(confidences):
            raise ValueError("costs must align with confidences")
        return any(c is None and k
                   for c, k in zip(costs, known))

    if answer_reliability is not None:
        answer_reliability = _validate_reliability(
            answer_reliability)
    specs = {}
    if missing(error_costs):
        specs["error_costs"] = (None, 20.0)
    if missing(ask_costs):
        specs["ask_costs"] = (None, 1.0)
    if answer_reliability is None:
        specs["answer_reliability"] = (None, 1.0)
    values, assumed = _resolve_prices(
        specs, illustrative_prices=illustrative_prices, door=door)
    reliability = (values["answer_reliability"]
                   if answer_reliability is None
                   else answer_reliability)

    def expand(costs, name, default):
        if costs is None:
            return [default] * len(confidences)
        if isinstance(costs, (int, float)):
            return [_validate_price(costs, name)] * len(confidences)
        costs = list(costs)
        if len(costs) != len(confidences):
            raise ValueError("%s must align with confidences"
                             % name)
        return [default if c is None
                else _validate_price(c, name) for c in costs]
    errors = expand(error_costs, "error_costs", 20.0)
    asks = expand(ask_costs, "ask_costs", 1.0)
    rows = []
    for conf, ok, err, ask in zip(confidences, correct,
                                  errors, asks):
        if ok is None:
            continue  # unknown gold never prices a threshold
        if not isinstance(ok, bool):
            raise ValueError("correct entries must be bool or "
                             "None, got %r" % (ok,))
        rows.append((_as_finite_float(conf, "confidence"),
                     ok, err, ask))
    if not rows:
        raise ValueError("no cases with known gold")
    return rows, assumed, reliability


def threshold_sweep(confidences, correct, error_costs=None,
                    ask_costs=None, answer_reliability=None,
                    illustrative_prices=False,
                    _door="threshold_sweep"):
    """The one priced threshold sweep, per-case costs included.

    Ask below the threshold, commit at/above it. Ask loss per
    case: ask_cost + (1 - answer_reliability) * error_cost
    (unresolved-wrong model, docs/reliability.md). Commit
    loss: error_cost when wrong, else 0. Returns one dict per
    candidate threshold (every distinct confidence, plus inf =
    always ask), ascending: threshold, ask_rate, loss (mean
    per case), wrong_commit_rate, selective_risk.

    Breaking (no silent prices): error_costs/ask_costs and
    answer_reliability must be declared (scalar or per-case;
    None entries on known-gold rows count as undeclared), or
    pass illustrative_prices=True for the old error=20 /
    ask=1 / answer_reliability=1.0, labelled
    illustrative_prices/prices_assumed on every row. Every
    row echoes answer_reliability.
    """
    rows, assumed, reliability = _priced_rows(
        confidences, correct, error_costs, ask_costs,
        illustrative_prices=illustrative_prices, door=_door,
        answer_reliability=answer_reliability)
    rows.sort(key=lambda r: r[0])
    n = len(rows)
    total_wrong_cost = sum(err for _, ok, err, _ in rows
                           if not ok)
    # Sweep ascending: prefix = asked, suffix = committed.
    asked = 0
    asked_loss = 0.0
    committed_wrong = sum(1 for _, ok, _, _ in rows if not ok)
    committed_wrong_cost = total_wrong_cost
    out = [{
        **_price_label(assumed),
        "answer_reliability": reliability,
        # Below-minimum candidate: always commit. Ties go to
        # fewer asks, so this wins equal-loss ties.
        "threshold": rows[0][0] - 1e-9,
        "ask_rate": 0.0,
        "loss": committed_wrong_cost / n,
        "wrong_commit_rate": committed_wrong / n,
        "selective_risk": committed_wrong / n,
    }]
    i = 0
    while i < n:
        conf = rows[i][0]
        committed = n - asked
        out.append({
            **_price_label(assumed),
            "answer_reliability": reliability,
            "threshold": conf,
            "ask_rate": asked / n,
            "loss": (asked_loss + committed_wrong_cost) / n,
            "wrong_commit_rate": committed_wrong / n,
            "selective_risk": (committed_wrong / committed
                               if committed else None),
        })
        while i < n and rows[i][0] == conf:
            _, ok, err, ask = rows[i]
            asked += 1
            asked_loss += ask + (1.0 - reliability) * err
            if not ok:
                committed_wrong -= 1
                committed_wrong_cost -= err
            i += 1
    out.append({
        **_price_label(assumed),
        "answer_reliability": reliability,
        "threshold": float("inf"),
        "ask_rate": 1.0,
        "loss": asked_loss / n,
        "wrong_commit_rate": 0.0,
        "selective_risk": None,
    })
    return out


def best_threshold(confidences, correct, error_costs=None,
                   ask_costs=None, answer_reliability=None,
                   illustrative_prices=False):
    """Loss-minimising threshold from threshold_sweep.

    Ties go to the smallest threshold (fewest asks at equal
    loss), matching the core Gate's priced door. Breaking
    (no silent prices): as threshold_sweep -- declare
    error_costs/ask_costs and answer_reliability or pass
    illustrative_prices=True for the old error=20 / ask=1 /
    answer_reliability=1.0, labelled on the result, which
    echoes answer_reliability.
    """
    sweep = threshold_sweep(
        confidences, correct, error_costs, ask_costs,
        answer_reliability,
        illustrative_prices=illustrative_prices,
        _door="best_threshold")
    best = sweep[0]
    scale = max(abs(r["loss"]) for r in sweep) or 1.0
    for row in sweep[1:]:
        if row["loss"] < best["loss"] - 1e-12 * scale:
            best = row
    return best


def calibration_race(probs, gold, methods=None, n_folds=5,
                     seed=0, min_improvement=1e-4):
    """The one recalibrator race: identity/Platt/beta/isotonic
    by cross-validated log-loss; a challenger must beat
    identity by more than ``min_improvement`` or identity is
    chosen and reported (do-no-harm). Delegates to the
    assurance implementation so there is one race, not five.
    """
    from .assurance import recalibrate
    if methods is None:
        return recalibrate(probs, gold, n_folds=n_folds,
                           seed=seed,
                           min_improvement=min_improvement)
    return recalibrate(probs, gold, methods=methods,
                       n_folds=n_folds, seed=seed,
                       min_improvement=min_improvement)


# ------------------------------------------------------- earned bar

@dataclass
class EarnedBar:
    """One earned-or-abstain bar, every knob named.

    statistic_name/min_statistic: the measured quantity and
    the floor it must reach (AUROC >= 0.55, Spearman >= 0.10).
    min_each: minimum known cases on each side (correct and
    wrong) before the statistic means anything.
    max_ece: optional calibration ceiling (sigma validity).
    Doors keep their measured defaults; they state them here
    so "earned" means the same sentence everywhere.
    """

    statistic_name: str = "auroc"
    min_statistic: float = 0.55
    min_each: int = 30
    max_ece: object = None

    def verdict(self, statistic, n_correct=None, n_wrong=None,
                ece=None):
        return earned_verdict(statistic, bar=self,
                              n_correct=n_correct,
                              n_wrong=n_wrong, ece=ece)


def earned_verdict(statistic, bar=None, n_correct=None,
                   n_wrong=None, ece=None):
    """Earned or abstain, with the reason named.

    Returns dict: verdict ("earned"/"abstain"), statistic,
    bar (the named parameters), reasons (every failed leg).
    A missing statistic abstains; it never defaults earned.
    """
    bar = bar or EarnedBar()
    if not math.isfinite(bar.min_statistic) or bar.min_each < 0:
        raise ValueError("EarnedBar parameters must be finite "
                         "with min_each >= 0")
    reasons = []
    if statistic is None or (isinstance(statistic, float)
                             and not math.isfinite(statistic)):
        reasons.append("%s not measurable on known gold"
                       % bar.statistic_name)
        statistic = None
    elif statistic < bar.min_statistic:
        reasons.append("%s %.3f below min_statistic %.3f"
                       % (bar.statistic_name, statistic,
                          bar.min_statistic))
    if n_correct is not None and n_correct < bar.min_each:
        reasons.append("only %d correct known cases "
                       "(min_each=%d)" % (n_correct, bar.min_each))
    if n_wrong is not None and n_wrong < bar.min_each:
        reasons.append("only %d wrong known cases "
                       "(min_each=%d)" % (n_wrong, bar.min_each))
    if bar.max_ece is not None:
        if ece is None:
            reasons.append("ece not measurable "
                           "(max_ece=%.3f)" % bar.max_ece)
        elif ece > bar.max_ece:
            reasons.append("ece %.3f above max_ece %.3f"
                           % (ece, bar.max_ece))
    return {
        "verdict": "abstain" if reasons else "earned",
        "statistic_name": bar.statistic_name,
        "statistic": statistic,
        "bar": {"min_statistic": bar.min_statistic,
                "min_each": bar.min_each,
                "max_ece": bar.max_ece},
        "reasons": reasons,
    }


# ------------------------------------------------------------- queue

def review_queue(rows, capacity_minutes=None, capacity_cases=None,
                 audit_share=0.1, seed=0, review_reliability=None,
                 default_minutes=None,
                 return_unused_audit=True,
                 illustrative_prices=False):
    """The one queue: expected loss avoided per reviewer minute.

    rows: dicts (or Cases) carrying expected_loss, or
    p_error + error_cost, plus ask_cost (or a door's own
    ask_loss, which prices the ask exactly and needs no
    ask_cost), review_minutes, id/case_id, kind. Capacity
    binds in minutes and/or cases, whichever hits first.
    ``audit_share`` of capacity is reserved for a random
    audit slice, selected separately and labelled
    kind="audit", so auditing only flagged cases never
    masquerades as population evidence.

    Breaking (no silent prices): review_reliability defaults
    to None and must be declared when any row lacks ask_loss
    (its avoided loss is review_reliability x expected_loss
    - ask_cost); when every row carries ask_loss the ask is
    already priced exactly, so review_reliability is not
    required -- omitted, it echoes as None (unused, stated in
    review_reliability_basis) and is never filled or labelled
    assumed. A row missing ask_cost (without ask_loss) or
    review_minutes raises too. Pass default_minutes= to
    declare the minutes fill for unrecorded rows (stated per
    row), or illustrative_prices=True for the old fills
    ask_cost=0 / review_minutes=1 / review_reliability=1.0
    (the reliability fill only where a row actually needs
    it), labelled illustrative_prices/prices_assumed in the
    result and on every queue row.

    Returns dict: queue (rows in work order, each with
    expected_loss_avoided, loss_per_minute, kind), selected
    ids, minutes/cases used, capacity, unselected count,
    review_reliability, review_reliability_basis,
    illustrative_prices, prices_assumed.
    Deterministic given seed.
    """
    if review_reliability is not None:
        review_reliability = _validate_reliability(
            review_reliability, "review_reliability")
    if not 0.0 <= audit_share <= 1.0:
        raise ValueError("audit_share must be in [0, 1]")
    if capacity_minutes is not None:
        capacity_minutes = _validate_price(capacity_minutes,
                                           "capacity_minutes")
    if capacity_cases is not None:
        if int(capacity_cases) != capacity_cases \
                or capacity_cases < 0:
            raise ValueError("capacity_cases must be a "
                             "non-negative integer")
        capacity_cases = int(capacity_cases)
    if default_minutes is not None:
        default_minutes = _as_finite_float(default_minutes,
                                           "default_minutes")
        if default_minutes <= 0:
            raise ValueError("default_minutes must be > 0")
    raw = []
    for i, row in enumerate(rows):
        if isinstance(row, Case):
            case = row
            row = dict(case.metadata, id=case.id,
                       error_cost=case.error_cost,
                       ask_cost=case.ask_cost)
            if "expected_loss" not in row \
                    and "p_error" not in row:
                if case.score_type == "probabilities" \
                        and case.scores:
                    total = sum(max(v, 0.0)
                                for v in case.scores)
                    if total > 0:
                        row["p_error"] = 1.0 - max(
                            case.scores) / total
                        row["p_error_basis"] = (
                            "1 - top1 probability "
                            "(uncalibrated proxy)")
                # else: error below names what is missing
        if not isinstance(row, dict):
            raise ValueError("queue rows must be dicts or Cases")
        expected = row.get("expected_loss")
        if expected is None:
            p_error = _first(row, ("p_error", "p_wrong"))
            error_cost = row.get("error_cost")
            if p_error is None or error_cost is None:
                raise ValueError(
                    "rows[%d] needs expected_loss or "
                    "p_error + error_cost" % i)
            p_error = _as_finite_float(p_error, "p_error")
            if not 0.0 <= p_error <= 1.0:
                raise ValueError("p_error must be in [0, 1]")
            expected = p_error * _validate_price(error_cost,
                                                 "error_cost")
        expected = _validate_price(expected, "expected_loss")
        raw.append({
            "index": i, "row": row, "expected_loss": expected,
            "ask_cost": row.get("ask_cost"),
            "ask_loss": row.get("ask_loss"),
            "minutes": _first(row, ("review_minutes",
                                    "minutes")),
        })
    specs = {}
    # review_reliability prices only rows without ask_loss;
    # when every row carries ask_loss it is unused, so an
    # omitted reliability echoes None instead of raising or
    # being filled/labelled assumed.
    reliability_needed = any(entry["ask_loss"] is None
                             for entry in raw)
    if review_reliability is None and reliability_needed:
        specs["review_reliability"] = (None, 1.0)
    if any(entry["ask_cost"] is None
           and entry["ask_loss"] is None for entry in raw):
        specs["ask_cost"] = (None, 0.0)
    if default_minutes is None and any(
            entry["minutes"] is None for entry in raw):
        specs["review_minutes"] = (None, 1.0)
    values, assumed = _resolve_prices(
        specs, illustrative_prices=illustrative_prices,
        door="priced_queue")
    reliability = (review_reliability
                   if review_reliability is not None
                   else values.get("review_reliability"))
    if not reliability_needed:
        reliability_basis = (
            "unused: every row carries ask_loss, which prices "
            "the ask exactly"
            + ("" if review_reliability is None
               else "; declared review_reliability echoed "
                    "but not used"))
    elif "review_reliability" in assumed:
        reliability_basis = "illustrative (assumed)"
    else:
        reliability_basis = "declared"
    prepared = []
    for entry in raw:
        i, row, expected = (entry["index"], entry["row"],
                            entry["expected_loss"])
        if entry["ask_loss"] is not None:
            # Door's own ask-loss model (e.g. audit's
            # unresolved-wrong ask_loss): avoided is exact
            # under that model, not re-derived here.
            ask_loss = _validate_price(entry["ask_loss"],
                                       "ask_loss")
            avoided = expected - ask_loss
            ask_cost = (None if entry["ask_cost"] is None
                        else _validate_price(entry["ask_cost"],
                                             "ask_cost"))
        else:
            ask_loss = None
            ask_cost = (values["ask_cost"]
                        if entry["ask_cost"] is None
                        else _validate_price(entry["ask_cost"],
                                             "ask_cost"))
            avoided = reliability * expected - ask_cost
        minutes = entry["minutes"]
        minutes_basis = "recorded"
        if minutes is None:
            if default_minutes is not None:
                minutes = default_minutes
                minutes_basis = ("default_minutes=%g"
                                 % default_minutes)
            else:
                minutes = values["review_minutes"]
                minutes_basis = ("illustrative "
                                 "review_minutes=%g (assumed, "
                                 "not recorded)" % minutes)
        minutes = _as_finite_float(minutes, "review_minutes")
        if minutes <= 0:
            raise ValueError("review_minutes must be > 0")
        prepared.append({
            "id": (_first(row, ("id", "case_id"))
                   if _first(row, ("id", "case_id")) is not None
                   else i),
            "pays": avoided > 0,
            "payload": {k: v for k, v in row.items()
                        if k not in ("expected_loss", "p_error",
                                     "p_wrong", "error_cost",
                                     "ask_cost", "ask_loss",
                                     "review_minutes", "minutes",
                                     "id", "case_id", "kind")},
            "expected_loss": expected,
            "expected_loss_avoided": avoided,
            "ask_cost": ask_cost,
            "ask_loss": ask_loss,
            "review_reliability": reliability,
            **_price_label(assumed),
            "review_minutes": minutes,
            "minutes_basis": minutes_basis,
            "loss_per_minute": avoided / minutes,
            "kind": row.get("kind", "active"),
            "_order": i,
        })
    ids = [p["id"] for p in prepared]
    if len(set(map(repr, ids))) != len(ids):
        raise ValueError("row ids must be unique; duplicates "
                         "would vanish from selection")

    def take(pool, minutes_cap, cases_cap, kind, prefix=False):
        chosen, used_minutes = [], 0.0
        for row in pool:
            if cases_cap is not None and len(chosen) >= cases_cap:
                break
            if minutes_cap is not None and \
                    used_minutes + row["review_minutes"] \
                    > minutes_cap + 1e-12:
                if prefix:
                    # Random-order prefix: skipping to smaller
                    # reviews would bias the audit slice toward
                    # short reviews.
                    break
                continue
            chosen.append(dict(row, kind=kind))
            used_minutes += row["review_minutes"]
        return chosen, used_minutes

    if capacity_minutes is None and capacity_cases is None:
        audit_share = 0.0  # share of no capacity reserves none
    audit_minutes = (capacity_minutes * audit_share
                     if capacity_minutes is not None else None)
    audit_cases = (int(capacity_cases * audit_share)
                   if capacity_cases is not None else None)
    active_minutes = (capacity_minutes - audit_minutes
                      if capacity_minutes is not None else None)
    active_cases = (capacity_cases - audit_cases
                    if capacity_cases is not None else None)

    rng = random.Random(seed)
    audit_pool = list(prepared)
    rng.shuffle(audit_pool)
    audit, audit_used = take(audit_pool, audit_minutes,
                             audit_cases, "audit", prefix=True) \
        if audit_share > 0 else ([], 0.0)
    audit_ids = {repr(r["id"]) for r in audit}
    active_pool = sorted(
        (r for r in prepared if repr(r["id"]) not in audit_ids),
        key=lambda r: (-r["loss_per_minute"], r["_order"]))
    if return_unused_audit:
        # Pooled: active may use everything audit did not.
        if capacity_minutes is not None:
            active_minutes = capacity_minutes - audit_used
        if capacity_cases is not None:
            active_cases = capacity_cases - len(audit)
    active, active_used = take(active_pool, active_minutes,
                               active_cases, "active")
    queue = active + audit
    for row in queue:
        row.pop("_order", None)
    return {
        **_price_label(assumed),
        "review_reliability": reliability,
        "review_reliability_basis": reliability_basis,
        "queue": queue,
        "selected_ids": [r["id"] for r in queue],
        "minutes_used": active_used + audit_used,
        "cases_selected": len(queue),
        "capacity_minutes": capacity_minutes,
        "capacity_cases": capacity_cases,
        "audit_share": audit_share,
        "n_audit": len(audit),
        "n_unselected": len(prepared) - len(queue),
        "ordering": "expected loss avoided per reviewer minute",
    }


# ------------------------------------------------------- persistence

def gate_to_dict(gate):
    """Fitted Gate -> plain JSON-able dict.

    Carries thresholds (priced + named), calibration settings
    (signal/score_type/reliability/top_k), costs, fit_info,
    threshold_info, warnings and the library version, so the
    threshold fitted offline is auditable as the threshold
    served live. Infinity thresholds serialise as "inf".
    The gate's illustrative_prices/prices_assumed label is
    persisted and restored, so an assumed price never becomes
    a declared one by round-tripping through JSON. That
    includes the per-case fills from the last fit
    (_per_case_prices_assumed, e.g. an illustrative ask_costs=1
    fill) and the illustrative opt-in itself
    (_illustrative_opt_in, which licenses labelled per-case
    fills in later fit/evaluate/decide calls even when no
    constructor price was assumed): both round-trip, so the
    restored gate labels exactly what the original labelled
    and permits exactly what it permitted.
    """
    from . import __version__

    def enc(value):
        if isinstance(value, float) and math.isinf(value):
            return {"__inf__": 1 if value > 0 else -1}
        if isinstance(value, float) and math.isnan(value):
            return {"__nan__": 1}
        if isinstance(value, dict):
            return {str(k): enc(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [enc(v) for v in value]
        return value

    prices_assumed = dict(
        getattr(gate, "prices_assumed", None) or {})
    per_case_assumed = dict(
        getattr(gate, "_per_case_prices_assumed", None) or {})
    illustrative_opt_in = bool(
        getattr(gate, "_illustrative_opt_in", False))
    return enc({
        "format": "commit-or-ask/gate",
        "format_version": 1,
        "library_version": __version__,
        "signal": gate.signal,
        "cost_ratio": gate.cost_ratio,
        # True when any price in force was assumed, per-case
        # fills included; the opt-in alone (nothing assumed
        # yet) is recorded separately below, not as a label.
        "illustrative_prices": bool(
            prices_assumed or per_case_assumed),
        "prices_assumed": prices_assumed,
        "per_case_prices_assumed": per_case_assumed,
        "illustrative_opt_in": illustrative_opt_in,
        "score_type": gate.score_type,
        "answer_reliability": gate.answer_reliability,
        "top_k": gate.top_k,
        "thresholds": {repr(k): v
                       for k, v in gate.thresholds.items()},
        "named_thresholds": dict(gate.named_thresholds),
        "threshold_info": gate.threshold_info,
        "fit_info": gate.fit_info,
        "warnings": gate.warnings,
    })


def gate_from_dict(data):
    """gate_to_dict output (or its JSON) -> fitted Gate.

    Refuses unknown formats; a library-version mismatch is
    recorded in fit_info, not silently served as identical.
    """
    if isinstance(data, (str, bytes)):
        data = json.loads(data)
    if not isinstance(data, dict) \
            or data.get("format") != "commit-or-ask/gate":
        raise ValueError("not a commit-or-ask gate dict "
                         "(format=%r)" % (data.get("format")
                                           if isinstance(data, dict)
                                           else type(data)))
    from . import __version__
    from .gate import Gate

    def dec(value):
        if isinstance(value, dict) and set(value) == {"__inf__"}:
            return float("inf") * value["__inf__"]
        if isinstance(value, dict) and set(value) == {"__nan__"}:
            return float("nan")
        if value == "inf":  # pre-tag blobs, thresholds only
            return float("inf")
        if value == "-inf":
            return float("-inf")
        if isinstance(value, dict):
            return {k: dec(v) for k, v in value.items()}
        if isinstance(value, list):
            return [dec(v) for v in value]
        return value

    # The opt-in is its own fact, distinct from "something was
    # assumed": a gate built illustrative_prices=True with
    # explicit prices assumed nothing yet but licenses labelled
    # per-case fills later, and a gate whose per-case fills came
    # from a fit(illustrative_prices=True) call has labels to
    # restore without that licence. Older blobs carry neither
    # key; for them an illustrative label is the best evidence
    # of the opt-in.
    if "illustrative_opt_in" in data:
        illustrative_opt_in = bool(data["illustrative_opt_in"])
    elif "_illustrative_opt_in" in data:
        illustrative_opt_in = bool(data["_illustrative_opt_in"])
    else:
        illustrative_opt_in = bool(
            data.get("illustrative_prices")
            or data.get("prices_assumed"))
    gate = Gate(signal=data["signal"],
                cost_ratio=data["cost_ratio"],
                score_type=data["score_type"],
                answer_reliability=data["answer_reliability"],
                top_k=data.get("top_k"),
                illustrative_prices=illustrative_opt_in)
    gate.thresholds = {float(k): dec(v) for k, v in
                       (data.get("thresholds") or {}).items()}
    gate.named_thresholds = {k: dec(v) for k, v in
                             (data.get("named_thresholds")
                              or {}).items()}
    gate.threshold = gate.thresholds.get(gate.cost_ratio)
    assumed = data.get("prices_assumed")
    gate.prices_assumed = dec(dict(assumed)) \
        if isinstance(assumed, dict) else {}
    per_case = data.get("per_case_prices_assumed")
    if not isinstance(per_case, dict):
        per_case = data.get("_per_case_prices_assumed")
    gate._per_case_prices_assumed = dec(dict(per_case)) \
        if isinstance(per_case, dict) else {}
    gate._illustrative_opt_in = illustrative_opt_in
    # Gate invariant: illustrative_prices tracks constructor
    # fills; per-case fills label through _assumed() merging
    # _per_case_prices_assumed, restored above.
    gate.illustrative_prices = bool(gate.prices_assumed)
    gate.threshold_info = dec(data.get("threshold_info") or {})
    gate.fit_info = dec(data.get("fit_info") or {})
    gate.warnings = dec(data.get("warnings") or [])
    if data.get("library_version") != __version__:
        gate.fit_info["loaded_from_library_version"] = \
            data.get("library_version")
    return gate


def gate_to_json(gate, **kwargs):
    return json.dumps(gate_to_dict(gate), **kwargs)


def gate_from_json(text):
    return gate_from_dict(text)


# Public alias: ``review_queue`` at package level is the partial
# door's long-standing signature; the spine queue is the priced
# capacity queue underneath it.
priced_queue = review_queue
