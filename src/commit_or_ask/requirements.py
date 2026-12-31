"""Requirements gathering: commit a typed requirement, or ask.

The workflow this prices is the front end of engineering design
-- agricultural machinery is the motivating instance (farmer /
operator / dealer / regulator needs become typed, verifiable
requirements, mapped to standards clauses, then a tradespace
candidate is selected), but nothing here is machinery-specific:

1. A classifier (or LLM, or keyword router) scores candidate
   requirement types for a stakeholder statement: functional,
   performance, safety, legal, usability, ... Committing the
   top type routes the statement to a design team, a test plan
   and a traceability chain. A wrong type is not a symmetric
   label error when safety/legal/compliance is one of the top
   two candidates: misrouting a safety need as "usability"
   loses it. Asking the stakeholder costs their time, which is
   scarce in season, but is cheap next to rework.
2. Independently of type uncertainty, the text itself can be
   defective: vague terms ("fast", "user-friendly"), escape
   clauses ("where possible"), unbounded comparatives
   ("minimise fuel use") with no measurable bound. A confident
   type on a vague statement is still not a verifiable
   requirement (INCOSE / ISO-IEC-IEEE 29148 quality rules), so
   the door can ask on text defects even when the classifier
   is sure. Flags are suspicion, not proof of ambiguity.
3. Standards mapping: candidate clauses (e.g. ISO 25119 safety,
   ISO 11783 ISOBUS interoperability, ISO 4254 machine safety)
   scored by a retriever. Three outcomes, not two: commit the
   mapping, ask an expert (close call, especially involving a
   safety clause), or no_map -- no clause clears the floor, so
   forcing the best clause would invent compliance.
4. Tradespace selection: candidate designs with predicted
   utility mean/sd and a probability of actually satisfying
   constraints. Commit the leader only when its expected
   regret against the field is worth less than asking /
   testing / going back to stakeholders.

This module fits no classifier, writes no requirements, and
certifies no compliance. Scores, costs, safety types and
floors are caller-declared. Vagueness flags are a deterministic
lexicon scan in the INCOSE tradition; they miss pragmatic
ambiguity (same words, different stakeholder readings) by
construction.

Ask loss model: perfect resolution, flat ask_cost (stakeholder answer resolves; no reliability parameter). Unified table: docs/reliability.md.
"""

import math
import random
import re
from dataclasses import dataclass

REQUIREMENTS_CAVEAT = (
    "Requirements door prices caller scores and declared costs; "
    "vagueness flags are lexicon suspicion, not proof of "
    "ambiguity, and standards mapping commits a candidate "
    "clause for expert traceability, never compliance. "
    "Safety/legal types and floors are caller-declared."
)

# INCOSE-style vague terms: quality words with no measurable bound.
VAGUE_TERMS = (
    "adequate", "appropriate", "reasonable", "sufficient",
    "efficient", "flexible", "user-friendly", "user friendly",
    "easy", "fast", "quickly", "robust", "reliable", "seamless",
    "modern", "state-of-the-art", "effective", "good", "better",
    "best", "optimal", "minimal", "maximum", "minimum",
    "significant", "several", "various", "many", "some",
    "approximately", "about", "normal", "typical", "acceptable",
    "comfortable", "durable", "lightweight", "powerful",
)
ESCAPE_CLAUSES = (
    "where possible", "if possible", "if necessary",
    "as appropriate", "as required", "to the extent possible",
    "where necessary", "if practical", "as needed",
    "when feasible", "etc", "and so on", "tbd", "tbc",
)
UNBOUNDED_COMPARATIVES = (
    "minimise", "minimize", "maximise", "maximize", "optimise",
    "optimize", "improve", "reduce", "increase", "enhance",
    "as much as possible", "as little as possible",
)
WEAK_MODALS = ("should", "may", "could", "would", "might")
STRONG_MODALS = ("shall", "must", "will")

DEFAULT_SAFETY_TYPES = frozenset(
    ("safety", "legal", "security", "compliance", "SE", "L"))

# Lexicon patterns compiled once at import: vagueness_scan runs
# per case in fit/evaluate, and recompiling ~70 regexes per
# call dominated it.
_VAGUE_PATTERNS = tuple(
    (term, re.compile(r"(?<![a-z-])" + re.escape(term)
                      + r"(?![a-z-])")) for term in VAGUE_TERMS)
_ESCAPE_PATTERNS = tuple(
    (term, re.compile(r"(?<![a-z])" + re.escape(term)
                      + r"(?![a-z])")) for term in ESCAPE_CLAUSES)
_COMPARATIVE_PATTERNS = tuple(
    (term, re.compile(r"(?<![a-z])" + re.escape(term)
                      + r"(?![a-z])"))
    for term in UNBOUNDED_COMPARATIVES)
_WEAK_PATTERNS = tuple(
    (m, re.compile(r"\b" + m + r"\b")) for m in WEAK_MODALS)
_STRONG_PATTERNS = tuple(
    (m, re.compile(r"\b" + m + r"\b")) for m in STRONG_MODALS)


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError("%s must be a finite number" % name)
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a finite number, got %r"
                         % (name, value))
    if not math.isfinite(out):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return out


def _normalise_scores(scores):
    """dict type->score to dict type->probability.

    Non-negative scores are normalised to sum 1; any negative
    score makes the whole dict logits (softmax). Empty or
    all-zero scores are an error: there is no candidate to
    commit and inventing one would hide an upstream failure.
    """
    if not scores:
        raise ValueError("scores must name at least one candidate")
    items = [(k, _finite(v, "score for %r" % (k,)))
             for k, v in dict(scores).items()]
    if any(v < 0 for _, v in items):
        top = max(v for _, v in items)
        exps = [(k, math.exp(v - top)) for k, v in items]
        total = sum(v for _, v in exps)
        return {k: v / total for k, v in exps}
    total = sum(v for _, v in items)
    if total <= 0:
        raise ValueError("scores must not all be zero")
    return {k: v / total for k, v in items}


def _ranked(scores):
    probs = _normalise_scores(scores)
    return sorted(probs.items(), key=lambda kv: (-kv[1], str(kv[0])))


def vagueness_scan(text):
    """Deterministic text-defect flags for one requirement.

    Returns flag dicts {kind, term, question}, a count, and
    whether any measurable quantity (a digit) is present.
    Kinds: vague_term, escape_clause, unbounded_comparative
    (only flagged when no digit gives it a bound), weak_modal
    (should/may/could with no shall/must), compound (and/or,
    or two strong modals: likely two requirements in one).
    A clean scan does not prove the requirement is clear.
    """
    if text is None:
        text = ""
    low = " " + str(text).lower() + " "
    has_digit = any(ch.isdigit() for ch in low)
    flags = []
    seen = set()

    def add(kind, term, question):
        if (kind, term) not in seen:
            seen.add((kind, term))
            flags.append({"kind": kind, "term": term,
                          "question": question})

    for term, pattern in _VAGUE_PATTERNS:
        if pattern.search(low):
            add("vague_term", term,
                "What measurable bound replaces '%s' -- value, "
                "unit, and under what conditions?" % term)
    for term, pattern in _ESCAPE_PATTERNS:
        if pattern.search(low):
            add("escape_clause", term,
                "Under exactly what conditions does '%s' excuse "
                "the requirement, and who decides?" % term)
    if not has_digit:
        for term, pattern in _COMPARATIVE_PATTERNS:
            if pattern.search(low):
                add("unbounded_comparative", term,
                    "'%s' relative to what baseline, to what "
                    "target value, by when?" % term)
    weak = [m for m, pattern in _WEAK_PATTERNS
            if pattern.search(low)]
    strong = [m for m, pattern in _STRONG_PATTERNS
              if pattern.search(low)]
    if weak and not strong:
        add("weak_modal", weak[0],
            "Is this mandatory (shall) or a preference? "
            "'%s' does not bind a design." % weak[0])
    if " and/or " in low or low.count(" shall ") >= 2 \
            or low.count(" must ") >= 2:
        add("compound", "and/or" if " and/or " in low else "shall",
            "This reads as more than one requirement; which "
            "single capability should be verified first?")
    return {"flags": flags, "flag_count": len(flags),
            "has_measurable": has_digit,
            "kinds": sorted({f["kind"] for f in flags}),
            "caveat": REQUIREMENTS_CAVEAT}


def requirement_clarification(scores, text="", stakeholder=None,
                              max_questions=3):
    """Top-2 clarification question plus text-defect questions.

    The type question names both candidates so the stakeholder
    answers a choice, not an essay; defect questions come from
    vagueness_scan. Returns a list of question strings.
    """
    ranked = _ranked(scores)
    who = (" (%s)" % stakeholder) if stakeholder else ""
    questions = []
    if len(ranked) >= 2:
        questions.append(
            "Is this need primarily '%s' or '%s'%s? The two "
            "route to different owners and tests."
            % (ranked[0][0], ranked[1][0], who))
    elif ranked:
        questions.append(
            "Confirm this need is '%s'%s before it is baselined?"
            % (ranked[0][0], who))
    for flag in vagueness_scan(text)["flags"]:
        if len(questions) >= max_questions:
            break
        questions.append(flag["question"])
    return questions[:max_questions]


@dataclass
class RequirementCase:
    """One stakeholder statement with candidate type scores.

    scores: dict requirement-type -> score (probabilities,
        similarities or logits; see _normalise_scores).
    text: the statement, for the vagueness scan.
    gold: known correct type, calibration/evaluation only.
    stakeholder: who to ask (farmer, operator, dealer,
        regulator, ...), carried into questions, never scored.
    """

    scores: dict
    text: str = ""
    gold: object = None
    stakeholder: object = None
    label: object = None

    def __post_init__(self):
        _normalise_scores(self.scores)


class RequirementGate:
    """Priced commit/ask over requirement-type scores.

    fit() chooses the margin (top1-top2 probability) threshold
    minimising declared loss on calibration cases: wrong_cost
    per wrong committed type (times safety_multiplier when the
    gold or committed type is a safety type), ask_cost per ask.
    decide() commits only when margin clears the threshold
    (raised by safety_multiplier when a safety type is in the
    top two) and the vagueness override does not fire:
    flag_count >= vagueness_override asks regardless of margin,
    because a confident type on defective text is still not a
    verifiable requirement. Set vagueness_override=None to
    disable; validation decides the shipped default.
    """

    def __init__(self, wrong_cost=10.0, ask_cost=1.0,
                 safety_types=None, safety_multiplier=2.0,
                 vagueness_override=2):
        self.wrong_cost = _finite(wrong_cost, "wrong_cost")
        self.ask_cost = _finite(ask_cost, "ask_cost")
        if self.wrong_cost <= 0 or self.ask_cost < 0:
            raise ValueError("wrong_cost > 0 and ask_cost >= 0 "
                             "required")
        self.safety_types = (DEFAULT_SAFETY_TYPES
                             if safety_types is None
                             else frozenset(safety_types))
        self.safety_multiplier = _finite(
            safety_multiplier, "safety_multiplier")
        if self.safety_multiplier < 1.0:
            raise ValueError("safety_multiplier must be >= 1: "
                             "safety close calls ask more, "
                             "never less")
        if vagueness_override is not None and \
                vagueness_override < 1:
            raise ValueError("vagueness_override must be >= 1 "
                             "or None")
        self.vagueness_override = vagueness_override
        self.threshold = None
        self.fit_report = None

    def _required_margin(self, ranked, threshold):
        top2 = [k for k, _ in ranked[:2]]
        if any(k in self.safety_types for k in top2):
            return min(1.0, threshold * self.safety_multiplier)
        return threshold

    def _decide_at(self, case, threshold):
        ranked = _ranked(case.scores)
        margin = ranked[0][1] - (ranked[1][1]
                                 if len(ranked) > 1 else 0.0)
        scan = vagueness_scan(case.text)
        reasons = []
        if self.vagueness_override is not None and \
                scan["flag_count"] >= self.vagueness_override:
            reasons.append("text_defect: %d vagueness flags (%s)"
                           % (scan["flag_count"],
                              ", ".join(scan["kinds"])))
        required = self._required_margin(ranked, threshold)
        if margin < required:
            safety = any(k in self.safety_types
                         for k, _ in ranked[:2])
            reasons.append(
                "margin %.3f below required %.3f%s"
                % (margin, required,
                   " (safety type in top two)" if safety else ""))
        return ranked, margin, scan, reasons

    def _prepared(self, cases):
        """Per-case facts fit/evaluate reuse across thresholds:
        ranked types, margin, and whether the text-defect
        override fires (threshold-independent)."""
        out = []
        for case in cases:
            ranked = _ranked(case.scores)
            margin = ranked[0][1] - (ranked[1][1]
                                     if len(ranked) > 1 else 0.0)
            defect = self.vagueness_override is not None and \
                vagueness_scan(case.text)["flag_count"] \
                >= self.vagueness_override
            out.append((case, ranked, margin, defect))
        return out

    def _loss_prepared(self, prepared, threshold):
        total = asks = wrong = 0
        for case, ranked, margin, defect in prepared:
            if defect or margin < self._required_margin(
                    ranked, threshold):
                asks += 1
                total += self.ask_cost
            elif ranked[0][0] != case.gold:
                wrong += 1
                mult = self.safety_multiplier if (
                    case.gold in self.safety_types
                    or ranked[0][0] in self.safety_types) else 1.0
                total += self.wrong_cost * mult
        return total / len(prepared), asks, wrong

    def _loss(self, cases, threshold):
        return self._loss_prepared(self._prepared(cases),
                                   threshold)

    def fit(self, cases):
        cases = list(cases)
        if not cases or any(c.gold is None for c in cases):
            raise ValueError("fit needs calibration cases with "
                             "gold types")
        prepared = self._prepared(cases)
        margins = sorted({round(margin, 6)
                          for _, _, margin, _ in prepared})
        grid = [0.0] + margins + [1.01]
        # Sweep instead of rescanning every case per grid point
        # (was O(unique margins x n), unusable past ~2k distinct
        # margins). A non-defect case commits iff threshold <=
        # cutoff, where cutoff is its margin, or margin /
        # safety_multiplier when a safety type is in its top
        # two (required margin min(1, t * multiplier); a safety
        # case with margin 1 commits at every threshold, cutoff
        # +inf). Defect cases always ask. Sorting cases by
        # cutoff once and dropping them as the ascending grid
        # passes their cutoff gives each grid point's asks /
        # wrong commits in O(1); the grid, its order, and the
        # strict-improvement tie rule are unchanged, so the
        # chosen threshold matches the rescan version (loss is
        # recomputed from counts, so float summation order --
        # and only that -- can differ in the last ulp).
        mult = self.safety_multiplier
        safety_types = self.safety_types
        droppable = []  # (cutoff, wrong_kind) wrong_kind: 0 right,
                        # 1 wrong, 2 wrong with safety multiplier
        asks = wrong_plain = wrong_safety = 0
        for case, ranked, margin, defect in prepared:
            if defect:
                asks += 1
                continue
            safety_top2 = ranked[0][0] in safety_types or (
                len(ranked) > 1 and ranked[1][0] in safety_types)
            if safety_top2:
                cutoff = (float("inf") if margin >= 1.0
                          else margin / mult)
            else:
                cutoff = margin
            if ranked[0][0] == case.gold:
                kind = 0
            elif case.gold in safety_types \
                    or ranked[0][0] in safety_types:
                kind = 2
            else:
                kind = 1
            droppable.append((cutoff, kind))
        droppable.sort(key=lambda item: item[0])
        # Start from the smallest grid point: drop every case
        # whose cutoff is already below it, counting them as
        # asks; the rest start committed.
        pos = 0
        n_drop = len(droppable)
        for _cutoff, kind in droppable:
            if kind == 1:
                wrong_plain += 1
            elif kind == 2:
                wrong_safety += 1
        committed_wrong = wrong_plain + wrong_safety
        best = None
        n_cases = len(prepared)
        for threshold in grid:
            while pos < n_drop and droppable[pos][0] < threshold:
                kind = droppable[pos][1]
                pos += 1
                asks += 1
                if kind == 1:
                    wrong_plain -= 1
                    committed_wrong -= 1
                elif kind == 2:
                    wrong_safety -= 1
                    committed_wrong -= 1
            loss = (asks * self.ask_cost
                    + wrong_plain * self.wrong_cost
                    + wrong_safety * self.wrong_cost * mult) \
                / n_cases
            if best is None or loss < best[0]:
                best = (loss, threshold, asks, committed_wrong)
        loss, self.threshold, asks, wrong = best
        self.fit_report = {
            "threshold": self.threshold, "calibration_loss": loss,
            "calibration_ask_rate": asks / len(cases),
            "calibration_wrong_commits": wrong, "n": len(cases),
            "caveat": REQUIREMENTS_CAVEAT}
        return self

    def decide(self, case):
        if self.threshold is None:
            raise ValueError("fit first")
        if not isinstance(case, RequirementCase):
            case = RequirementCase(scores=case)
        ranked, margin, scan, reasons = self._decide_at(
            case, self.threshold)
        action = "ask" if reasons else "commit"
        return {
            "action": action,
            "committed_type": ranked[0][0] if action == "commit"
            else None,
            "top_type": ranked[0][0],
            "runner_up": ranked[1][0] if len(ranked) > 1 else None,
            "margin": margin, "reasons": reasons,
            "vagueness": scan,
            "questions": requirement_clarification(
                case.scores, case.text, case.stakeholder)
            if action == "ask" else [],
            "stakeholder": case.stakeholder,
            "caveat": REQUIREMENTS_CAVEAT}

    def evaluate(self, cases):
        if self.threshold is None:
            raise ValueError("fit first")
        cases = list(cases)
        if not cases or any(c.gold is None for c in cases):
            raise ValueError("evaluate needs cases with gold")
        prepared = self._prepared(cases)
        loss, asks, wrong = self._loss_prepared(
            prepared, self.threshold)
        committed = len(cases) - asks
        # Reason counts from the prepared facts directly: this
        # used to call decide() per case (re-ranking, rescanning
        # the text, and building clarification questions) plus
        # a third ranking pass for always-commit. The keys are
        # the same first words decide()'s reasons carry.
        by_reason = {}
        always_wrong = 0
        for case, ranked, margin, defect in prepared:
            if ranked[0][0] != case.gold:
                always_wrong += 1
            if defect:
                by_reason["text_defect"] = \
                    by_reason.get("text_defect", 0) + 1
            if margin < self._required_margin(
                    ranked, self.threshold):
                by_reason["margin"] = \
                    by_reason.get("margin", 0) + 1
        return {"mean_loss": loss, "ask_rate": asks / len(cases),
                "wrong_commits": wrong,
                "wrong_commit_rate": wrong / len(cases),
                "committed_accuracy": (
                    1.0 - wrong / committed) if committed else None,
                "always_commit_wrong_rate":
                    always_wrong / len(cases),
                "asks_by_reason": by_reason, "n": len(cases),
                "caveat": REQUIREMENTS_CAVEAT}


def standards_mapping(scores, floor=0.5, margin_threshold=0.1,
                      safety_clauses=(), safety_margin_factor=2.0):
    """Commit / ask / no_map for requirement->standard-clause.

    scores: clause -> similarity in [0, 1] (not renormalised:
    the floor is absolute, so a weak best match stays weak).
    Best below floor -> no_map (forcing a clause would invent
    compliance). Margin below margin_threshold -> ask_expert;
    a safety clause in the top two widens the ask margin by
    safety_margin_factor. Otherwise commit_map.
    """
    if not scores:
        raise ValueError("scores must name at least one clause")
    items = []
    for clause, score in dict(scores).items():
        value = _finite(score, "score for %r" % (clause,))
        if not 0.0 <= value <= 1.0:
            raise ValueError("clause scores must be in [0, 1]; "
                             "normalise retriever scores first")
        items.append((clause, value))
    floor = _finite(floor, "floor")
    margin_threshold = _finite(margin_threshold,
                               "margin_threshold")
    if not 0.0 <= floor <= 1.0 or margin_threshold < 0:
        raise ValueError("floor in [0, 1], margin_threshold >= 0")
    ranked = sorted(items, key=lambda kv: (-kv[1], str(kv[0])))
    best, best_score = ranked[0]
    runner, runner_score = ranked[1] if len(ranked) > 1 \
        else (None, 0.0)
    margin = best_score - runner_score
    safety = frozenset(safety_clauses)
    required = margin_threshold * (
        safety_margin_factor
        if best in safety or runner in safety else 1.0)
    if best_score < floor:
        action, reason = "no_map", (
            "best clause %.3f below floor %.3f; no applicable "
            "clause claimed" % (best_score, floor))
    elif margin < required:
        action, reason = "ask_expert", (
            "margin %.3f below required %.3f%s"
            % (margin, required,
               " (safety clause in top two)"
               if required > margin_threshold else ""))
    else:
        action, reason = "commit_map", "clears floor and margin"
    return {"action": action,
            "clause": best if action == "commit_map" else None,
            "best_clause": best, "runner_up": runner,
            "best_score": best_score, "margin": margin,
            "reason": reason, "caveat": REQUIREMENTS_CAVEAT}


@dataclass
class TradespaceCandidate:
    """One design candidate: predicted utility mean/sd,
    probability it actually satisfies constraints (feasible),
    and cost already converted into utility units. Infeasible
    candidates pay -cost in the regret model (rejected at
    integration, cost sunk); declare a different shape elsewhere if that
    is wrong for your programme."""

    mean: float
    sd: float = 0.0
    feasible_prob: float = 1.0
    cost: float = 0.0
    label: object = None

    def __post_init__(self):
        for name in ("mean", "sd", "feasible_prob", "cost"):
            _finite(getattr(self, name), name)
        if self.sd < 0:
            raise ValueError("sd must be >= 0")
        if not 0.0 <= self.feasible_prob <= 1.0:
            raise ValueError("feasible_prob must be in [0, 1]")


def select_tradespace(candidates, ask_cost=1.0, n_sim=4000,
                      seed=0):
    """Commit the leading design, or ask/test/stakeholder-check.

    Leader = highest expected utility feasible_prob*mean-cost.
    Seeded Monte Carlo over independent normal utilities (0 if
    infeasible) gives P(leader is truly best) and expected
    regret E[max utility - leader utility]. Commit iff
    expected regret <= ask_cost (same utility units): asking
    is priced as resolving the choice, so regret above the
    ask price means the information is worth buying.
    Independence is declared: correlated candidates (shared
    platform, shared supplier risk) overstate regret.
    """
    candidates = list(candidates)
    if len(candidates) < 2:
        raise ValueError("tradespace selection needs >= 2 "
                         "candidates")
    ask_cost = _finite(ask_cost, "ask_cost")
    if ask_cost < 0 or n_sim < 100:
        raise ValueError("ask_cost >= 0 and n_sim >= 100")
    expected = [c.feasible_prob * c.mean - c.cost
                for c in candidates]
    leader = max(range(len(candidates)),
                 key=lambda i: expected[i])
    rng = random.Random(seed)
    rand = rng.random
    gauss = rng.gauss
    columns = [(c.mean, c.sd, c.feasible_prob, c.cost)
               for c in candidates]
    wins = regret = 0.0
    for _ in range(n_sim):
        best_util = None
        leader_util = None
        for i, (mean, sd, feasible_prob, cost) in \
                enumerate(columns):
            if rand() > feasible_prob:
                util = -cost
            else:
                util = gauss(mean, sd) - cost
            if i == leader:
                leader_util = util
            if best_util is None or util > best_util:
                best_util = util
        wins += 1.0 if leader_util >= best_util else 0.0
        regret += best_util - leader_util
    expected_regret = regret / n_sim
    action = "commit" if expected_regret <= ask_cost else "ask"
    ranking = sorted(range(len(candidates)),
                     key=lambda i: -expected[i])
    return {"action": action, "leader_index": leader,
            "leader_label": candidates[leader].label,
            "ranking": ranking,
            "expected_utilities": expected,
            "prob_leader_best": wins / n_sim,
            "expected_regret": expected_regret,
            "ask_cost": ask_cost,
            "reason": ("expected regret %.3f %s ask cost %.3f"
                       % (expected_regret,
                          "<=" if action == "commit" else ">",
                          ask_cost)),
            "caveat": REQUIREMENTS_CAVEAT}
