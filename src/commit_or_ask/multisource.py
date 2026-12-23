"""Conflicting evidence: several sources score the same cases.

A classifier and a retriever, two models, a model and a rule
engine -- each ranks the same candidates, and they do not always
agree. The ordinary gate reads one score list per case, so
conflict between sources is invisible to it: a case where source
A is sure of candidate 1 and source B is sure of candidate 2 can
look exactly like a case where both mildly prefer candidate 1,
once something upstream has averaged them.

This module makes conflict explicit and prices it with the
existing gate, in three steps:

1. fuse_sources() combines the sources into one probability
   list per case (mean / geometric / rank / primary) and
   measures per-case disagreement in [0, 1]: half top-choice
   disagreement (do the sources even pick the same candidate?)
   and half Jensen-Shannon divergence between their
   distributions (do they spread probability the same way?).
   The equal halves are a fixed, stated choice, not learned.
2. apply_disagreement() shrinks the fused probabilities toward
   uniform in proportion to disagreement. The commit candidate
   never changes (shrinking toward uniform preserves the
   ordering); the margin shrinks, so an ordinary
   Gate(score_type="probabilities") fitted on penalised cases
   asks more often exactly where sources conflict. Fit,
   evaluate, triage and the budget/price/target doors then work
   unchanged -- conflict is priced by the same loss model as
   every other uncertainty signal here.
3. disagreement_report() shows error rate by disagreement bin
   when gold exists, so "disagreement predicts errors here" is
   checked on labelled data instead of assumed.

Honest limits, stated up front:

- Correlated sources blunt the signal. Two models trained on
  the same data with the same features tend to be wrong
  together, and agreement between them is weak evidence. The
  disagreement number cannot know how correlated its sources
  are; identical or near-identical sources are warned about,
  but subtler correlation is the caller's to judge. Diverse
  sources (different data, different family, retriever +
  classifier) are where conflict carries information.
- The fusion rule, the source weights and the penalty strength
  are chosen by the caller, not learned from data. Nothing here
  fits them; disagreement_report() and a calibration split are
  how a choice is checked, and choosing them on test data would
  invalidate the gate's delta_L like any other test-set fitting.
- Fused probabilities are not calibrated probabilities, and
  rank-fused shares are not probabilities at all (they are
  Borda shares). The gate threshold is fitted on calibration
  cases exactly as with raw scores; that fitting, not the
  fused number itself, prices the decision.
- Penalising disagreement can only make the gate ask more on
  conflicted cases. It never flips the commit candidate to the
  other source's pick. If the fused/primary choice is
  systematically the wrong side of a conflict, that is a fusion
  or weighting problem, not something a penalty can fix.
"""

import math
import warnings
from dataclasses import dataclass, field

from .gate import (
    KNOWN_WRONG,
    _as_finite_float,
    _as_list,
    _auroc_rows,
    _normalise_gold,
    _validate_score_type,
    _validate_unit_interval,
    to_probabilities,
)

FUSION_METHODS = ("mean_prob", "geometric", "rank", "primary")

_BASIS = (
    "disagreement = 0.5 * weighted pairwise top-choice "
    "disagreement + 0.5 * weighted pairwise Jensen-Shannon "
    "divergence (base 2); fixed weights, not learned; agreement "
    "between correlated sources is weak evidence")


def _warn(warning_list, code, message):
    warning_list.append(
        {"level": "warning", "code": code, "message": message})
    warnings.warn(message, UserWarning, stacklevel=3)


def _as_rows(source, name):
    """One source -> list of validated score lists."""
    if hasattr(source, "tolist"):
        source = source.tolist()
    if isinstance(source, (str, bytes)):
        raise ValueError(
            "%s must be a list of cases (one score list per case), "
            "got a string" % name)
    try:
        rows = list(source)
    except TypeError:
        raise ValueError(
            "%s must be a list of cases (one score list per case)"
            % name)
    if not rows:
        raise ValueError("%s is empty: no cases" % name)
    out = []
    for i, case in enumerate(rows):
        if isinstance(case, (str, bytes)) or not hasattr(
                case, "__iter__") and not hasattr(case, "tolist"):
            raise ValueError(
                "%s case %d must be a list of candidate scores, "
                "got %r; sources are [source][case][candidate]"
                % (name, i, case))
        try:
            out.append(_as_list(case))
        except (TypeError, ValueError) as exc:
            raise ValueError("%s case %d: %s" % (name, i, exc))
    return out


def _validate_weights(weights, n_sources):
    if weights is None:
        return [1.0 / n_sources] * n_sources
    if isinstance(weights, (str, bytes)):
        raise ValueError("weights must be one number per source")
    weights = list(weights.tolist()) if hasattr(weights, "tolist") \
        else list(weights)
    if len(weights) != n_sources:
        raise ValueError(
            "weights must align with sources (%d weights, %d "
            "sources)" % (len(weights), n_sources))
    out = []
    for i, w in enumerate(weights):
        w = _as_finite_float(w, "weights[%d]" % i)
        if w < 0:
            raise ValueError(
                "weights must be non-negative, got %r at index %d; "
                "a source you distrust gets weight 0 (excluded), "
                "not a negative vote" % (w, i))
        out.append(w)
    total = sum(out)
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return [w / total for w in out]


def _validate_score_types(score_types, n_sources):
    if score_types is None:
        return ["probabilities"] * n_sources
    if isinstance(score_types, str):
        return [_validate_score_type(score_types)] * n_sources
    score_types = list(score_types)
    if len(score_types) != n_sources:
        raise ValueError(
            "score_types must be one score type broadcast to all "
            "sources or one per source (%d given, %d sources)"
            % (len(score_types), n_sources))
    return [_validate_score_type(t) for t in score_types]


def _source_probabilities(rows, score_type, name, warning_list):
    """Validated rows -> probability rows, with honest warnings."""
    if score_type == "probabilities":
        for i, values in enumerate(rows):
            if min(values) < -1e-12:
                raise ValueError(
                    "%s case %d has a negative probability (%r); "
                    "pass score_type='logits' or 'scores' if these "
                    "are not probabilities"
                    % (name, i, min(values)))
            if sum(values) <= 0:
                raise ValueError(
                    "%s case %d probabilities sum to %r; need a "
                    "positive sum" % (name, i, sum(values)))
        off = [abs(sum(values) - 1.0) for values in rows]
        if sum(off) / len(off) > 0.05:
            _warn(
                warning_list, "probabilities_renormalised",
                "%s probabilities sum to %.3f on average, not 1: "
                "they are renormalised per case, which inflates "
                "margin/top1 if these are truncated top-k lists; "
                "fused cases inherit that distortion"
                % (name, sum(sum(v) for v in rows) / len(rows)))
    elif score_type == "scores":
        _warn(
            warning_list, "scores_softmaxed",
            "%s has score_type='scores': raw scores are softmaxed "
            "to probabilities for fusion, which is a normalisation "
            "convenience, not calibration -- the softmax scale is "
            "the raw scores' scale, so a source with larger raw "
            "gaps will look more certain and disagree more. "
            "fusion='rank' avoids the scale question entirely"
            % name)
    return [to_probabilities(values, score_type) for values in rows]


def _argmax(values):
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best = i
    return best


def _js_divergence(p, q):
    """Jensen-Shannon divergence, base 2, so in [0, 1]."""
    total = 0.0
    for a, b in zip(p, q):
        m = 0.5 * (a + b)
        if a > 0:
            total += 0.5 * a * math.log2(a / m)
        if b > 0:
            total += 0.5 * b * math.log2(b / m)
    return min(1.0, max(0.0, total))


def _rank_shares(probs):
    """Borda shares: K points for best down to 1 for worst.

    Ties take the average points of the tied block. Normalised
    to sum to 1 so rank fusion returns the same shape as the
    other fusions (with K=2, agreement gives [2/3, 1/3], not a
    degenerate [1, 0]). These are shares, not probabilities:
    rank fusion discards how *much* a source prefers its top
    candidate, which is the point when sources' scales are not
    comparable, and the cost when they are.
    """
    k = len(probs)
    order = sorted(range(k), key=lambda i: -probs[i])
    scores = [0.0] * k
    i = 0
    while i < k:
        j = i
        while j + 1 < k and probs[order[j + 1]] == probs[order[i]]:
            j += 1
        # Average rank (0-based) over the tied block i..j.
        avg_rank = 0.5 * (i + j)
        points = k - avg_rank
        for t in range(i, j + 1):
            scores[order[t]] = points
        i = j + 1
    total = sum(scores)
    return [s / total for s in scores]


@dataclass
class FusionResult:
    """Result of fuse_sources: fused cases plus conflict measures.

    cases: fused probability list per case (rank fusion: Borda
    shares). Feed penalised() output -- or cases directly, for
    the margin-only comparator -- to Gate(score_type=
    "probabilities").
    disagreement / top_disagreement / js_divergence: per case,
    each in [0, 1]; disagreement is their equal average.
    source_choices: per case, each source's top candidate index,
    in source order. fused_choices: per case, argmax of cases.
    weights: normalised source weights actually used.
    warnings: list of {level, code, message} dicts (also issued
    as UserWarnings where they indicate likely misuse).
    """
    cases: list
    disagreement: list
    top_disagreement: list
    js_divergence: list
    source_choices: list
    fused_choices: list
    weights: list
    fusion: str
    score_types: list
    n_sources: int
    warnings: list = field(default_factory=list)
    basis: str = _BASIS

    @property
    def n_cases(self):
        return len(self.cases)

    def penalised(self, strength=1.0):
        """Fused cases shrunk toward uniform by disagreement.

        Same as apply_disagreement(self.cases, self.disagreement,
        strength). Fit and evaluate the gate on penalised cases
        from calibration and test alike; mixing penalised
        calibration with unpenalised test (or the reverse) makes
        the threshold meaningless.
        """
        return apply_disagreement(
            self.cases, self.disagreement, strength=strength)


def fuse_sources(sources, weights=None, fusion="mean_prob",
                 score_types=None):
    """Fuse several sources' scores over the same cases/candidates.

    sources: [source][case][candidate] -- one entry per source,
    each a list of per-case score lists, all sources covering
    the same cases in the same order with the same candidate
    count per case (candidate counts may vary across cases).
    At least two sources: one source has no conflict to measure.

    score_types: "probabilities" (default), "logits" or
    "scores", either one value broadcast to all sources or one
    per source. Each source is converted to probabilities its
    own way (softmax for logits; clip-and-renormalise for
    probabilities, with a warning when sums are far from 1;
    softmax as a stated convenience for raw scores) before
    fusion and disagreement are computed, so sources on
    different scales must declare their type honestly.

    weights: one non-negative trust weight per source,
    normalised to sum to 1 (default equal). Weight 0 excludes a
    source from fusion *and* from disagreement -- it is treated
    as not a source, with a warning. Weights are chosen, not
    learned here.

    fusion:
    - "mean_prob": weighted arithmetic mean of probabilities.
      A source that is sure of a different candidate still
      leaves the fused choice with real competition, so the
      fused margin already shrinks under conflict.
    - "geometric": weighted geometric mean (log-opinion pool),
      renormalised. Sharper than mean_prob when sources agree;
      a zero probability from any weighted source vetoes that
      candidate. If every candidate is vetoed by someone, that
      case falls back to mean_prob and is counted in a warning.
    - "rank": weighted Borda rank shares. Ignores score scale
      and confidence magnitude entirely; the right choice when
      sources' scales are incomparable (cosine vs logits), the
      wasteful choice when magnitudes are meaningful.
    - "primary": the first source's probabilities are the fused
      cases, untouched; the other sources contribute only
      disagreement. Use when the pipeline already commits to
      the primary's answer and other sources exist to check it
      (retriever vs classifier, model vs rules). Weights do not
      change the fused cases under "primary" -- they still
      weight the disagreement pairs.

    Disagreement per case is in [0, 1]:
        0.5 * (weighted fraction of source pairs whose top
               choices differ)
      + 0.5 * (weighted mean pairwise Jensen-Shannon divergence
               between source distributions, base 2)
    Both components are returned separately. The equal halves
    are fixed and stated, not fitted: top-choice disagreement
    is the decision-relevant part, JS divergence catches
    sources that pick the same winner for very different
    reasons (one sure, one nearly uniform). With two sources
    the top-choice component is 0 or 1.

    Returns a FusionResult. Identical sources, a single
    effectively-weighted source, a dominant weight, renormalised
    probabilities and softmaxed raw scores are warned about:
    agreement between (near-)identical sources is not evidence,
    and the result says so instead of letting disagreement=0
    read as safety.
    """
    if fusion not in FUSION_METHODS:
        raise ValueError(
            "fusion must be one of %s, got %r"
            % (FUSION_METHODS, fusion))
    if hasattr(sources, "tolist"):
        sources = sources.tolist()
    if isinstance(sources, (str, bytes)):
        raise ValueError(
            "sources must be a list of sources, each a list of "
            "per-case score lists: [source][case][candidate]")
    try:
        sources = list(sources)
    except TypeError:
        raise ValueError(
            "sources must be a list of sources, each a list of "
            "per-case score lists: [source][case][candidate]")
    if len(sources) < 2:
        raise ValueError(
            "need at least two sources to measure conflicting "
            "evidence, got %d; a single source goes to the gate "
            "directly" % len(sources))
    n_sources = len(sources)
    weights = _validate_weights(weights, n_sources)
    score_types = _validate_score_types(score_types, n_sources)
    warning_list = []
    prob_sources = []
    for s, source in enumerate(sources):
        rows = _as_rows(source, "sources[%d]" % s)
        prob_sources.append(_source_probabilities(
            rows, score_types[s], "sources[%d]" % s, warning_list))
    n_cases = len(prob_sources[0])
    for s in range(1, n_sources):
        if len(prob_sources[s]) != n_cases:
            raise ValueError(
                "sources must cover the same cases: sources[0] "
                "has %d cases, sources[%d] has %d"
                % (n_cases, s, len(prob_sources[s])))
    for i in range(n_cases):
        counts = [len(prob_sources[s][i]) for s in range(n_sources)]
        if len(set(counts)) != 1:
            raise ValueError(
                "case %d candidate counts differ across sources "
                "(%s); sources must score the same candidates in "
                "the same order"
                % (i, "/".join(str(c) for c in counts)))

    active = [s for s in range(n_sources) if weights[s] > 0]
    if len(active) < n_sources:
        _warn(
            warning_list, "zero_weight_source",
            "source(s) %s have weight 0 and are excluded from "
            "fusion and disagreement; their conflict, if any, is "
            "not priced"
            % [s for s in range(n_sources) if weights[s] == 0])
    if fusion == "primary" and active and 0 not in active:
        _warn(
            warning_list, "primary_zero_weight",
            "fusion='primary' commits to sources[0] but its "
            "weight is 0; the fused cases are still sources[0], "
            "and disagreement is measured among the weighted "
            "sources only")
    if len(active) == 1 and fusion != "primary":
        _warn(
            warning_list, "single_effective_source",
            "only sources[%d] has positive weight: fusion is "
            "that source alone and disagreement is 0 by "
            "construction, which is absence of a check, not "
            "evidence of agreement" % active[0])
    elif weights and max(weights) > 0.9 and fusion != "primary":
        _warn(
            warning_list, "dominant_weight",
            "sources[%d] carries weight %.3f: fusion is nearly "
            "that source alone, and disagreement is down-weighted "
            "with it" % (weights.index(max(weights)),
                         max(weights)))

    # Pair weights for disagreement, normalised over active pairs.
    pairs = [(a, b) for i, a in enumerate(active)
             for b in active[i + 1:]]
    pair_total = sum(weights[a] * weights[b] for a, b in pairs)

    cases, disagreement, top_dis, js_dis = [], [], [], []
    source_choices, fused_choices = [], []
    geometric_fallbacks = 0
    for i in range(n_cases):
        dists = [prob_sources[s][i] for s in range(n_sources)]
        choices = [_argmax(d) for d in dists]
        source_choices.append(choices)
        if pairs and pair_total > 0:
            top = sum(weights[a] * weights[b]
                      for a, b in pairs
                      if choices[a] != choices[b]) / pair_total
            js = sum(weights[a] * weights[b]
                     * _js_divergence(dists[a], dists[b])
                     for a, b in pairs) / pair_total
        else:
            top = js = 0.0
        top_dis.append(top)
        js_dis.append(js)
        disagreement.append(0.5 * top + 0.5 * js)

        k = len(dists[0])
        if fusion == "primary":
            fused = list(dists[0])
        elif fusion == "rank":
            fused = [0.0] * k
            for s in active:
                shares = _rank_shares(dists[s])
                for c in range(k):
                    fused[c] += weights[s] * shares[c]
            total = sum(fused)
            fused = [v / total for v in fused]
        elif fusion == "geometric":
            fused = []
            for c in range(k):
                if any(dists[s][c] <= 0 for s in active):
                    fused.append(0.0)  # a weighted source vetoes
                else:
                    fused.append(math.exp(sum(
                        weights[s] * math.log(dists[s][c])
                        for s in active)))
            total = sum(fused)
            if total <= 0:
                geometric_fallbacks += 1
                fused = [sum(weights[s] * dists[s][c]
                             for s in active) for c in range(k)]
                total = sum(fused)
            fused = [v / total for v in fused]
        else:  # mean_prob
            fused = [sum(weights[s] * dists[s][c] for s in active)
                     for c in range(k)]
            total = sum(fused)
            fused = [v / total for v in fused]
        cases.append(fused)
        fused_choices.append(_argmax(fused))

    if geometric_fallbacks:
        _warn(
            warning_list, "geometric_veto_fallback",
            "geometric fusion: every candidate was vetoed by "
            "some weighted source on %d of %d cases; those cases "
            "fell back to mean_prob. Zeros are vetoes under "
            "geometric fusion -- smooth the sources first if "
            "that is not intended" % (geometric_fallbacks, n_cases))
    mean_dis = sum(disagreement) / n_cases
    if len(active) >= 2 and mean_dis < 0.01:
        _warn(
            warning_list, "sources_nearly_identical",
            "mean disagreement is %.4f: the sources are identical "
            "or near-identical, so agreement carries almost no "
            "information and the penalty will almost never fire. "
            "Correlated sources agreeing is not independent "
            "confirmation" % mean_dis)
    return FusionResult(
        cases=cases, disagreement=disagreement,
        top_disagreement=top_dis, js_divergence=js_dis,
        source_choices=source_choices,
        fused_choices=fused_choices, weights=weights,
        fusion=fusion, score_types=score_types,
        n_sources=n_sources, warnings=warning_list)


def apply_disagreement(cases, disagreement, strength=1.0):
    """Shrink probability cases toward uniform by disagreement.

    cases: fused probability lists (from fuse_sources, or any
    probabilities). disagreement: one value in [0, 1] per case,
    or a single number broadcast to all cases. strength >= 0
    scales the penalty (default 1.0, predeclared in validation;
    it is chosen, not learned here).

    Per case, alpha = min(0.999, strength * disagreement) and
        p' = (1 - alpha) * p + alpha / n_candidates.
    The 0.999 cap matters: at alpha=1 every candidate would tie
    at uniform and argmax would silently become candidate 0,
    flipping the commit candidate the penalty promises to
    preserve. Consequences, exactly: the candidate ordering and
    therefore the commit candidate are always preserved; the
    margin is multiplied by (1 - alpha), so at most a
    thousandth of it survives maximal conflict; top1 shrinks
    toward 1/K. So a
    Gate(score_type="probabilities", signal="margin") fitted on
    penalised calibration cases asks more where sources
    conflict, at a rate the budget/price doors price -- and
    strength=0 returns the cases renormalised but otherwise
    unchanged, the margin-only comparator.

    Apply the same strength to calibration and test cases.
    Fitting the threshold on unpenalised cases and deciding on
    penalised ones (or choosing strength on test outcomes)
    breaks the delta_L reading exactly as fitting on test data
    would.
    """
    strength = _as_finite_float(strength, "strength")
    if strength < 0:
        raise ValueError(
            "strength must be >= 0, got %r; a negative strength "
            "would reward conflict" % (strength,))
    if isinstance(cases, (str, bytes)):
        raise ValueError("cases must be a list of probability lists")
    cases = list(cases.tolist()) if hasattr(cases, "tolist") \
        else list(cases)
    if not cases:
        raise ValueError("cases is empty")
    if isinstance(disagreement, (int, float)) and not isinstance(
            disagreement, bool):
        disagreement = [_validate_unit_interval(
            disagreement, "disagreement")] * len(cases)
    else:
        disagreement = list(disagreement.tolist()) \
            if hasattr(disagreement, "tolist") \
            else list(disagreement)
        if len(disagreement) != len(cases):
            raise ValueError(
                "disagreement must align with cases (%d values, "
                "%d cases), or be a single number"
                % (len(disagreement), len(cases)))
        disagreement = [
            _validate_unit_interval(d, "disagreement[%d]" % i)
            for i, d in enumerate(disagreement)]
    out = []
    for i, case in enumerate(cases):
        if isinstance(case, (str, bytes)) or not hasattr(
                case, "__iter__") and not hasattr(case, "tolist"):
            raise ValueError(
                "cases[%d] must be a probability list, got %r; "
                "cases is a list of cases, not one case"
                % (i, case))
        values = _as_list(case)
        if min(values) < -1e-12:
            raise ValueError(
                "cases[%d] has a negative probability (%r); "
                "apply_disagreement takes probabilities -- fuse "
                "or convert logits/scores first"
                % (i, min(values)))
        total = sum(values)
        if total <= 0:
            raise ValueError(
                "cases[%d] probabilities sum to %r; need a "
                "positive sum" % (i, total))
        probs = [max(v, 0.0) / total for v in values]
        alpha = min(0.999, strength * disagreement[i])
        uniform = 1.0 / len(probs)
        out.append([(1.0 - alpha) * p + alpha * uniform
                    for p in probs])
    return out


def disagreement_report(fused, disagreement=None, gold=None,
                        bins=5):
    """Error rate by disagreement bin: does conflict predict error?

    Two call shapes:
        disagreement_report(fusion_result, gold=gold)
        disagreement_report(cases, disagreement, gold=gold)
    gold is the correct candidate index per case, None for
    unknown (excluded from error rates), or KNOWN_WRONG when
    only the fused choice's wrongness is recorded. Without gold
    the report is the disagreement distribution only, and error
    fields are None -- stated, not filled in.

    bins: an int (that many equal-width bins over [0, 1]) or a
    sequence of bin edges within [0, 1], strictly increasing,
    starting at 0 and ending at 1. The last bin includes 1.0.

    Returns a dict: n, overall error rate (known gold), bins
    (lo, hi, n, share, mean_disagreement, mean_margin,
    n_known, error_rate), agree vs disagree subsets (top-choice
    disagreement zero vs positive when a FusionResult is given;
    disagreement zero vs positive otherwise), pairwise source
    top-choice agreement (FusionResult only), and
    auroc_disagreement -- P(a wrong case has higher
    disagreement than a correct case), ties half -- when gold
    has both classes. Bins are descriptive: a rising error rate
    across bins is the evidence that penalising disagreement
    has something to price here; flat bins say conflict does not
    predict error on these sources, whatever it does elsewhere.
    Small bins are flagged in notes rather than smoothed over.
    """
    top_dis = None
    source_choices = None
    if isinstance(fused, FusionResult):
        if disagreement is not None and gold is None \
                and not isinstance(disagreement, (int, float)):
            # disagreement_report(result, gold_list) positionally.
            gold, disagreement = disagreement, None
        elif disagreement is not None:
            raise ValueError(
                "pass either a FusionResult (disagreement comes "
                "from it) or cases + disagreement, not both")
        cases = fused.cases
        disagreement = fused.disagreement
        top_dis = fused.top_disagreement
        source_choices = fused.source_choices
    else:
        cases = fused
        if disagreement is None:
            raise ValueError(
                "disagreement_report needs a FusionResult or "
                "cases + disagreement")
    cases = [list(c) for c in cases]
    disagreement = list(disagreement)
    if not cases or len(cases) != len(disagreement):
        raise ValueError(
            "cases and disagreement must be non-empty and aligned "
            "(%d cases, %d disagreement values)"
            % (len(cases), len(disagreement)))
    disagreement = [
        _validate_unit_interval(d, "disagreement[%d]" % i)
        for i, d in enumerate(disagreement)]
    probs = []
    for i, case in enumerate(cases):
        values = _as_list(case)
        if min(values) < -1e-12 or sum(values) <= 0:
            raise ValueError(
                "cases[%d] must be probabilities with a positive "
                "sum" % i)
        total = sum(values)
        probs.append([max(v, 0.0) / total for v in values])
    choices = [_argmax(p) for p in probs]
    margins = []
    for p in probs:
        ordered = sorted(p, reverse=True)
        margins.append(ordered[0] - ordered[1])

    if gold is not None:
        gold = list(gold)
        if len(gold) != len(cases):
            raise ValueError(
                "gold must align with cases (%d vs %d)"
                % (len(gold), len(cases)))
        correct = []
        for i, g in enumerate(gold):
            g = _normalise_gold(g, len(probs[i]))
            if g is None:
                correct.append(None)
            elif g == KNOWN_WRONG:
                correct.append(False)
            else:
                correct.append(choices[i] == g)
    else:
        correct = [None] * len(cases)

    edges = _validate_bins(bins)
    bin_rows = []
    notes = []
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        idx = [i for i, d in enumerate(disagreement)
               if lo <= d < hi or (b == len(edges) - 2 and d == hi)]
        known = [i for i in idx if correct[i] is not None]
        bin_rows.append({
            "lo": lo, "hi": hi, "n": len(idx),
            "share": len(idx) / len(cases),
            "mean_disagreement": (
                sum(disagreement[i] for i in idx) / len(idx)
                if idx else None),
            "mean_margin": (
                sum(margins[i] for i in idx) / len(idx)
                if idx else None),
            "n_known": len(known),
            "error_rate": (
                sum(1 for i in known if not correct[i]) / len(known)
                if known else None),
        })
        if 0 < len(known) < 30:
            notes.append(
                "bin [%.3g, %.3g) has only %d known-gold cases; "
                "its error rate is noisy" % (lo, hi, len(known)))

    split_values = top_dis if top_dis is not None else disagreement
    subsets = {}
    for name, idx in (
            ("agree", [i for i, v in enumerate(split_values)
                       if v == 0]),
            ("disagree", [i for i, v in enumerate(split_values)
                          if v > 0])):
        known = [i for i in idx if correct[i] is not None]
        subsets[name] = {
            "n": len(idx), "share": len(idx) / len(cases),
            "n_known": len(known),
            "error_rate": (
                sum(1 for i in known if not correct[i]) / len(known)
                if known else None),
            "mean_disagreement": (
                sum(disagreement[i] for i in idx) / len(idx)
                if idx else None),
        }

    known_all = [i for i in range(len(cases))
                 if correct[i] is not None]
    # _auroc_rows reads confidence (higher = safer); disagreement
    # is higher = riskier, so negate it.
    auroc_dis = _auroc_rows(
        [(-disagreement[i], correct[i]) for i in known_all]) \
        if known_all else None
    if auroc_dis is not None and auroc_dis < 0.5:
        notes.append(
            "disagreement anti-predicts error here (AUROC %.3f "
            "< 0.5): penalising conflict would spend asks on "
            "the wrong cases -- a weaker source's dissent is "
            "not informative for this pair (measured FEVER "
            "2026-12-22, AUROC 0.403, penalty hurt AUROC). "
            "Do not apply_disagreement for this source pair "
            "without re-checking on held-out gold" % auroc_dis)
    pairwise = None
    if source_choices is not None:
        n_sources = len(source_choices[0])
        pairwise = [[None] * n_sources for _ in range(n_sources)]
        for a in range(n_sources):
            for b in range(n_sources):
                if a == b:
                    pairwise[a][b] = 1.0
                else:
                    pairwise[a][b] = sum(
                        1 for ch in source_choices
                        if ch[a] == ch[b]) / len(source_choices)
    if gold is None:
        notes.append(
            "no gold: error rates are unknown, not zero; label a "
            "sample (the disagreeing cases first) to check "
            "whether conflict predicts error here")
    return {
        "n": len(cases),
        "n_known": len(known_all),
        "error_rate": (
            sum(1 for i in known_all if not correct[i])
            / len(known_all) if known_all else None),
        "mean_disagreement": sum(disagreement) / len(disagreement),
        "bins": bin_rows,
        "subsets": subsets,
        "subset_basis": ("top-choice disagreement zero vs "
                         "positive" if top_dis is not None else
                         "disagreement zero vs positive"),
        "auroc_disagreement": auroc_dis,
        "pairwise_top_agreement": pairwise,
        "notes": notes,
        "basis": _BASIS,
    }


def _validate_bins(bins):
    if isinstance(bins, bool):
        raise ValueError("bins must be a positive integer or edges")
    if isinstance(bins, int):
        if bins < 1:
            raise ValueError("bins must be a positive integer")
        return [i / bins for i in range(bins + 1)]
    edges = [_as_finite_float(e, "bin edge") for e in bins]
    if len(edges) < 2 or edges[0] != 0.0 or edges[-1] != 1.0:
        raise ValueError(
            "bin edges must start at 0 and end at 1, got %r"
            % (edges,))
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(
            "bin edges must be strictly increasing, got %r"
            % (edges,))
    return edges
