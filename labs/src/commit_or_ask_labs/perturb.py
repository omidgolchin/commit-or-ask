"""Perturbation calibration for a deterministic black box.

Score-free mode (scorefree.py) needs something to vary between
calls. A stochastic system varies on its own; a deterministic
one -- same input, same label, no scores -- agrees with itself
perfectly and says nothing. Perturbing the input is the
variation, and perturbation strength sets the signal:

- Too weak: every resample agrees, unanimous rate ~1, no signal.
- Too strong: disagreement measures the perturbation destroying
  the input, not the case being hard. Flip rate and perturbed
  accuracy collapse say so.
- In between, sometimes: disagreement ranks the original
  answer's errors. Sometimes there is no such band, and the
  honest answer is a no-signal floor, not a stronger shove.

This module provides (1) a seeded strength ladder of zero-
dependency text perturbations compatible with
BlackBoxSampler(perturb=...), and (2) calibrate_perturbation():
run the ladder on labelled cases, measure agreement / unanimous
rate / flip rate / AUROC of disagreement vs error / budget-door
gate delta_L per strength, and recommend the weakest strength
meeting pre-stated criteria -- or report that none does.

Text only, by design. For non-text inputs (images, structured
records, plans), write your own perturb(x, rng, i) for your
modality -- noise, dropout, reordering, paraphrase by a model --
and pass perturb_for_strength=lambda s: your_perturb_at(s) to
calibrate_perturbation(); the measurement and criteria are
modality-free. What transfers across modalities is the
calibration discipline, not any particular strength number.

Perturbations here are deliberately crude (dropout, swaps,
typos, surface noise). They are a measuring instrument for
"does disagreement carry signal on this system", not a claim
that the perturbed text means the same thing. A paraphrase
model would preserve meaning better and cost a call per sample;
calibrate whichever variation you will actually deploy, because
the strength that works for one family says little about
another.
"""

import math
import random
import re
import warnings

from commit_or_ask._core import (_price_label, _resolve_prices,
                    _validate_reliability)
from commit_or_ask.gate import Gate, _as_finite_float
from .scorefree import BlackBoxSampler, _label_key, net_delta_l

# Default ladder: identity control, surface-level, then
# increasingly destructive. Fine at the weak end, where the
# usable band (if any) usually starts.
STRENGTH_LADDER = (0.0, 0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80)

PERTURBATION_KINDS = (
    "mixed", "surface", "stopword_drop", "synonym",
    "word_dropout", "word_swap", "char_typo", "truncation",
    "none",
)

# Small literal stopword set: dropping these rarely changes what
# a case is about, which is exactly why it is a weak rung.
_STOPWORDS = frozenset(
    "a an the and or but if then else of at by for with about "
    "into through after over between out against during without "
    "before under around among i you he she it we they me him "
    "her us them my your his its our their this that these those "
    "am is are was were be been being have has had do does did "
    "will would shall should can could may might must to from "
    "in on as so than too very just".split())

# Synonym-lite: a handful of meaning-preserving swaps. Deliberately
# tiny -- a real thesaurus is a dependency and a false promise of
# semantic equivalence; this rung only tests surface-form
# sensitivity.
_SYNONYMS = {
    "please": "kindly", "need": "require", "want": "wish",
    "get": "receive", "got": "received", "buy": "purchase",
    "help": "assist", "big": "large", "small": "little",
    "fast": "quick", "quickly": "rapidly", "start": "begin",
    "end": "finish", "show": "display", "ask": "request",
    "tell": "inform", "check": "verify", "fix": "repair",
    "send": "forward", "receive": "get", "make": "create",
    "use": "using", "using": "use", "new": "fresh",
    "old": "previous", "good": "fine", "bad": "poor",
    "many": "numerous", "much": "plenty", "also": "additionally",
    "however": "though", "because": "since", "about": "regarding",
}

_WORD = re.compile(r"\S+")


def _validate_strength(strength):
    s = _as_finite_float(strength, "strength")
    if not 0.0 <= s <= 1.0:
        raise ValueError(
            "strength must be in [0, 1], got %r" % (strength,))
    return s


def perturbation_levels():
    """The strength ladder, rung by rung (for docs/reports).

    Returns a list of dicts: level, strength (representative
    value for kind="mixed"), what changes. Strength is a
    probability-like dial in [0, 1], not a semantic distance:
    0.2 does not mean "20% different meaning" on any system.
    """
    return [
        {"level": 0, "strength": 0.0,
         "what": "identity: input unchanged (control; a "
                 "deterministic box is unanimous here)"},
        {"level": 1, "strength": 0.05,
         "what": "surface only: case flips, punctuation "
                 "stripping, extra whitespace"},
        {"level": 2, "strength": 0.10,
         "what": "surface + light stopword drop / synonym-lite"},
        {"level": 3, "strength": 0.20,
         "what": "above + light word dropout"},
        {"level": 4, "strength": 0.30,
         "what": "above + character typos"},
        {"level": 5, "strength": 0.45,
         "what": "heavier dropout/typos + adjacent word swaps"},
        {"level": 6, "strength": 0.60,
         "what": "strong: a large share of words dropped or "
                 "mangled; destruction likely"},
        {"level": 7, "strength": 0.80,
         "what": "very strong: most of the input gone or "
                 "mangled; a destruction probe, not a candidate"},
    ]


def _surface(words, p, rng):
    out = []
    for w in words:
        if rng.random() < p:
            r = rng.random()
            if r < 0.4:
                w = w.swapcase()
            elif r < 0.7:
                w = w.strip(".,!?;:'\"()[]")
                if not w:
                    continue
            else:
                w = w.lower() if w[:1].isupper() else w.capitalize()
        out.append(w)
    return out


def _drop(words, p, rng, only=None):
    kept = [w for w in words
            if not ((only is None or w.lower().strip(".,!?;:'\"")
                     in only) and rng.random() < p)]
    if kept:
        return kept
    # Never return empty text: an empty input measures the
    # system's empty-input behaviour, not this case. Keep one
    # word (the first) -- documented bound on destruction.
    return words[:1]


def _synonym(words, p, rng):
    out = []
    for w in words:
        key = w.lower().strip(".,!?;:'\"")
        if key in _SYNONYMS and rng.random() < p:
            out.append(_SYNONYMS[key])
        else:
            out.append(w)
    return out


def _swap(words, p, rng):
    words = list(words)
    i = 0
    while i < len(words) - 1:
        if rng.random() < p:
            words[i], words[i + 1] = words[i + 1], words[i]
            i += 2
        else:
            i += 1
    return words


def _typo_word(w, rng):
    if len(w) < 3:
        return w
    i = rng.randrange(len(w))
    r = rng.random()
    if r < 0.35:      # delete a character
        return w[:i] + w[i + 1:]
    if r < 0.65 and i < len(w) - 1:   # swap adjacent characters
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if r < 0.85:      # duplicate a character
        return w[:i] + w[i] + w[i:]
    # replace with a neighbouring-ish letter (deterministic pool)
    return w[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + w[i + 1:]


def _typo(words, p, rng):
    return [_typo_word(w, rng) if rng.random() < p else w
            for w in words]


def _truncate(words, strength, rng):
    n = len(words)
    keep = max(1, int(math.ceil((1.0 - strength) * n)))
    if keep >= n:
        return words
    start = rng.randrange(n - keep + 1)
    return words[start:start + keep]


def _mixed(words, s, rng):
    """Staged composition: each mechanism fades in with strength.

    Surface noise first (meaning-preserving), then stopword /
    synonym, then content-word dropout, then typos, then swaps.
    Probabilities are chosen so destruction grows monotonically
    in expectation; any single draw can still be gentler than a
    weaker strength's draw -- that is what n_samples averages.
    """
    words = _surface(words, min(1.0, 3.0 * s), rng)
    words = _drop(words, min(1.0, 2.0 * s), rng, only=_STOPWORDS)
    words = _synonym(words, min(1.0, 2.0 * s), rng)
    if s > 0.10:
        words = _drop(words, (s - 0.10) * 0.7, rng)
    if s > 0.20:
        words = _typo(words, (s - 0.20) * 0.8, rng)
    if s > 0.30:
        words = _swap(words, (s - 0.30) * 0.8, rng)
    return words


def make_perturbation(strength, kind="mixed"):
    """A perturb(x, rng, i) for BlackBoxSampler, text inputs.

    strength in [0, 1]: 0 is the identity for every kind. For
    single-mechanism kinds strength is (roughly) the per-word
    probability the mechanism fires: word_dropout drops each
    word with probability=strength, char_typo mangles each word
    with probability=strength, truncation keeps a random
    contiguous window of about (1-strength) of the words,
    surface/stopword_drop/synonym/word_swap likewise per word
    (or per adjacent pair). kind="mixed" is the staged ladder
    composition (see perturbation_levels()). kind="none" is
    always identity (the deterministic control).

    The returned function is deterministic given the rng the
    sampler passes: same seed, same perturbations. It never
    returns empty text for non-empty input (at least one word
    survives), so extreme strength measures a mangled case, not
    the system's empty-input path. Non-string input raises
    TypeError with guidance: write a modality-specific perturb
    and calibrate it via perturb_for_strength=.
    """
    s = _validate_strength(strength)
    if kind not in PERTURBATION_KINDS:
        raise ValueError(
            "kind must be one of %s, got %r"
            % (", ".join(PERTURBATION_KINDS), kind))

    def perturb(x, rng, i):
        if not isinstance(x, str):
            raise TypeError(
                "text perturbation needs a string input, got %s; "
                "for non-text inputs write your own "
                "perturb(x, rng, i) for your modality and pass "
                "perturb_for_strength= to calibrate_perturbation"
                % type(x).__name__)
        if s == 0.0 or kind == "none" or not x.split():
            return x
        words = x.split()
        if kind == "mixed":
            words = _mixed(words, s, rng)
        elif kind == "surface":
            words = _surface(words, s, rng)
        elif kind == "stopword_drop":
            words = _drop(words, s, rng, only=_STOPWORDS)
        elif kind == "synonym":
            words = _synonym(words, s, rng)
        elif kind == "word_dropout":
            words = _drop(words, s, rng)
        elif kind == "word_swap":
            words = _swap(words, s, rng)
        elif kind == "char_typo":
            words = _typo(words, s, rng)
        elif kind == "truncation":
            words = _truncate(words, s, rng)
        return " ".join(words) if words else x.split()[0]

    perturb.strength = s
    perturb.kind = kind
    return perturb


def _auroc(scores, positive):
    """Mann-Whitney AUROC; ties half. None if one class absent."""
    pos = [s for s, p in zip(scores, positive) if p]
    neg = [s for s, p in zip(scores, positive) if not p]
    if not pos or not neg:
        return None
    ranked = sorted(zip(scores, positive))
    rank_sum_pos = 0.0
    i = 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0   # 1-based ranks i+1..j
        rank_sum_pos += avg_rank * sum(
            1 for k in range(i, j) if ranked[k][1])
        i = j
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) \
        / (n_pos * n_neg)


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1,
              max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _gate_delta_l(agreement, correct, ask_budget, cost_ratio,
                  seed, assumed=None, answer_reliability=1.0):
    """Split-half budget-door delta_L, candidate="first" cases.

    Threshold fitted on a seeded calibration half, delta_L point
    estimate on the held-out half. Returns dict or None (too few
    labelled cases to split honestly).
    """
    idx = [i for i, c in enumerate(correct) if c is not None]
    if len(idx) < 40:
        return None
    rng = random.Random(seed)
    rng.shuffle(idx)
    half = len(idx) // 2
    cal, test = idx[:half], idx[half:]

    def cases(idxs):
        return [[agreement[i], 0.0] for i in idxs]

    def gold(idxs):
        return [0 if correct[i] else "wrong" for i in idxs]

    gate = Gate(score_type="scores", signal="margin",
                cost_ratio=(None if assumed
                            and "cost_ratio" in assumed
                            else cost_ratio),
                answer_reliability=(
                    None if assumed and "answer_reliability" in assumed
                    else answer_reliability),
                illustrative_prices=bool(assumed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cases(cal), gold(cal), ask_budget=ask_budget)
    name = "ask_budget=%g" % ask_budget
    threshold = gate.named_thresholds.get(name)
    if threshold is None:
        return None
    asks = wrong_commits = 0
    for i in test:
        if agreement[i] < threshold:
            asks += 1
        elif not correct[i]:
            wrong_commits += 1
    n = len(test)
    err = sum(1 for i in test if not correct[i]) / n
    # Unresolved-wrong ask model, same as Gate: every ask is
    # charged 1 + (1 - answer_reliability) * cost_ratio in
    # expectation, whether or not the top pick was correct --
    # an unresolved answer leaves the case wrong. Pricing asks
    # at a flat 1 here would flatter the gate whenever
    # answer_reliability < 1.
    ask_loss = 1.0 + (1.0 - answer_reliability) * cost_ratio
    loss_gate = ask_loss * asks / n \
        + cost_ratio * wrong_commits / n
    return {
        "delta_l": loss_gate - cost_ratio * err,
        "answer_reliability": answer_reliability,
        "ask_loss": ask_loss,
        "ask_rate_test": asks / n,
        "threshold": threshold,
        "n_cal": len(cal),
        "n_test": n,
        "basis": "split-half: budget-door threshold fitted on "
                 "calibration half, delta_L point estimate on "
                 "held-out half, candidate='first'",
    }


def calibrate_perturbation(predict, inputs, gold,
                           strengths=STRENGTH_LADDER,
                           kind="mixed", n_samples=5, seed=0,
                           ask_budget=0.10, cost_ratio=None,
                           call_cost_in_asks=None,
                           answer_reliability=None,
                           max_unanimous=0.90, min_auroc=0.60,
                           max_flip_rate=0.50,
                           max_accuracy_drop=0.20,
                           perturb_for_strength=None,
                           illustrative_prices=False):
    """Measure the perturbation-strength ladder on labelled cases.

    predict(x) -> one label (deterministic black box; scores, if
    any exist, are never read). inputs/gold align; gold entries
    may be None (excluded from AUROC/accuracy/gate, kept for
    agreement/flip). For each strength, every case is sampled
    n_samples times through BlackBoxSampler (original first,
    then perturbed) with a per-strength derived seed, cache off.

    Per strength the report row carries: agreement distribution
    (mean/median/p25/p75/min of agreement-with-first, histogram),
    unanimous_rate, flip_rate (perturbed samples differing from
    the original label), case_flip_rate (cases with >=1 flip),
    original/plurality/perturbed accuracy, accuracy_drop,
    auroc_disagreement_vs_error (None when no errors or no
    correct cases), gate budget-door delta_L (split-half; None
    under 40 labelled cases) gross and net of resampling cost,
    per-criterion pass flags, and a row verdict:
    usable / too_weak / no_signal / destructive (a row can be
    both no_signal and destructive; verdict names the first
    failing gate in criteria order, flags carry the rest).

    Criteria (pre-state yours before running; defaults):
    unanimous < max_unanimous, AUROC >= min_auroc,
    flip_rate <= max_flip_rate, accuracy_drop <=
    max_accuracy_drop. Recommendation = weakest usable strength.
    If none: verdict "no_signal_floor" classified as
    all_too_weak / auroc_never_reaches / signal_only_destructive
    / insufficient_labels -- an honest floor, not a licence to
    crank strength until disagreement appears (that manufactures
    signal about the perturbation).

    Breaking (no silent prices): cost_ratio and
    call_cost_in_asks default to None and must be declared
    (call_cost_in_asks=0 declares free resampling); or pass
    illustrative_prices=True for the old cost_ratio=20,
    call_cost_in_asks=0 and answer_reliability=1.0, labelled
    illustrative_prices/prices_assumed in the result,
    criteria, gate rows, recommendation and markdown report.
    Gate delta_L prices every ask at
    1 + (1 - answer_reliability) * cost_ratio (the Gate
    unresolved-wrong model); answer_reliability is echoed in
    the result, criteria and each gate row.

    perturb_for_strength: optional callable strength ->
    perturb(x, rng, i), for non-text modalities or a paraphrase
    model; overrides kind. Cost: len(strengths) * n_cases *
    n_samples predict calls; reported in the result. The
    original call is repeated per strength, so a stateful or
    rate-limited predict feels the full ladder -- subsample
    cases first if calls are expensive.
    """
    if not callable(predict):
        raise ValueError("predict must be callable")
    inputs = list(inputs)
    gold = list(gold)
    if not inputs:
        raise ValueError("no cases: inputs is empty")
    if len(gold) != len(inputs):
        raise ValueError(
            "gold must align with inputs (%d vs %d)"
            % (len(gold), len(inputs)))
    strengths = [_validate_strength(s) for s in strengths]
    if not strengths:
        raise ValueError("strengths ladder is empty")
    if perturb_for_strength is None and kind not in PERTURBATION_KINDS:
        raise ValueError(
            "kind must be one of %s, got %r"
            % (", ".join(PERTURBATION_KINDS), kind))
    values, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0),
         "call_cost_in_asks": (call_cost_in_asks, 0.0),
         "answer_reliability": (answer_reliability, 1.0)},
        illustrative_prices=illustrative_prices,
        door="calibrate_perturbation")
    cost_ratio = _as_finite_float(values["cost_ratio"],
                                  "cost_ratio")
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    cost = _as_finite_float(values["call_cost_in_asks"],
                            "call_cost_in_asks")
    if cost < 0:
        raise ValueError("call_cost_in_asks must be >= 0")
    answer_reliability = _validate_reliability(
        values["answer_reliability"])

    rows = []
    total_calls = 0
    for si, s in enumerate(strengths):
        perturb = (perturb_for_strength(s)
                   if perturb_for_strength is not None
                   else make_perturbation(s, kind=kind))
        sampler = BlackBoxSampler(
            predict, n_samples=n_samples, perturb=perturb,
            seed=seed + 1009 * si, cache=False,
            call_cost_in_asks=cost)
        results = [sampler.sample(x) for x in inputs]
        total_calls += sampler.total_calls

        agreement = [r.agreement_with_first for r in results]
        unanimous = sum(1 for r in results
                        if len(r.counts) == 1) / len(results)
        flips = perturbed_total = perturbed_correct = 0
        case_flips = 0
        correct, plurality_correct = [], []
        for r, g in zip(results, gold):
            first_key = _label_key(r.first_label)
            case_flip = False
            for lab in r.samples[1:]:
                perturbed_total += 1
                if _label_key(lab) != first_key:
                    flips += 1
                    case_flip = True
                if g is not None and _label_key(lab) == _label_key(g):
                    perturbed_correct += 1
            case_flips += 1 if case_flip else 0
            correct.append(
                None if g is None
                else _label_key(r.first_label) == _label_key(g))
            plurality_correct.append(
                None if g is None
                else _label_key(r.label) == _label_key(g))
        labelled = [c for c in correct if c is not None]
        n_lab = len(labelled)
        original_acc = (sum(labelled) / n_lab) if n_lab else None
        plurality_acc = (
            sum(c for c in plurality_correct if c is not None)
            / n_lab) if n_lab else None
        perturbed_acc = (
            perturbed_correct / (n_lab * (n_samples - 1))
            if n_lab else None)
        accuracy_drop = (
            original_acc - perturbed_acc
            if original_acc is not None else None)
        auroc = _auroc(
            [1.0 - a for a, c in zip(agreement, correct)
             if c is not None],
            [not c for c in correct if c is not None]) \
            if n_lab else None
        flip_rate = flips / perturbed_total if perturbed_total else 0.0
        gate_row = _gate_delta_l(
            agreement, correct, ask_budget, cost_ratio, seed + 1,
            assumed=assumed,
            answer_reliability=answer_reliability)
        if gate_row is not None:
            gate_row["net_delta_l"] = net_delta_l(
                gate_row["delta_l"], n_samples, cost)
            gate_row["call_cost_in_asks"] = cost
            gate_row.update(_price_label(assumed))

        ordered = sorted(agreement)
        histogram = {}
        for a in agreement:
            key = "%.3f" % a
            histogram[key] = histogram.get(key, 0) + 1
        criteria = {
            "unanimous_below_max": unanimous < max_unanimous,
            "auroc_at_least_min": (
                auroc is not None and auroc >= min_auroc),
            "flip_rate_within_max": flip_rate <= max_flip_rate,
            "accuracy_drop_within_max": (
                accuracy_drop is not None
                and accuracy_drop <= max_accuracy_drop),
        }
        usable = all(criteria.values())
        if usable:
            verdict = "usable"
        elif not criteria["unanimous_below_max"]:
            verdict = "too_weak"
        elif not criteria["auroc_at_least_min"]:
            verdict = "no_signal"
        else:
            verdict = "destructive"
        rows.append({
            "strength": s,
            "kind": kind if perturb_for_strength is None else "custom",
            "n_cases": len(inputs),
            "n_labelled": n_lab,
            "agreement_mean": sum(agreement) / len(agreement),
            "agreement_median": _quantile(ordered, 0.5),
            "agreement_p25": _quantile(ordered, 0.25),
            "agreement_p75": _quantile(ordered, 0.75),
            "agreement_min": ordered[0],
            "agreement_histogram": dict(sorted(histogram.items())),
            "unanimous_rate": unanimous,
            "flip_rate": flip_rate,
            "case_flip_rate": case_flips / len(results),
            "original_accuracy": original_acc,
            "plurality_accuracy": plurality_acc,
            "perturbed_accuracy": perturbed_acc,
            "accuracy_drop": accuracy_drop,
            "auroc_disagreement_vs_error": auroc,
            "gate": gate_row,
            "criteria": criteria,
            "usable": usable,
            "verdict": verdict,
        })

    usable_rows = [r for r in rows if r["usable"]]
    if usable_rows:
        best = min(usable_rows, key=lambda r: r["strength"])
        recommendation = {
            "verdict": "usable_strength_found",
            "strength": best["strength"],
            "kind": best["kind"],
            "reason": "weakest strength meeting all pre-stated "
                      "criteria (unanimous < %g, AUROC >= %g, "
                      "flip <= %g, accuracy drop <= %g); "
                      "stronger usable rungs exist but measure "
                      "more perturbation, not more case"
                      % (max_unanimous, min_auroc, max_flip_rate,
                         max_accuracy_drop),
        }
    else:
        signal_rows = [r for r in rows
                       if r["criteria"]["unanimous_below_max"]
                       and r["criteria"]["auroc_at_least_min"]]
        if all(r["n_labelled"] == 0 for r in rows):
            floor = "insufficient_labels"
            reason = ("no labelled cases: agreement/flip are "
                      "measured, but AUROC and accuracy criteria "
                      "cannot be judged without gold")
        elif signal_rows:
            floor = "signal_only_destructive"
            reason = ("disagreement ranks errors only at "
                      "strengths that also destroy the input "
                      "(flip/accuracy criteria fail there); "
                      "that signal is about the perturbation, "
                      "not the case -- do not deploy it")
        elif all(not r["criteria"]["unanimous_below_max"]
                 for r in rows):
            floor = "all_too_weak"
            reason = ("every strength is near-unanimous: this "
                      "perturbation family does not move this "
                      "system; try a different variation "
                      "(paraphrase, modality-native noise), not "
                      "just more of the same")
        else:
            floor = "auroc_never_reaches"
            reason = ("perturbation moves the system but "
                      "disagreement does not rank the original "
                      "answer's errors at any non-destructive "
                      "strength (AUROC < %g): no-signal floor "
                      "for this family on this system"
                      % min_auroc)
        recommendation = {
            "verdict": "no_signal_floor",
            "floor": floor,
            "strength": None,
            "kind": kind if perturb_for_strength is None else "custom",
            "reason": reason,
        }

    if assumed:
        recommendation["reason"] += (
            " Illustrative prices assumed (%s), not "
            "caller-declared; gate delta_L is priced at "
            "assumed prices."
            % ", ".join("%s=%g" % item
                        for item in assumed.items()))

    return {
        **_price_label(assumed),
        "answer_reliability": answer_reliability,
        "kind": kind if perturb_for_strength is None else "custom",
        "n_samples": n_samples,
        "seed": seed,
        "n_cases": len(inputs),
        "total_predict_calls": total_calls,
        "criteria": {
            "max_unanimous": max_unanimous,
            "min_auroc": min_auroc,
            "max_flip_rate": max_flip_rate,
            "max_accuracy_drop": max_accuracy_drop,
            "ask_budget": ask_budget,
            "cost_ratio": cost_ratio,
            "call_cost_in_asks": cost,
            "answer_reliability": answer_reliability,
            **_price_label(assumed),
        },
        "rows": rows,
        "recommendation": recommendation,
        "basis": "agreement-with-first across perturbed "
                 "resamples of a deterministic black box; "
                 "stability, not a calibrated probability; "
                 "gate delta_L is split-half budget-door, "
                 "candidate='first'",
    }


def _fmt(value, digits=3):
    return "n/a" if value is None else "%.*f" % (digits, value)


def markdown_perturbation_report(report):
    """Markdown table + recommendation from calibrate_perturbation."""
    crit = report["criteria"]
    lines = [
        "Perturbation calibration (kind=%s, n_samples=%d, "
        "%d cases, %d predict calls). Criteria: unanimous < %g, "
        "AUROC >= %g, flip <= %g, accuracy drop <= %g. "
        "Gate delta_L prices asks at 1 + (1 - "
        "answer_reliability) * cost_ratio with "
        "answer_reliability=%g, cost_ratio=%g."
        % (report["kind"], report["n_samples"], report["n_cases"],
           report["total_predict_calls"], crit["max_unanimous"],
           crit["min_auroc"], crit["max_flip_rate"],
           crit["max_accuracy_drop"],
           crit.get("answer_reliability",
                    report.get("answer_reliability", 1.0)),
           crit["cost_ratio"])
        + (" Illustrative prices assumed (%s), not "
           "caller-declared."
           % ", ".join("%s=%g" % item for item in
                       report["prices_assumed"].items())
           if report.get("prices_assumed") else ""),
        "",
        "| strength | agree mean | unanimous | flip | AUROC | "
        "perturbed acc | acc drop | gate dL (budget) | ask | "
        "verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["rows"]:
        gate = r["gate"] or {}
        lines.append(
            "| %g | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (r["strength"], _fmt(r["agreement_mean"]),
               _fmt(r["unanimous_rate"]), _fmt(r["flip_rate"]),
               _fmt(r["auroc_disagreement_vs_error"]),
               _fmt(r["perturbed_accuracy"]),
               _fmt(r["accuracy_drop"]),
               _fmt(gate.get("delta_l")),
               _fmt(gate.get("ask_rate_test")),
               r["verdict"]))
    rec = report["recommendation"]
    lines += ["", "Recommendation: **%s**%s — %s" % (
        rec["verdict"],
        (" at strength %g" % rec["strength"])
        if rec["strength"] is not None
        else " (%s)" % rec.get("floor", ""),
        rec["reason"])]
    return "\n".join(lines) + "\n"
