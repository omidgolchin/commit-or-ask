"""Score-free mode: no candidate scores, only repeated answers.

Some systems expose no scores at all -- an API that returns one
label, a robot planner that returns one action, a vendor model
behind a wall. The gate cannot read a margin that does not exist.
What it can read is stability: call the system several times on
the same case (stochastic decoding, paraphrases, perturbations)
and count how often it gives the same answer. Agreement across
resamples is a real uncertainty signal -- a case the system
answers five different ways is not a case to commit blindly --
but it is a coarser and more expensive one than scores:

- Resolution is 1/n_samples. With 5 samples the vote share takes
  six values; ties are common and budget doors undershoot.
- Every case costs n_samples calls instead of one. The extra
  calls are priced here, in ask units, so delta_L can be read
  net of resampling cost instead of gross.
- A deterministic system called repeatedly on identical input
  agrees with itself perfectly and says nothing. Agreement only
  carries information when something varies between calls:
  sampling temperature, paraphrased input, perturbed input.
  sample_many() warns when every case is unanimous, because
  that is the signature of a deterministic black box (or of
  perturbations too weak to matter).
- Vote share is not a calibrated probability. 4/5 agreement
  does not mean 80% correct; the gate threshold is fitted on
  calibration cases exactly as with scores, and that fitting --
  not the share itself -- is what prices the decision.

The adapter turns vote counts into ordinary gate cases (vote
shares as probabilities over the observed labels), so every
existing surface -- fit/evaluate, doors, triage, reports --
works unchanged with Gate(score_type="probabilities"). The
plurality label is the commit candidate; when the gate asks,
the runner-up label is the clarification alternative.

Output-only text signals (answer length, hedging markers) are
included as weak auxiliaries, labelled weak everywhere they
appear: they rank suspicion at best and are never a substitute
for agreement or scores.

Ask loss model: priced resampling (call_cost_in_asks has no silent default: omitting it raises unless illustrative_prices=True assumes free resampling, labelled prices_assumed); the gate on top is unresolved-wrong. Unified table: docs/reliability.md.
"""

import math
import random
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field

from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.gate import AdapterResult, KNOWN_WRONG, _as_finite_float

# Hedging / uncertainty markers for the weak text signal. Deliberately
# small and literal: this is a suspicion ranker, not a classifier.
_HEDGES = (
    "maybe", "perhaps", "possibly", "probably", "might", "could be",
    "not sure", "uncertain", "i think", "i believe", "seems",
    "appears", "likely", "unlikely", "approximately", "roughly",
    "around", "about", "guess", "unclear", "ambiguous",
    "it depends", "on the other hand", "however", "although",
    "either", "or maybe",
)
_WORD = re.compile(r"[a-z']+")


def _no_silent_prices(specs, illustrative_prices, door):
    """Resolve price params with no silent defaults.

    specs: {name: (value_or_None, illustrative_value)}. A missing
    (None) value raises unless illustrative_prices=True, in
    which case the illustrative value is used and reported in
    the returned assumed dict {name: illustrative_value} so
    every output can label it as assumed, not the caller's.
    Returns (values dict, assumed dict).
    """
    values, assumed = _resolve_prices(specs, illustrative_prices,
                                      door)
    if not isinstance(values, dict):
        values = dict(zip(specs, values))
    if isinstance(assumed, dict):
        assumed = dict(assumed)
    elif assumed is True:
        assumed = {k: spec[1] for k, spec in specs.items()
                   if spec[0] is None}
    elif assumed:
        assumed = {k: specs[k][1] for k in assumed}
    else:
        assumed = {}
    return values, assumed


def _assumed_label(assumed):
    """Human label for assumed illustrative prices, or None."""
    if not assumed:
        return None
    # _core._price_label(assumed) is the dict form spread into
    # result dicts ({"illustrative_prices": bool,
    # "prices_assumed": {...}}); this is its human-string form
    # for reasons / CLI headers.
    prices = _price_label(assumed)["prices_assumed"]
    return ("illustrative prices assumed (not your prices): "
            + ", ".join("%s=%g" % kv
                        for kv in prices.items()))



def _validate_n_samples(n_samples):
    if isinstance(n_samples, bool):
        raise ValueError("n_samples must be an integer >= 2")
    try:
        n = int(n_samples)
    except (TypeError, ValueError):
        raise ValueError("n_samples must be an integer >= 2, got %r"
                         % (n_samples,))
    if n != n_samples or n < 2:
        raise ValueError(
            "n_samples must be an integer >= 2 (one sample carries "
            "no agreement information), got %r" % (n_samples,))
    return n


def _label_key(label):
    """Hashable key for a label; unhashable labels key by repr."""
    try:
        hash(label)
        return label
    except TypeError:
        return repr(label)


def agreement_signal(samples):
    """Agreement summary for one case's repeated answers.

    samples: the labels one black-box system returned for the
    same case across resamples / paraphrases / perturbations.
    Returns a dict: n, distinct, top_label, runner_up,
    agreement_rate (share of samples equal to the plurality
    label), margin (top share minus runner-up share), entropy
    (normalised, over observed labels), counts (label -> count,
    plurality first). Ties for plurality break by first
    appearance, so the original (first) call wins ties -- pass
    the unperturbed answer first.

    agreement_rate is a stability measure, not a probability of
    being correct. Fit a gate on calibration cases to price it.
    """
    samples = list(samples)
    if len(samples) < 2:
        raise ValueError(
            "need at least two samples per case for an agreement "
            "signal, got %d" % len(samples))
    counts = {}
    order = []
    for label in samples:
        key = _label_key(label)
        if key not in counts:
            counts[key] = [label, 0]
            order.append(key)
        counts[key][1] += 1
    ranked = sorted(order, key=lambda k: -counts[k][1])
    n = len(samples)
    top_label, top_count = counts[ranked[0]]
    runner_up, runner_count = (counts[ranked[1]]
                               if len(ranked) > 1 else (None, 0))
    shares = [counts[k][1] / n for k in ranked]
    entropy = 0.0
    if len(shares) > 1:
        entropy = -sum(p * math.log(p) for p in shares) \
            / math.log(len(shares))
    return {
        "n": n,
        "distinct": len(ranked),
        "top_label": top_label,
        "runner_up": runner_up,
        "agreement_rate": top_count / n,
        "margin": (top_count - runner_count) / n,
        "entropy": entropy,
        "counts": {counts[k][0]: counts[k][1] for k in ranked},
        "basis": "agreement across %d black-box samples; "
                 "stability, not a calibrated probability" % n,
    }


def from_agreement(samples_per_case, gold=None, labels=None,
                   groups=None, case_ids=None,
                   candidate="plurality"):
    """Vote counts -> gate-ready cases.

    samples_per_case: one list of repeated labels per case.
    labels: optional fixed candidate set (flat list). With it,
    every case is a vote-share vector over the same candidates
    (labels never sampled get share 0) and gold may be given as
    labels or indices. Without it, each case's candidates are
    the labels observed for that case, plurality first, and
    gold must be labels (or None / KNOWN_WRONG) -- there is no
    shared index space to give indices in.

    gold: correct label (or index, with labels=) per case, None
    for unknown (excluded downstream), KNOWN_WRONG when the
    plurality label is known wrong. A gold label outside a
    fixed labels= set is an error; without labels=, a gold
    label never sampled becomes known-wrong partial gold --
    the plurality cannot be right, which is all the gate needs.

    candidate="plurality" (default): the majority label is the
    commit candidate. candidate="first": the first sample --
    the answer the pipeline actually produced, before any
    resampling -- is the commit candidate, and each case is
    [share matching it, 0.0], labelled [first label, None]:
    gate it with Gate(score_type="scores", signal="margin"),
    so margin/top1 read the agreement share directly and the
    original answer stays the commit candidate even when a
    majority of resamples disagree with it. Use "first" when
    resamples
    exist only to check the stability of an answer already
    produced (paraphrase/perturbation checks): plurality can
    flip the commit candidate to a label the system never
    chose, inflating the error rate the gate is priced on.
    labels= is not used with candidate="first".

    Returns AdapterResult (cases, gold, labels, groups) with
    .case_ids, like the other adapters. Cases are vote shares;
    use Gate(score_type="probabilities", signal="margin") --
    margin is then top share minus runner-up share, top1 is
    the agreement rate. Warns when every case is unanimous:
    a deterministic system resampled identically, or
    perturbations too weak to move it, produce agreement 1.0
    everywhere and no signal at all.
    """
    samples_per_case = [list(s) for s in samples_per_case]
    n_cases = len(samples_per_case)
    if n_cases == 0:
        raise ValueError("no cases: samples_per_case is empty")
    for name, values in (("gold", gold), ("groups", groups),
                         ("case_ids", case_ids)):
        if values is not None and len(values) != n_cases:
            raise ValueError(
                "%s must align with samples_per_case (%d vs %d)"
                % (name, len(values), n_cases))
    if candidate not in ("plurality", "first"):
        raise ValueError(
            "candidate must be 'plurality' or 'first', got %r"
            % (candidate,))
    if candidate == "first" and labels is not None:
        raise ValueError(
            "labels= is not used with candidate='first' (cases "
            "are binary match/mismatch shares)")
    fixed = list(labels) if labels is not None else None
    if fixed is not None:
        if len(fixed) < 2:
            raise ValueError("labels needs at least two candidates")
        fixed_keys = [_label_key(lab) for lab in fixed]
        if len(set(fixed_keys)) != len(fixed_keys):
            raise ValueError("labels contains duplicates")
    cases, out_labels, out_gold = [], [], []
    unanimous = 0
    for i, samples in enumerate(samples_per_case):
        sig = agreement_signal(samples)
        if sig["distinct"] == 1:
            unanimous += 1
        counts = sig["counts"]
        if candidate == "first":
            first = samples[0]
            share = counts[first] / sig["n"] \
                if first in counts else 0.0
            # counts keys are labels; unhashable first labels key
            # by repr there, so recount directly to be safe.
            share = sum(1 for s in samples
                        if _label_key(s) == _label_key(first)) \
                / sig["n"]
            case = [share, 0.0]
            case_labels = [first, None]
            cases.append(case)
            out_labels.append(case_labels)
            g = gold[i] if gold is not None else None
            if g is None or (isinstance(g, str)
                             and g in (KNOWN_WRONG, "!wrong")):
                out_gold.append(g if g is None else KNOWN_WRONG)
            elif _label_key(g) == _label_key(first):
                out_gold.append(0)
            else:
                out_gold.append(KNOWN_WRONG)
            continue
        if fixed is not None:
            case_labels = list(fixed)
            by_key = {_label_key(lab): c
                      for lab, c in counts.items()}
            extra = [lab for lab in counts
                     if _label_key(lab) not in set(fixed_keys)]
            if extra:
                raise ValueError(
                    "case %d sampled label(s) %r outside the "
                    "fixed labels set; extend labels or drop it "
                    "to use observed labels per case"
                    % (i, extra))
            case = [by_key.get(k, 0) / sig["n"] for k in fixed_keys]
        else:
            case_labels = list(counts)
            if len(case_labels) == 1:
                # Gate cases need >= 2 candidates. A unanimous
                # case gets a zero-share placeholder runner-up,
                # labelled None so it is never mistaken for a
                # real alternative the system produced.
                case_labels = case_labels + [None]
                case = [1.0, 0.0]
            else:
                case = [counts[lab] / sig["n"]
                        for lab in case_labels]
        cases.append(case)
        out_labels.append(case_labels)
        out_gold.append(_agreement_gold(
            gold[i] if gold is not None else None,
            case_labels, fixed, i))
    if unanimous == n_cases:
        warnings.warn(
            "every case is unanimous across samples: agreement "
            "carries no signal here. A deterministic system "
            "called repeatedly on identical input always agrees "
            "with itself -- vary something between calls "
            "(sampling temperature, paraphrase, perturbation) "
            "or the gate has nothing to price.",
            UserWarning, stacklevel=2)
    return AdapterResult(
        cases, out_gold, out_labels,
        list(groups) if groups is not None else [None] * n_cases,
        case_ids=list(case_ids) if case_ids is not None else None)


def _agreement_gold(gold, case_labels, fixed, i):
    if gold is None:
        return None
    if isinstance(gold, str) and gold in (KNOWN_WRONG, "!wrong"):
        return KNOWN_WRONG
    if fixed is not None and isinstance(gold, int) \
            and not isinstance(gold, bool):
        if not 0 <= gold < len(fixed):
            raise ValueError(
                "gold index %d out of range for %d labels (case %d)"
                % (gold, len(fixed), i))
        return gold
    keys = [_label_key(lab) for lab in case_labels]
    key = _label_key(gold)
    if key in keys:
        return keys.index(key)
    if fixed is not None:
        raise ValueError(
            "gold label %r (case %d) is outside the fixed labels "
            "set" % (gold, i))
    # Never sampled: plurality is certainly wrong.
    return KNOWN_WRONG


@dataclass
class SampleResult:
    """One case sampled through a black-box predict function."""
    label: object            # plurality label (commit candidate)
    samples: list            # every label returned, first = original
    counts: dict             # label -> count, plurality first
    agreement_rate: float
    margin: float            # top share - runner-up share
    runner_up: object = None
    first_label: object = None   # the original pipeline answer
    agreement_with_first: float = 0.0
    n_calls: int = 0         # predict calls actually made
    extra_calls: int = 0     # calls beyond the one the pipeline
                             # would have made anyway
    cached: bool = False
    resample_cost_asks: float = 0.0  # extra_calls priced in asks
    # Illustrative prices assumed for this result, e.g.
    # {"call_cost_in_asks": 0.0} when the sampler was built
    # with illustrative_prices=True and no declared call cost.
    # Empty when the call cost was declared.
    prices_assumed: dict = field(default_factory=dict,
                                 compare=False)
    basis: str = field(default=(
        "agreement across black-box samples; stability, not a "
        "calibrated probability"))

    @property
    def illustrative_prices(self):
        return bool(self.prices_assumed)


class BlackBoxSampler:
    """Resample a label-only predict function; price the extra calls.

    predict(x) returns one label -- no scores. sample(x) calls
    it n_samples times: once on x itself, then on perturb(x,
    rng, i) for i = 1..n_samples-1 when perturb is given
    (paraphrase / input perturbation), or on x again when it is
    not (stochastic decoding). The plurality label is the commit
    candidate; agreement_rate / margin feed the gate via
    from_agreement() or decide().

    Cost accounting: the pipeline would have made one call
    anyway, so extra_calls = n_samples - 1 per uncached case.
    call_cost_in_asks prices one extra call in units of one ask
    (the gate's loss unit): if an API call costs a tenth of a
    human clarification, call_cost_in_asks=0.1, and each case's
    resampling costs (n_samples - 1) * 0.1 asks, charged
    whether the gate then commits or asks. net_delta_l()
    subtracts that from a gross delta_L. It has no silent
    default (breaking change): omitting call_cost_in_asks
    raises, unless illustrative_prices=True, which assumes
    the old default call_cost_in_asks=0 (free resampling,
    gross-only numbers) as an explicitly illustrative price
    -- recorded in ``prices_assumed`` on the sampler, every
    SampleResult and cost_summary(). Pass
    call_cost_in_asks=0 explicitly to declare free
    resampling as your own price. Loss model:
    docs/reliability.md.

    Caching: identical inputs (by cache_key(x), default the
    input itself when hashable, else repr) reuse stored samples
    and make no new calls. Note the consequence: a cached case
    re-decided later reuses the old agreement, so cache only
    within a batch or a stable deployment window, and clear()
    when the underlying system changes.

    Seeds: rng is seeded once (seed=) and advanced per
    perturbation, so a sample_many() run is reproducible given
    the same predict behaviour; a stochastic predict is only as
    reproducible as its own seeding, which this wrapper cannot
    control -- record the seed and n_samples with any result.
    """

    def __init__(self, predict, n_samples=5, perturb=None,
                 seed=0, cache=True, cache_key=None,
                 call_cost_in_asks=None,
                 illustrative_prices=False):
        if not callable(predict):
            raise ValueError("predict must be callable")
        if perturb is not None and not callable(perturb):
            raise ValueError("perturb must be callable or None")
        self.predict = predict
        self.n_samples = _validate_n_samples(n_samples)
        self.perturb = perturb
        self.seed = seed
        self._rng = random.Random(seed)
        self.cache_enabled = bool(cache)
        self.cache_key = cache_key
        prices, self.prices_assumed = _no_silent_prices(
            {"call_cost_in_asks": (call_cost_in_asks, 0.0)},
            illustrative_prices, "scorefree BlackBoxSampler")
        call_cost_in_asks = prices["call_cost_in_asks"]
        self.illustrative_prices = bool(self.prices_assumed)
        cost = _as_finite_float(call_cost_in_asks,
                                "call_cost_in_asks")
        if cost < 0:
            raise ValueError("call_cost_in_asks must be >= 0")
        self.call_cost_in_asks = cost
        self._cache = {}
        self.total_calls = 0
        self.total_extra_calls = 0
        self.cache_hits = 0
        self.cases_sampled = 0

    def _key(self, x):
        if self.cache_key is not None:
            return self.cache_key(x)
        try:
            hash(x)
            return x
        except TypeError:
            return repr(x)

    def sample(self, x):
        """Sample one case; returns a SampleResult."""
        key = self._key(x) if self.cache_enabled else None
        if self.cache_enabled and key in self._cache:
            stored = self._cache[key]
            self.cache_hits += 1
            self.cases_sampled += 1
            return SampleResult(
                label=stored.label, samples=list(stored.samples),
                counts=dict(stored.counts),
                agreement_rate=stored.agreement_rate,
                margin=stored.margin, runner_up=stored.runner_up,
                first_label=stored.first_label,
                agreement_with_first=stored.agreement_with_first,
                n_calls=0, extra_calls=0, cached=True,
                resample_cost_asks=0.0,
                prices_assumed=dict(stored.prices_assumed))
        samples = [self.predict(x)]
        for i in range(1, self.n_samples):
            xi = self.perturb(x, self._rng, i) \
                if self.perturb is not None else x
            samples.append(self.predict(xi))
        sig = agreement_signal(samples)
        extra = self.n_samples - 1
        result = SampleResult(
            label=sig["top_label"], samples=samples,
            counts=sig["counts"],
            agreement_rate=sig["agreement_rate"],
            margin=sig["margin"], runner_up=sig["runner_up"],
            first_label=samples[0],
            agreement_with_first=sum(
                1 for v in samples
                if _label_key(v) == _label_key(samples[0]))
            / len(samples),
            n_calls=self.n_samples, extra_calls=extra,
            cached=False,
            resample_cost_asks=extra * self.call_cost_in_asks,
            prices_assumed=dict(self.prices_assumed))
        self.total_calls += self.n_samples
        self.total_extra_calls += extra
        self.cases_sampled += 1
        if self.cache_enabled:
            self._cache[key] = result
        return result

    def sample_many(self, inputs, gold=None, labels=None,
                    groups=None, case_ids=None,
                    candidate="plurality"):
        """Sample many cases -> (AdapterResult, [SampleResult]).

        The AdapterResult feeds Gate(score_type="probabilities")
        directly and carries the sampler's illustrative_prices/
        prices_assumed label as attributes; gold/labels/groups/
        case_ids pass through to from_agreement(). Warns when
        every case is unanimous (deterministic black box /
        perturbations too weak).
        """
        inputs = list(inputs)
        results = [self.sample(x) for x in inputs]
        adapted = from_agreement(
            [r.samples for r in results], gold=gold, labels=labels,
            groups=groups, case_ids=case_ids, candidate=candidate)
        # The AdapterResult carries the sampler's assumed-price
        # label: resampling priced on an illustrative call
        # cost must not read as caller-priced downstream.
        adapted.prices_assumed = dict(self.prices_assumed)
        adapted.illustrative_prices = bool(self.prices_assumed)
        adapted.price_label = _assumed_label(self.prices_assumed)
        return adapted, results

    def decide(self, x, gate, labels=None, candidate="plurality",
               **decide_kwargs):
        """Sample one case and run it through a fitted gate.

        gate must be fitted on agreement cases from the same
        n_samples / perturbation setup (Gate(score_type=
        "probabilities") for candidate="plurality";
        Gate(score_type="scores", signal="margin") for
        candidate="first", which gates the original answer).
        Returns (Decision, SampleResult);
        Decision.label is the plurality label, and the runner-up
        label is on the SampleResult for the clarification
        question. The resampling cost is on the SampleResult --
        it is spent whether the gate commits or asks. The
        Decision carries the sampler's illustrative_prices/
        prices_assumed label merged with any gate assumed
        prices (detail, provenance and attributes).
        """
        result = self.sample(x)

        def labelled(decision):
            # Merge the sampler's assumed call-cost label into
            # the gate Decision (detail + provenance +
            # attributes), alongside any gate assumed prices.
            assumed = dict(
                (getattr(decision, "detail", None) or {}).get(
                    "prices_assumed") or {})
            assumed.update(self.prices_assumed)
            label = _price_label(assumed)
            if getattr(decision, "detail", None) is None:
                decision.detail = {}
            decision.detail.update(label)
            if getattr(decision, "provenance", None) is None:
                decision.provenance = {}
            decision.provenance.update(label)
            decision.prices_assumed = dict(assumed)
            decision.illustrative_prices = bool(assumed)
            if self.prices_assumed:
                note = _assumed_label(self.prices_assumed)
                decision.caveat = (
                    "%s; %s" % (decision.caveat, note)
                    if getattr(decision, "caveat", None)
                    else note)
            return decision

        if candidate == "first":
            if labels is not None:
                raise ValueError(
                    "labels= is not used with candidate='first'")
            case = [result.agreement_with_first, 0.0]
            decision = gate.decide(
                case, labels=[result.first_label, None],
                **decide_kwargs)
            return labelled(decision), result
        if candidate != "plurality":
            raise ValueError(
                "candidate must be 'plurality' or 'first', got %r"
                % (candidate,))
        if labels is not None:
            case_labels = list(labels)
            by_key = {_label_key(lab): c
                      for lab, c in result.counts.items()}
            case = [by_key.get(_label_key(lab), 0) / self.n_samples
                    for lab in case_labels]
        else:
            case_labels = list(result.counts)
            if len(case_labels) == 1:
                case_labels = case_labels + [None]
                case = [1.0, 0.0]
            else:
                case = [result.counts[lab] / self.n_samples
                        for lab in case_labels]
        decision = gate.decide(case, labels=case_labels,
                               **decide_kwargs)
        return labelled(decision), result

    def clear_cache(self):
        self._cache.clear()

    def cost_summary(self):
        """Calls made and resampling cost, in ask units."""
        return {
            "cases_sampled": self.cases_sampled,
            "total_calls": self.total_calls,
            "extra_calls": self.total_extra_calls,
            "cache_hits": self.cache_hits,
            "n_samples": self.n_samples,
            "call_cost_in_asks": self.call_cost_in_asks,
            "prices_assumed": dict(self.prices_assumed),
            "illustrative_prices": bool(self.prices_assumed),
            "price_label": _assumed_label(self.prices_assumed),
            "resample_cost_asks_total":
                self.total_extra_calls * self.call_cost_in_asks,
            "resample_cost_asks_per_case": (
                self.total_extra_calls * self.call_cost_in_asks
                / self.cases_sampled if self.cases_sampled else None),
            "basis": ("extra calls beyond the one call the "
                      "pipeline would have made; priced at "
                      "call_cost_in_asks each"
                      if self.call_cost_in_asks else
                      "call_cost_in_asks=0%s: resampling cost "
                      "unpriced, delta_L figures are gross"
                      % (" assumed illustrative (free "
                         "resampling was not declared)"
                         if self.prices_assumed else "")),
        }


def net_delta_l(delta_l, n_samples, call_cost_in_asks):
    """Gross delta_L minus the resampling cost that bought it.

    delta_l is in ask units per case (negative is good). Each
    case paid (n_samples - 1) extra calls at call_cost_in_asks
    asks each, committed or not, so the net saving is
    delta_l + (n_samples - 1) * call_cost_in_asks. A score-free
    gate whose gross delta_L is smaller than its resampling
    bill loses money at that call price -- read this number,
    not the gross one, before deploying. call_cost_in_asks is
    required with no default and no illustrative form: the
    return is a bare float, so an assumed price could not be
    labelled in the output.
    """
    n = _validate_n_samples(n_samples)
    cost = _as_finite_float(call_cost_in_asks, "call_cost_in_asks")
    if cost < 0:
        raise ValueError("call_cost_in_asks must be >= 0")
    return delta_l + (n - 1) * cost


def text_signals(text):
    """Weak output-only signals from one text answer.

    Returns length (chars/words), hedging-marker count and
    density, question marks, and weak_uncertainty in [0, 1]
    (hedge density scaled, higher = more hedged). This is a
    suspicion ranker only: hedging style varies by model,
    prompt and domain, length correlates with difficulty in
    both directions, and neither was ever a probability.
    Validate it against labelled outcomes on your own system
    (AUROC vs errors) before letting it near a threshold; the
    agreement signal is the score-free signal with evidence
    behind it, this one is an auxiliary.
    """
    if not isinstance(text, str):
        raise ValueError("text_signals needs a string, got %s"
                         % type(text).__name__)
    words = _WORD.findall(text.lower())
    lowered = " " + " ".join(words) + " "
    hedges = sum(lowered.count(" " + h + " ") for h in _HEDGES)
    density = hedges / max(1, len(words))
    return {
        "chars": len(text),
        "words": len(words),
        "hedge_count": hedges,
        "hedge_density": density,
        "question_marks": text.count("?"),
        # Saturating scale: ~3 hedges per 20 words reads as 0.5.
        "weak_uncertainty": density / (density + 0.15)
        if density else 0.0,
        "basis": "weak output-only signal (length/hedging); "
                 "suspicion ranking only, not a probability "
                 "and not a substitute for agreement or scores",
    }


def rank_by_text_uncertainty(texts, case_ids=None):
    """Rank text answers most-hedged first (weak signal only).

    Returns rows (index, case_id, weak_uncertainty, words,
    hedge_count, basis) sorted by weak_uncertainty descending,
    ties by shorter answer first. For review queues where no
    scores and no resampling exist; validate against labels
    before trusting the order.
    """
    texts = list(texts)
    if case_ids is not None and len(case_ids) != len(texts):
        raise ValueError("case_ids must align with texts")
    rows = []
    for i, text in enumerate(texts):
        sig = text_signals(text)
        rows.append({
            "index": i,
            "case_id": case_ids[i] if case_ids is not None else None,
            "weak_uncertainty": sig["weak_uncertainty"],
            "words": sig["words"],
            "hedge_count": sig["hedge_count"],
            "basis": sig["basis"],
        })
    rows.sort(key=lambda r: (-r["weak_uncertainty"], r["words"],
                             r["index"]))
    return rows
