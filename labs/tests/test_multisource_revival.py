"""Revival pieces: earned penalty, triage-only, reliability.

The always-on disagreement penalty helped on BANKING77 and was
not demonstrated on AG News / FEVER / HotpotQA (2026-12-22),
where dissent was uninformative or anti-predictive. These
tests pin the guard behaviour: penalise only when calibration
dissent predicts error under the stated criterion, abstain
explicitly otherwise, rank conflict without deciding in
triage-only mode, and weight sources by calibration accuracy
only as a declared option.
"""
import random
import warnings

import pytest

from commit_or_ask import Gate, evaluate
from commit_or_ask_labs.multisource import (
    EarnedPenalty,
    ReliabilityWeights,
    disagreement_report,
    disagreement_triage,
    earned_penalty,
    fuse_sources,
    reliability_weights,
)


def informative_sources(n, rng):
    """A confident, wrong 30%; B right, conflicts when A wrong."""
    a_cases, b_cases, gold = [], [], []
    for i in range(n):
        truth = i % 2
        pick = 1 - truth if rng.random() < 0.3 else truth
        a = [0.1, 0.1]
        a[pick] = 0.9
        b = [0.15, 0.15]
        b[truth] = 0.85
        a_cases.append(a)
        b_cases.append(b)
        gold.append(truth)
    return a_cases, b_cases, gold


def test_earned_penalty_applies_when_dissent_predicts_error():
    rng = random.Random(1)
    cal_a, cal_b, cal_gold = informative_sources(600, rng)
    test_a, test_b, test_gold = informative_sources(600, rng)
    cal = fuse_sources([cal_a, cal_b], fusion="primary")
    test = fuse_sources([test_a, test_b], fusion="primary")
    verdict = earned_penalty(cal, cal_gold, mode="penalty")
    assert isinstance(verdict, EarnedPenalty)
    assert verdict.verdict == "apply"
    assert verdict.applies
    assert verdict.strength == 1.0
    assert verdict.auroc_disagreement > 0.9
    assert verdict.error_rate_disagree > verdict.error_rate_agree
    assert all(r.startswith("pass") for r in verdict.reasons)
    assert "apply" in verdict.summary()
    # Applying the verdict is exactly the penalised cases.
    assert verdict.apply(cal) == cal.penalised(1.0)
    assert verdict.penalised(test) == test.penalised(1.0)
    assert verdict.to_dict()["verdict"] == "apply"
    # FusionResult convenience shape agrees.
    assert cal.earned_penalty(cal_gold, mode="penalty").verdict == "apply"
    # default is triage-only since 2026-12-30
    assert cal.earned_penalty(cal_gold).verdict == "triage_only"
    # And the earned cases price conflict in the ordinary gate.
    results = {}
    for name, cal_cases, test_cases in (
            ("margin_only", cal.cases, test.cases),
            ("earned", verdict.apply(cal), verdict.apply(test))):
        gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate.fit(cal_cases, cal_gold, ask_budget=0.30)
        results[name] = evaluate(
            gate, test_cases, test_gold,
            threshold_names=["ask_budget=0.3"], n_boot=0)
    plain = results["margin_only"]["by_threshold"]["ask_budget=0.3"]
    earned = results["earned"]["by_threshold"]["ask_budget=0.3"]
    assert earned["delta_L"] < plain["delta_L"]


def test_earned_penalty_abstains_when_dissent_anti_predicts():
    # Disagreement high exactly where the commit is correct:
    # the FEVER pattern. Penalising would spend asks wrongly.
    cases = [[0.9, 0.1]] * 50 + [[0.6, 0.4]] * 50
    disagreement = [0.9] * 50 + [0.0] * 50
    gold = [0] * 50 + [1] * 50
    verdict = earned_penalty(cases, gold, mode="penalty",
                             disagreement=disagreement)
    assert verdict.verdict == "abstain"
    assert not verdict.applies
    assert verdict.strength == 0.0
    assert verdict.requested_strength == 1.0
    assert verdict.auroc_disagreement == 0.0
    assert any(r.startswith("fail") and "AUROC" in r
               for r in verdict.reasons)
    assert any("abstaining" in r for r in verdict.reasons)
    # Abstention preserves the margin-only cases exactly.
    assert verdict.apply(cases, disagreement) == cases


def test_earned_penalty_abstains_without_evidence():
    rng = random.Random(2)
    cal_a, cal_b, cal_gold = informative_sources(600, rng)
    cal = fuse_sources([cal_a, cal_b], fusion="primary")
    # No gold at all: abstain, never penalise on no evidence.
    no_gold = earned_penalty(cal, mode="penalty")
    assert no_gold.verdict == "abstain"
    assert no_gold.auroc_disagreement is None
    assert no_gold.apply(cal) == cal.cases
    # Too few known cases in a subset, by a declared criterion.
    thin = earned_penalty(cal, cal_gold, mode="penalty", min_subset=10000)
    assert thin.verdict == "abstain"
    assert any("at least 10000" in r for r in thin.reasons)
    # A declared stricter AUROC bar is honoured.
    strict = earned_penalty(cal, cal_gold, mode="penalty", min_auroc=1.0)
    assert strict.verdict in ("apply", "abstain")
    if strict.auroc_disagreement < 1.0:
        assert strict.verdict == "abstain"
    # Single-class gold: AUROC undefined, abstain.
    one_class = earned_penalty(
        [[0.9, 0.1]] * 80, [0] * 80, mode="penalty",
        disagreement=[0.0] * 40 + [0.9] * 40)
    assert one_class.verdict == "abstain"
    assert one_class.auroc_disagreement is None
    # Unknown gold excluded; known-wrong counts as error.
    partial_gold = [None] * 300 + cal_gold[300:]
    partial = earned_penalty(cal, partial_gold, mode="penalty")
    assert partial.n_known == 300


def test_triage_only_mode_never_penalises():
    rng = random.Random(1)
    cal_a, cal_b, cal_gold = informative_sources(600, rng)
    cal = fuse_sources([cal_a, cal_b], fusion="primary")
    verdict = earned_penalty(cal, cal_gold, mode="triage_only")
    # Criterion would have passed; triage-only still abstains
    # from pricing, and says so.
    assert verdict.verdict == "triage_only"
    assert verdict.strength == 0.0
    assert verdict.auroc_disagreement > 0.9
    assert any("triage_only" in r for r in verdict.reasons)
    assert verdict.apply(cal) == cal.cases
    rows = verdict.triage(cal, limit=5)
    assert len(rows) == 5
    assert all(row["top_disagreement"] == 1.0 for row in rows)


def test_disagreement_triage_ranks_without_deciding():
    a = [[0.9, 0.1], [0.6, 0.4], [0.7, 0.2, 0.1],
         [0.55, 0.45]]
    b = [[0.1, 0.9], [0.55, 0.45], [0.2, 0.7, 0.1],
         [0.5, 0.5]]
    result = fuse_sources([a, b])
    before = [list(case) for case in result.cases]
    rows = disagreement_triage(result, case_ids=list("wxyz"))
    assert [row["rank"] for row in rows] == [1, 2, 3, 4]
    disagreements = [row["disagreement"] for row in rows]
    assert disagreements == sorted(disagreements, reverse=True)
    assert rows[0]["index"] == 0  # head-on conflict first
    assert rows[0]["source_choices"] == [0, 1]
    assert rows[0]["case_id"] == "w"
    assert rows[0]["scores"] == result.cases[0]
    # Triage changed nothing.
    assert result.cases == before
    # limit / share / min_disagreement caps.
    assert len(disagreement_triage(result, limit=2)) == 2
    assert len(disagreement_triage(result, share=0.5)) == 2
    assert len(result.disagreement_triage(limit=1)) == 1
    high = disagreement_triage(result, min_disagreement=0.5)
    assert all(row["disagreement"] >= 0.5 for row in high)
    assert disagreement_triage(result, limit=0) == []
    # Plain cases + disagreement shape.
    plain = disagreement_triage(
        [[0.9, 0.1], [0.6, 0.4]], [0.1, 0.8])
    assert plain[0]["index"] == 1
    assert plain[0]["top_disagreement"] is None
    assert plain[0]["source_choices"] is None
    assert plain[0]["margin"] == pytest.approx(0.2)


def picks_to_cases(picks):
    cases = []
    for pick in picks:
        case = [0.1, 0.1]
        case[pick] = 0.9
        cases.append(case)
    return cases


def test_reliability_weights_from_calibration_accuracy():
    # A right 30/40, B right 24/40, gold all candidate 0.
    gold = [0] * 40
    a = picks_to_cases([0] * 30 + [1] * 10)
    b = picks_to_cases([0] * 24 + [1] * 16)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning expected
        weights = reliability_weights([a, b], gold)
    assert isinstance(weights, ReliabilityWeights)
    assert weights.accuracies == pytest.approx([0.75, 0.6])
    assert weights.n_correct == [30, 24]
    assert weights.n_known == [40, 40]
    # Proportional to Laplace-smoothed accuracy: 31/42, 25/42.
    assert weights.weights == pytest.approx([31 / 56, 25 / 56])
    assert sum(weights.weights) == pytest.approx(1.0)
    # Iterable as plain weights for fuse_sources.
    assert list(weights) == weights.weights
    fused = fuse_sources([a, b], weights=weights)
    assert fused.weights == pytest.approx(weights.weights)
    assert fused.reliability is None  # plain weights declared
    # FusionResult shape gives the same weights.
    cal = fuse_sources([a, b])
    assert reliability_weights(cal, gold).weights == \
        pytest.approx(weights.weights)
    assert weights.to_dict()["accuracies"] == \
        pytest.approx([0.75, 0.6])


def test_reliability_declared_option_in_fuse_sources():
    gold = [0] * 40
    a = picks_to_cases([0] * 30 + [1] * 10)
    b = picks_to_cases([0] * 24 + [1] * 16)
    cal = fuse_sources([a, b], weights="reliability",
                       calibration_gold=gold)
    assert cal.weights == pytest.approx([31 / 56, 25 / 56])
    assert cal.reliability is not None
    assert cal.reliability.accuracies == pytest.approx(
        [0.75, 0.6])
    # Test fusion reuses the numbers, does not re-estimate.
    test = fuse_sources([a, b], weights=cal.weights)
    assert test.weights == pytest.approx(cal.weights)
    assert test.reliability is None
    # The declared option must be declared completely.
    with pytest.raises(ValueError, match="calibration_gold"):
        fuse_sources([a, b], weights="reliability")
    with pytest.raises(ValueError, match="only used with"):
        fuse_sources([a, b], calibration_gold=gold)
    with pytest.raises(ValueError, match="declared option"):
        fuse_sources([a, b], weights="accuracy")


def test_reliability_weighting_can_flip_fused_choice():
    # B is usually right; on a conflict case equal weights tie
    # toward A, reliability weights follow B.
    gold = [0] * 40
    a = picks_to_cases([0] * 20 + [1] * 20)
    b = picks_to_cases([0] * 36 + [1] * 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights = reliability_weights([a, b], gold)
    conflict_a = [[0.9, 0.1]]
    conflict_b = [[0.1, 0.9]]
    equal = fuse_sources([conflict_a, conflict_b])
    weighted = fuse_sources([conflict_a, conflict_b],
                            weights=weights)
    assert equal.cases[0] == pytest.approx([0.5, 0.5])
    assert weighted.fused_choices == [1]
    assert weighted.weights[1] > weighted.weights[0]


def test_reliability_gold_shapes_and_warnings():
    # Set-valued gold: either acceptable pick is correct.
    a = picks_to_cases([0, 1, 0, 1] * 10)
    b = picks_to_cases([1, 1, 1, 1] * 10)
    gold = [{0, 1}] * 20 + [0] * 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights = reliability_weights([a, b], gold)
    assert weights.n_known == [40, 40]
    # Unknown and known-wrong gold excluded per source.
    mixed = [0] * 20 + [None] * 10 + ["wrong"] * 10
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights = reliability_weights([a, b], mixed)
    assert weights.n_known == [20, 20]
    # Below-chance source and thin calibration warn.
    gold = [0] * 10
    a = picks_to_cases([0] * 9 + [1])
    b = picks_to_cases([1] * 8 + [0] * 2)
    with pytest.warns(UserWarning, match="below chance"):
        weights = reliability_weights([a, b], gold)
    assert any(w["code"] == "source_at_or_below_chance"
               for w in weights.warnings)
    assert any(w["code"] == "reliability_thin_calibration"
               for w in weights.warnings)
    # No known gold for a source: refuse, do not invent weights.
    with pytest.raises(ValueError, match="no known-gold"):
        reliability_weights([a, b], [None] * 10)
    with pytest.raises(ValueError, match="need calibration gold"):
        reliability_weights([a, b])
    with pytest.raises(ValueError, match="align"):
        reliability_weights([a, b], [0] * 3)


def test_set_valued_gold_in_report_and_earned_penalty():
    cases = [[0.9, 0.1]] * 50 + [[0.55, 0.45]] * 50
    disagreement = [0.0] * 50 + [0.9] * 50
    # Second half: acceptable set excludes the fused pick.
    gold = [{0, 1}] * 50 + [{1}] * 50
    report = disagreement_report(cases, disagreement, gold=gold)
    assert report["error_rate"] == pytest.approx(0.5)
    assert report["auroc_disagreement"] == pytest.approx(1.0)
    verdict = earned_penalty(cases, gold, mode="penalty",
                             disagreement=disagreement)
    assert verdict.verdict == "apply"
    with pytest.raises(ValueError, match="gold set is empty"):
        disagreement_report(cases, disagreement,
                            gold=[set()] * 100)


def test_revival_validation_errors():
    rng = random.Random(1)
    cal_a, cal_b, cal_gold = informative_sources(60, rng)
    cal = fuse_sources([cal_a, cal_b], fusion="primary")
    with pytest.raises(ValueError, match="mode must be"):
        earned_penalty(cal, cal_gold, mode="always")
    with pytest.raises(ValueError, match="strength must be"):
        earned_penalty(cal, cal_gold, strength=-1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        earned_penalty(cal, cal_gold, min_auroc=1.5)
    with pytest.raises(ValueError, match="min_subset"):
        earned_penalty(cal, cal_gold, min_subset=0)
    with pytest.raises(ValueError, match="not both"):
        earned_penalty(cal, cal_gold, disagreement=[0.0] * 60)
    with pytest.raises(ValueError, match="needs a calibration"):
        earned_penalty(cal.cases, cal_gold)
    verdict = earned_penalty(cal, cal_gold, mode="penalty", min_subset=5)
    with pytest.raises(ValueError, match="not both"):
        verdict.apply(cal, disagreement=[0.0] * 60)
    with pytest.raises(ValueError, match="limit or share"):
        disagreement_triage(cal, limit=1, share=0.5)
    with pytest.raises(ValueError, match="limit must be"):
        disagreement_triage(cal, limit=-1)
    with pytest.raises(ValueError, match="case_ids must align"):
        disagreement_triage(cal, case_ids=["only"])
    with pytest.raises(ValueError, match="needs a FusionResult"):
        disagreement_triage(cal.cases)
    with pytest.raises(ValueError, match="score_types only"):
        reliability_weights(cal, cal_gold,
                            score_types="probabilities")
