import math
import random
import warnings

import pytest

from commit_or_ask import Gate, evaluate, triage
from commit_or_ask_labs.multisource import (
    FUSION_METHODS,
    FusionResult,
    apply_disagreement,
    disagreement_report,
    fuse_sources,
)

A = [[0.9, 0.1], [0.6, 0.4], [0.7, 0.2, 0.1]]
B = [[0.1, 0.9], [0.55, 0.45], [0.2, 0.7, 0.1]]


def test_mean_prob_fusion_and_disagreement_components():
    result = fuse_sources([A, B])
    assert isinstance(result, FusionResult)
    assert result.cases[0] == pytest.approx([0.5, 0.5])
    assert result.cases[1] == pytest.approx([0.575, 0.425])
    for case in result.cases:
        assert sum(case) == pytest.approx(1.0)
    assert result.source_choices == [[0, 1], [0, 0], [0, 1]]
    assert result.top_disagreement == [1.0, 0.0, 1.0]
    # JS divergence: identical distributions 0, disjoint 1.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = fuse_sources([[[0.5, 0.5]], [[0.5, 0.5]]])
    assert same.js_divergence == [0.0]
    assert same.disagreement == [0.0]
    disjoint = fuse_sources([[[1.0, 0.0]], [[0.0, 1.0]]])
    assert disjoint.js_divergence == pytest.approx([1.0])
    assert disjoint.disagreement == pytest.approx([1.0])
    for top, js, dis in zip(result.top_disagreement,
                            result.js_divergence,
                            result.disagreement):
        assert dis == pytest.approx(0.5 * top + 0.5 * js)
        assert 0.0 <= dis <= 1.0
    # Same top choice, very different spread: JS still fires.
    spread = fuse_sources([[[0.99, 0.01]], [[0.51, 0.49]]])
    assert spread.top_disagreement == [0.0]
    assert spread.disagreement[0] > 0.1


def test_weights_and_score_types():
    result = fuse_sources([A, B], weights=[3, 1])
    assert result.weights == pytest.approx([0.75, 0.25])
    assert result.cases[0] == pytest.approx([0.7, 0.3])
    logits = fuse_sources(
        [[[2.0, 0.0]], [[0.0, 2.0]]], score_types="logits")
    assert logits.cases[0] == pytest.approx([0.5, 0.5])
    assert logits.score_types == ["logits", "logits"]
    mixed = fuse_sources(
        [[[2.0, 0.0]], [[0.1, 0.9]]],
        score_types=["logits", "probabilities"])
    assert mixed.fused_choices[0] in (0, 1)
    with pytest.warns(UserWarning, match="softmaxed"):
        fuse_sources([[[0.9, 0.1]], [[0.8, 0.2]]],
                     score_types=["scores", "probabilities"])
    with pytest.warns(UserWarning, match="renormalised"):
        fuse_sources([[[0.45, 0.05]], [[0.4, 0.1]]])


def test_geometric_rank_primary_fusions():
    geo = fuse_sources([A, B], fusion="geometric")
    assert geo.cases[1][0] > 0.5  # both prefer 0, sharpened
    assert sum(geo.cases[1]) == pytest.approx(1.0)
    # Zero vetoes; every candidate vetoed falls back to mean.
    with pytest.warns(UserWarning, match="vetoed"):
        veto = fuse_sources([[[1.0, 0.0]], [[0.0, 1.0]]],
                            fusion="geometric")
    assert veto.cases[0] == pytest.approx([0.5, 0.5])
    assert any(w["code"] == "geometric_veto_fallback"
               for w in veto.warnings)
    rank = fuse_sources([A, B], fusion="rank")
    assert rank.cases[0] == pytest.approx([0.5, 0.5])
    # Agreement with K=2 gives Borda shares, not [1, 0].
    assert rank.cases[1] == pytest.approx([2 / 3, 1 / 3])
    primary = fuse_sources([A, B], fusion="primary",
                           weights=[0.1, 0.9])
    assert all(got == pytest.approx(want)
               for got, want in zip(primary.cases, A))
    assert primary.fused_choices == [0, 0, 0]
    assert primary.top_disagreement == [1.0, 0.0, 1.0]
    assert set(FUSION_METHODS) == {
        "mean_prob", "geometric", "rank", "primary"}


def test_three_sources_pairwise_disagreement():
    sources = [[[0.9, 0.1]], [[0.8, 0.2]], [[0.1, 0.9]]]
    result = fuse_sources(sources)
    # Pairs: (0,1) agree, (0,2) and (1,2) disagree -> 2/3.
    assert result.top_disagreement == pytest.approx([2 / 3])
    report = disagreement_report(result, gold=[0])
    assert report["pairwise_top_agreement"][0][1] == 1.0
    assert report["pairwise_top_agreement"][0][2] == 0.0


def test_identical_and_zero_weight_sources_warn():
    with pytest.warns(UserWarning, match="near-identical"):
        same = fuse_sources([A, [list(c) for c in A]])
    assert same.disagreement == pytest.approx([0.0, 0.0, 0.0])
    assert any(w["code"] == "sources_nearly_identical"
               for w in same.warnings)
    with pytest.warns(UserWarning, match="weight 0"):
        zeroed = fuse_sources([A, B], weights=[1, 0])
    assert all(got == pytest.approx(want)
               for got, want in zip(zeroed.cases, A))
    assert zeroed.disagreement == [0.0, 0.0, 0.0]


def test_apply_disagreement_shrinks_margin_preserves_choice():
    cases = [[0.8, 0.1, 0.1], [0.6, 0.4]]
    out = apply_disagreement(cases, [0.5, 0.0])
    assert out[0] == pytest.approx(
        [0.5 * 0.8 + 0.5 / 3, 0.5 * 0.1 + 0.5 / 3,
         0.5 * 0.1 + 0.5 / 3])
    assert out[1] == pytest.approx([0.6, 0.4])
    # Margin scales by exactly (1 - alpha).
    margin_before = 0.8 - 0.1
    margin_after = out[0][0] - out[0][1]
    assert margin_after == pytest.approx(0.5 * margin_before)
    # strength 0 is the margin-only comparator; alpha caps at
    # 0.999 so maximal conflict never ties candidates at uniform
    # and flips argmax to candidate 0.
    assert apply_disagreement(cases, [1.0, 1.0], strength=0) == \
        [pytest.approx(c) for c in cases]
    capped = apply_disagreement([[0.1, 0.8, 0.1]], 1.0,
                                strength=5.0)
    assert capped[0] == pytest.approx(
        [0.001 * 0.1 + 0.999 / 3, 0.001 * 0.8 + 0.999 / 3,
         0.001 * 0.1 + 0.999 / 3])
    assert capped[0].index(max(capped[0])) == 1
    # Scalar disagreement broadcasts; ordering never flips.
    rng = random.Random(0)
    for _ in range(200):
        case = [rng.random() for _ in range(5)]
        total = sum(case)
        case = [c / total for c in case]
        shrunk = apply_disagreement([case], [rng.random()])[0]
        assert shrunk.index(max(shrunk)) == case.index(max(case))
        assert sum(shrunk) == pytest.approx(1.0)


def test_penalised_cases_price_conflict_in_ordinary_gate():
    # Source A is confident everywhere; B conflicts exactly on
    # the cases where A is wrong. Margin-only fused cases still
    # look confident there; penalised cases should ask.
    rng = random.Random(1)
    cal_a, cal_b, cal_gold = [], [], []
    test_a, test_b, test_gold = [], [], []
    for sink_a, sink_b, sink_gold in (
            (cal_a, cal_b, cal_gold), (test_a, test_b, test_gold)):
        for i in range(600):
            gold = i % 2
            wrong = rng.random() < 0.3
            pick = 1 - gold if wrong else gold
            a = [0.1, 0.1]
            a[pick] = 0.9
            b = [0.15, 0.15]
            b[gold] = 0.85  # B is right; conflicts when A wrong
            sink_a.append(a)
            sink_b.append(b)
            sink_gold.append(gold)
    cal = fuse_sources([cal_a, cal_b], fusion="primary")
    test = fuse_sources([test_a, test_b], fusion="primary")
    results = {}
    for name, cal_cases, test_cases in (
            ("margin_only", cal.cases, test.cases),
            ("penalised", cal.penalised(), test.penalised())):
        gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate.fit(cal_cases, cal_gold, ask_budget=0.30)
        results[name] = evaluate(
            gate, test_cases, test_gold,
            threshold_names=["ask_budget=0.3"], n_boot=0)
    plain = results["margin_only"]["by_threshold"]["ask_budget=0.3"]
    penalised = results["penalised"]["by_threshold"]["ask_budget=0.3"]
    assert results["penalised"]["auroc"] > \
        results["margin_only"]["auroc"]
    assert penalised["delta_L"] < plain["delta_L"]
    assert penalised["wrong_commits_per_100"] < \
        plain["wrong_commits_per_100"]
    rows = triage(test.penalised(), score_type="probabilities",
                  limit=5)
    assert rows[0]["confidence"] <= rows[-1]["confidence"]


def test_disagreement_report_bins_and_subsets():
    # Disagreement perfectly separates errors here.
    cases = [[0.9, 0.1]] * 50 + [[0.55, 0.45]] * 50
    disagreement = [0.0] * 50 + [0.9] * 50
    gold = [0] * 50 + [1] * 50
    report = disagreement_report(cases, disagreement, gold=gold,
                                 bins=5)
    assert report["error_rate"] == pytest.approx(0.5)
    assert report["bins"][0]["error_rate"] == 0.0
    assert report["bins"][-1]["error_rate"] == 1.0
    assert report["bins"][-1]["n"] == 50
    assert report["auroc_disagreement"] == pytest.approx(1.0)
    assert report["subsets"]["agree"]["error_rate"] == 0.0
    assert report["subsets"]["disagree"]["error_rate"] == 1.0
    # No gold: error fields are None, stated in notes.
    bare = disagreement_report(cases, disagreement)
    assert bare["error_rate"] is None
    assert bare["bins"][0]["error_rate"] is None
    assert bare["auroc_disagreement"] is None
    assert any("no gold" in note for note in bare["notes"])
    # Partial gold: unknown excluded, known-wrong counts.
    partial = disagreement_report(
        cases, disagreement, gold=[0] * 25 + [None] * 25
        + ["wrong"] * 50)
    assert partial["n_known"] == 75
    assert partial["error_rate"] == pytest.approx(50 / 75)
    # Custom edges; disagreement exactly 1 lands in the last bin.
    edged = disagreement_report(
        [[0.6, 0.4]], [1.0], gold=[1], bins=[0.0, 0.5, 1.0])
    assert edged["bins"][-1]["n"] == 1
    # FusionResult shape, gold positionally.
    fused = fuse_sources([A, B])
    via_result = disagreement_report(fused, [0, 0, 1])
    assert via_result["subsets"]["disagree"]["n"] == 2
    assert via_result["pairwise_top_agreement"][0][1] == \
        pytest.approx(1 / 3)


def test_validation_errors():
    with pytest.raises(ValueError, match="at least two sources"):
        fuse_sources([A])
    with pytest.raises(ValueError, match="fusion must be"):
        fuse_sources([A, B], fusion="median")
    with pytest.raises(ValueError, match="same cases"):
        fuse_sources([A, B[:2]])
    with pytest.raises(ValueError, match="candidate counts differ"):
        fuse_sources([[[0.5, 0.5]], [[0.3, 0.3, 0.4]]])
    with pytest.raises(ValueError, match="weights must align"):
        fuse_sources([A, B], weights=[1.0])
    with pytest.raises(ValueError, match="non-negative"):
        fuse_sources([A, B], weights=[2.0, -1.0])
    with pytest.raises(ValueError, match="positive sum"):
        fuse_sources([A, B], weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="score_type"):
        fuse_sources([A, B], score_types=["probabilities", "nope"])
    with pytest.raises(ValueError, match="score_types must"):
        fuse_sources([A, B], score_types=["logits"] * 3)
    with pytest.raises(ValueError, match="negative probability"):
        fuse_sources([[[-0.1, 1.1]], [[0.5, 0.5]]])
    with pytest.raises(ValueError, match="finite"):
        fuse_sources([[[math.nan, 0.5]], [[0.5, 0.5]]])
    with pytest.raises(ValueError, match="at least two candidate"):
        fuse_sources([[[1.0]], [[1.0]]])
    with pytest.raises(ValueError, match="strength must be >= 0"):
        apply_disagreement([[0.5, 0.5]], [0.5], strength=-1)
    with pytest.raises(ValueError, match="must align"):
        apply_disagreement([[0.5, 0.5]], [0.1, 0.2])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        apply_disagreement([[0.5, 0.5]], [1.5])
    with pytest.raises(ValueError, match="negative probability"):
        apply_disagreement([[-0.1, 1.1]], [0.5])
    with pytest.raises(ValueError, match="bin edges"):
        disagreement_report([[0.5, 0.5]], [0.5], bins=[0.0, 0.5])
    with pytest.raises(ValueError, match="gold must align"):
        disagreement_report([[0.5, 0.5]], [0.5], gold=[0, 1])
    with pytest.raises(ValueError, match="out of range"):
        disagreement_report([[0.5, 0.5]], [0.5], gold=[2])


def test_disagreement_report_warns_when_anti_predictive():
    # disagreement high exactly where the commit is correct
    cases = [[0.9, 0.1]] * 20 + [[0.6, 0.4]] * 20
    disagreement = [0.9] * 20 + [0.0] * 20
    gold = [0] * 20 + [1] * 20
    report = disagreement_report(cases, disagreement, gold=gold)
    assert report["auroc_disagreement"] < 0.5
    assert any("anti-predicts" in n for n in report["notes"])
