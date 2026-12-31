"""Assurance bundle: certified ceilings, recalibrators, AURC,
sensitivity / break-even (2026-12-30 lit-review bundle)."""
import math
import random

import pytest

from commit_or_ask import (
    Gate, apply_recalibrator, aurc_report, break_even_prices,
    certified_threshold, crc_threshold, evaluate, recalibrate,
    sensitivity_curves,
)
from commit_or_ask.assurance import _binom_cdf, _crossings


def make_cases(rng, n, strength=0.45, base=0.55):
    """Margin m ~ U(0,1); P(correct) = base + strength*m."""
    cases, gold = [], []
    for _ in range(n):
        m = rng.random()
        correct = rng.random() < base + strength * m
        cases.append([(1 + m) / 2, (1 - m) / 2])
        gold.append(0 if correct else 1)
    return cases, gold


def test_binom_cdf_matches_comb():
    for n, p in ((10, 0.3), (100, 0.05), (500, 0.5)):
        for k in (0, n // 4, n // 2, n - 1):
            exact = sum(
                math.comb(n, i) * p ** i * (1 - p) ** (n - i)
                for i in range(k + 1))
            assert _binom_cdf(k, n, p) == pytest.approx(
                exact, rel=1e-9)


def test_certified_wrong_commit_cheapest_ask_and_guarantee():
    rng = random.Random(0)
    cases, gold = make_cases(rng, 3000)
    r = certified_threshold(
        cases, gold, alpha=0.01, delta=0.10,
        metric="wrong_commit_rate", score_type="probabilities")
    assert r["chosen"] is not None
    assert r["correction"] == "fixed_sequence"
    assert r["guarantee"]["type"] == "high_probability"
    assert "delta_L" in r["guarantee"]["does_not_cover"]
    # Cheapest-ask: no certified threshold asks less.
    assert r["chosen"]["ask_rate"] == min(
        c["ask_rate"] for c in r["certified"])
    # Certification costs asks vs the point-estimate ceiling.
    assert r["insurance_extra_ask_rate"] >= -1e-9
    assert r["chosen_threshold"] >= \
        r["point_estimate_threshold"] - 0.01


def test_certified_selective_risk_holm_and_empty_commit_never():
    rng = random.Random(1)
    cases, gold = make_cases(rng, 4000, strength=0.44, base=0.55)
    r = certified_threshold(
        cases, gold, alpha=0.10, delta=0.10,
        metric="selective_risk", score_type="probabilities")
    assert r["correction"] == "holm"
    for c in r["certified"]:
        assert c["committed"] > 0
        assert c["selective_risk"] is not None


def test_certified_none_is_fallback_not_certificate():
    rng = random.Random(2)
    cases, gold = make_cases(rng, 300, strength=0.0, base=0.6)
    r = certified_threshold(
        cases, gold, alpha=0.01, delta=0.05,
        metric="selective_risk", score_type="probabilities")
    assert r["chosen"] is None
    assert r["only_always_ask"] is True
    assert "not a certificate" in r["fallback"]


def test_total_loss_certification_refused():
    rng = random.Random(3)
    cases, gold = make_cases(rng, 100)
    with pytest.raises(ValueError, match="non-monotone"):
        certified_threshold(cases, gold, metric="total_loss",
                            score_type="probabilities")
    with pytest.raises(ValueError, match="non-monotone"):
        crc_threshold(cases, gold, metric="delta_L",
                      score_type="probabilities")


def test_crc_expectation_and_selective_refused():
    rng = random.Random(0)
    cases, gold = make_cases(rng, 3000)
    r = crc_threshold(cases, gold, alpha=0.01,
                      score_type="probabilities")
    assert r["guarantee"]["type"] == "expectation"
    assert r["chosen"] is not None
    n = r["n_calibration"]
    corrected = n / (n + 1) * r["chosen"]["wrong_commit_rate"] \
        + 1 / (n + 1)
    assert corrected <= 0.01 + 1e-12
    # CRC threshold is at or below the LTT one here: expectation
    # is the weaker statement, so it should not ask more.
    ltt = certified_threshold(
        cases, gold, alpha=0.01, delta=0.10,
        metric="wrong_commit_rate", score_type="probabilities")
    assert r["chosen"]["ask_rate"] <= \
        ltt["chosen"]["ask_rate"] + 1e-9
    with pytest.raises(ValueError, match="ratio"):
        crc_threshold(cases, gold, alpha=0.05,
                      metric="selective_risk",
                      score_type="probabilities")


def test_crc_tiny_alpha_always_ask_fallback():
    rng = random.Random(4)
    cases, gold = make_cases(rng, 100)
    r = crc_threshold(cases, gold, alpha=0.001,
                      score_type="probabilities")
    assert r["only_always_ask"] is True
    assert r["chosen_threshold"] == float("inf")


def test_raw_scores_require_prespecified_grid():
    cases = [[2.0, 1.0], [1.1, 1.0]] * 50
    gold = [0, 1] * 50
    with pytest.raises(ValueError, match="grid"):
        certified_threshold(cases, gold, score_type="scores")
    r = certified_threshold(cases, gold, alpha=0.6, delta=0.5,
                            metric="wrong_commit_rate",
                            score_type="scores",
                            thresholds=[0.0, 0.5, 1.5])
    assert r["grid_size"] == 3


def test_recalibrate_distorted_probs_beat_identity():
    rng = random.Random(5)
    probs, gold = [], []
    for _ in range(3000):
        p = rng.random()
        probs.append(p ** 0.3)  # pushed toward 1: overconfident
        gold.append(int(rng.random() < p))
    r = recalibrate(probs, gold)
    assert r["method"] in ("platt", "beta", "isotonic")
    assert r["cv"][r["method"]]["logloss"] < \
        r["cv"]["identity"]["logloss"] - 0.05
    applied = apply_recalibrator([0.1, 0.5, 0.9], r)
    assert applied == sorted(applied)  # monotone
    assert all(0.0 <= p <= 1.0 for p in applied)


def test_recalibrate_calibrated_probs_identity_wins():
    rng = random.Random(6)
    probs = [rng.random() for _ in range(3000)]
    gold = [int(rng.random() < p) for p in probs]
    r = recalibrate(probs, gold)
    assert r["method"] == "identity"
    assert apply_recalibrator([0.2, 0.8], r) == [0.2, 0.8]


def test_recalibrate_validation():
    with pytest.raises(ValueError):
        recalibrate([0.5, 1.5], [0, 1])
    with pytest.raises(ValueError):
        recalibrate([0.5] * 10, [1] * 10)
    with pytest.raises(ValueError):
        apply_recalibrator([2.0], {"method": "identity",
                                   "params": {}})


def test_aurc_oracle_excess_and_ties():
    # Perfect ranking: correct cases all more confident.
    cases = [[0.95, 0.05], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]]
    gold = [0, 0, 1, 1]
    gate = Gate(score_type="probabilities", cost_ratio=20.0, answer_reliability=1.0)
    r = aurc_report(gate, cases, gold)
    assert r["excess_aurc"] == pytest.approx(0.0, abs=1e-12)
    assert r["aurc"] < r["aurc_random"]
    # All tied: expected curve is the random reference.
    tied = [[0.75, 0.25]] * 4
    r2 = aurc_report(gate, tied, gold)
    assert r2["aurc"] == pytest.approx(r2["aurc_random"])
    assert r2["excess_aurc"] > 0


def test_sensitivity_curves_and_crossings():
    rng = random.Random(7)
    cal = make_cases(rng, 2000)
    test = make_cases(rng, 2000)
    s = sensitivity_curves(cal[0], cal[1], test[0], test[1],
                           cost_ratios=(1,2,5,10,20,50,100,200),
                           score_type="probabilities")
    rel1 = s["by_reliability"][1.0]
    # Pays at high cost ratio, not at ratio 1.
    assert rel1["delta_L"][200.0] < 0
    assert rel1["delta_L"][1.0] >= 0
    assert rel1["break_even_cost_ratios"]
    assert all(1.0 <= x <= 200.0
               for x in rel1["break_even_cost_ratios"])
    r20 = s["by_cost_ratio"][20.0]
    assert r20["delta_L"][1.0] < r20["delta_L"][0.4]
    # Zero-plateau handling: leading zeros then negative is one
    # crossing at the plateau edge, not one per zero.
    assert _crossings([1, 2, 5], [0.0, 0.0, -1.0],
                      log_x=True) == [2]
    assert _crossings([0.4, 0.6, 0.8], [0.0, 0.2, -0.9]) == \
        pytest.approx([0.6363636], rel=1e-6)


def test_break_even_exact_against_evaluate():
    rng = random.Random(8)
    cal = make_cases(rng, 2000)
    test = make_cases(rng, 2000)
    gate = Gate(cost_ratio=20, score_type="probabilities", answer_reliability=1.0)
    gate.fit(cal[0], cal[1])
    be = break_even_prices(gate, test[0], test[1])
    ev = evaluate(gate, test[0], test[1], n_boot=0)
    assert be["delta_L"] == pytest.approx(
        ev["by_cost_ratio"][20.0]["delta_L"], abs=1e-9)
    # At the break-even ratio the frozen threshold's delta_L
    # is exactly zero by construction of the linear formula.
    r_star = be["break_even_cost_ratio"]
    assert r_star is not None and 0 < r_star < 20
    a, w, e = be["ask_rate"], be["wrong_commit_rate"], \
        be["error_rate"]
    assert a + r_star * (w - e) == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < be["break_even_reliability"] < 1.0


def test_isotonic_tied_probabilities_pooled():
    # Order of tied points must not change the fit: pooled
    # value at p=0.5 is 0.5 either way (checker defect
    # 2026-12-30: unpooled PAVA returned 0.0 or 0.5 by order).
    from commit_or_ask.assurance import _fit_recalibrator
    for gold in ([0, 1], [1, 0]):
        params = _fit_recalibrator("isotonic", [0.5, 0.5], gold)
        applied = apply_recalibrator(
            [0.5], {"method": "isotonic", "params": params})
        assert applied == [0.5]
    with pytest.raises(ValueError, match="min_improvement"):
        recalibrate([0.2, 0.8] * 10, [0, 1] * 10,
                    min_improvement=-1.0)
