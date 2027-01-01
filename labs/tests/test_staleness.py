import math
import random
import warnings

import pytest

from commit_or_ask import Gate, evaluate, signals, triage
from commit_or_ask_labs.staleness import (
    age_report,
    decay_weight,
    markdown_age_report,
    stale_triage,
)


def test_decay_weight_formula():
    assert decay_weight(0, 30) == 1.0
    assert decay_weight(30, 30) == pytest.approx(0.5)
    assert decay_weight(60, 30) == pytest.approx(0.25)
    # Units are the caller's: same ratio, same weight.
    assert decay_weight(2, 1) == decay_weight(60, 30)
    with pytest.raises(ValueError):
        decay_weight(-1, 30)
    with pytest.raises(ValueError):
        decay_weight(1, 0)
    with pytest.raises(ValueError):
        decay_weight(1, float("inf"))


def _synthetic(n, seed=0, stale_error=False):
    """Probabilities + gold; optionally old cases err more."""
    rng = random.Random(seed)
    cases, gold, ages = [], [], []
    for i in range(n):
        age = rng.uniform(0, 120)
        margin = rng.uniform(0.05, 0.9)
        top = 0.5 + margin / 2
        cases.append([top, 1 - top])
        error_p = 0.05 + (0.4 * age / 120 if stale_error else 0.0)
        gold.append(1 if rng.random() < error_p else 0)
        ages.append(age)
    return cases, gold, ages


def test_stale_triage_ranking_and_components():
    cases = [[0.55, 0.45],   # fresh, uncertain
             [0.55, 0.45],   # old, uncertain -> first
             [0.99, 0.01],   # old, confident -> low priority
             [0.99, 0.01]]   # fresh, confident -> last
    ages = [0, 90, 90, 0]
    rows = stale_triage(cases, ages, half_life=30,
                        labels=["a", "b"], case_ids=list("wxyz"))
    assert [r["index"] for r in rows] == [1, 2, 0, 3]
    top = rows[0]
    assert top["rank"] == 1 and top["case_id"] == "x"
    assert top["label"] == "a" and top["runner_up_label"] == "b"
    assert top["staleness"] == pytest.approx(1 - 0.125)
    assert top["uncertainty"] == pytest.approx(0.9)
    assert top["stale_priority"] == pytest.approx(0.875 * 0.9)
    assert top["age_weighted_margin"] == pytest.approx(0.125 * 0.1)
    assert top["half_lives"] == pytest.approx(3.0)
    assert "not an error probability" in top["caveat"]
    assert "confident-but-stale" in top["caveat"]
    # Fresh-but-uncertain and old-but-confident both rank low:
    # that is the stated design, not an oversight.
    assert rows[-1]["stale_priority"] == 0.0
    limited = stale_triage(cases, ages, half_life=30, limit=2)
    assert [r["index"] for r in limited] == [1, 2]
    assert stale_triage(cases, ages, half_life=30, limit=0) == []
    with pytest.raises(ValueError):
        stale_triage(cases, ages, half_life=30, limit=-1)
    with pytest.raises(ValueError):
        stale_triage(cases, ages[:-1], half_life=30)


def test_age_report_bins_and_counts():
    cases = [[0.9, 0.1]] * 4 + [[0.6, 0.4]] * 4
    gold = [0, 0, 1, None, 0, 1, "wrong", 1]
    ages = [1, 2, 3, 4, 50, 60, 70, 80]
    report = age_report(cases, gold, ages, bins=[0, 10, 100], cost_ratio=20.0)
    young, old = report["bins"]
    assert young["n"] == 4 and young["n_known_gold"] == 3
    assert young["n_unknown_gold"] == 1
    assert young["error_rate"] == pytest.approx(1 / 3)
    assert young["mean_margin"] == pytest.approx(0.8)
    assert old["n_known_wrong"] == 1
    assert old["error_rate"] == pytest.approx(3 / 4)
    assert old["overconfidence_gap"] == pytest.approx(0.6 - 0.25)
    assert report["trend"][
        "error_rate_diff_oldest_minus_youngest"] == pytest.approx(
            3 / 4 - 1 / 3)
    # Integer bins: equal-width over the observed range.
    report5 = age_report(cases, gold, ages, bins=4, cost_ratio=20.0)
    assert len(report5["bins"]) == 4
    assert sum(b["n"] for b in report5["bins"]) == 8
    # Ages outside explicit edges are an error, never dropped.
    with pytest.raises(ValueError, match="outside the bins"):
        age_report(cases, gold, ages, bins=[0, 10], cost_ratio=20.0)
    with pytest.raises(ValueError):
        age_report(cases, gold, ages, bins=[10, 10], cost_ratio=20.0)
    with pytest.raises(ValueError):
        age_report(cases, gold[:-1], ages, cost_ratio=20.0)


def test_age_report_insufficient_gold_says_so():
    cases, gold, ages = _synthetic(60, seed=2, stale_error=True)
    report = age_report(cases, gold, ages, bins=[0, 60, 120], cost_ratio=20.0)
    for row in report["bins"]:
        rec = row["recalibration"]
        assert rec["status"] == "insufficient_gold"
        assert "insufficient gold" in rec["suggestion"]
        assert "pool" in rec["suggestion"]
    assert any("insufficient gold" in s
               for s in report["suggestions"])


def test_age_report_recalibration_with_enough_gold():
    cases, gold, ages = _synthetic(2000, seed=3, stale_error=True)
    report = age_report(cases, gold, ages, bins=[0, 60, 120],
                        min_gold_per_bin=100, cost_ratio=20.0)
    for row in report["bins"]:
        rec = row["recalibration"]
        assert rec["status"] == "ok"
        assert rec["threshold_cost_ratio"] is not None \
            or rec["threshold_always_ask"]
        assert 0.0 <= rec["ask_rate_at_budget_threshold"] <= 1.0
        assert rec["temperature"] is not None
        assert rec["temperature"] > 0
        assert "validate" in rec["suggestion"]  # held-out warning
    # Error rises with age, margin does not: signature named.
    assert report["trend"][
        "error_rate_diff_oldest_minus_youngest"] > 0.1
    assert any("confident-but-stale signature" in s
               for s in report["suggestions"])


def test_age_report_no_gradient_says_unsupported():
    cases, gold, ages = _synthetic(2000, seed=4, stale_error=False)
    report = age_report(cases, gold, ages, bins=[0, 60, 120], cost_ratio=20.0)
    assert any("unsupported" in s or "falls with age" in s
               for s in report["suggestions"])
    assert any("proxy" in c for c in report["caveats"])
    assert any("not learned" in c for c in report["caveats"])


def test_age_report_empty_bin_and_single_age():
    report = age_report([[0.9, 0.1], [0.8, 0.2]], [0, 0], [5, 5],
                        bins=3, cost_ratio=20.0)
    assert len(report["bins"]) == 1  # one distinct age, one bin
    report = age_report([[0.9, 0.1]] * 3, [0, 1, 0], [1, 2, 3],
                        bins=[0, 10, 20, 30], cost_ratio=20.0)
    assert report["bins"][1]["n"] == 0
    assert report["bins"][1]["error_rate"] is None
    assert report["bins"][1]["recalibration"]["status"] == \
        "insufficient_gold"


def test_markdown_age_report():
    cases, gold, ages = _synthetic(500, seed=5, stale_error=True)
    report = age_report(cases, gold, ages, bins=[0, 30, 60, 90, 120],
                        min_gold_per_bin=200, cost_ratio=20.0)
    md = markdown_age_report(report)
    assert "| age bin |" in md
    assert "## Recalibration by age bin" in md
    assert "## Caveats" in md
    assert "confident-but-stale" in md
    assert "insufficient gold" in md  # min_gold_per_bin=200 > bin n


def test_age_report_suggestion_requires_verification():
    cases = [[0.9, 0.1]] * 40
    gold = [0] * 20 + [1] * 20
    ages = list(range(20)) + list(range(100, 120))
    report = age_report(cases, gold, ages, bins=[0, 50, 150], cost_ratio=20.0)
    text = " ".join(report["suggestions"])
    assert "confident-but-stale" in text
    assert "permutation" in text
