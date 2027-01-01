import random

import pytest

from commit_or_ask_labs.groups import (
    evaluate_group_gate, fit_group_thresholds)


def make(n=400, seed=0):
    rng = random.Random(seed)
    cases, gold, groups = [], [], []
    for i in range(n):
        grp = "easy" if i % 2 == 0 else "hard"
        # hard group: scores less informative
        correct = rng.random() < (0.95 if grp == "easy" else 0.7)
        conf = rng.uniform(0.55, 0.99)
        scores = [conf, 1 - conf]
        cases.append(scores)
        gold.append(0 if correct else 1)
        groups.append(grp)
    return cases, gold, groups


def test_group_thresholds_protect_hard_group():
    cases, gold, groups = make()
    fit = fit_group_thresholds(cases, gold, groups, ceiling=0.02,
                               signal="top1",
                               score_type="probabilities")
    assert fit["thresholds"]["hard"] >= fit["thresholds"]["easy"]
    out = evaluate_group_gate(fit, cases, gold, groups, cost_ratio=20.0)
    assert out["group_thresholds"]["worst_group_wrong_rate"] <= \
        out["single_threshold"]["worst_group_wrong_rate"] + 1e-9


def test_small_group_gets_overall_and_named():
    cases, gold, groups = make(200)
    cases += [[0.9, 0.1]] * 5
    gold += [0] * 5
    groups += ["tiny"] * 5
    with pytest.warns(UserWarning):
        fit = fit_group_thresholds(cases, gold, groups, ceiling=0.02,
                                   signal="top1",
                                   score_type="probabilities")
    assert "tiny" in fit["small_groups"]
    assert fit["thresholds"]["tiny"] == fit["overall_threshold"]


def test_unseen_group_reported():
    cases, gold, groups = make()
    fit = fit_group_thresholds(cases, gold, groups, ceiling=0.05,
                               signal="top1",
                               score_type="probabilities")
    out = evaluate_group_gate(fit, [[0.9, 0.1]], [0], ["new-site"], cost_ratio=20.0)
    assert out["unseen_groups_got_overall"] == ["new-site"]


def test_invalid_ceiling():
    cases, gold, groups = make(100)
    with pytest.raises(ValueError):
        fit_group_thresholds(cases, gold, groups, ceiling=2)
