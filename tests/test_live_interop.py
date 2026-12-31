"""Live-install interop checks (optional dependency).

Shape tests in test_interop.py are the floor; these run the real
crepes library end to end when it is installed:

    pip install "commit-or-ask[interop]" pytest
    python -m pytest tests/test_live_interop.py -q

When crepes is absent the module skips, and that skip is
unverified, not verified -- docs/interop.md states which live
checks have actually been run and at what versions.
"""

import pytest

crepes = pytest.importorskip("crepes")

from commit_or_ask import from_conformal_pvalues, from_prediction_sets  # noqa: E402


def _alphas(probs):
    return [[1.0 - p for p in row] for row in probs]


def test_live_crepes_prediction_sets_and_pvalues():
    from crepes import ConformalClassifier

    # Calibration: 3 classes, model mostly right and confident.
    cal_probs, cal_y = [], []
    for i in range(300):
        y = i % 3
        row = [0.1, 0.1, 0.1]
        row[y] = 0.8
        cal_probs.append(row)
        cal_y.append(y)
    cc = ConformalClassifier()
    cc.fit([1.0 - row[y] for row, y in zip(cal_probs, cal_y)])

    test_probs = [[0.8, 0.1, 0.1], [0.34, 0.33, 0.33],
                  [0.1, 0.8, 0.1]]
    sets = cc.predict_set(_alphas(test_probs), confidence=0.9,
                          smoothing=False)
    result = from_prediction_sets(
        [list(map(bool, row)) for row in sets],
        labels=["a", "b", "c"], scores=test_probs,
        gold=["a", "b", "b"], cost_ratio=20.0)
    assert [r["action"] for r in result.rows] == \
        ["commit", "ask", "commit"]
    assert result.summary["wrong_singleton_rate"] == 0.0

    pvalues = cc.predict_p(_alphas(test_probs), smoothing=False)
    cases = from_conformal_pvalues(
        [list(map(float, row)) for row in pvalues],
        labels=["a", "b", "c"], gold=["a", "b", "b"])
    assert cases[1] == [0, 1, 1]  # gold indices recovered
