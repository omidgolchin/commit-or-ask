"""0.9.0 no-silent-prices contract: every priced door requires
explicit costs or illustrative_prices=True, labelled in output."""
import pytest

from commit_or_ask import Gate
from commit_or_ask_labs.cascade import CascadeGate
from commit_or_ask_labs.referral import ScreeningGate
from commit_or_ask_labs.regression import RegressionGate
from commit_or_ask_labs.requirements import RequirementGate
from commit_or_ask_labs.screening import ScreenCandidate, value_of_test
from commit_or_ask_labs.setvalued import SetGate


@pytest.mark.parametrize("make", [
    lambda: Gate(), lambda: SetGate(), lambda: CascadeGate(),
    lambda: ScreeningGate(), lambda: RegressionGate(),
    lambda: RequirementGate(),
    lambda: ScreenCandidate(mean=1.0, sd=1.0),
    lambda: Gate(cost_ratio=20.0),  # reliability also priced
])
def test_missing_prices_raise(make):
    with pytest.raises(ValueError, match="no silent prices"):
        make()


def test_illustrative_labelled_in_verdict():
    gate = Gate(illustrative_prices=True)
    gate.fit([[2.0, 0.0]] * 20 + [[0.1, 0.0]] * 20,
             [0] * 20 + [1] * 20)
    decision = gate.decide([2.0, 0.0])
    assert decision.detail["illustrative_prices"] is True
    assert decision.detail["prices_assumed"] == {
        "cost_ratio": 20.0, "answer_reliability": 1.0}
    explicit = Gate(cost_ratio=20.0, answer_reliability=1.0)
    assert explicit.illustrative_prices is False
    assert explicit.prices_assumed == {}


def test_screening_illustrative_labelled():
    cand = ScreenCandidate(mean=10.0, sd=2.0, illustrative_prices=True)
    out = value_of_test(cand, tau=10.0, illustrative_prices=True)
    assert out["illustrative_prices"] is True
    assert out["prices_assumed"]
