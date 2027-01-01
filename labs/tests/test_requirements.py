import pytest

from commit_or_ask_labs.requirements import (
    RequirementCase, RequirementGate, TradespaceCandidate,
    requirement_clarification, select_tradespace,
    standards_mapping, vagueness_scan)


def fitted(**kw):
    cases = []
    for i in range(40):
        gold = "functional" if i % 2 == 0 else "performance"
        other = "performance" if gold == "functional" \
            else "functional"
        cases.append(RequirementCase(
            scores={gold: 0.75, other: 0.25},
            text="The system shall log every event.",
            gold=gold))
    for i in range(20):
        cases.append(RequirementCase(
            scores={"functional": 0.505, "performance": 0.495},
            text="The system shall log every event.",
            gold="performance" if i % 2 else "functional"))
    kw.setdefault("wrong_cost",10.0); kw.setdefault("ask_cost",1.0); kw.setdefault("safety_multiplier",2.0)
    return RequirementGate(**kw).fit(cases)


def test_vagueness_flags_kinds():
    scan = vagueness_scan(
        "The planter should be fast and user-friendly where "
        "possible and minimise seed waste")
    kinds = {f["kind"] for f in scan["flags"]}
    assert {"vague_term", "escape_clause",
            "unbounded_comparative", "weak_modal"} <= kinds
    assert scan["has_measurable"] is False


def test_vagueness_clean_measurable():
    scan = vagueness_scan(
        "The planter shall hold seed depth within 5 mm of "
        "target at 8 km/h.")
    assert scan["flag_count"] == 0
    assert scan["has_measurable"] is True


def test_vagueness_no_substring_false_positive():
    scan = vagueness_scan(
        "The system shall log enhancement requests within "
        "2 seconds.")
    assert scan["flag_count"] == 0


def test_compound_and_bounded_comparative():
    assert "compound" in vagueness_scan(
        "The system shall log and/or export records.")["kinds"]
    # a digit bounds the comparative: no unbounded flag
    scan = vagueness_scan("Fuel use shall reduce by 10 %.")
    assert "unbounded_comparative" not in scan["kinds"]


def test_gate_commits_confident_asks_close():
    gate = fitted()
    sure = gate.decide(RequirementCase(
        scores={"functional": 0.95, "performance": 0.05},
        text="The system shall log every event."))
    close = gate.decide(RequirementCase(
        scores={"functional": 0.52, "performance": 0.48},
        text="The system shall log every event."))
    assert sure["action"] == "commit"
    assert sure["committed_type"] == "functional"
    assert close["action"] == "ask"
    assert close["questions"]


def test_vagueness_override_asks_despite_confidence():
    gate = fitted()
    d = gate.decide(RequirementCase(
        scores={"functional": 0.99, "performance": 0.01},
        text="It shall be fast and user-friendly where "
             "possible."))
    assert d["action"] == "ask"
    assert any(r.startswith("text_defect") for r in d["reasons"])
    gate_off = fitted(vagueness_override=None)
    assert gate_off.decide(RequirementCase(
        scores={"functional": 0.99, "performance": 0.01},
        text="It shall be fast and user-friendly where "
             "possible."))["action"] == "commit"


def test_safety_close_call_asks_more():
    gate = fitted()
    # margin that commits for non-safety types
    plain = gate.decide(RequirementCase(
        scores={"functional": 0.8, "performance": 0.2},
        text="The system shall log every event."))
    safety = gate.decide(RequirementCase(
        scores={"safety": 0.8, "performance": 0.2},
        text="The system shall log every event."))
    assert plain["action"] == "commit"
    assert safety["action"] == "ask"
    assert "safety" in safety["reasons"][0]


def test_gate_logits_and_evaluate():
    gate = fitted()
    d = gate.decide(RequirementCase(
        scores={"functional": 4.0, "performance": -1.0},
        text="The system shall log every event."))
    assert d["action"] == "commit"
    ev = gate.evaluate([RequirementCase(
        scores={"functional": 0.9, "performance": 0.1},
        text="The system shall log every event.",
        gold="functional")])
    assert ev["mean_loss"] == 0.0
    assert ev["committed_accuracy"] == 1.0


def test_gate_validation_errors():
    with pytest.raises(ValueError):
        RequirementGate(safety_multiplier=0.5, wrong_cost=10.0, ask_cost=1.0)
    with pytest.raises(ValueError):
        RequirementCase(scores={})
    with pytest.raises(ValueError):
        RequirementCase(scores={"a": 0.0, "b": 0.0})
    with pytest.raises(ValueError):
        RequirementGate(wrong_cost=10.0, ask_cost=1.0, safety_multiplier=2.0).decide({"a": 1.0})
    with pytest.raises(ValueError):
        RequirementGate(wrong_cost=10.0, ask_cost=1.0, safety_multiplier=2.0).fit([RequirementCase(scores={"a": 1})])


def test_clarification_top2_and_defects():
    qs = requirement_clarification(
        {"safety": 0.45, "usability": 0.40, "performance": 0.15},
        "The cab shall be comfortable",
        stakeholder="operator")
    assert "safety" in qs[0] and "usability" in qs[0]
    assert "operator" in qs[0]
    assert any("comfortable" in q for q in qs[1:])


def test_standards_mapping_three_outcomes():
    assert standards_mapping(
        {"ISO11783": 0.9, "ISO4254": 0.4})["action"] \
        == "commit_map"
    assert standards_mapping(
        {"ISO11783": 0.3})["action"] == "no_map"
    assert standards_mapping(
        {"ISO25119": 0.80, "ISO11783": 0.75},
        safety_clauses={"ISO25119"})["action"] == "ask_expert"
    # same margin, no safety clause: commits
    assert standards_mapping(
        {"ISO11783": 0.80, "ISO4254": 0.75},
        margin_threshold=0.04)["action"] == "commit_map"
    with pytest.raises(ValueError):
        standards_mapping({"ISO11783": 1.5})


def test_tradespace_commit_ask_and_feasibility():
    clear = select_tradespace(
        [TradespaceCandidate(20, 0.5, label="A", cost=0.0),
         TradespaceCandidate(9, 1, label="B", cost=0.0)], ask_cost=0.1)
    assert clear["action"] == "commit"
    assert clear["leader_label"] == "A"
    close = select_tradespace(
        [TradespaceCandidate(10, 1, label="A", cost=0.0),
         TradespaceCandidate(9.9, 3, label="B", cost=0.0)], ask_cost=0.1)
    assert close["action"] == "ask"
    assert close["expected_regret"] > 0.1
    # feasibility flips the leader
    risky = select_tradespace(
        [TradespaceCandidate(20, 0.5, feasible_prob=0.3,
                             label="risky", cost=0.0),
         TradespaceCandidate(9, 0.5, label="safe", cost=0.0)],
        ask_cost=100.0)
    assert risky["leader_label"] == "safe"
    with pytest.raises(ValueError):
        select_tradespace([TradespaceCandidate(1, cost=0.0)], ask_cost=1.0)
    with pytest.raises(ValueError):
        TradespaceCandidate(1, feasible_prob=1.5, cost=0.0)
