"""Shadow mode: run the gate silently before enabling it.

ShadowGate wraps a fitted gate and records what it *would* have done
-- commit or ask -- without acting on it. Your system keeps behaving
exactly as before. When outcomes arrive (gold labels, operator
corrections, downstream success/failure), record them against the
logged cases and read the summary: would-ask rate, wrong commits the
gate would have prevented, asks it would have wasted, and the loss
difference versus what actually happened (always commit).

This is the rollout step between "the curve looks good on logged
data" and "the gate is live on the line".

Reliability accounting: under the library's answer-reliability
model (see Gate), an ask resolves the case with probability
answer_reliability, so "wrong commits prevented" is reported as an
expectation -- reliability x (would-ask cases whose top pick was
wrong) -- with the raw count alongside as
wrong_commits_prevented_count. At reliability 1.0 the two agree.
"""

import copy

from .gate import (
    _ask_loss,
    _correctness,
    _normalise_gold,
    _validate_cost_ratio,
)


class ShadowGate:
    """Log would-be decisions from a fitted gate; never act on them.

    Decisions are taken from the gate at observe() time. If the
    gate is later refitted or its settings changed, already-logged
    entries keep the decision that was recorded; new observations
    use the new thresholds. cost_ratio prices the summary (and,
    unless threshold_name is given, selects the priced threshold);
    with threshold_name, cost_ratio only prices that named
    threshold's summary.
    """

    def __init__(self, gate, cost_ratio=None, threshold_name=None):
        self.gate = gate
        self.cost_ratio = (gate.cost_ratio if cost_ratio is None
                           else _validate_cost_ratio(cost_ratio))
        self.threshold_name = threshold_name
        self._log = []       # one dict per observed case
        self._by_id = {}

    def observe(self, scores, labels=None, case_id=None):
        """Record what the gate would do for this case. Returns the
        would-be Decision; the caller decides whether to ignore it
        (shadow mode) -- this class never acts.

        case_id must be unique among observed cases: reusing one
        is an error, since outcomes are addressed by case_id and a
        duplicate would silently overwrite the earlier case.
        """
        if case_id is not None and case_id in self._by_id:
            raise ValueError(
                "duplicate shadow case_id %r; case_ids must be "
                "unique so outcomes attach to the right case"
                % (case_id,))
        decision = self.gate.decide(
            scores, labels=labels,
            cost_ratio=None if self.threshold_name else self.cost_ratio,
            threshold_name=self.threshold_name)
        entry = {
            "index": len(self._log),
            "case_id": case_id,
            "would_action": decision.action,
            "choice": decision.choice,
            "label": decision.label,
            "confidence": decision.confidence,
            "threshold": decision.threshold,
            "n_candidates": len(list(scores)),
            "gold": None,
            "gold_recorded": False,
        }
        self._log.append(entry)
        if case_id is not None:
            self._by_id[case_id] = entry
        return decision

    def record_outcome(self, gold, case_id=None, index=None):
        """Attach the eventual outcome to a logged case.

        gold: correct candidate index (integral floats and numpy
        integers accepted), KNOWN_WRONG ("wrong") when only the top
        pick's wrongness is known, or None/NaN for unknown -- which
        records the case as still without a known outcome, excluded
        from the loss figures. Address the case by case_id (as
        passed to observe) or by its log index. Returns a copy of
        the updated entry.
        """
        if case_id is not None and index is not None:
            raise ValueError("pass case_id or index, not both")
        if case_id is not None:
            if case_id not in self._by_id:
                raise KeyError("no shadow case with id %r" % (case_id,))
            entry = self._by_id[case_id]
        elif index is not None:
            entry = self._log[index]
        else:
            raise ValueError("pass case_id or index")
        normalised = _normalise_gold(gold, entry["n_candidates"])
        entry["gold"] = normalised
        entry["gold_recorded"] = normalised is not None
        return copy.deepcopy(entry)

    @property
    def log(self):
        """Logged would-be decisions with outcomes recorded so far."""
        """Deep copy of the log; mutating it cannot corrupt state."""
        return copy.deepcopy(self._log)

    def summary(self):
        """Would-be performance versus what actually happened.

        "Actual" is always-commit (shadow mode changes nothing).
        Loss in units of one ask at the gate's cost ratio, with the
        gate's answer reliability. Cases without recorded outcomes
        (including outcomes recorded as unknown) count toward the
        would-ask rate but not the loss figures.

        wrong_commits_prevented is the reliability expectation:
        answer_reliability x (would-ask cases with a wrong top
        pick), because an unresolved answer does not prevent the
        wrong commit. wrong_commits_prevented_count is the raw
        count. At reliability 1.0 they are equal, and prevented +
        remaining then equals the always-commit wrong total.
        """
        n = len(self._log)
        would_ask = sum(1 for e in self._log
                        if e["would_action"] == "ask")
        known = [e for e in self._log if e["gold_recorded"]]
        reliability = self.gate.answer_reliability
        ask_loss = _ask_loss(self.cost_ratio, reliability)

        prevented_count = wasted = wrong_commits = 0
        shadow_loss = actual_loss = 0.0
        for e in known:
            correct = _correctness(e["choice"], e["gold"])
            if not correct:
                actual_loss += self.cost_ratio
            if e["would_action"] == "ask":
                shadow_loss += ask_loss
                if correct:
                    wasted += 1       # would have asked needlessly
                else:
                    prevented_count += 1  # ask may dodge a wrong commit
            elif not correct:
                shadow_loss += self.cost_ratio
                wrong_commits += 1
        m = len(known)
        return {
            "n_observed": n,
            "n_with_outcomes": m,
            "would_ask": would_ask,
            "would_ask_rate": (would_ask / n) if n else None,
            "would_asks_per_100": (100.0 * would_ask / n) if n else None,
            "wrong_commits_prevented": reliability * prevented_count,
            "wrong_commits_prevented_count": prevented_count,
            "asks_wasted_on_correct": wasted,
            "wrong_commits_remaining": wrong_commits,
            "shadow_loss_per_case": (shadow_loss / m) if m else None,
            "actual_loss_per_case": (actual_loss / m) if m else None,
            "delta_L": ((shadow_loss - actual_loss) / m) if m else None,
            "cost_ratio": self.cost_ratio,
            "answer_reliability": reliability,
        }
