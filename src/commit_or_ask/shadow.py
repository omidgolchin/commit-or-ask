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

from __future__ import annotations

import copy

from ._core import _price_label
from .gate import (
    _ask_loss,
    _correctness,
    _normalise_gold,
    _validate_cost_ratio,
)

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Iterable
    from .gate import Gate


class ShadowGate:
    """Log would-be decisions from a fitted gate; never act on them.

    Decisions are taken from the gate at observe() time. If the
    gate is later refitted or its settings changed, already-logged
    entries keep the decision that was recorded; new observations
    use the new thresholds. cost_ratio prices the summary (and,
    unless threshold_name is given, selects the priced threshold);
    with threshold_name, cost_ratio only prices that named
    threshold's summary.

    No silent prices: with no cost_ratio the summary inherits
    the gate's price and its illustrative_prices/prices_assumed
    label (an illustrative gate price stays labelled here);
    an explicit cost_ratio is caller-declared and clears only
    the cost_ratio label -- an assumed answer_reliability (or
    any other assumed price) the summary still uses stays
    labelled. illustrative_prices=True with no cost_ratio marks
    the inherited gate price assumed in the summary.

    Prices and labels are live-read from the gate, never a
    snapshot taken here: if the gate is refitted or its
    cost_ratio / answer_reliability is reassigned after this
    ShadowGate is built (an explicit assignment declares that
    price and clears its assumed label on the gate), the
    summary prices and labels what the gate holds at summary
    time -- including per-case assumed fills from the gate's
    last fit. Only an explicit cost_ratio passed here is
    pinned, because the caller declared it for this summary.
    """

    def __init__(
        self,
        gate: "Gate",
        cost_ratio: float | None = None,
        threshold_name: str | None = None,
        illustrative_prices: bool = False,
    ) -> None:
        self.gate = gate
        self._explicit_cost_ratio = (
            None if cost_ratio is None
            else _validate_cost_ratio(cost_ratio))
        self._illustrative_opt_in = bool(illustrative_prices)
        self.threshold_name = threshold_name
        self._log = []       # one dict per observed case
        self._by_id = {}

    @property
    def cost_ratio(self):
        """Explicit summary price, else the gate's live price."""
        if self._explicit_cost_ratio is not None:
            return self._explicit_cost_ratio
        return self.gate.cost_ratio

    @cost_ratio.setter
    def cost_ratio(self, value: Any):
        self._explicit_cost_ratio = (
            None if value is None
            else _validate_cost_ratio(value))

    def _live_assumed(self):
        """Assumed-price label as the gate holds it right now.

        Constructor fills plus per-case fills from the gate's
        last fit (gate._assumed() merges both), with the
        cost_ratio / answer_reliability entries refreshed to
        the gate's live values, an explicit shadow cost_ratio
        clearing only its own label, and this shadow's
        illustrative opt-in marking an inherited gate price
        assumed. Nothing is cached between calls.
        """
        gate = self.gate
        assumed_fn = getattr(gate, "_assumed", None)
        if callable(assumed_fn):
            assumed = dict(assumed_fn() or {})
        else:
            assumed = dict(
                getattr(gate, "prices_assumed", None) or {})
            assumed.update(getattr(
                gate, "_per_case_prices_assumed", None) or {})
        if "answer_reliability" in assumed:
            assumed["answer_reliability"] = \
                gate.answer_reliability
        if self._explicit_cost_ratio is not None:
            assumed.pop("cost_ratio", None)
        elif "cost_ratio" in assumed:
            assumed["cost_ratio"] = gate.cost_ratio
        elif self._illustrative_opt_in:
            assumed["cost_ratio"] = gate.cost_ratio
        return assumed

    @property
    def prices_assumed(self):
        return self._live_assumed()

    @property
    def illustrative_prices(self):
        return bool(self._live_assumed())

    def observe(
        self,
        scores: Iterable[Any],
        labels: Iterable[Any] | None = None,
        case_id: Any = None,
    ):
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

    def record_outcome(
        self,
        gold: Iterable[Any],
        case_id: Any = None,
        index: int | None = None,
    ):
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
        # Live-read at summary time: price, reliability and
        # the assumed-price label all come from the gate as it
        # stands now, so a refit or an explicit reassignment
        # since construction is priced and labelled as such,
        # never from a construction-time snapshot.
        reliability = self.gate.answer_reliability
        cost_ratio = self.cost_ratio
        assumed = self._live_assumed()
        ask_loss = _ask_loss(cost_ratio, reliability)

        prevented_count = wasted = wrong_commits = 0
        shadow_loss = actual_loss = 0.0
        for e in known:
            correct = _correctness(e["choice"], e["gold"])
            if not correct:
                actual_loss += cost_ratio
            if e["would_action"] == "ask":
                shadow_loss += ask_loss
                if correct:
                    wasted += 1       # would have asked needlessly
                else:
                    prevented_count += 1  # ask may dodge a wrong commit
            elif not correct:
                shadow_loss += cost_ratio
                wrong_commits += 1
        m = len(known)
        return {
            **_price_label(assumed),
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
            "cost_ratio": cost_ratio,
            "answer_reliability": reliability,
        }
