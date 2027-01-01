"""Group-constrained thresholds: one threshold, unequal consequences.

A single confidence threshold can satisfy an overall wrong-commit
budget while leaving one subgroup -- a clinical site, a scanner,
a product type, a demographic group -- with a far higher
wrong-commit rate, or asking that group far more often. Selective
prediction is known to magnify subgroup disparities as coverage
falls, and deployed clinical triage performance varies by site
and subgroup at a fixed threshold. `group_report` in gate.py
diagnoses this; this module acts on it.

`fit_group_thresholds` chooses a per-group signal threshold on
calibration data: the least-asking threshold whose calibration
wrong-commit rate (wrong commits per case in the group) meets a
declared ceiling, per group. Groups too small to judge get the
overall threshold and are named, never silently fitted.
`evaluate_group_gate` compares per-group vs single-threshold on
held-out data: overall and worst-group wrong-commit rate, ask
rate, and delta_L at a declared cost ratio.

Declared-input honesty: group definitions, the ceiling, and
whether per-group thresholds are permissible in the deployment
context are the caller's governance decision -- in regulated
settings (clinical, credit, employment) group-specific thresholds
may require legal/ethical review, and this module is an audit and
pricing tool, not a fairness certification. Constraints fitted on
calibration do not guarantee held-out rates; evaluate_group_gate
reports the gap, including when the constraint fails held-out.

Ask loss model: perfect resolution, flat ask cost in mean-loss reporting (ask=1, wrong=cost_ratio). Unified table: docs/reliability.md.
"""

import warnings

from commit_or_ask._core import _price_label, _resolve_prices
from commit_or_ask.gate import KNOWN_WRONG, signals, _validate_score_type

GROUP_CAVEAT = (
    "Per-group thresholds fitted on calibration do not guarantee "
    "held-out group rates; group definitions and permissibility "
    "are the caller's governance decision. Not a fairness "
    "certification."
)

# Echoed as ask_loss_model in every output: unlike Gate, this
# module has no answer_reliability parameter, so mean-loss
# reporting prices an ask as perfect resolution. Stated in the
# result, not only in the module docstring, so a loss number
# never travels without its ask model.
ASK_LOSS_MODEL = (
    "perfect resolution: ask=1, wrong commit=cost_ratio, asked "
    "cases resolved (no answer_reliability parameter; an "
    "unreliable answer would cost more than this model charges)"
)


def _rows(cases, gold, groups, signal, score_type):
    if not (len(cases) == len(gold) == len(groups)):
        raise ValueError("cases, gold, groups must align")
    _validate_score_type(score_type)
    rows = []
    for scores, g, grp in zip(cases, gold, groups):
        if g is None:
            continue
        sig = signals(scores, score_type)
        # entropy: larger = less confident; invert so larger = safer
        value = -sig[signal] if signal == "entropy" else sig[signal]
        wrong = (g == KNOWN_WRONG) or (sig["choice"] != g)
        rows.append({"value": value, "wrong": bool(wrong),
                     "group": grp})
    if not rows:
        raise ValueError("no gold-labelled cases")
    return rows


def _threshold_for(rows, ceiling):
    """Least-asking threshold (commit if value >= t) whose
    wrong-commit rate per case <= ceiling. Returns (t, ask_rate,
    wrong_rate, feasible).

    One descending sweep over distinct values with cumulative
    committed/wrong counts: O(n log n), replacing a full rescan
    per candidate threshold (O(unique values x n)). Candidate
    order and tie-breaking match the rescan version exactly:
    -inf first (commit all), then each distinct value
    descending, then +inf; a candidate replaces the best only
    on a strictly lower ask rate.
    """
    n = len(rows)
    ordered = sorted(rows, key=lambda r: r["value"], reverse=True)
    total_wrong = sum(r["wrong"] for r in ordered)
    best = None

    def consider(t, committed, wrong):
        nonlocal best
        wrong_rate = wrong / n
        ask_rate = 1.0 - committed / n
        if wrong_rate <= ceiling and (best is None
                                      or ask_rate < best[1]):
            best = (t, ask_rate, wrong_rate, True)

    consider(float("-inf"), n, total_wrong)
    committed = wrong = 0
    i = 0
    while i < n:
        value = ordered[i]["value"]
        while i < n and ordered[i]["value"] == value:
            committed += 1
            wrong += ordered[i]["wrong"]
            i += 1
        consider(value, committed, wrong)
    # +inf commits only infinite-valued rows (normally none);
    # those are the first group of the descending sweep.
    inf_committed = inf_wrong = 0
    for r in ordered:
        if r["value"] != float("inf"):
            break
        inf_committed += 1
        inf_wrong += r["wrong"]
    consider(float("inf"), inf_committed, inf_wrong)
    if best is None:
        return float("inf"), 1.0, 0.0, False
    return best


def fit_group_thresholds(cases, gold, groups, ceiling=0.02,
                         signal="margin", score_type="logits",
                         min_group=50):
    """Fit per-group thresholds under a wrong-commit ceiling.

    ceiling: max wrong commits per case, per group, on
        calibration. Declared by the caller.
    min_group: groups with fewer labelled calibration cases get
        the overall threshold and are listed in `small_groups`.
    Returns dict: thresholds {group: t}, overall_threshold,
    per-group calibration ask/wrong rates, small_groups, caveat.
    Commit when signal value >= threshold (entropy inverted).
    """
    if not 0.0 <= ceiling <= 1.0:
        raise ValueError("ceiling must be in [0, 1]")
    rows = _rows(cases, gold, groups, signal, score_type)
    overall_t, overall_ask, overall_wrong, _ = \
        _threshold_for(rows, ceiling)
    thresholds, per_group, small = {}, {}, []
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    for grp in sorted(by_group, key=str):
        sub = by_group[grp]
        if len(sub) < min_group:
            thresholds[grp] = overall_t
            small.append(grp)
            t = overall_t
            committed = [r for r in sub if r["value"] >= t]
            per_group[grp] = {
                "n": len(sub), "threshold": t, "fitted": False,
                "ask_rate": 1 - len(committed) / len(sub),
                "wrong_commit_rate":
                    sum(r["wrong"] for r in committed) / len(sub)}
            continue
        t, ask, wrong, feasible = _threshold_for(sub, ceiling)
        thresholds[grp] = t
        per_group[grp] = {"n": len(sub), "threshold": t,
                          "fitted": True, "feasible": feasible,
                          "ask_rate": ask, "wrong_commit_rate": wrong}
    if small:
        warnings.warn("groups below min_group=%d got the overall "
                      "threshold: %r" % (min_group, small))
    return {"thresholds": thresholds,
            "overall_threshold": overall_t,
            "overall_calibration": {"ask_rate": overall_ask,
                                    "wrong_commit_rate": overall_wrong},
            "per_group": per_group, "small_groups": small,
            "ceiling": ceiling, "signal": signal,
            "score_type": score_type, "caveat": GROUP_CAVEAT,
            "ask_loss_model": ASK_LOSS_MODEL,
            # Threshold fitting itself uses no price.
            **_price_label({})}


def evaluate_group_gate(fit, cases, gold, groups, cost_ratio=None,
                        illustrative_prices=False):
    """Held-out: per-group thresholds vs the single overall one.

    Reports overall/worst-group wrong-commit and ask rates and
    mean loss (ask=1, wrong commit=cost_ratio) for both policies,
    and whether each group met the ceiling held-out. The loss
    prices asks as perfect resolution (no reliability
    parameter); the result echoes that as ask_loss_model.

    No silent prices (breaking change): cost_ratio has no default.
    Pass it explicitly, or pass illustrative_prices=True to use the
    labelled illustrative cost_ratio=20; the result carries
    illustrative_prices / prices_assumed either way.
    """
    prices, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0)},
        illustrative_prices=illustrative_prices,
        door="evaluate_group_gate")
    cost_ratio = float(prices["cost_ratio"])
    rows = _rows(cases, gold, groups, fit["signal"],
                 fit["score_type"])

    def summarise(threshold_of):
        # One pass aggregating per group (was a full rescan of
        # rows per group, twice over for the two policies).
        agg = {}
        for r in rows:
            grp = r["group"]
            entry = agg.get(grp)
            if entry is None:
                # n, committed, wrong, threshold for this group
                entry = agg[grp] = [0, 0, 0, threshold_of(grp)]
            entry[0] += 1
            if r["value"] >= entry[3]:
                entry[1] += 1
                entry[2] += r["wrong"]
        per = {}
        for grp in sorted(agg, key=str):
            n_sub, n_committed, wrong, _t = agg[grp]
            per[grp] = {
                "n": n_sub,
                "ask_rate": 1 - n_committed / n_sub,
                "wrong_commit_rate": wrong / n_sub,
                "meets_ceiling": wrong / n_sub <= fit["ceiling"],
                "loss": (n_sub - n_committed
                         + cost_ratio * wrong) / n_sub}
        n = len(rows)
        return {
            "per_group": per,
            "ask_rate": sum(p["ask_rate"] * p["n"]
                            for p in per.values()) / n,
            "wrong_commit_rate": sum(p["wrong_commit_rate"] * p["n"]
                                     for p in per.values()) / n,
            "worst_group_wrong_rate":
                max(p["wrong_commit_rate"] for p in per.values()),
            "loss": sum(p["loss"] * p["n"] for p in per.values()) / n,
            "groups_meeting_ceiling":
                sum(p["meets_ceiling"] for p in per.values()),
            "n_groups": len(per)}

    grouped = summarise(lambda g: fit["thresholds"].get(
        g, fit["overall_threshold"]))
    single = summarise(lambda g: fit["overall_threshold"])
    unseen = sorted(set(r["group"] for r in rows)
                    - set(fit["thresholds"]), key=str)
    return {"group_thresholds": grouped, "single_threshold": single,
            "ceiling": fit["ceiling"], "cost_ratio": cost_ratio,
            "unseen_groups_got_overall": unseen,
            "caveat": GROUP_CAVEAT,
            "ask_loss_model": ASK_LOSS_MODEL,
            **_price_label(assumed)}
