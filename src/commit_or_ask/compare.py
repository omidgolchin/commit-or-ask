"""Head-to-head comparison of uncertainty signals.

Which signal should the gate watch -- margin, top1, entropy, or one of
your own? This fits a gate per signal on calibration data and compares
them on held-out test data: AUROC as an error detector and delta_L
(loss saved versus always committing), each with bootstrap intervals.

No silent winner: a signal is recommended only when the paired
bootstrap interval for its delta_L advantage over *every* other
signal excludes zero. When intervals overlap, the result says so
and names the tied signals instead of picking one.

Selection-bias caveat: the "best" signal is chosen on the same
test data the intervals are computed on, so the winner's delta_L
is optimistic (winner's curse), and paired intervals against the
others do not account for that selection -- with many signals
compared, some will look separable by chance. Treat a
recommendation as a shortlist to confirm on fresh data, not as a
measured advantage.
"""

import random

from .gate import (
    _check_aligned,
    _normalise_gold,
    _validate_cost_ratio,
    _validate_n_boot,
    _validate_reliability,
    _validate_score_type,
    _correctness,
    signals,
)


def _confidences(cases, signal, score_type, custom):
    if custom is not None:
        # Custom signal: callable(scores) -> confidence, larger = safer.
        out = []
        for scores in cases:
            value = float(custom(scores))
            if value != value or value in (float("inf"),
                                           float("-inf")):
                raise ValueError(
                    "custom signal %r returned a non-finite "
                    "confidence" % (signal,))
            out.append(value)
        return out
    out = []
    for scores in cases:
        sig = signals(scores, score_type)
        if signal == "margin":
            out.append(sig["margin"])
        elif signal == "top1":
            out.append(sig["top1"])
        elif signal == "entropy":
            out.append(1.0 - sig["entropy"])
        else:
            raise ValueError("unknown signal %r" % (signal,))
    return out


def _rows(cases, gold, signal, score_type, custom):
    confs = _confidences(cases, signal, score_type, custom)
    rows = []
    for scores, conf, g in zip(cases, confs, gold):
        choice = signals(scores, score_type)["choice"]
        gold_index = _normalise_gold(g, len(list(scores)))
        correct = _correctness(choice, gold_index)
        if correct is not None:
            rows.append((conf, correct))
    if not rows:
        raise ValueError("no cases with known gold")
    return rows


def _best_threshold(rows, cost_ratio, answer_reliability):
    ask = 1.0 + (1.0 - answer_reliability) * cost_ratio
    candidates = sorted(set(c for c, _ in rows))
    candidates = [candidates[0] - 1e-9] + candidates + [float("inf")]
    best_t, best_loss = None, None
    for t in candidates:
        loss = sum(
            ask if conf < t else (0.0 if correct else cost_ratio)
            for conf, correct in rows) / len(rows)
        if best_loss is None or loss < best_loss - 1e-12:
            best_t, best_loss = t, loss
    return best_t


def _case_losses(rows, threshold, cost_ratio, answer_reliability):
    """Per-case delta_L contribution: gate loss minus always-commit."""
    ask = 1.0 + (1.0 - answer_reliability) * cost_ratio
    out = []
    for conf, correct in rows:
        gate = ask if conf < threshold else (0.0 if correct
                                             else cost_ratio)
        always = 0.0 if correct else cost_ratio
        out.append(gate - always)
    return out


def _auroc(rows):
    wrong = [c for c, ok in rows if not ok]
    right = [c for c, ok in rows if ok]
    if not wrong or not right:
        return None
    score = 0.0
    for w in wrong:
        for r in right:
            if w < r:
                score += 1.0
            elif w == r:
                score += 0.5
    return score / (len(wrong) * len(right))


def _bootstrap_mean_ci(values, n_boot, seed):
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0 or not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(rng.choices(values, k=n)) / n)
    means.sort()
    return (means[int(0.025 * n_boot)],
            means[min(n_boot - 1, int(0.975 * n_boot))])


def _bootstrap_auroc_ci(rows, n_boot, seed):
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0:
        return None
    rng = random.Random(seed)
    n = len(rows)
    values = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        value = _auroc(sample)
        if value is not None:
            values.append(value)
    if len(values) < 20:
        return None
    values.sort()
    m = len(values)
    return (values[int(0.025 * m)], values[min(m - 1, int(0.975 * m))])


def compare_signals(calibration_cases, calibration_gold,
                    test_cases, test_gold, cost_ratio=20.0,
                    score_type="logits", answer_reliability=1.0,
                    custom_signals=None, n_boot=1000, seed=0):
    """Compare margin / top1 / entropy (+ custom) on held-out data.

    custom_signals: {name: callable(scores) -> confidence}, larger =
    safer to commit, same convention as the built-in signals.

    Returns per-signal threshold (fitted on calibration), test AUROC
    and delta_L with bootstrap intervals, plus a recommendation:
    "recommended" is a signal name only when its paired delta_L
    advantage over every other signal excludes zero (per-signal
    intervals under "advantage_vs"); otherwise it is None and
    "tied" lists the signals that cannot be separated from the
    best. n_boot=0 disables intervals (and therefore any
    recommendation). See the module docstring for the
    selection-bias caveat on picking the best on test data.
    """
    calibration_cases = list(calibration_cases)
    calibration_gold = list(calibration_gold)
    test_cases = list(test_cases)
    test_gold = list(test_gold)
    _check_aligned(("calibration_cases", calibration_cases),
                   ("calibration_gold", calibration_gold))
    _check_aligned(("test_cases", test_cases),
                   ("test_gold", test_gold))
    cost_ratio = _validate_cost_ratio(cost_ratio)
    _validate_score_type(score_type)
    answer_reliability = _validate_reliability(answer_reliability)
    n_boot = _validate_n_boot(n_boot)
    custom_signals = dict(custom_signals or {})
    collisions = sorted(set(custom_signals)
                        & {"margin", "top1", "entropy"})
    if collisions:
        raise ValueError(
            "custom signal name(s) %s collide with built-in signals"
            % collisions)
    for name, fn in custom_signals.items():
        if not callable(fn):
            raise ValueError("custom signal %r is not callable"
                             % (name,))
    names = ["margin", "top1", "entropy"] + list(custom_signals)
    per_signal = {}
    losses = {}
    for name in names:
        custom = custom_signals.get(name)
        cal_rows = _rows(calibration_cases, calibration_gold,
                         name, score_type, custom)
        test_rows = _rows(test_cases, test_gold,
                          name, score_type, custom)
        threshold = _best_threshold(cal_rows, cost_ratio,
                                    answer_reliability)
        case_losses = _case_losses(test_rows, threshold, cost_ratio,
                                   answer_reliability)
        losses[name] = case_losses
        per_signal[name] = {
            "threshold": threshold,
            "auroc": _auroc(test_rows),
            "auroc_ci": _bootstrap_auroc_ci(test_rows, n_boot, seed),
            "delta_L": sum(case_losses) / len(case_losses),
            "delta_L_ci": _bootstrap_mean_ci(case_losses, n_boot, seed),
            "ask_rate": sum(1 for c, _ in test_rows if c < threshold)
                        / len(test_rows),
            "n_test": len(test_rows),
        }

    ranked = sorted(names, key=lambda s: per_signal[s]["delta_L"])
    best = ranked[0]
    # Paired advantage of the best against *every* other signal:
    # beating the runner-up on point estimate does not imply the
    # interval against a third signal (different variance) also
    # excludes zero.
    advantage_vs = {}
    tied = [best]
    for other in ranked[1:]:
        diffs = [a - b for a, b in zip(losses[best], losses[other])]
        ci = _bootstrap_mean_ci(diffs, n_boot, seed + 1)
        advantage_vs[other] = {
            "delta_L_advantage": sum(diffs) / len(diffs),
            "ci": ci,
        }
        if ci is None or ci[1] >= 0:
            tied.append(other)
    recommended = best if len(tied) == 1 else None
    if len(ranked) > 1:
        runner = ranked[1]
        per_signal[best]["delta_L_advantage_over_runner_up"] = (
            advantage_vs[runner]["delta_L_advantage"])
        per_signal[best]["advantage_ci"] = advantage_vs[runner]["ci"]

    return {
        "cost_ratio": float(cost_ratio),
        "signals": per_signal,
        "ranked_by_delta_L": ranked,
        "recommended": recommended,
        "tied": tied,
        "advantage_vs": advantage_vs,
        "note": ("recommended only when the paired delta_L interval "
                 "against every other signal excludes zero; "
                 "otherwise the tied signals cannot be separated "
                 "on this data. Selection bias: the best signal "
                 "was picked on this same test data, so its "
                 "delta_L is optimistic and the intervals do not "
                 "account for that selection; confirm a "
                 "recommendation on fresh data."),
    }
