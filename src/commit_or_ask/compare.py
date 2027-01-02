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

from __future__ import annotations

import bisect
import math
import random

from ._core import (
    _AGGREGATED_BOOTSTRAP_MIN_UNITS,
    _aggregated_bootstrap_cis,
    _binomial,
    _bootstrap_mean_ci as _core_bootstrap_mean_ci,
    _bootstrap_mean_cis,
    _percentile_ci as _core_percentile_ci,
    _price_label,
    _resolve_prices,
)
from .gate import (
    _as_list,
    _signals_and_probs,
    _auroc_rows,
    _best_threshold_rows,
    _check_aligned,
    _normalise_gold,
    _validate_cost_ratio,
    _validate_n_boot,
    _validate_reliability,
    _validate_score_type,
    _correctness,
)

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Iterable


def _all_rows(cases, gold, score_type, custom_signals):
    """{signal name: [(confidence, correct)]} in one pass.

    signals() computes margin/top1/entropy together; calling it
    once per signal per case tripled the row-building cost at
    scale for identical numbers. Custom signals are called once
    per case each, as before. Unknown-gold cases are excluded
    from every signal, so rows stay aligned across signals.
    """
    _validate_score_type(score_type)
    names = ["margin", "top1", "entropy"] + list(custom_signals)
    rows = {name: [] for name in names}
    for scores, g in zip(cases, gold):
        values = _as_list(scores)
        sig = _signals_and_probs(values, score_type,
                                 need_probs=False)[0]
        custom_confs = {}
        for name, custom in custom_signals.items():
            conf = float(custom(scores))
            if conf != conf or conf in (float("inf"),
                                         float("-inf")):
                raise ValueError(
                    "custom signal %r returned a non-finite "
                    "confidence" % (name,))
            custom_confs[name] = conf
        gold_index = _normalise_gold(g, len(values))
        correct = _correctness(sig["choice"], gold_index)
        if correct is None:
            continue
        rows["margin"].append((sig["margin"], correct))
        rows["top1"].append((sig["top1"], correct))
        rows["entropy"].append((1.0 - sig["entropy"], correct))
        for name, conf in custom_confs.items():
            rows[name].append((conf, correct))
    if not rows["margin"]:
        raise ValueError("no cases with known gold")
    return rows


def _best_threshold(rows, cost_ratio, answer_reliability):
    return _best_threshold_rows(rows, cost_ratio,
                                answer_reliability)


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
    return _auroc_rows(rows)


def _bootstrap_mean_ci(values, n_boot, seed):
    """Shared-core mean CI (aggregated at large n)."""
    return _core_bootstrap_mean_ci(values, n_boot, seed)


def _bootstrap_auroc_ci(rows, n_boot, seed):
    """Bootstrap AUROC interval, O(n) per resample after one sort.

    Resampling is counted, not materialised: rows are sorted by
    confidence once, each resample is a multiplicity per sorted
    row, and the weighted Mann-Whitney statistic is swept over
    tie groups in a single pass. The pairwise AUROC this
    replaces was O(n_wrong * n_right) per resample -- at
    n=3,800 the default n_boot=1000 extrapolated to ~19 minutes
    for four signals.
    """
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0:
        return None
    ordered = sorted(rows, key=lambda row: row[0])
    n = len(ordered)
    wrong_flag = [not correct for _, correct in ordered]
    # Tie groups over sorted rows: (start, end) index ranges.
    groups = []
    i = 0
    while i < n:
        j = i
        while j < n and ordered[j][0] == ordered[i][0]:
            j += 1
        groups.append((i, j))
        i = j
    rng = random.Random(seed)
    values = []
    if n >= _AGGREGATED_BOOTSTRAP_MIN_UNITS and len(groups) <= 256:
        # Aggregated exact bootstrap: resample counts per
        # (tie group, wrong/right) category are multinomial,
        # drawn as sequential binomials -- same distribution,
        # O(groups) per resample instead of O(n), different
        # random stream (seeded endpoints may move within
        # Monte Carlo error). Continuous confidences have
        # ~n tie groups and keep the sweep below;
        # compare_signals switches those to DeLong at large n.
        categories = []  # (group_index, is_wrong, freq)
        for gi, (gs, ge) in enumerate(groups):
            wrong = sum(wrong_flag[gs:ge])
            if wrong:
                categories.append((gi, True, wrong))
            if ge - gs - wrong:
                categories.append((gi, False, ge - gs - wrong))
        for _ in range(n_boot):
            remaining, remaining_freq = n, n
            per_group = [[0, 0] for _ in groups]
            for ci, (gi, is_wrong, freq) in enumerate(categories):
                if ci == len(categories) - 1:
                    count = remaining
                else:
                    count = _binomial(rng, remaining,
                                      freq / remaining_freq)
                remaining -= count
                remaining_freq -= freq
                per_group[gi][0 if is_wrong else 1] += count
            score_below = right_below = 0.0
            total_wrong = total_right = 0
            for wrong_in_group, right_in_group in per_group:
                score_below += wrong_in_group * (
                    right_below + 0.5 * right_in_group)
                right_below += right_in_group
                total_wrong += wrong_in_group
                total_right += right_in_group
            if total_wrong and total_right:
                values.append(
                    1.0 - score_below
                    / (total_wrong * total_right))
        if len(values) < 20:
            return None
        values.sort()
        m = len(values)
        return (values[int(0.025 * m)],
                values[min(m - 1, int(0.975 * m))])
    # Batched index draws in bounded blocks (same sequence as
    # per-resample draws, without materialising n * n_boot).
    chunks = []
    block = max(1, 200000 // n)
    done = 0
    while done < n_boot:
        take = min(block, n_boot - done)
        draws = rng.choices(range(n), k=n * take)
        chunks.extend(draws[start:start + n]
                      for start in range(0, len(draws), n))
        done += take
    for chunk in chunks:
        counts = {}
        for index in chunk:
            counts[index] = counts.get(index, 0) + 1
        # Sweep ascending accumulating pairs (wrong, right) with
        # wrong conf > right conf, ties half; AUROC is one
        # minus that share of all pairs.
        score_below = 0.0
        right_below = 0
        total_wrong = 0
        total_right = 0
        for group_start, group_end in groups:
            wrong_in_group = 0
            right_in_group = 0
            for k in range(group_start, group_end):
                count = counts.get(k, 0)
                if count:
                    if wrong_flag[k]:
                        wrong_in_group += count
                    else:
                        right_in_group += count
            score_below += wrong_in_group * (
                right_below + 0.5 * right_in_group)
            right_below += right_in_group
            total_wrong += wrong_in_group
            total_right += right_in_group
        if total_wrong and total_right:
            values.append(
                1.0 - score_below / (total_wrong * total_right))
    if len(values) < 20:
        return None
    values.sort()
    m = len(values)
    return (values[int(0.025 * m)], values[min(m - 1, int(0.975 * m))])


def _delong_auroc_ci(rows, auroc):
    """DeLong AUROC interval: placement-value variance, O(n log n).

    AUROC here is P(conf_wrong < conf_correct) + 0.5 P(tie).
    Placement values: for each wrong case, the share of correct
    cases it ranks below (ties half); symmetrically for correct
    cases. Variance = var(wrong placements)/n_wrong +
    var(correct placements)/n_correct (DeLong et al. 1988, the
    standard AUROC variance). Used at large n, where the
    bootstrap sweep is O(n_boot * n) per signal -- minutes at
    100k cases -- and the normal interval this gives agrees
    with the bootstrap interval to within Monte Carlo error
    (checked in experiments/verification-2026-12-22/). Below
    the large-n threshold the bootstrap interval is kept.
    Returns None with fewer than 2 cases in either class.
    """
    wrong_confs = sorted(conf for conf, correct in rows
                         if not correct)
    right_confs = sorted(conf for conf, correct in rows if correct)
    n_wrong, n_right = len(wrong_confs), len(right_confs)
    if n_wrong < 2 or n_right < 2 or auroc is None:
        return None

    def placements(confs, other, wrong_side):
        values = []
        n_other = len(other)
        for conf in confs:
            below = bisect.bisect_left(other, conf)
            equal = bisect.bisect_right(other, conf) - below
            if wrong_side:
                # share of correct cases above this wrong case
                values.append(
                    (n_other - below - 0.5 * equal) / n_other)
            else:
                # share of wrong cases below this correct case
                values.append((below + 0.5 * equal) / n_other)
        return values

    def sample_variance(values):
        mean = sum(values) / len(values)
        return (sum((v - mean) ** 2 for v in values)
                / (len(values) - 1))

    variance = (
        sample_variance(placements(wrong_confs, right_confs, True))
        / n_wrong
        + sample_variance(
            placements(right_confs, wrong_confs, False))
        / n_right)
    half = 1.96 * math.sqrt(variance)
    return (max(0.0, auroc - half), min(1.0, auroc + half))


def _percentile_ci(values, n_boot):
    return _core_percentile_ci(values, n_boot)


def _mean_cis_multi(value_lists, n_boot, seed):
    """Mean CIs for several value lists, one shared draw sequence
    (shared core: aggregated type counts at large n, blocked
    choices() below; same bootstrap distribution)."""
    return _bootstrap_mean_cis(value_lists, n_boot, seed)


def _signal_bootstraps(data, n_boot, seed):
    """(auroc_ci, delta_L_ci, auroc_ci_method) per signal.

    data: [(test_rows, case_losses, auroc), ...], all over the same
    test cases in the same order. At ordinary sizes AUROC and
    delta_L intervals for every signal come from one shared
    index sequence (the same cases resampled for each signal --
    paired, and drawn once instead of per signal); resamples
    are counted once per boot and swept per signal over its
    tie groups. At >= _AGGREGATED_BOOTSTRAP_MIN_UNITS test
    cases that sweep is O(n_boot * n) per signal (minutes at
    100k), so delta_L intervals come from aggregated type
    counts (same bootstrap distribution) and AUROC intervals
    from the DeLong variance; the method is reported per
    signal so the switch is never silent.
    """
    n_boot = _validate_n_boot(n_boot)
    if n_boot == 0 or not data:
        return [(None, None, None)] * len(data)
    n = len(data[0][0])
    if n >= _AGGREGATED_BOOTSTRAP_MIN_UNITS:
        delta_cis = _aggregated_bootstrap_cis(
            [losses for _rows, losses, _a in data], [1] * n,
            n_boot, seed)
        if delta_cis is not None:
            return [(_delong_auroc_ci(rows, auroc),
                     delta_ci, "delong")
                    for (rows, _losses, auroc), delta_ci
                    in zip(data, delta_cis)]
    prepared = []
    for rows, losses, _auroc_value in data:
        ordered = sorted(range(n), key=lambda i: rows[i][0])
        # Flat sorted arrays + tie-group end positions, swept
        # in one pass per resample (no per-group generator sums:
        # most groups are singletons at continuous confidences).
        group_ends = set()
        for position in range(n):
            if position + 1 == n or rows[ordered[position + 1]][0] \
                    != rows[ordered[position]][0]:
                group_ends.add(position)
        prepared.append((
            ordered,
            [not rows[index][1] for index in ordered],
            group_ends,
            losses,
        ))
    auroc_values = [[] for _ in data]
    delta_means = [[] for _ in data]
    rng = random.Random(seed)
    block = max(1, 200000 // n)
    done = 0
    while done < n_boot:
        take = min(block, n_boot - done)
        indices = rng.choices(range(n), k=n * take)
        chunks = [indices[start:start + n]
                  for start in range(0, len(indices), n)]
        for chunk in chunks:
            counts = {}
            for index in chunk:
                counts[index] = counts.get(index, 0) + 1
            get_count = counts.get
            for signal_index, (ordered, wrong_flag, group_ends,
                               losses) in enumerate(prepared):
                score_below = 0.0
                right_below = 0
                total_wrong = 0
                total_right = 0
                wrong_in_group = 0
                right_in_group = 0
                for position, index in enumerate(ordered):
                    count = get_count(index, 0)
                    if count:
                        if wrong_flag[position]:
                            wrong_in_group += count
                        else:
                            right_in_group += count
                    if position in group_ends:
                        score_below += wrong_in_group * (
                            right_below + 0.5 * right_in_group)
                        right_below += right_in_group
                        total_wrong += wrong_in_group
                        total_right += right_in_group
                        wrong_in_group = 0
                        right_in_group = 0
                if total_wrong and total_right:
                    auroc_values[signal_index].append(
                        1.0 - score_below
                        / (total_wrong * total_right))
                delta_means[signal_index].append(
                    sum(map(losses.__getitem__, chunk)) / n)
        done += take
    out = []
    for values, means in zip(auroc_values, delta_means):
        auroc_ci = None
        if len(values) >= 20:
            values = sorted(values)
            m = len(values)
            auroc_ci = (values[int(0.025 * m)],
                        values[min(m - 1, int(0.975 * m))])
        out.append((auroc_ci, _percentile_ci(means, n_boot),
                    "bootstrap"))
    return out


def compare_signals(
    calibration_cases: Iterable[Any],
    calibration_gold: Iterable[Any],
    test_cases: Iterable[Any],
    test_gold: Iterable[Any],
    cost_ratio: float | None = None,
    score_type: str = "logits",
    answer_reliability: float | None = None,
    custom_signals: Any = None,
    n_boot: int = 1000,
    seed: int = 0,
    illustrative_prices: bool = False,
) -> dict[str, Any]:
    """Compare margin / top1 / entropy (+ custom) on held-out data.

    custom_signals: {name: callable(scores) -> confidence}, larger =
    safer to commit, same convention as the built-in signals.

    Returns per-signal threshold (fitted on calibration), test AUROC
    and delta_L with intervals, plus a recommendation:
    "recommended" is a signal name only when its paired delta_L
    advantage over every other signal excludes zero (per-signal
    intervals under "advantage_vs"); otherwise it is None and
    "tied" lists the signals that cannot be separated from the
    best. n_boot=0 disables intervals (and therefore any
    recommendation). Intervals are bootstrap percentile at
    ordinary sizes; at 2,000+ test cases delta_L/advantage
    intervals use aggregated bootstrap resampling (same
    distribution, faster) and AUROC intervals use the DeLong
    variance -- per-signal "auroc_ci_method" says which. See
    the module docstring for the selection-bias caveat on
    picking the best on test data.

    No silent prices (breaking change): cost_ratio and
    answer_reliability have no defaults -- a reliability of 1.0
    (asking always resolves the case) is a price-like
    assumption, not a fact. Pass both explicitly, or pass
    illustrative_prices=True to use the labelled illustrative
    cost_ratio=20 / answer_reliability=1.0; the result carries
    illustrative_prices / prices_assumed either way and echoes
    the answer_reliability in force at top level and per signal.
    """
    calibration_cases = list(calibration_cases)
    calibration_gold = list(calibration_gold)
    test_cases = list(test_cases)
    test_gold = list(test_gold)
    _check_aligned(("calibration_cases", calibration_cases),
                   ("calibration_gold", calibration_gold))
    _check_aligned(("test_cases", test_cases),
                   ("test_gold", test_gold))
    prices, assumed = _resolve_prices(
        {"cost_ratio": (cost_ratio, 20.0),
         "answer_reliability": (answer_reliability, 1.0)},
        illustrative_prices=illustrative_prices,
        door="compare_signals")
    cost_ratio = _validate_cost_ratio(prices["cost_ratio"])
    _validate_score_type(score_type)
    answer_reliability = _validate_reliability(
        prices["answer_reliability"])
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
    cal_rows_by_signal = _all_rows(calibration_cases,
                                   calibration_gold, score_type,
                                   custom_signals)
    test_rows_by_signal = _all_rows(test_cases, test_gold,
                                    score_type, custom_signals)
    per_signal = {}
    losses = {}
    bootstrap_data = []
    for name in names:
        cal_rows = cal_rows_by_signal[name]
        test_rows = test_rows_by_signal[name]
        threshold = _best_threshold(cal_rows, cost_ratio,
                                    answer_reliability)
        case_losses = _case_losses(test_rows, threshold, cost_ratio,
                                   answer_reliability)
        losses[name] = case_losses
        auroc = _auroc(test_rows)
        bootstrap_data.append((test_rows, case_losses, auroc))
        per_signal[name] = {
            "threshold": threshold,
            "auroc": auroc,
            "delta_L": sum(case_losses) / len(case_losses),
            "ask_rate": sum(1 for c, _ in test_rows if c < threshold)
                        / len(test_rows),
            "n_test": len(test_rows),
            "answer_reliability": answer_reliability,
            **_price_label(assumed),
        }
    # One shared (paired) resample sequence for every signal's
    # AUROC and delta_L intervals, drawn once (aggregated /
    # DeLong at large n; see _signal_bootstraps).
    for name, (auroc_ci, delta_ci, method) in zip(
            names, _signal_bootstraps(bootstrap_data, n_boot,
                                      seed)):
        per_signal[name]["auroc_ci"] = auroc_ci
        per_signal[name]["auroc_ci_method"] = method
        per_signal[name]["delta_L_ci"] = delta_ci

    ranked = sorted(names, key=lambda s: per_signal[s]["delta_L"])
    best = ranked[0]
    # Paired advantage of the best against *every* other signal:
    # beating the runner-up on point estimate does not imply the
    # interval against a third signal (different variance) also
    # excludes zero.
    diff_lists = []
    for other in ranked[1:]:
        diff_lists.append([a - b for a, b in zip(losses[best],
                                                 losses[other])])
    advantage_cis = _mean_cis_multi(diff_lists, n_boot, seed + 1)
    advantage_vs = {}
    tied = [best]
    for other, diffs, ci in zip(ranked[1:], diff_lists,
                                advantage_cis):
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
        "answer_reliability": answer_reliability,
        **_price_label(assumed),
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
