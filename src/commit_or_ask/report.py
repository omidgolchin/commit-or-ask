"""One-page markdown report: the artifact a researcher forwards.

build_report() runs the whole offline workflow (fit already done by
the caller, evaluate here) and returns markdown. markdown_report()
renders an evaluate() result dict you already have.
"""

from .gate import (
    evaluate,
    group_report,
    n_for_selective_risk,
    risk_coverage,
)

LIMITS = [
    "The curve is measured on the scores supplied; whether the "
    "signal predicts errors in deployment is what AUROC and the "
    "random-gate control speak to, and only for this data.",
    "Thresholds do not transfer under shift (operators, sites, "
    "phrasings, lighting). Recalibrate per context; shift_check "
    "is how staleness is detected.",
    "Asking is charged at the stated answer reliability. If "
    "answers are noisier than that, the saving shrinks.",
    "Bootstrap intervals hold the threshold fixed: test sampling "
    "noise only, not calibration noise.",
    "Unknown-gold cases are excluded; known-wrong cases count "
    "for loss and rates but cannot say which candidate should "
    "have won.",
]


def _escape_md(value):
    """Escape user-controlled text (titles, group names) for markdown
    tables/headings: pipes would break table columns, newlines
    would break rows."""
    return (str(value).replace("\\", "\\\\")
            .replace("|", "\\|")
            .replace("\r\n", " ").replace("\n", " ")
            .replace("\r", " "))


def _fmt(value, digits=3):
    if value is None:
        return "n/a"
    if value == float("inf"):
        return "inf (always ask)"
    return "%.*f" % (digits, value)


def _curve_rows(curve, coverages=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)):
    rows = []
    for target in coverages:
        point = min(curve, key=lambda p: abs(p["coverage"] - target))
        rows.append(point)
    # De-duplicate when the test set is small.
    seen, unique = set(), []
    for point in rows:
        if point["committed"] not in seen:
            seen.add(point["committed"])
            unique.append(point)
    return unique


def markdown_report(result, curve=None, groups=None, shift=None,
                    title="Commit-or-ask report",
                    sample_size_note=True, context=None):
    """Render an evaluate() result as a markdown one-pager.

    curve: risk_coverage() output, optional. groups: group_report()
    output, optional. shift: shift_check() output, optional.
    context: optional list of plain-language lines stating how the
    numbers were produced (calibration size, split, signal, score
    type, chosen cost ratio and doors); rendered under the title.
    Budget/target rows state the cost ratio they are priced at.
    """
    lines = ["# %s" % _escape_md(title), ""]
    for line in context or []:
        lines.append(_escape_md(line))
    if context:
        lines.append("")
    lines.append(
        "Test cases: %d known-gold of %d total "
        "(%d unknown excluded, %d known-wrong). "
        "Always-commit error rate: %.1f per 100. "
        "Signal AUROC as error detector: %s (0.5 is chance). "
        "Answer reliability assumed: %.2f."
        % (result["n"], result.get("n_total", result["n"]),
           result.get("n_unknown_excluded", 0),
           result.get("n_known_wrong", 0),
           100.0 * result["error_rate_always_commit"],
           _fmt(result.get("auroc")), result["answer_reliability"]))
    bootstrap = result.get("bootstrap") or {}
    if bootstrap.get("single_group_fallback"):
        lines.append(
            "Bootstrap note: only one distinct group among "
            "known-gold test cases, so intervals resample single "
            "cases, not whole groups; they understate cluster "
            "uncertainty.")
    if result.get("top_k") is not None:
        lines.append(
            "Top-%d truncated candidate lists: margin/top1 are "
            "inflated by renormalisation over the logged subset "
            "and entropy understates uncertainty; thresholds are "
            "comparable only to lists truncated the same way."
            % result["top_k"])
    lines.append("")
    lines.append("## Gate vs always committing")
    lines.append("")
    lines.append("| setting | threshold | asks /100 | wrong commits "
                 "/100 | selective risk | gate loss | always-commit "
                 "loss | random-gate loss | delta_L [95% CI] |")
    lines.append("|---|---|---|---|---|---|---|---|---|")

    def row(name, summary):
        ci = summary.get("delta_L_ci")
        ci_text = (" [%s, %s]" % (_fmt(ci[0]), _fmt(ci[1]))
                   if ci else "")
        return ("| %s | %s | %.1f | %.1f | %s | %s | %s | %s | "
                "%s%s |"
                % (name, _fmt(summary["threshold"]),
                   summary["asks_per_100"],
                   summary["wrong_commits_per_100"],
                   _fmt(summary["selective_risk"]),
                   _fmt(summary["gate_loss"]),
                   _fmt(summary["always_commit_loss"]),
                   _fmt(summary["random_gate_loss"]),
                   _fmt(summary["delta_L"]), ci_text))

    for ratio in sorted(result["by_cost_ratio"]):
        lines.append(row("cost ratio %g" % ratio,
                         result["by_cost_ratio"][ratio]))
    for name in sorted(result.get("by_threshold") or {}):
        summary = result["by_threshold"][name]
        priced = summary.get("priced_at_cost_ratio")
        label = name
        if priced is not None:
            label = "%s (priced at cost ratio %g)" % (name, priced)
        lines.append(row(_escape_md(label), summary))
    lines.append("")
    lines.append("Loss is in units of one ask. Negative delta_L: "
                 "the gate saves that much per case. The random "
                 "gate asks at the same rate with no signal; "
                 "beating it is what shows the signal carries "
                 "information. Ask rates shown are achieved rates "
                 "on this test set; a budget fitted on calibration "
                 "can be undershot when confidences tie, and test "
                 "rates drift under shift. Budget/target rows are "
                 "priced at the stated cost ratio, but their "
                 "thresholds come from the budget/ceiling fitted "
                 "on calibration, not from minimising loss at "
                 "that price.")
    lines.append("")

    if curve:
        lines.append("## Risk-coverage curve")
        lines.append("")
        lines.append("| coverage | selective risk | committed | "
                     "errors |")
        lines.append("|---|---|---|---|")
        for point in _curve_rows(curve):
            lines.append("| %.2f | %.3f | %d | %d |"
                         % (point["coverage"],
                            point["selective_risk"],
                            point["committed"], point["errors"]))
        lines.append("")

    if groups:
        lines.append("## Per group")
        lines.append("")
        lines.append("| group | n | asks /100 | wrong commits /100 "
                     "| selective risk | delta_L |")
        lines.append("|---|---|---|---|---|---|")
        for name in sorted(groups, key=lambda g: str(g)):
            summary = groups[name]
            lines.append("| %s | %d | %s | %s | %s | %s |"
                         % (_escape_md(name), summary["n"],
                            _fmt(summary["asks_per_100"], 1),
                            _fmt(summary["wrong_commits_per_100"], 1),
                            _fmt(summary["selective_risk"]),
                            _fmt(summary["delta_L"])))
        lines.append("")

    if shift is not None:
        lines.append("## Shift status")
        lines.append("")
        if shift["alarm"]:
            lines.append("**Alarm: threshold may be stale.**")
            for reason in shift["reasons"]:
                lines.append("- %s" % _escape_md(reason))
            for caveat in shift.get("caveats") or []:
                lines.append("- Caveat: %s" % _escape_md(caveat))
        else:
            lines.append("No drift alarm: ask-rate and delta_L "
                         "intervals on the new batch overlap the "
                         "calibration intervals.")
            for caveat in shift.get("caveats") or []:
                lines.append("- Caveat: %s" % _escape_md(caveat))
        lines.append("")

    if sample_size_note:
        need = n_for_selective_risk()
        lines.append("## Sample size")
        lines.append("")
        lines.append(
            "Estimating a 2%% selective risk to +/-1 point at 85%% "
            "coverage needs about %d committed cases (about %d "
            "total). This report's test set has %d known-gold "
            "cases; read intervals accordingly."
            % (need["committed_cases"], need["total_cases"],
               result["n"]))
        lines.append("")

    lines.append("## Honest limits")
    lines.append("")
    for limit in LIMITS:
        lines.append("- %s" % limit)
    lines.append("")
    return "\n".join(lines)


def build_report(gate, test_cases, test_gold, cost_ratios=(5.0, 20.0, 100.0),
                 groups=None, threshold_names=None, shift=None,
                 title="Commit-or-ask report", n_boot=1000, seed=0,
                 context=None):
    """Evaluate a fitted gate and render the markdown one-pager.

    Includes the risk-coverage curve, per-group table when groups
    are given, and shift status when a shift_check() result is
    passed. Returns the markdown string.
    """
    result = evaluate(gate, test_cases, test_gold,
                      cost_ratios=cost_ratios, groups=groups,
                      threshold_names=threshold_names,
                      n_boot=n_boot, seed=seed)
    curve = risk_coverage(gate, test_cases, test_gold)
    group_table = None
    if groups is not None and any(g is not None for g in groups):
        group_table = group_report(gate, test_cases, test_gold,
                                   groups)
    return markdown_report(result, curve=curve, groups=group_table,
                           shift=shift, title=title, context=context)
