"""One-page markdown report: the artifact a researcher forwards.

build_report() runs the whole offline workflow (fit already done by
the caller, evaluate here) and returns markdown. markdown_report()
renders an evaluate() result dict you already have.
"""

from __future__ import annotations

from ._core import _price_label
from .gate import (
    _format_number,
    evaluate,
    group_report,
    n_for_selective_risk,
    risk_coverage,
)

# Read by type checkers and editors only; costs nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Iterable
    from .gate import Gate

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


def _context_lines(context):
    """Validate/normalise markdown_report context.

    A string is one block (rendered as-is, line breaks kept);
    a list/tuple is one line per element. Anything else is an
    error -- iterating a string character-per-line was the
    silent failure this guards (context="one line" rendering
    o/n/e/... down the page).
    """
    if context is None:
        return []
    if isinstance(context, str):
        return [_escape_md_preserving_lines(context)] \
            if context else []
    if isinstance(context, (list, tuple)):
        lines = []
        for entry in context:
            if not isinstance(entry, str):
                raise TypeError(
                    "context lines must be strings, got %r; pass "
                    "context as a single string (one block) or a "
                    "list of strings (one line each)" % (entry,))
            lines.append(_escape_md(entry))
        return lines
    raise TypeError(
        "context must be a string (one block) or a list of "
        "strings (one line each), got %s"
        % type(context).__name__)


def _escape_md_preserving_lines(value):
    return "\n".join(_escape_md(line)
                     for line in str(value).splitlines())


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


def markdown_report(
    result: dict[str, Any],
    curve: Any = None,
    groups: Any = None,
    shift: Any = None,
    title: str = "Commit-or-ask report",
    sample_size_note: bool = True,
    context: Any = None,
    illustrative_prices: bool = False,
) -> str:
    """Render an evaluate() result as a markdown one-pager.

    curve: risk_coverage() output, optional. groups: group_report()
    output, optional. shift: shift_check() output, optional.
    context: optional plain-language context stating how the
    numbers were produced (calibration size, split, signal, score
    type, chosen cost ratio and doors); rendered under the title.
    A string is one block; a list of strings is one line each;
    anything else raises TypeError. Budget/target rows state the
    cost ratio they are priced at. Thresholds are printed with
    enough digits that distinct cuts never render identically.
    The bootstrap unit (cases vs whole groups, and how many
    groups) is stated, as are degenerate always-ask/always-
    commit doors and the answer-reliability sensitivity rows
    evaluate() computed. No silent prices: when the result
    (or any by_cost_ratio summary) carries prices_assumed, or
    illustrative_prices=True is passed, the report header
    labels every priced verdict illustrative, not
    caller-declared.
    """
    lines = ["# %s" % _escape_md(title), ""]
    context_lines = _context_lines(context)
    lines.extend(context_lines)
    if context_lines:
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
    assumed = dict(result.get("prices_assumed") or {})
    for summary in (result.get("by_cost_ratio") or {}).values():
        for name, value in (summary.get("prices_assumed")
                            or {}).items():
            assumed.setdefault(name, value)
    if assumed or illustrative_prices:
        lines.append(
            "**Illustrative prices:** %s -- priced verdicts "
            "below use assumed, not caller-declared, prices."
            % (("assumed " + ", ".join(
                "%s=%g" % item
                if isinstance(item[1], (int, float))
                and not isinstance(item[1], bool)
                else "%s=%r" % item
                for item in assumed.items()))
               if assumed else
               "prices were assumed illustrative (values not "
               "recorded in the result)"))
    bootstrap = result.get("bootstrap") or {}
    if bootstrap:
        if not bootstrap.get("n_boot"):
            lines.append(
                "Bootstrap: n_boot=0, so no intervals are shown; "
                "delta_L values are point estimates only.")
        elif bootstrap.get("unit") == "group":
            n_groups = bootstrap.get("n_groups")
            lines.append(
                "Bootstrap: %d resamples of whole groups "
                "(%s groups among known-gold test cases), "
                "threshold held fixed. Intervals reflect group-"
                "level sampling noise.%s"
                % (bootstrap["n_boot"], n_groups,
                   (" With only %s groups the interval itself is "
                    "unreliable -- few clusters, wide interval; "
                    "read it as a warning, not a measurement."
                    % n_groups)
                   if isinstance(n_groups, int) and n_groups < 10
                   else ""))
        else:
            lines.append(
                "Bootstrap: %d resamples of single cases, "
                "threshold held fixed. Intervals reflect test "
                "sampling noise, not calibration noise."
                % bootstrap["n_boot"])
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

    all_thresholds = [
        summary["threshold"]
        for summary in list(result["by_cost_ratio"].values())
        + list((result.get("by_threshold") or {}).values())]

    def row(name, summary):
        ci = summary.get("delta_L_ci")
        ci_text = (" [%s, %s]" % (_fmt(ci[0]), _fmt(ci[1]))
                   if ci else "")
        return ("| %s | %s | %.1f | %.1f | %s | %s | %s | %s | "
                "%s%s |"
                % (name,
                   _format_number(summary["threshold"],
                                  all_thresholds),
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
    for ratio in sorted(result["by_cost_ratio"]):
        summary = result["by_cost_ratio"][ratio]
        if summary.get("degeneracy"):
            lines.append("**Degenerate door:** %s"
                         % _escape_md(summary["degeneracy"]))
            lines.append("")
    for name in sorted(result.get("by_threshold") or {}):
        summary = result["by_threshold"][name]
        if summary.get("degeneracy"):
            lines.append("**Degenerate door:** %s"
                         % _escape_md(summary["degeneracy"]))
            lines.append("")
    incumbent = result.get("incumbent")
    if incumbent:
        lines.append("## Against your current cutoff (%g)"
                     % incumbent["threshold"])
        lines.append("")
        lines.append("Your cutoff acts when the top score is at least "
                     "%g. On these test cases it asks %.1f and makes "
                     "%.1f wrong commits per 100."
                     % (incumbent["threshold"],
                        incumbent["asks_per_100"],
                        incumbent["wrong_commits_per_100"]))
        lines.append("")
        lines.append("| cost ratio | your cutoff's loss | gate loss | "
                     "gate minus yours [95% CI] | reading |")
        lines.append("|---|---|---|---|---|")
        for ratio in sorted(incumbent["by_cost_ratio"]):
            entry = incumbent["by_cost_ratio"][ratio]
            ci = entry["gate_minus_incumbent_ci"]
            lines.append("| %g | %s | %s | %s%s | %s |" % (
                ratio, _fmt(entry["incumbent_loss"]),
                _fmt(entry["gate_loss"]),
                _fmt(entry["gate_minus_incumbent"]),
                " [%s, %s]" % (_fmt(ci[0]), _fmt(ci[1])) if ci else "",
                entry["verdict"]))
        lines.append("")
    sensitivity = result.get("reliability_sensitivity") or []
    if len(sensitivity) > 1:
        lines.append("Answer-reliability sensitivity (primary "
                     "door, cost ratio %g, threshold held fixed "
                     "at the fitted value; point estimates, no "
                     "interval). The headline delta_L assumes "
                     "reliability %.2f; if answers resolve less "
                     "often, the saving shrinks and can flip sign:"
                     % (sensitivity[0].get("cost_ratio", 0),
                        result["answer_reliability"]))
        lines.append("")
        lines.append("| answer reliability | asks /100 | wrong "
                     "commits /100 | delta_L |")
        lines.append("|---|---|---|---|")
        for entry in sensitivity:
            lines.append("| %.2f | %.1f | %.1f | %s |"
                         % (entry["answer_reliability"],
                            entry["asks_per_100"],
                            entry["wrong_commits_per_100"],
                            _fmt(entry["delta_L"])))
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
        prices = sorted(set(
            summary.get("priced_at_cost_ratio")
            for summary in groups.values()
            if summary.get("priced_at_cost_ratio") is not None))
        if len(prices) == 1:
            lines.append(
                "Per-group rows are priced at cost ratio %g "
                "(the primary door), whatever grid the table "
                "above shows." % prices[0])
            lines.append("")
        lines.append("| group | n | asks /100 | wrong commits /100 "
                     "| selective risk | delta_L%s |"
                     % (" | priced at cost ratio"
                        if len(prices) > 1 else ""))
        lines.append("|---|---|---|---|---|---|%s|"
                     % ("---|" if len(prices) > 1 else ""))
        for name in sorted(groups, key=lambda g: str(g)):
            summary = groups[name]
            lines.append("| %s | %d | %s | %s | %s | %s%s |"
                         % (_escape_md(name), summary["n"],
                            _fmt(summary["asks_per_100"], 1),
                            _fmt(summary["wrong_commits_per_100"], 1),
                            _fmt(summary["selective_risk"]),
                            _fmt(summary["delta_L"]),
                            (" | %g" % summary[
                                "priced_at_cost_ratio"]
                             if len(prices) > 1 else "")))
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


def build_report(
    gate: "Gate",
    test_cases: Iterable[Any],
    test_gold: Iterable[Any],
    cost_ratios: Iterable[Any] | None = None,
    groups: Iterable[Any] | None = None,
    threshold_names: Iterable[Any] | None = None,
    shift: Any = None,
    title: str = "Commit-or-ask report",
    n_boot: int = 1000,
    seed: int = 0,
    context: Any = None,
    reliability_sensitivity: Iterable[Any] | None = (1.0, 0.9, 0.8),
    illustrative_prices: bool = False,
    incumbent_threshold: float | None = None,
) -> str:
    """Evaluate a fitted gate and render the markdown one-pager.

    incumbent_threshold: the cutoff you run today (e.g. 0.80 on the
    top score); adds a table comparing it with the fitted gate.

    Includes the risk-coverage curve, per-group table when groups
    are given, and shift status when a shift_check() result is
    passed. Returns the markdown string.

    Note groups does double duty, now stated in the report:
    it adds the per-group table (priced at the primary cost
    ratio, stated there) AND switches the delta_L bootstrap to
    whole-group resampling (unit and n_groups stated in the
    report header). context: string (one block) or list of
    strings (lines); see markdown_report. No silent prices:
    an illustrative gate price (gate.prices_assumed) or
    illustrative_prices=True labels the report header.
    """
    result = evaluate(
        gate, test_cases, test_gold,
        cost_ratios=cost_ratios, groups=groups,
        threshold_names=threshold_names,
        n_boot=n_boot, seed=seed,
        reliability_sensitivity=reliability_sensitivity,
        incumbent_threshold=incumbent_threshold)
    curve = risk_coverage(gate, test_cases, test_gold)
    group_table = None
    if groups is not None and any(g is not None for g in groups):
        group_table = group_report(gate, test_cases, test_gold,
                                   groups)
    gate_assumed = getattr(gate, "prices_assumed", None)
    if gate_assumed and not result.get("prices_assumed"):
        result = dict(result, **_price_label(gate_assumed))
    return markdown_report(
        result, curve=curve, groups=group_table,
        shift=shift, title=title, context=context,
        illustrative_prices=bool(
            illustrative_prices
            or getattr(gate, "prices_assumed", None)))
