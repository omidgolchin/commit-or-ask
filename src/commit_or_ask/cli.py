"""Command line: zero code from logged scores to a report.

    commit-or-ask evaluate logged.csv --budget 0.10
    commit-or-ask evaluate logged.csv --cost-ratio 20
    commit-or-ask evaluate logged.csv --risk-ceiling 0.01
    commit-or-ask report logged.csv --budget 0.10 --out report.md
    commit-or-ask triage logged.csv --limit 50 --out queue.csv
    commit-or-ask curve logged.csv

triage/curve need no gold: triage exports the most uncertain
cases as a review queue, curve prints threshold-free flag-share
cuts. evaluate/report on a log with too little known gold fall
back to the no-gold triage report instead of failing -- ranking
only, no invented delta_L.

Input is the logged-scores CSV (case_id,candidate,score,gold,group)
or a .jsonl file in any shape from_jsonl accepts. Cases are split
calibration/test by group when groups are present (no leakage),
otherwise by seeded shuffle. The threshold is fitted on the
calibration half only; the report is measured on the test half.
group is the split unit, not a reporting stratum: a label-like
group column (topic, length bucket) holds whole subpopulations
out, so grouped runs warn loudly (stderr and report header)
and name the groups on each side. triage queues carry the
input case_id so rows join back to source cases.

Door combination rules (consistent with Gate.fit): --cost-ratio
always sets the price (default 20) and its row always appears in
the report, alongside the reference grid 5/20/100. --budget,
--risk-ceiling and --wrong-commit-ceiling each add a named
threshold fitted to that budget/ceiling on calibration; they may
be combined with each other and with --cost-ratio. Budget/target
rows are priced at the chosen --cost-ratio in the report, and the
report states that pricing explicitly -- their threshold values
come from the budget/ceiling, not from minimising loss at that
price.
"""

import argparse
import math
import random
import sys
import warnings

from .adapters import _describe_grouped_split, from_jsonl, grouped_split
from .gate import Gate, _format_number, read_logged_scores
from .report import build_report
from .partial import quick_report, review_queue, uncertainty_curve

_REFERENCE_RATIOS = (5.0, 20.0, 100.0)


def _load(path):
    if str(path).lower().endswith((".jsonl", ".ndjson")):
        return from_jsonl(path), "JSONL"
    return read_logged_scores(path), "CSV"


def _split(cases, gold, labels, groups, share, seed,
           case_ids=None):
    """Returns (calibration, test, split_description)."""
    if groups and any(g is not None for g in groups) \
            and len(set(groups)) >= 2:
        split = grouped_split(cases, gold, groups,
                              calibration_share=share, seed=seed,
                              labels=labels, case_ids=case_ids)
        warning = _describe_grouped_split(split)
        print("warning: %s" % warning, file=sys.stderr)
        description = (
            "grouped split by group id (no group on both sides), "
            "requested calibration share %.2f, achieved %.2f, "
            "seed %d. %s"
            % (share, split["calibration_share"], seed, warning))
        return split["calibration"], split["test"], description
    order = list(range(len(cases)))
    random.Random(seed).shuffle(order)
    cut = max(1, min(len(cases) - 1, int(share * len(cases))))
    cal_idx, test_idx = sorted(order[:cut]), sorted(order[cut:])

    def side(indices):
        return {
            "indices": indices,
            "cases": [cases[i] for i in indices],
            "gold": [gold[i] for i in indices],
            "labels": [labels[i] for i in indices],
            "groups": [groups[i] for i in indices],
            "case_ids": ([case_ids[i] for i in indices]
                         if case_ids is not None else None),
        }

    description = ("seeded shuffle split (no usable groups), "
                   "requested calibration share %.2f, seed %d"
                   % (share, seed))
    return side(cal_idx), side(test_idx), description


def _run(args):
    result, input_format = _load(args.path)
    cases, gold, labels, groups = result
    case_ids = result.case_ids
    known = sum(1 for g in gold if g is not None)
    if known < 10 or len(cases) < 20:
        # Partial use: no priced estimate is honest here, but the
        # ranking is. Same command, degraded output, stated plainly.
        return quick_report(
            result, signal=args.signal,
            score_type=args.score_type, cost_ratio=args.cost_ratio,
            budget=args.budget, top_k=args.top_k)
    if len(cases) < 4:
        raise ValueError("need at least 4 logged cases to split "
                         "calibration/test, got %d" % len(cases))
    calibration, test, split_description = _split(
        cases, gold, labels, groups, args.split, args.seed,
        case_ids=case_ids)
    gate = Gate(signal=args.signal, cost_ratio=args.cost_ratio,
                score_type=args.score_type,
                answer_reliability=args.answer_reliability,
                top_k=args.top_k)
    # The chosen cost ratio is always fitted and always reported,
    # alongside the reference grid.
    report_ratios = tuple(sorted(
        set(_REFERENCE_RATIOS) | {float(args.cost_ratio)}))
    fit_kwargs = {"cost_ratios": list(report_ratios)}
    threshold_names = []
    doors = ["price: cost ratio %g (one wrong commit = %g asks)"
             % (args.cost_ratio, args.cost_ratio)]
    if args.budget is not None:
        fit_kwargs["ask_budget"] = args.budget
        threshold_names.append("ask_budget=%g" % args.budget)
        doors.append("budget: ask on at most %.1f%% of calibration "
                     "cases" % (100.0 * args.budget))
    if args.risk_ceiling is not None:
        fit_kwargs["selective_risk_ceiling"] = args.risk_ceiling
        threshold_names.append(
            "selective_risk<=%g" % args.risk_ceiling)
        doors.append("target: selective risk at most %g on "
                     "calibration" % args.risk_ceiling)
    if args.wrong_commit_ceiling is not None:
        fit_kwargs["wrong_commit_ceiling"] = args.wrong_commit_ceiling
        threshold_names.append(
            "wrong_commit<=%g" % args.wrong_commit_ceiling)
        doors.append("target: wrong commits at most %g overall on "
                     "calibration" % args.wrong_commit_ceiling)
    with warnings.catch_warnings():
        # fit() issues UserWarnings; print them once, cleanly,
        # from gate.warnings below instead of twice.
        warnings.simplefilter("ignore")
        gate.fit(calibration["cases"], calibration["gold"],
                 **fit_kwargs)
    for note in gate.warnings:
        print("warning: %s" % note["message"], file=sys.stderr)
    test_groups = test["groups"]
    if not any(g is not None for g in test_groups):
        test_groups = None
    context = [
        "Input: logged candidate scores (%s), %d cases. "
        "Calibration: %d cases; test: %d cases. Split: %s."
        % (input_format, len(cases), len(calibration["cases"]),
           len(test["cases"]), split_description),
        "Signal: %s. Score type: %s. Answer reliability: %.2f.%s"
        % (args.signal, args.score_type, args.answer_reliability,
           (" Top-%d truncated candidate lists." % args.top_k)
           if args.top_k else ""),
        "Doors fitted on calibration: %s." % "; ".join(doors),
        "Chosen cost ratio %g is reported below alongside the "
        "reference grid (5/20/100). Budget/target rows are priced "
        "at cost ratio %g; their thresholds come from the "
        "budget/ceiling, not from minimising loss at that price. "
        "Thresholds were fitted on the calibration cases only; "
        "all rates below are measured on the test cases."
        % (args.cost_ratio, args.cost_ratio),
    ]
    return build_report(
        gate, test["cases"], test["gold"],
        cost_ratios=report_ratios, groups=test_groups,
        threshold_names=threshold_names or None,
        title="Commit-or-ask report",
        n_boot=args.n_boot, seed=args.seed, context=context)


def _run_triage(args):
    result, _fmt = _load(args.path)
    cases, gold, labels, groups = result
    rows = review_queue(cases, labels=labels, groups=groups,
                        case_ids=result.case_ids,
                        signal=args.signal,
                        score_type=args.score_type,
                        limit=args.limit, share=args.share,
                        out=args.out)
    if args.out:
        return "wrote %d review-queue rows to %s" % (len(rows),
                                                     args.out)
    lines = ["# Review queue (most uncertain first; no gold used)",
             "",
             "| rank | case | top pick | runner-up | confidence |",
             "|---|---|---|---|---|"]
    confidences = [row["confidence"] for row in rows]
    for row in rows:
        case = row.get("case_id")
        if case is None:
            case = row["index"]
        lines.append("| %d | %s | %s | %s | %s |" % (
            row["rank"],
            str(case).replace("|", "\\|"),
            str(row["label"]).replace("|", "\\|"),
            str(row["runner_up_label"]).replace("|", "\\|"),
            _format_number(row["confidence"], confidences)))
    return "\n".join(lines)


def _run_curve(args):
    (cases, gold, labels, groups), _fmt = _load(args.path)
    curve = uncertainty_curve(cases, signal=args.signal,
                              score_type=args.score_type)
    lines = ["# Uncertainty curve (threshold-free, no gold)",
             "",
             "%d cases, signal %s. Cuts are workload shares, not "
             "calibrated error rates." % (curve["n"],
                                          curve["signal"]),
             "",
             "| flag share | confidence cut | flagged | mean "
             "confidence flagged | unflagged |",
             "|---|---|---|---|---|"]
    cuts = [point["threshold"] for point in curve["points"]]
    for point in curve["points"]:
        lines.append("| %.0f%% | %s | %d (%.1f%%) | %s | %s |"
                     % (100 * point["share"],
                        _format_number(point["threshold"], cuts),
                        point["flagged"],
                        100 * point["flagged_share"],
                        _format_number(
                            point["mean_confidence_flagged"]),
                        _format_number(
                            point["mean_confidence_unflagged"])))
    quantile_values = list(curve["quantiles"].values())
    lines += ["", "Confidence quantiles: " + ", ".join(
        "%d%%=%s" % (100 * q, _format_number(v, quantile_values))
        for q, v in sorted(curve["quantiles"].items())) + "."]
    return "\n".join(lines)


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(
            "must be a finite number, got %r" % text)
    return value


def main(argv=None):
    """CLI entry point: evaluate/report/triage/curve on logged scores."""
    from . import __version__
    # Reports carry candidate/group labels verbatim; on Windows a
    # redirected stdout defaults to the locale code page (cp1252),
    # which crashes or mangles non-ASCII labels. UTF-8 out,
    # everywhere; guarded because captured/test streams may not
    # support reconfigure.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    parser = argparse.ArgumentParser(
        prog="commit-or-ask",
        description="Price the commit-or-ask trade-off on logged "
                    "candidate scores.")
    parser.add_argument("--version", action="version",
                        version="commit-or-ask %s" % __version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
            ("evaluate", "print the markdown report"),
            ("report", "write the markdown report to a file")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("path", help="logged scores .csv or .jsonl")
        cmd.add_argument("--budget", type=_finite_float, default=None,
                         help="also fit a budget threshold: ask on "
                              "at most this share, e.g. 0.10")
        cmd.add_argument("--cost-ratio", type=_finite_float,
                         default=20.0,
                         help="wrong commit costs this many asks "
                              "(default 20); always shown in the "
                              "report and used to price "
                              "budget/target rows")
        cmd.add_argument("--risk-ceiling", type=_finite_float,
                         default=None,
                         help="also fit a target threshold: errors "
                              "among committed at most this, "
                              "e.g. 0.01")
        cmd.add_argument("--wrong-commit-ceiling",
                         type=_finite_float, default=None,
                         help="also fit a target threshold: wrong "
                              "commits overall at most this")
        cmd.add_argument("--signal", default="margin",
                         choices=["margin", "top1", "entropy"])
        cmd.add_argument("--score-type", default="logits",
                         choices=["logits", "probabilities", "scores"])
        cmd.add_argument("--answer-reliability", type=_finite_float,
                         default=1.0)
        cmd.add_argument("--top-k", type=int, default=None,
                         help="candidate lists are truncated to "
                              "the top k; warns that signals are "
                              "distorted by renormalisation")
        cmd.add_argument("--split", type=_finite_float, default=0.5,
                         help="calibration share (default 0.5)")
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--n-boot", type=int, default=1000,
                         help="bootstrap resamples (0 = no "
                              "intervals)")
        if name == "report":
            cmd.add_argument("--out", default="commit-or-ask-report.md",
                             help="output markdown path")
    tri = sub.add_parser(
        "triage", help="export most uncertain cases (no gold "
                       "needed)")
    tri.add_argument("path", help="logged scores .csv or .jsonl")
    tri.add_argument("--limit", type=int, default=None,
                     help="queue size (default 50)")
    tri.add_argument("--share", type=_finite_float, default=None,
                     help="queue as share of cases, e.g. 0.10")
    tri.add_argument("--out", default=None,
                     help="write queue to .csv/.jsonl/.md path")
    tri.add_argument("--signal", default="margin",
                     choices=["margin", "top1", "entropy"])
    tri.add_argument("--score-type", default="logits",
                     choices=["logits", "probabilities", "scores"])
    cur = sub.add_parser(
        "curve", help="threshold-free flag-share cuts (no gold)")
    cur.add_argument("path", help="logged scores .csv or .jsonl")
    cur.add_argument("--signal", default="margin",
                     choices=["margin", "top1", "entropy"])
    cur.add_argument("--score-type", default="logits",
                     choices=["logits", "probabilities", "scores"])
    args = parser.parse_args(argv)
    if args.command in ("triage", "curve"):
        if getattr(args, "share", None) is not None and not \
                0.0 <= args.share <= 1.0:
            parser.error("--share must be in [0, 1]")
        if getattr(args, "limit", None) is not None and \
                args.limit < 0:
            parser.error("--limit must be >= 0")
        try:
            print(_run_triage(args) if args.command == "triage"
                  else _run_curve(args))
        except FileNotFoundError as exc:
            # A missing --out directory is not a missing input;
            # naming the input file here sent users hunting for
            # a file that exists.
            if exc.filename and str(exc.filename) != str(args.path):
                parser.error("cannot write output: %s" % exc)
            parser.error("input file not found: %s" % args.path)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
        return 0
    problems = []
    if args.cost_ratio <= 0:
        problems.append("--cost-ratio must be positive")
    for flag, value in (("--budget", args.budget),
                        ("--risk-ceiling", args.risk_ceiling),
                        ("--wrong-commit-ceiling",
                         args.wrong_commit_ceiling),
                        ("--answer-reliability",
                         args.answer_reliability)):
        if value is not None and not 0.0 <= value <= 1.0:
            problems.append("%s must be in [0, 1]" % flag)
    if not 0.0 < args.split < 1.0:
        problems.append("--split must be in (0, 1)")
    if args.n_boot < 0:
        problems.append("--n-boot must be >= 0")
    if args.top_k is not None and args.top_k < 1:
        problems.append("--top-k must be a positive integer")
    if problems:
        parser.error("; ".join(problems))
    try:
        text = _run(args)
    except FileNotFoundError:
        parser.error("input file not found: %s" % args.path)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.command == "report":
        try:
            with open(args.out, "w", encoding="utf-8",
                      newline="\n") as handle:
                handle.write(text)
        except OSError as exc:
            parser.error("cannot write report: %s" % exc)
        print("wrote %s" % args.out)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
