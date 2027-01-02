"""Command line: zero code from logged scores to a report.

    commit-or-ask evaluate logged.csv --budget 0.10 \
        --cost-ratio 20 --answer-reliability 0.95
    commit-or-ask evaluate logged.csv --illustrative-prices
    commit-or-ask evaluate logged.csv --risk-ceiling 0.01 \
        --cost-ratio 20 --answer-reliability 0.95
    commit-or-ask report logged.csv --budget 0.10 --out report.md \
        --cost-ratio 20 --answer-reliability 0.95
    commit-or-ask triage logged.csv --limit 50 --out queue.csv
    commit-or-ask curve logged.csv
    commit-or-ask demo            # synthetic data, no file needed
    commit-or-ask audit log.csv --incumbent 0.75 \
        --cost-ratio 20 --answer-reliability 0.95
                                  # scalar log: id,score,correct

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
out, so grouped runs warn in the report header and name the
groups on each side; stderr carries a one-line pointer to that
warning, not a second copy of it. triage queues carry the
input case_id so rows join back to source cases.

Prices have no silent defaults (breaking change): evaluate /
report / audit require --cost-ratio and --answer-reliability
(audit also accepts --error-cost + --ask-cost in place of
--cost-ratio, and a scalar log whose per-row error_cost /
ask_cost columns cover every row needs no --cost-ratio at
all -- the CLI inspects the file header and rows for those
columns before demanding one), or --illustrative-prices,
which fills the old defaults (cost ratio 20, answer
reliability 1.0) as explicitly illustrative prices labelled
in the output; where a per-row/scalar price covers one side
only, the header labels the actual fill audit applies
(ask_cost=1, or error_cost=20 / the declared cost ratio),
never a cost_ratio=20 that was not used. The audit queue
CSV carries answer_reliability on every row, and the markdown
audit report header states cost_ratio and answer_reliability
with whether each is explicit or illustrative. demo is the one
exception: synthetic data may default to illustrative prices,
labelled prominently in its header.

Door combination rules (consistent with Gate.fit): --cost-ratio
always sets the price and its row always appears in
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
import csv
import json
import math
import random
import sys
import warnings

from ._core import _price_label, _resolve_prices
from .adapters import _describe_grouped_split, from_jsonl, grouped_split
from .gate import Gate, _format_number, read_logged_scores
from .report import build_report
from .partial import quick_report, review_queue, uncertainty_curve
from .audit import (audit_scalar_log, markdown_audit_report,
                    threshold_decision_record)

_REFERENCE_RATIOS = (5.0, 20.0, 100.0)
_ILLUSTRATIVE_COST_RATIO = 20.0
_ILLUSTRATIVE_ANSWER_RELIABILITY = 1.0


# Per-row price columns the audit reader recognises (audit.py
# _ERROR_COST_KEYS / _ASK_COST_KEYS); the CLI inspects the
# scalar log for them before demanding --cost-ratio.
_AUDIT_ERROR_COST_KEYS = ("error_cost", "cost_wrong",
                          "wrong_cost", "cost_error")
_AUDIT_ASK_COST_KEYS = ("ask_cost", "review_cost", "cost_ask",
                        "cost_review")


def _audit_value_present(value):
    """A per-row price cell counts as declared when the audit
    reader would read a value from it: not None, not blank,
    not NaN. (A non-numeric string counts as present here;
    the audit reader then rejects it by name.)"""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return value == value  # NaN is unequal to itself


def _audit_per_row_coverage(path):
    """Per-row error/ask price coverage of a scalar log file.

    Inspects the file header (CSV fieldnames / JSONL object
    keys) for the per-row error_cost / ask_cost columns the
    audit reader recognises, then the rows themselves: a side
    is "covered" only when every row carries a value for it
    (a column of blanks covers nothing), and "any" when at
    least one row declares it. Returns {"error_covered",
    "ask_covered", "error_any", "ask_any", "n"}, or None when
    the file cannot be inspected (missing, unparseable, no
    rows) -- the audit reader then reports that itself.
    """
    try:
        text_path = str(path)
        if text_path.lower().endswith((".jsonl", ".ndjson")):
            with open(path, encoding="utf-8",
                      errors="replace") as handle:
                records = [json.loads(line) for line in handle
                           if line.strip()]
        elif text_path.lower().endswith(".json"):
            with open(path, encoding="utf-8",
                      errors="replace") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                data = data.get("rows", data.get("records"))
            if not isinstance(data, list):
                return None
            records = data
        else:
            with open(path, newline="", encoding="utf-8-sig",
                      errors="replace") as handle:
                records = list(csv.DictReader(handle))
    except (OSError, ValueError):
        return None
    if not records or not all(isinstance(r, dict)
                              for r in records):
        return None
    coverage = {"error_covered": True, "ask_covered": True,
                "error_any": False, "ask_any": False,
                "n": len(records)}
    for record in records:
        row = {str(k).strip().lower(): v
               for k, v in record.items() if k is not None}
        for side, keys in (("error", _AUDIT_ERROR_COST_KEYS),
                           ("ask", _AUDIT_ASK_COST_KEYS)):
            present = any(_audit_value_present(row.get(key))
                          for key in keys)
            coverage[side + "_any"] = \
                coverage[side + "_any"] or present
            coverage[side + "_covered"] = \
                coverage[side + "_covered"] and present
        if coverage["error_any"] and coverage["ask_any"] \
                and not coverage["error_covered"] \
                and not coverage["ask_covered"]:
            break  # both sides partial: fills already known
    return coverage


_AUDIT_COVERAGE_UNSET = object()


def _cli_prices(args, door, demo=False,
                audit_coverage=_AUDIT_COVERAGE_UNSET):
    """Resolve CLI prices with no silent defaults.

    Returns (cost_ratio, answer_reliability, assumed) with the
    illustrative fills applied for display/reporting; callers
    still pass the original (possibly None) flag values plus
    illustrative_prices through to Gate / audit / quick_report
    so the library labels the same assumption. Missing prices
    raise ValueError unless --illustrative-prices was given
    (or demo=True: synthetic data defaults to illustrative,
    labelled in the demo header). Audit's --error-cost +
    --ask-cost pair substitutes for --cost-ratio, and so does
    full per-row coverage: when audit_coverage (from
    _audit_per_row_coverage on the input file) plus any scalar
    flags cover both sides, no --cost-ratio is required, and
    a partial side fills only as the actual labelled fill
    audit_scalar_log applies (ask_cost=1; error_cost=the
    declared cost ratio or 20) -- the header never labels a
    cost_ratio=20 that priced nothing. audit_coverage=None
    with an audit door means the file could not be inspected;
    price resolution then defers to the audit reader, which
    reports the missing/unparseable file (or the missing
    price) itself.
    """
    illustrative = bool(getattr(args, "illustrative_prices",
                                False) or demo)
    cost_ratio = getattr(args, "cost_ratio", None)
    reliability = getattr(args, "answer_reliability", None)
    if door == "cli audit":
        if audit_coverage is _AUDIT_COVERAGE_UNSET:
            # Direct call without coverage: inspect the input
            # file when there is one; with no path, resolve
            # from the scalar flags alone (plain-log logic).
            path = getattr(args, "path", None)
            audit_coverage = (
                _audit_per_row_coverage(path)
                if path is not None else
                {"error_covered": False, "ask_covered": False,
                 "error_any": False, "ask_any": False, "n": 0})
        return _cli_audit_prices(args, illustrative, cost_ratio,
                                 reliability, audit_coverage)
    specs = {"cost_ratio": (cost_ratio,
                            _ILLUSTRATIVE_COST_RATIO),
             "answer_reliability": (
                 reliability,
                 _ILLUSTRATIVE_ANSWER_RELIABILITY)}
    values, assumed = _no_silent_prices(specs, illustrative,
                                        door)
    return (values.get("cost_ratio"),
            values["answer_reliability"], assumed)


def _cli_audit_prices(args, illustrative, cost_ratio,
                      reliability, coverage):
    """Audit-door price resolution; see _cli_prices."""
    error_cost = getattr(args, "error_cost", None)
    ask_cost = getattr(args, "ask_cost", None)
    specs = {}
    if reliability is None:
        specs["answer_reliability"] = (
            None, _ILLUSTRATIVE_ANSWER_RELIABILITY)
    if coverage is None:
        # File not inspectable: defer to the audit reader for
        # the file/price error, filling only an illustrative
        # reliability here so the header can label it.
        values, assumed = _no_silent_prices(
            specs, illustrative, "cli audit")
        resolved_reliability = (
            reliability if reliability is not None
            else values["answer_reliability"])
        return cost_ratio, resolved_reliability, assumed
    error_covered = (error_cost is not None
                     or coverage["error_covered"])
    ask_covered = (ask_cost is not None
                   or coverage["ask_covered"])
    any_declared = (error_cost is not None
                    or ask_cost is not None
                    or coverage["error_any"]
                    or coverage["ask_any"])
    if error_covered and ask_covered:
        # Both sides declared (per-row, scalar, or one of
        # each): no cost_ratio is needed or invented.
        values, assumed = _no_silent_prices(
            specs, illustrative, "cli audit")
        resolved_ratio = cost_ratio
        if resolved_ratio is None and error_cost is not None \
                and ask_cost:
            resolved_ratio = error_cost / ask_cost
        resolved_reliability = (
            reliability if reliability is not None
            else values["answer_reliability"])
        return resolved_ratio, resolved_reliability, assumed
    if not any_declared:
        # The pure cost-ratio door: ratio declared, or the
        # illustrative 20 labelled as cost_ratio=20 -- the
        # price that actually prices the audit.
        specs["cost_ratio"] = (cost_ratio,
                               _ILLUSTRATIVE_COST_RATIO)
        values, assumed = _no_silent_prices(
            specs, illustrative, "cli audit")
        resolved_reliability = (
            reliability if reliability is not None
            else values["answer_reliability"])
        return (values["cost_ratio"], resolved_reliability,
                assumed)
    # Partial per-row/scalar mixing: the missing side fills
    # only as a labelled illustrative price, named by the
    # side actually filled -- ask_cost=1, or error_cost=the
    # declared cost ratio (else 20) -- matching
    # audit_scalar_log's fills, never cost_ratio=20.
    if not error_covered:
        specs["error_cost"] = (
            None, float(cost_ratio) if cost_ratio is not None
            else _ILLUSTRATIVE_COST_RATIO)
    if not ask_covered:
        specs["ask_cost"] = (None, 1.0)
    values, assumed = _no_silent_prices(
        specs, illustrative, "cli audit")
    resolved_reliability = (
        reliability if reliability is not None
        else values["answer_reliability"])
    return cost_ratio, resolved_reliability, assumed


def _no_silent_prices(specs, illustrative_prices, door):
    """Resolve price params with no silent defaults.

    specs: {name: (value_or_None, illustrative_value)}. A missing
    (None) value raises unless illustrative_prices=True, in
    which case the illustrative value is used and reported in
    the returned assumed dict {name: illustrative_value} so
    every output can label it as assumed, not the caller's.
    Returns (values dict, assumed dict).
    """
    values, assumed = _resolve_prices(specs, illustrative_prices,
                                      door)
    if not isinstance(values, dict):
        values = dict(zip(specs, values))
    if isinstance(assumed, dict):
        assumed = dict(assumed)
    elif assumed is True:
        assumed = {k: spec[1] for k, spec in specs.items()
                   if spec[0] is None}
    elif assumed:
        assumed = {k: specs[k][1] for k in assumed}
    else:
        assumed = {}
    return values, assumed


def _assumed_label(assumed):
    """Human label for assumed illustrative prices, or None."""
    if not assumed:
        return None
    # _core._price_label(assumed) is the dict form spread into
    # result dicts ({"illustrative_prices": bool,
    # "prices_assumed": {...}}); this is its human-string form
    # for reasons / CLI headers.
    prices = _price_label(assumed)["prices_assumed"]
    return ("illustrative prices assumed (not your prices): "
            + ", ".join("%s=%g" % kv
                        for kv in prices.items()))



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
        # One line on stderr; the full warning (group names and
        # all) is in the report header via the description below.
        # Printing it in full in both places just duplicated it.
        print("warning: grouped split -- group is the split unit, "
              "not a reporting stratum; whole groups are held "
              "out. Full warning and group names are in the "
              "report header.", file=sys.stderr)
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


def _reliability_arg(args):
    """answer_reliability to pass through to Gate / audit /
    quick_report: None when it was filled illustratively, so
    the library records it in prices_assumed itself (with
    illustrative_prices=True), instead of receiving the
    resolved 1.0 as if caller-declared."""
    if "answer_reliability" in (
            getattr(args, "prices_assumed", None) or {}):
        return None
    return args.resolved_answer_reliability


def _ensure_cli_prices(args, door, demo=False):
    """Fill resolved-price attrs when main() did not (direct
    _run* calls); main() resolves first for parser.error."""
    if not hasattr(args, "prices_assumed"):
        coverage = (_audit_per_row_coverage(args.path)
                    if door == "cli audit"
                    and getattr(args, "path", None) is not None
                    else None)
        (args.resolved_cost_ratio,
         args.resolved_answer_reliability,
         args.prices_assumed) = _cli_prices(
             args, door, demo=demo, audit_coverage=coverage)
    if not hasattr(args, "illustrative_prices"):
        args.illustrative_prices = False


def _run(args):
    _ensure_cli_prices(args, "cli evaluate")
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
            budget=args.budget, top_k=args.top_k,
            answer_reliability=_reliability_arg(args),
            illustrative_prices=bool(
                args.illustrative_prices
                or getattr(args, "prices_assumed", None)))
    if len(cases) < 4:
        raise ValueError("need at least 4 logged cases to split "
                         "calibration/test, got %d" % len(cases))
    calibration, test, split_description = _split(
        cases, gold, labels, groups, args.split, args.seed,
        case_ids=case_ids)
    gate = Gate(signal=args.signal, cost_ratio=args.cost_ratio,
                score_type=args.score_type,
                answer_reliability=_reliability_arg(args),
                top_k=args.top_k,
                illustrative_prices=bool(
                    args.illustrative_prices
                    or getattr(args, "prices_assumed", None)))
    # The chosen cost ratio is always fitted and always reported,
    # alongside the reference grid. Display uses the resolved
    # value (illustrative fill included); the gate above got
    # the original flags so it labels the same assumption.
    cost_ratio = args.resolved_cost_ratio
    report_ratios = tuple(sorted(
        set(_REFERENCE_RATIOS) | {float(cost_ratio)}))
    fit_kwargs = {"cost_ratios": list(report_ratios)}
    threshold_names = []
    doors = ["price: cost ratio %g (one wrong commit = %g asks)"
             % (cost_ratio, cost_ratio)]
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
    seen = set()
    for note in gate.warnings:
        if note["message"] in seen:
            continue
        seen.add(note["message"])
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
        % (args.signal, args.score_type,
           args.resolved_answer_reliability,
           (" Top-%d truncated candidate lists." % args.top_k)
           if args.top_k else ""),
        "Doors fitted on calibration: %s." % "; ".join(doors),
        "Chosen cost ratio %g is reported below alongside the "
        "reference grid (5/20/100). Budget/target rows are priced "
        "at cost ratio %g; their thresholds come from the "
        "budget/ceiling, not from minimising loss at that price. "
        "Thresholds were fitted on the calibration cases only; "
        "all rates below are measured on the test cases."
        % (cost_ratio, cost_ratio),
    ]
    label = _assumed_label(args.prices_assumed)
    if label:
        context.insert(0, "ILLUSTRATIVE PRICES: %s. Pass "
                          "--cost-ratio and "
                          "--answer-reliability to price this "
                          "report with your own costs." % label)
    return build_report(
        gate, test["cases"], test["gold"],
        cost_ratios=report_ratios, groups=test_groups,
        threshold_names=threshold_names or None,
        title="Commit-or-ask report",
        n_boot=args.n_boot, seed=args.seed, context=context,
        incumbent_threshold=getattr(args, "incumbent", None))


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


def _run_demo(args):
    """Synthetic end-to-end run: no input file, nothing to install
    beyond the package. The data are generated here, in code, so
    the demo can never drift from a shipped sample file: 1,600
    invented cases, four candidates each, where the correct
    candidate usually (not always) scores highest. Half fit the
    gate, half are the held-out test the report is measured on.
    It shows the shape of the output; the numbers say nothing
    about your system -- run evaluate on your own logged scores
    for that. Prices: demo defaults to illustrative prices
    (cost ratio 20, answer reliability 1.0) for any price not
    passed explicitly, labelled prominently in the header --
    synthetic data has no real costs to declare."""
    _ensure_cli_prices(args, "cli demo", demo=True)
    rng = random.Random(args.seed)

    def make(n):
        cases, gold = [], []
        for _ in range(n):
            correct = rng.randrange(4)
            # Mostly clear cases, some genuinely close ones: the
            # close ones are where asking earns its keep.
            boost = 3.5 if rng.random() < 0.8 else 1.0
            scores = [rng.gauss(0, 1) for _ in range(4)]
            scores[correct] += boost
            cases.append(scores)
            gold.append(correct)
        return cases, gold

    cal_cases, cal_gold = make(800)
    test_cases, test_gold = make(800)
    gate = Gate(cost_ratio=args.cost_ratio,
                answer_reliability=_reliability_arg(args),
                illustrative_prices=True)
    cost_ratio = args.resolved_cost_ratio
    report_ratios = tuple(sorted(
        set(_REFERENCE_RATIOS) | {float(cost_ratio)}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gate.fit(cal_cases, cal_gold, ask_budget=0.10,
                 cost_ratios=list(report_ratios))
    header = [
        "# Demo (synthetic data, generated in code; seed %d)"
        % args.seed,
        "",
        "1,600 invented cases, four candidates each; the correct "
        "candidate usually scores highest, sometimes barely. The "
        "gate is fitted on 800 and the report below is measured "
        "on the other 800. Cost ratio %g (one wrong commit "
        "priced as %g asks -- pass --cost-ratio and "
        "--answer-reliability to price it your way). A budget "
        "door (ask on at most 10%%) is fitted alongside. For "
        "your own numbers: `commit-or-ask evaluate logged.csv "
        "--budget 0.10 --cost-ratio 20 "
        "--answer-reliability 0.95`."
        % (cost_ratio, cost_ratio),
        "",
    ]
    label = _assumed_label(args.prices_assumed)
    if label:
        header[2:2] = [
            "**ILLUSTRATIVE PRICES ASSUMED: %s.** These are "
            "placeholders for synthetic data, not your costs."
            % label,
            "",
        ]
    report = build_report(
        gate, test_cases, test_gold,
        cost_ratios=report_ratios,
        threshold_names=["ask_budget=0.1"],
        title="Commit-or-ask demo report",
        n_boot=args.n_boot, seed=args.seed,
        context=["Synthetic demo data (seed %d): calibration "
                 "800 cases, test 800 cases, generated in code "
                 "by `commit-or-ask demo`. Not measurements of "
                 "any real system." % args.seed])
    return "\n".join(header) + report


def _run_audit(args):
    _ensure_cli_prices(args, "cli audit")
    # --error-cost + --ask-cost are explicit prices; pass their
    # ratio through as cost_ratio so the audit layer sees one
    # consistent price (derived, not assumed: nothing is
    # labelled illustrative for it).
    cost_ratio = args.cost_ratio
    if cost_ratio is None and args.error_cost is not None \
            and args.ask_cost:
        cost_ratio = args.error_cost / args.ask_cost
    result = audit_scalar_log(
        args.path, incumbent_threshold=args.incumbent,
        cost_ratio=cost_ratio, error_cost=args.error_cost,
        ask_cost=args.ask_cost,
        answer_reliability=_reliability_arg(args),
        budget=args.budget, seed=args.seed, n_boot=args.n_boot,
        queue_limit=args.queue_limit,
        assurance_n=args.assurance_n,
        illustrative_prices=bool(
            args.illustrative_prices
            or getattr(args, "prices_assumed", None)))
    if args.queue_out:
        import csv as _csv
        fields = ["rank", "id", "score", "p_error_est",
                  "error_cost", "ask_cost", "answer_reliability",
                  "expected_loss_avoided", "pays", "route",
                  "group", "illustrative_prices",
                  "prices_assumed", "caveat"]
        with open(args.queue_out, "w", newline="",
                  encoding="utf-8") as handle:
            writer = _csv.DictWriter(handle, fieldnames=fields,
                                     extrasaction="ignore")
            writer.writeheader()
            for row in result["queue"]:
                flat = dict(row)
                if flat.get("answer_reliability") is None:
                    flat["answer_reliability"] = (
                        result.get("prices") or {}).get(
                            "answer_reliability")
                flat["illustrative_prices"] = bool(
                    row.get("prices_assumed"))
                flat["prices_assumed"] = json.dumps(
                    row.get("prices_assumed") or {})
                writer.writerow(flat)
        print("wrote %d queue rows to %s"
              % (len(result["queue"]), args.queue_out),
              file=sys.stderr)
    if args.decision_record:
        from . import __version__
        with open(args.decision_record, "w", encoding="utf-8",
                  newline="\n") as handle:
            handle.write(threshold_decision_record(
                result, version=__version__))
        print("wrote %s" % args.decision_record, file=sys.stderr)
    if getattr(args, "json", False):
        return json.dumps(_jsonable(result), indent=2, sort_keys=True)
    text = markdown_audit_report(result)
    # prices_assumed names the fills actually applied (e.g.
    # ask_cost=1 for a log whose per-row error_cost column
    # covers every row), resolved against the file header in
    # _cli_prices -- not a blanket cost_ratio=20.
    label = _assumed_label(args.prices_assumed)
    if label:
        text = ("> **ILLUSTRATIVE PRICES ASSUMED: %s.** Pass "
                "--cost-ratio (or --error-cost + --ask-cost) "
                "and --answer-reliability to price this audit "
                "with your own costs.\n\n" % label) + text
    return text


def _jsonable(value):
    """Plain JSON: no infinities, tuples or non-string keys."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else (
            "inf" if value > 0 else "-inf")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _has_correct_column(path):
    """True for an id,score,correct log; False for candidate lists."""
    with open(path, encoding="utf-8-sig") as handle:
        first = handle.readline()
    if first.lstrip().startswith("{"):
        try:
            return "correct" in json.loads(first)
        except ValueError:
            return False
    return "correct" in [name.strip().strip('"').lower()
                         for name in first.split(",")]


def _run_check(args):
    from .readiness import check_rows, markdown_model_check, model_check
    prices = {"cost_ratio": args.cost_ratio,
              "answer_reliability": args.answer_reliability,
              "seed": args.seed,
              "illustrative_prices": args.illustrative_prices}
    if _has_correct_column(args.path):
        from .audit import from_scalar_log
        log = from_scalar_log(args.path)["rows"]
        known = [row for row in log if row["correct"] is not None]
        result = check_rows(
            [(row["score"], row["correct"]) for row in known], **prices)
    else:
        (cases, gold, _labels, groups), _format = _load(args.path)
        if not any(g is not None for g in groups or []):
            groups = None
        result = model_check(cases, gold, signal=args.signal,
                             score_type=args.score_type, groups=groups,
                             **prices)
    if args.json:
        return json.dumps(_jsonable(result), indent=2, sort_keys=True)
    return markdown_model_check(result)


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(
            "must be a finite number, got %r" % text)
    return value


def main(argv=None):
    """CLI entry point: evaluate/report/triage/curve/audit/demo."""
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
                         default=None,
                         help="wrong commit costs this many asks "
                              "(required, no default: a price "
                              "you choose, not a measured "
                              "constant; or pass "
                              "--illustrative-prices); always "
                              "shown in the report and used to "
                              "price budget/target rows")
        cmd.add_argument("--illustrative-prices",
                         action="store_true",
                         help="fill any omitted price with the "
                              "old illustrative defaults (cost "
                              "ratio 20, answer reliability "
                              "1.0), labelled ILLUSTRATIVE "
                              "PRICES in the output")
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
                         default=None,
                         help="probability an ask resolves the "
                              "case (required, no default; or "
                              "pass --illustrative-prices)")
        cmd.add_argument("--top-k", type=int, default=None,
                         help="candidate lists are truncated to "
                              "the top k; warns that signals are "
                              "distorted by renormalisation")
        cmd.add_argument("--incumbent", type=_finite_float,
                         default=None,
                         help="the cutoff you use today on the top "
                              "score (e.g. 0.80); adds a comparison "
                              "table")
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
    aud = sub.add_parser(
        "audit",
        help="audit an incumbent threshold on a scalar log "
             "(id,score,correct[,route,error_cost,ask_cost])")
    aud.add_argument("path", help="scalar log .csv or .jsonl")
    aud.add_argument("--incumbent", type=_finite_float,
                     default=None,
                     help="constant in production, on the log's "
                          "scale (0.75, or 75 for 0-100 scores)")
    aud.add_argument("--cost-ratio", type=_finite_float,
                     default=None,
                     help="wrong commit costs this many asks "
                          "(required unless --error-cost + "
                          "--ask-cost are given or per-row "
                          "error_cost/ask_cost columns cover "
                          "every row; no default, or pass "
                          "--illustrative-prices)")
    aud.add_argument("--illustrative-prices", action="store_true",
                     help="fill any omitted price with the old "
                          "illustrative defaults (cost ratio "
                          "20, or ask_cost=1 / error_cost=20 "
                          "for a missing per-row/scalar side, "
                          "answer reliability 1.0), labelled "
                          "ILLUSTRATIVE PRICES in the output")
    aud.add_argument("--error-cost", type=_finite_float,
                     default=None,
                     help="scalar wrong-commit cost (per-row "
                          "error_cost column wins)")
    aud.add_argument("--ask-cost", type=_finite_float,
                     default=None,
                     help="scalar ask/review cost (per-row "
                          "ask_cost column wins)")
    aud.add_argument("--answer-reliability", type=_finite_float,
                     default=None,
                     help="probability an ask resolves the case "
                          "(required, no default; or pass "
                          "--illustrative-prices)")
    aud.add_argument("--budget", type=_finite_float, default=None,
                     help="also fit a budget threshold asking "
                          "at most this share, e.g. 0.10")
    aud.add_argument("--seed", type=int, default=0)
    aud.add_argument("--n-boot", type=int, default=1000)
    aud.add_argument("--queue-limit", type=int, default=50)
    aud.add_argument("--assurance-n", type=int, default=50)
    aud.add_argument("--out", default=None,
                     help="write the audit report to this path")
    aud.add_argument("--queue-out", default=None,
                     help="write expected-loss queue CSV here")
    aud.add_argument("--decision-record", default=None,
                     help="write threshold decision record here")
    aud.add_argument("--json", action="store_true",
                     help="print the result as JSON, for scripts and "
                          "agents")
    chk = sub.add_parser(
        "check",
        help="is this model good enough to act on its own, or is "
             "always asking cheaper?")
    chk.add_argument("path", help="a log of id,score,correct, or logged "
                                  "candidate scores (.csv or .jsonl)")
    chk.add_argument("--cost-ratio", type=_finite_float, default=None,
                     help="one wrong action costs this many questions "
                          "(required, no default)")
    chk.add_argument("--answer-reliability", type=_finite_float,
                     default=None,
                     help="chance that asking settles the case "
                          "(required, no default)")
    chk.add_argument("--illustrative-prices", action="store_true",
                     help="use labelled example prices (20 and 1.0) for "
                          "the ones you leave out")
    chk.add_argument("--signal", default="margin",
                     choices=("margin", "top1", "entropy"),
                     help="candidate logs only")
    chk.add_argument("--score-type", default="logits",
                     choices=("logits", "probabilities", "scores"),
                     help="candidate logs only")
    chk.add_argument("--seed", type=int, default=0)
    chk.add_argument("--json", action="store_true",
                     help="print the result as JSON, for scripts and "
                          "agents")
    demo = sub.add_parser(
        "demo", aliases=["sample"],
        help="run the whole pipeline on synthetic data "
             "(no input file needed)")
    demo.add_argument("--cost-ratio", type=_finite_float,
                      default=None,
                      help="wrong commit costs this many asks "
                           "(demo defaults to the illustrative "
                           "20, labelled in the header)")
    demo.add_argument("--answer-reliability", type=_finite_float,
                      default=None,
                      help="probability an ask resolves the "
                           "case (demo defaults to the "
                           "illustrative 1.0, labelled in "
                           "the header)")
    demo.add_argument("--illustrative-prices", action="store_true",
                      help="accepted for symmetry; demo already "
                           "defaults omitted prices to "
                           "illustrative, labelled in the "
                           "header")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--n-boot", type=int, default=200,
                      help="bootstrap resamples (0 = no intervals)")
    args = parser.parse_args(argv)
    if args.command == "check":
        try:
            print(_run_check(args))
        except FileNotFoundError:
            parser.error("input file not found: %s" % args.path)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
        return 0
    if args.command in ("demo", "sample"):
        # Demo defaults omitted prices to illustrative (labelled
        # in the header); explicit prices are validated as-is.
        (args.resolved_cost_ratio,
         args.resolved_answer_reliability,
         args.prices_assumed) = _cli_prices(args, "cli demo",
                                            demo=True)
        if args.resolved_cost_ratio <= 0:
            parser.error("--cost-ratio must be positive")
        if not 0.0 <= args.resolved_answer_reliability <= 1.0:
            parser.error("--answer-reliability must be in [0, 1]")
        if args.n_boot < 0:
            parser.error("--n-boot must be >= 0")
        print(_run_demo(args))
        return 0
    if args.command == "audit":
        try:
            (args.resolved_cost_ratio,
             args.resolved_answer_reliability,
             args.prices_assumed) = _cli_prices(
                 args, "cli audit",
                 audit_coverage=_audit_per_row_coverage(
                     args.path))
        except ValueError as exc:
            parser.error(
                "%s. No silent prices: pass --cost-ratio (or "
                "--error-cost + --ask-cost, or per-row "
                "error_cost/ask_cost columns covering every "
                "row) and --answer-reliability, or "
                "--illustrative-prices to fill the missing "
                "side(s) with labelled illustrative prices "
                "(cost ratio 20 / ask_cost=1 / error_cost=20 / "
                "answer reliability 1.0, as applicable)." % exc)
        if args.resolved_cost_ratio is not None \
                and args.resolved_cost_ratio <= 0:
            parser.error("--cost-ratio must be positive")
        for flag, value in (("--error-cost", args.error_cost),
                            ("--ask-cost", args.ask_cost)):
            if value is not None and value < 0:
                parser.error("%s must be >= 0" % flag)
        if args.budget is not None and not 0.0 <= args.budget <= 1.0:
            parser.error("--budget must be in [0, 1]")
        if not 0.0 <= args.resolved_answer_reliability <= 1.0:
            parser.error("--answer-reliability must be in [0, 1]")
        if args.n_boot < 0 or args.queue_limit < 0 \
                or args.assurance_n < 0:
            parser.error("counts must be >= 0")
        try:
            text = _run_audit(args)
        except FileNotFoundError as exc:
            if exc.filename and str(exc.filename) != str(args.path):
                parser.error("cannot write output: %s" % exc)
            parser.error("input file not found: %s" % args.path)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
        if args.out:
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
    try:
        (args.resolved_cost_ratio,
         args.resolved_answer_reliability,
         args.prices_assumed) = _cli_prices(
            args, "cli %s" % args.command)
    except ValueError as exc:
        parser.error(
            "%s. No silent prices: pass --cost-ratio and "
            "--answer-reliability, or --illustrative-prices to "
            "use illustrative cost ratio 20 / answer "
            "reliability 1.0, labelled in the output." % exc)
    problems = []
    if args.resolved_cost_ratio <= 0:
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
