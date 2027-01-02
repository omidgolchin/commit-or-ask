"""commit-or-ask-labs on the command line."""

import argparse
import json
import sys

from .compare import (_units, compare_rules, markdown_comparison,
                      read_decision_log, write_comparison)
from .recheck import recheck_cutoff


def _columns(text):
    """"score=confidence,group=scene" -> {"score": "confidence", ...}"""
    pairs = [part.split("=", 1) for part in text.split(",") if part]
    if any(len(pair) != 2 for pair in pairs):
        raise argparse.ArgumentTypeError(
            "write pairs such as score=confidence,group=scene")
    return {name.strip(): theirs.strip() for name, theirs in pairs}


def _parser():
    parser = argparse.ArgumentParser(
        prog="commit-or-ask-labs",
        description="Compare ways to decide between acting and asking.")
    commands = parser.add_subparsers(dest="command", required=True)
    com = commands.add_parser(
        "compare", help="compare act-or-ask rules on one log; writes a "
                        "table, a chart and a methods paragraph")
    rec = commands.add_parser(
        "recheck-cutoff", help="does a cutoff still hold on a new robot, "
                               "site, task or model version?")
    for sub in (com, rec):
        sub.add_argument("log", help=".csv or .jsonl with score and correct, "
                                     "or id, answer and truth with one row "
                                     "per repeated answer")
        sub.add_argument("--cost-ratio", type=float,
                         help="one wrong action costs this many questions")
        sub.add_argument("--mistake-cost", type=float,
                         help="instead of --cost-ratio: what one wrong "
                              "action costs, in minutes or money")
        sub.add_argument("--question-cost", type=float,
                         help="what one question costs, in the same unit, "
                              "waiting included")
        sub.add_argument("--answer-reliability", type=float, required=True,
                         help="chance that asking settles the case")
        sub.add_argument("--columns", type=_columns, default={},
                         help="your column names: score=confidence,"
                              "correct=was_right,group=scene")
        sub.add_argument("--act-on", help="for repeated answers: the answer "
                                          "that means go ahead")
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--json", action="store_true",
                         help="print the result as JSON")
    com.add_argument("--unit", help="the unit of both costs, such as "
                                    "minutes or dollars")
    com.add_argument("--max-asks-per-100", type=float,
                     help="how many questions people can answer per 100 "
                          "cases")
    com.add_argument("--own-method", action="append", default=[],
                     metavar="COLUMN",
                     help="a column with what your own method did, ask or "
                          "act; repeat for more than one")
    com.add_argument("--fit-setting", action="append", metavar="SETTING",
                     help="fit here and test in the other settings; repeat "
                          "for more than one")
    com.add_argument("--fixed-cutoff", type=float, default=0.80)
    com.add_argument("--draws", type=int, default=2000)
    com.add_argument("--out", help="folder for the table, chart and text")
    rec.add_argument("--old", required=True, help="setting the cutoff is from")
    rec.add_argument("--new", required=True, help="setting to check")
    rec.add_argument("--cutoff", type=float, help="the cutoff in use; left "
                                                  "out, it is fitted on --old")
    return parser


def _recheck(args, rows, cost_ratio):
    """One check per model, because each model has its own scores."""
    def part(setting, model):
        return [r for r in rows if r.get("setting") == setting
                and r.get("model") == model]

    for setting in (args.old, args.new):
        if not any(r.get("setting") == setting for r in rows):
            raise ValueError("no rows for setting %r" % setting)
    out = {}
    for model in dict.fromkeys(r.get("model") for r in rows):
        new = part(args.new, model)
        if not new:
            continue
        has_groups = all(r.get("group") for r in new)
        out[model or "model"] = recheck_cutoff(
            [(r["score"], str(r["correct"]) in ("1", "True", "true"))
             for r in part(args.old, model)],
            [(r["score"], str(r["correct"]) in ("1", "True", "true"))
             for r in new],
            cost_ratio, args.answer_reliability, cutoff=args.cutoff,
            groups=[r["group"] for r in new] if has_groups else None,
            seed=args.seed)
    return out


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        rows = read_decision_log(args.log, args.columns, args.act_on)
        if args.command == "compare":
            result = compare_rules(
                rows, args.cost_ratio, args.answer_reliability,
                fit_settings=args.fit_setting, own_methods=args.own_method,
                max_asks_per_100=args.max_asks_per_100,
                mistake_cost=args.mistake_cost,
                question_cost=args.question_cost, unit=args.unit,
                fixed_cutoff=args.fixed_cutoff, draws=args.draws,
                seed=args.seed)
            if args.out:
                files = write_comparison(result, args.out)
                print("Wrote %s to %s" % (", ".join(files), args.out),
                      file=sys.stderr)
            print(json.dumps(result) if args.json
                  else markdown_comparison(result))
        else:
            cost_ratio = _units(args.cost_ratio, args.mistake_cost,
                                args.question_cost, None)[0]
            result = _recheck(args, rows, cost_ratio)
            print(json.dumps(result) if args.json else "\n".join(
                "%s: %s. %s" % (model, r["verdict"], r["reason"])
                for model, r in result.items()))
    except (OSError, ValueError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
