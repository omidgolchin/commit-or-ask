"""commit-or-ask-labs on the command line."""

import argparse
import json
import sys

from .newplace import new_place_check
from .studies import markdown_study, read_study_log, study, write_study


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
    stu = commands.add_parser(
        "study", help="compare act-or-ask rules on one log; writes a "
                      "table, a chart and a methods paragraph")
    new = commands.add_parser(
        "new-place", help="does a cutoff still hold on a new robot, site, "
                          "task or model version?")
    for sub in (stu, new):
        sub.add_argument("log", help=".csv or .jsonl with score and correct, "
                                     "or id, answer and truth with one row "
                                     "per repeated answer")
        sub.add_argument("--cost-ratio", type=float, required=True,
                         help="one wrong action costs this many questions")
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
    stu.add_argument("--fit-setting", action="append", metavar="SETTING",
                     help="fit here and test in the other settings; repeat "
                          "for more than one")
    stu.add_argument("--fixed-cutoff", type=float, default=0.80)
    stu.add_argument("--draws", type=int, default=2000)
    stu.add_argument("--out", help="folder for the table, chart and text")
    new.add_argument("--old", required=True, help="setting the cutoff is from")
    new.add_argument("--new", required=True, help="setting to check")
    new.add_argument("--cutoff", type=float, help="the cutoff in use; left "
                                                  "out, it is fitted on --old")
    return parser


def _new_place(args, rows):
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
        out[model or "model"] = new_place_check(
            [(r["score"], str(r["correct"]) in ("1", "True", "true"))
             for r in part(args.old, model)],
            [(r["score"], str(r["correct"]) in ("1", "True", "true"))
             for r in new],
            args.cost_ratio, args.answer_reliability, cutoff=args.cutoff,
            groups=[r["group"] for r in new] if has_groups else None,
            seed=args.seed)
    return out


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        rows = read_study_log(args.log, args.columns, args.act_on)
        if args.command == "study":
            result = study(rows, args.cost_ratio, args.answer_reliability,
                           fit_settings=args.fit_setting,
                           fixed_cutoff=args.fixed_cutoff, draws=args.draws,
                           seed=args.seed)
            if args.out:
                files = write_study(result, args.out)
                print("Wrote %s to %s" % (", ".join(files), args.out),
                      file=sys.stderr)
            print(json.dumps(result) if args.json
                  else markdown_study(result))
        else:
            result = _new_place(args, rows)
            print(json.dumps(result) if args.json else "\n".join(
                "%s: %s. %s" % (model, r["verdict"], r["reason"])
                for model, r in result.items()))
    except (OSError, ValueError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
