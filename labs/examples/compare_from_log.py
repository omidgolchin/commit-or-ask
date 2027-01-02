"""Compare act-or-ask rules on public robot instructions.

Fits every rule on household instructions, tests it in three settings it has
never seen, and writes the table, chart and methods text to a folder.
Public data; see data/README.md.

Run: python examples/compare_from_log.py [folder]
"""

import sys
from pathlib import Path

from commit_or_ask_labs import (compare_rules, markdown_comparison,
                                read_decision_log, write_comparison)

DATA = Path(__file__).parent / "data" / "robot_instructions.csv"
COLUMNS = {"score": "confidence", "correct": "was_right", "group": "scene"}


def main(folder=None, draws=2000, **options):
    result = compare_rules(read_decision_log(DATA, COLUMNS), cost_ratio=20,
                           answer_reliability=1.0, fit_settings="household",
                           draws=draws, **options)
    print(markdown_comparison(result))
    if folder:
        files = write_comparison(result, folder)
        print("Wrote", ", ".join(files), "to", folder)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])
