"""Compare act-or-ask rules on public robot instructions.

Fits every rule on household instructions, tests it in three settings it has
never seen, and writes the table, chart and methods text to a folder.
Public data; see data/README.md.

Run: python examples/study_from_log.py [folder]
"""

import sys
from pathlib import Path

from commit_or_ask_labs import markdown_study, read_study_log, study, write_study

DATA = Path(__file__).parent / "data" / "robot_instructions.csv"
COLUMNS = {"score": "confidence", "correct": "was_right", "group": "scene"}


def main(folder=None, draws=2000):
    result = study(read_study_log(DATA, COLUMNS), cost_ratio=20,
                   answer_reliability=1.0, fit_settings="household",
                   draws=draws)
    print(markdown_study(result))
    if folder:
        print("Wrote", ", ".join(write_study(result, folder)), "to", folder)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])
