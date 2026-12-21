"""Regenerate examples/logged_scores.csv (synthetic, labelled as such).

600 synthetic tool-selection cases, 4 tools each, ten batches
as groups. A few gold entries are "!wrong" (top pick known wrong,
correct tool not recorded) and a few blank (unknown), so the
partial-gold paths show up in the CLI report.

Run:  python examples/make_logged_scores.py
"""

import csv
import os
import random

TOOLS = ["wrench", "hammer", "pliers", "screwdriver"]


def main():
    rng = random.Random(42)
    path = os.path.join(os.path.dirname(__file__), "logged_scores.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "candidate", "score", "gold",
                         "group"])
        for i in range(600):
            correct = rng.randrange(len(TOOLS))
            boost = 2.6 if rng.random() < 0.75 else 0.6
            scores = [rng.gauss(0, 1) for _ in TOOLS]
            scores[correct] += boost
            top = max(range(len(TOOLS)), key=lambda j: scores[j])
            if i % 97 == 0 and top != correct:
                gold = "!wrong"      # known wrong, answer not recorded
            elif i % 89 == 0:
                gold = ""            # unknown
            else:
                gold = TOOLS[correct]
            group = "batch-%d" % (i // 60)
            for tool, score in zip(TOOLS, scores):
                writer.writerow(["c%d" % (i + 1), tool,
                                 "%.3f" % score, gold, group])
    print("wrote", path)


if __name__ == "__main__":
    main()
