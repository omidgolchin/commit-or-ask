"""Should a robot act on this instruction, or ask?

Fits on household instructions, then tests in three settings it has never
seen, including a production cell. Public data; see data/README.md.

Run: python examples/robot_missing_info.py
"""

import csv
from collections import defaultdict
from pathlib import Path

from commit_or_ask_labs import MissingInfoGate

DATA = Path(__file__).parent / "data" / "robot_instructions.csv"
SIGNALS = ("ambiguity", "infeasibility", "risk")
NEW_SETTINGS = ("production cell", "mobile robot", "navigation")
COST_RATIOS = (5, 20)


def columns(rows):
    """Split rows into what the gate takes."""
    return ([float(r["confidence"]) for r in rows],
            [{name: float(r[name]) for name in SIGNALS} for r in rows],
            [r["was_right"] == "1" for r in rows],
            [r["scene"] for r in rows])


def fixed_cutoff_cost(rows, cost_ratio, cutoff=0.80):
    """Cost per case of the round number people usually pick."""
    return sum(1.0 if float(r["confidence"]) < cutoff
               else 0.0 if r["was_right"] == "1" else cost_ratio
               for r in rows) / len(rows)


def main():
    with open(DATA, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    models = sorted({r["model"] for r in rows})
    for cost_ratio in COST_RATIOS:
        costs = defaultdict(list)
        for model in models:
            own = [r for r in rows if r["model"] == model]
            home = [r for r in own if r["setting"] == "household"]
            confidence, missing, right, scenes = columns(home)
            gate = MissingInfoGate(cost_ratio=cost_ratio,
                                   answer_reliability=1.0)
            gate.fit(confidence, missing, right, groups=scenes)
            for setting in NEW_SETTINGS:
                new = [r for r in own if r["setting"] == setting]
                confidence, missing, right, scenes = columns(new)
                result = gate.evaluate(confidence, missing, right,
                                       groups=scenes, n_boot=0)
                for name, cost in result["cost_per_case"].items():
                    costs[setting, name].append(cost)
                costs[setting, "fixed_0.80"].append(
                    fixed_cutoff_cost(new, cost_ratio))
        print("\nOne mistake costs %d questions. Cost per instruction, "
              "average of %d models:" % (cost_ratio, len(models)))
        print("%-20s" % "" + "".join("%17s" % s for s in NEW_SETTINGS))
        for name in ("always_act", "always_ask", "fixed_0.80",
                     "confidence_only", "with_missing_info"):
            print("%-20s" % name + "".join(
                "%17.2f" % (sum(costs[s, name]) / len(models))
                for s in NEW_SETTINGS))


if __name__ == "__main__":
    main()
