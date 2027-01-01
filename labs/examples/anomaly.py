"""Anomaly flags example (synthetic): gamed-looking score patterns.

A trusted reference batch sets the margin/top1 tail. The scored
batch contains a boosted winner, an exact copy, a jittered copy,
and a repeated template pattern among ordinary cases. Flags rank
those cases first for human review -- detection-only suspicion,
never proof of gaming.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "src"))
from commit_or_ask_labs.anomaly import (  # noqa: E402
    anomaly_flags, markdown_anomaly_report, triage_anomalies,
)

rng = random.Random(0)
labels = ["hammer", "drill", "saw", "wrench", "level", "tape"]


def ordinary_case():
    return [rng.gauss(0, 1) for _ in labels]


reference = [ordinary_case() for _ in range(600)]
cases = [ordinary_case() for _ in range(200)]
cases.append([25.0, 0.0, -1.0, -2.0, -3.0, -4.0])   # boosted winner
cases.append(list(cases[0]))                        # exact copy
cases.append([x + 0.001 for x in cases[1]])         # jittered copy
template = [1.2344, 0.1111, -0.5, -1.0, -2.0, -3.0]
cases += [[x + d for x in template]
          for d in (0.0, 0.0004, -0.0004)]          # repeated pattern

result = anomaly_flags(cases, labels=labels,
                       reference_cases=reference)
summary = result["summary"]
print("flagged %d of %d (flag rate %.3f)"
      % (summary["n_flagged"], summary["n"], summary["flag_rate"]))
for kind, entry in summary["by_kind"].items():
    print("  %-36s %d" % (kind, entry["count"]))
print("caveat:", summary["caveat"])
print("\nreview queue (flagged first):")
for row in triage_anomalies(result, limit=6):
    print("  #%d case %d label=%s kinds=%s"
          % (row["review_priority"], row["index"], row["label"],
             ", ".join(row["kinds"])))
    for reason in row["reasons"]:
        print("      -", reason)
print("\n" + markdown_anomaly_report(result, limit=3))
