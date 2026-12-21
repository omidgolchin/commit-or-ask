"""Post-hoc exploratory check (2026-12-20, after frozen run): was the
contamination-0 control advantage (-0.19) a calibration artefact?

In the frozen run, calibration logs were always generated at
contamination 0.6, even when the test contamination varied. Here the
calibration contamination is matched to the test contamination, and
each condition is run on five calibration/test seed pairs.
Exploratory, not part of the frozen protocol; synthetic testbed.
"""
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from commit_or_ask import (SequentialGate, compare_policies_simulated,
                           latent_to_episodes, make_latent_episodes)


def run(cont, cal_cont, seed):
    cal = latent_to_episodes(make_latent_episodes(3000, seed=seed),
                             contamination=cal_cont)
    gate = SequentialGate(cost_ratio=20, propagation=0.5)
    gate.fit(cal, ask_budget=0.15)
    test = make_latent_episodes(6000, seed=seed + 100000)
    r = compare_policies_simulated(gate, test, contamination=cont,
                                   n_boot=500, seed=7)
    return (r["allocated_vs_independent"]["delta"],
            r["policies"]["allocated"]["ask_rate"]
            - r["policies"]["independent"]["ask_rate"])


if __name__ == "__main__":
    for label, cal_mode in [("matched-cal", None), ("orig cal=0.6", 0.6)]:
        print(label)
        for cont in (0.0, 0.3, 0.6, 1.0):
            ds, ars = [], []
            for s in (20261220, 111, 222, 333, 444):
                d, ar = run(cont, cont if cal_mode is None else cal_mode, s)
                ds.append(d)
                ars.append(ar)
            print(" cont=%s: delta mean %.3f sd %.3f seeds %s "
                  "askdiff mean %.4f"
                  % (cont, statistics.mean(ds), statistics.pstdev(ds),
                     [round(x, 3) for x in ds], statistics.mean(ars)))
