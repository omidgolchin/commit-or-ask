"""Post-protocol fresh-seed replication (exploratory, labelled).

Written after PROTOCOL_C results, before running it. Purpose:
(1) check the adj_cum confounded-harm point pass (sigma=1.5) and
the cum/adj_cum strong-contamination gains on seeds never used in
the frozen run (seed_offset=5000); (2) test SE-soft-thresholded
cumulative variants (adj_cum_se / cum_se / adj_strat_se, defined in
estimators.py at the same time) motivated by adj_cum's small-
calibration bias in D_small_c0. These variants are post-hoc
candidates: this replication is their first evaluation, on fresh
seeds, but the frozen adoption criterion was not written for them.
Writes results_replication.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_sim import run_cell  # noqa: E402

ARMS = ("err_only", "current", "cum", "adj_cum", "cum_se",
        "adj_cum_se", "adj_strat_se")
CELLS = {
    "A_c1": dict(c=1.0),
    "B_sigma1": dict(c=0.0, sigma=1.0),
    "B_sigma1.5": dict(c=0.0, sigma=1.5),
    "C_mixed_c1_sigma1": dict(c=1.0, sigma=1.0),
    "D_small_c0": dict(c=0.0, n_cal=250, reps=10),
    "D_small_c1": dict(c=1.0, n_cal=250, reps=10),
}


def main():
    results = {"note": "post-protocol fresh-seed replication, "
                       "seed_offset=5000", "cells": {}}
    for name, kw in CELLS.items():
        cell = run_cell(seed_offset=5000, arms=ARMS, **kw)
        results["cells"][name] = cell
        print(name, " ".join(
            "%s-err=%+.3f" % (a, cell["contrasts"]
                              ["%s_minus_err_only" % a]["delta"])
            for a in ARMS if a != "err_only"), flush=True)
    with open(os.path.join(HERE, "results_replication.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote results_replication.json")


if __name__ == "__main__":
    main()
