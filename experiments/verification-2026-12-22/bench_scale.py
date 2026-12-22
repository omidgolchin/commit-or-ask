"""Scale bench: 100k+ logged cases, realistic synthetic logs.

Synthetic (labelled): candidate count varies 4-12, gold advantage is
a mixture (easy / torn / hard cases), 5% unknown gold, 200 groups.
Each op runs in its own process (invoke once per op) so peak RSS is
attributable. Usage:

    python bench_scale.py <op> [n]
    op in fit evaluate compare triage triage_limit cli_csv
          cli_csv_grouped
          fit_badrows escalation

Prints one JSON line: seconds (op only, data generation excluded),
tracemalloc peak MB during op, process peak RSS MB, sanity fields.
cli_csv writes the logged-scores CSV to /tmp and times the real CLI
evaluate command in-process (split 50/50, default n_boot=1000).
"""

import json
import os
import random
import resource
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "..", "src"))
TRACE = os.environ.get("TRACE") == "1"  # tracemalloc inflates time


def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def make_cases(n, seed):
    rng = random.Random(seed)
    cases, gold, groups = [], [], []
    for i in range(n):
        k = rng.choice((4, 5, 6, 8, 8, 10, 12))
        g = rng.randrange(k)
        u = rng.random()
        if u < 0.55:
            advantage = rng.gauss(3.2, 1.0)    # easy
        elif u < 0.85:
            advantage = rng.gauss(1.4, 0.9)    # torn
        else:
            advantage = rng.gauss(0.2, 0.8)    # hard / mislabelled-ish
        scores = [rng.gauss(0, 1) for _ in range(k)]
        scores[g] += advantage
        cases.append(scores)
        gold.append(None if rng.random() < 0.05 else g)
        groups.append("g%d" % (i % 200))
    return cases, gold, groups


def main():
    op = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
    from commit_or_ask import (EscalationGate, Gate, compare_signals,
                               evaluate, triage)

    extra = {}
    if op in ("cli_csv", "cli_csv_grouped"):
        cases, gold, groups = make_cases(n, seed=11)
        grouped = op == "cli_csv_grouped"
        path = "/tmp/coa_scale_logged.csv"
        with open(path, "w") as fh:
            fh.write("case_id,candidate,score,gold,group\n"
                     if grouped else
                     "case_id,candidate,score,gold\n")
            for i, (scores, g) in enumerate(zip(cases, gold)):
                gold_name = "" if g is None else "c%d" % g
                for j, s in enumerate(scores):
                    if grouped:
                        fh.write("case%d,c%d,%.6f,%s,%s\n"
                                 % (i, j, s, gold_name, groups[i]))
                    else:
                        fh.write("case%d,c%d,%.6f,%s\n"
                                 % (i, j, s, gold_name))
        extra["csv_mb"] = round(os.path.getsize(path) / 1e6, 1)
        del cases, gold
        from commit_or_ask.cli import main as cli_main
        import contextlib
        import io
        buf = io.StringIO()
        rss_before = _rss_mb()
        if TRACE:
            tracemalloc.start()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            cli_main(["evaluate", path])
        seconds = time.perf_counter() - t0
        extra["report_chars"] = len(buf.getvalue())
    else:
        cal, cal_gold, _ = make_cases(n, seed=11)
        if op == "fit":
            gate = Gate(cost_ratio=20)
            rss_before = _rss_mb()
            if TRACE:
                tracemalloc.start()
            t0 = time.perf_counter()
            gate.fit(cal, cal_gold, cost_ratios=[5, 20, 100],
                     ask_budget=0.10)
            seconds = time.perf_counter() - t0
            extra["threshold"] = gate.thresholds[20.0]
        elif op == "fit_badrows":
            # 1% non-finite scores: check_scores path. fit() will
            # raise on them after check_scores; time to the raise.
            for i in range(0, n, 100):
                cal[i][0] = float("nan")
            gate = Gate(cost_ratio=20)
            rss_before = _rss_mb()
            if TRACE:
                tracemalloc.start()
            t0 = time.perf_counter()
            try:
                gate.fit(cal, cal_gold)
                extra["raised"] = False
            except ValueError:
                extra["raised"] = True
            seconds = time.perf_counter() - t0
        elif op == "evaluate":
            gate = Gate(cost_ratio=20).fit(cal, cal_gold,
                                           cost_ratios=[5, 20, 100])
            test, test_gold, _ = make_cases(n, seed=12)
            rss_before = _rss_mb()
            if TRACE:
                tracemalloc.start()
            t0 = time.perf_counter()
            result = evaluate(gate, test, test_gold)  # n_boot=1000
            seconds = time.perf_counter() - t0
            row = result["by_cost_ratio"][20.0]
            extra["delta_L"] = row["delta_L"]
            extra["delta_L_ci"] = row["delta_L_ci"]
        elif op == "compare":
            test, test_gold, _ = make_cases(n, seed=12)
            rss_before = _rss_mb()
            if TRACE:
                tracemalloc.start()
            t0 = time.perf_counter()
            result = compare_signals(cal, cal_gold, test, test_gold)
            seconds = time.perf_counter() - t0
            extra["ranked"] = result["ranked_by_delta_L"]
            extra["margin_auroc_ci"] = \
                result["signals"]["margin"]["auroc_ci"]
        elif op in ("triage", "triage_limit"):
            labels = ["c%d" % j for j in range(12)]
            # flat labels need uniform k; use per-case via None here
            rss_before = _rss_mb()
            if TRACE:
                tracemalloc.start()
            t0 = time.perf_counter()
            rows = triage(cal, limit=50 if op == "triage_limit"
                          else None)
            seconds = time.perf_counter() - t0
            extra["rows"] = len(rows)
            extra["first_conf"] = rows[0]["confidence"]
        elif op == "escalation":
            gate = EscalationGate(cost_ratio=20, ask_price=1.0,
                                  escalate_price=5.0,
                                  ask_capacity=0.10)
            rss_before = _rss_mb()
            if TRACE:
                tracemalloc.start()
            t0 = time.perf_counter()
            gate.fit(cal, cal_gold)
            seconds = time.perf_counter() - t0
            extra["fit_rates"] = gate.fit_rates
        else:
            raise SystemExit("unknown op %r" % op)
    peak = 0
    if TRACE:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    print(json.dumps({
        "op": op, "n": n, "seconds": round(seconds, 3),
        "tracemalloc_peak_mb": round(peak / 1e6, 1) if TRACE else None,
        "rss_peak_mb": round(_rss_mb(), 1),
        "rss_before_op_mb": round(rss_before, 1),
        **extra,
    }))


if __name__ == "__main__":
    main()
