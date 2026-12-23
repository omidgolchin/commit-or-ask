"""Staleness validation: simulated drift on real BANKING77 scores.

Protocol frozen in PROTOCOL.md before this run. This is a labelled
simulation on real scores, not a real time-split: ages and gold
drift are simulated; scores and the original gold are the logged
BANKING77 top-10 Naive Bayes log. Writes results.json and
REPORT.md here. Run: python3 run.py
"""
import json
import math
import os
import random
import statistics
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from commit_or_ask import (  # noqa: E402
    Gate, evaluate, read_logged_scores, to_probabilities, triage,
)
from commit_or_ask.staleness import (  # noqa: E402
    age_report, age_weighted_cases, markdown_age_report,
    stale_triage,
)

warnings.filterwarnings("ignore")
SEED = 20261222
REPLICATES = 20
CAL_N = 1998
AGE_MAX_DAYS = 120.0
HALF_LIVES = (15.0, 30.0, 60.0)   # 30 primary, frozen pre-run
DRIFT_Q_MAX = 0.6
DRIFT_TAU_DAYS = 45.0


def drift_gold(cases, gold, ages, uniforms, rng, drift=True):
    """With prob q(age) redraw gold uniformly from the candidates."""
    out = []
    for scores, g, age, u in zip(cases, gold, ages, uniforms):
        q = (DRIFT_Q_MAX * (1 - math.exp(-age / DRIFT_TAU_DAYS))
             if drift else 0.0)
        if u < q:
            out.append(rng.randrange(len(scores)))
        else:
            out.append(g)
    return out


def gate_numbers(cal_cases, cal_gold, test_cases, test_gold):
    gate = Gate(signal="margin", cost_ratio=20,
                score_type="probabilities")
    gate.fit(cal_cases, cal_gold, ask_budget=0.10)
    result = evaluate(gate, test_cases, test_gold,
                      threshold_names=["ask_budget=0.1"], n_boot=0)
    priced = result["by_cost_ratio"][20.0]
    budget = result["by_threshold"]["ask_budget=0.1"]
    return {
        "auroc": result["auroc"],
        "error_rate": result["error_rate_always_commit"],
        "delta_L_cost20": priced["delta_L"],
        "ask_rate_cost20": priced["ask_rate"],
        "always_ask_cost20": priced["always_ask"],
        "delta_L_budget10": budget["delta_L"],
        "ask_rate_budget10": budget["ask_rate"],
        "always_ask_budget10": budget["always_ask"],
    }


def top_decile_error(rows, gold):
    wrong = sum(1 for r in rows
                if gold[r["index"]] != r["choice"])
    return wrong / len(rows)


def run_replicate(rep, cal_probs, cal_gold, test_probs, test_gold):
    rng = random.Random(SEED + rep)
    cal_ages = [rng.uniform(0, AGE_MAX_DAYS) for _ in cal_probs]
    test_ages = [rng.uniform(0, AGE_MAX_DAYS) for _ in test_probs]
    cal_uniforms = [rng.random() for _ in cal_probs]
    test_uniforms = [rng.random() for _ in test_probs]
    cal_gold_drift = drift_gold(cal_probs, cal_gold, cal_ages,
                                cal_uniforms, rng)
    test_gold_drift = drift_gold(test_probs, test_gold, test_ages,
                                 test_uniforms, rng)

    cells = {}
    # (scenario, drift, cal gold, test gold, cal ages for weighting)
    scenarios = {
        "A_age_labelled_cal_drift":
            (cal_gold_drift, test_gold_drift, cal_ages),
        "B_fresh_cal_drift":
            (cal_gold, test_gold_drift, [0.0] * len(cal_probs)),
        "A_age_labelled_cal_no_drift":
            (cal_gold, test_gold, cal_ages),
        "B_fresh_cal_no_drift":
            (cal_gold, test_gold, [0.0] * len(cal_probs)),
    }
    for name, (c_gold, t_gold, c_ages) in scenarios.items():
        cells[name] = {"plain": gate_numbers(
            cal_probs, c_gold, test_probs, t_gold)}
        for half_life in HALF_LIVES:
            cells[name]["age_weighted_hl%g" % half_life] = \
                gate_numbers(
                    age_weighted_cases(cal_probs, c_ages, half_life),
                    c_gold,
                    age_weighted_cases(test_probs, test_ages,
                                       half_life),
                    t_gold)

    k = math.ceil(0.10 * len(test_probs))
    stale_rows = stale_triage(test_probs, test_ages, 30.0, limit=k)
    plain_rows = triage(test_probs, score_type="probabilities",
                        limit=k)
    triage_numbers = {
        "k": k,
        "stale_triage_top10_error":
            top_decile_error(stale_rows, test_gold_drift),
        "plain_triage_top10_error":
            top_decile_error(plain_rows, test_gold_drift),
        "test_error_rate_drift": sum(
            1 for scores, g in zip(test_probs, test_gold_drift)
            if g != max(range(len(scores)),
                        key=lambda j: scores[j])) / len(test_probs),
    }
    return cells, triage_numbers, test_ages, test_gold_drift


METRICS = ("auroc", "error_rate", "delta_L_cost20",
           "ask_rate_cost20", "delta_L_budget10",
           "ask_rate_budget10")


def aggregate(replicates):
    """Mean/sd per cell/arm/metric plus paired weighted-plain diffs."""
    out = {}
    for cell in replicates[0]:
        out[cell] = {}
        for arm in replicates[0][cell]:
            out[cell][arm] = {}
            for metric in METRICS:
                values = [r[cell][arm][metric] for r in replicates]
                out[cell][arm][metric] = {
                    "mean": statistics.mean(values),
                    "sd": statistics.stdev(values),
                }
            out[cell][arm]["always_ask_cost20_replicates"] = sum(
                1 for r in replicates
                if r[cell][arm]["always_ask_cost20"])
            out[cell][arm]["always_ask_budget10_replicates"] = sum(
                1 for r in replicates
                if r[cell][arm]["always_ask_budget10"])
        out[cell]["paired_diff_weighted_minus_plain"] = {}
        for half_life in HALF_LIVES:
            arm = "age_weighted_hl%g" % half_life
            diffs = {}
            for metric in ("auroc", "delta_L_cost20",
                           "delta_L_budget10"):
                values = [r[cell][arm][metric]
                          - r[cell]["plain"][metric]
                          for r in replicates]
                diffs[metric] = {
                    "mean": statistics.mean(values),
                    "sd": statistics.stdev(values),
                }
            out[cell]["paired_diff_weighted_minus_plain"][arm] = \
                diffs
    return out


def fmt(cell):
    return "%.3f (%.3f)" % (cell["mean"], cell["sd"])


def write_report(results):
    agg = results["aggregate"]
    lines = [
        "# Staleness validation report (2026-12-22)",
        "",
        "**Labelled simulation on real scores, not a real "
        "time-split.** BANKING77 logged top-10 scores (cal "
        "1,998 / test 3,080); ages Uniform(0, 120) days and gold "
        "drift q(age) = 0.6 * (1 - exp(-age/45d)) simulated per "
        "PROTOCOL.md (frozen pre-run). Half-life 30 days primary "
        "(caller-chosen, not fitted to the drift); 15/60 "
        "sensitivity. Means (sd) over %d replicates; sd is "
        "age/drift simulation noise on fixed scores."
        % REPLICATES,
        "",
    ]
    titles = {
        "A_age_labelled_cal_drift":
            "A. Age-labelled calibration, drift",
        "B_fresh_cal_drift":
            "B. Fresh calibration, stale deployment (drift)",
        "A_age_labelled_cal_no_drift":
            "A control. Age-labelled calibration, no drift",
        "B_fresh_cal_no_drift":
            "B control. Fresh calibration, no drift",
    }
    for cell, title in titles.items():
        lines += ["## " + title, "",
                  "| arm | AUROC | error | dL cost-20 | ask "
                  "cost-20 | dL budget-10% | ask budget |",
                  "|---|---|---|---|---|---|---|"]
        for arm in ("plain", "age_weighted_hl15",
                    "age_weighted_hl30", "age_weighted_hl60"):
            a = agg[cell][arm]
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s |"
                % (arm, fmt(a["auroc"]), fmt(a["error_rate"]),
                   fmt(a["delta_L_cost20"]),
                   fmt(a["ask_rate_cost20"]),
                   fmt(a["delta_L_budget10"]),
                   fmt(a["ask_rate_budget10"])))
        diff = agg[cell]["paired_diff_weighted_minus_plain"][
            "age_weighted_hl30"]
        lines += [
            "",
            "Paired age-weighted (hl=30) minus plain: AUROC "
            "%+.3f (sd %.3f), budget-10%% dL %+.3f (sd %.3f), "
            "cost-20 dL %+.3f (sd %.3f). Negative dL diff = "
            "weighting saves loss."
            % (diff["auroc"]["mean"], diff["auroc"]["sd"],
               diff["delta_L_budget10"]["mean"],
               diff["delta_L_budget10"]["sd"],
               diff["delta_L_cost20"]["mean"],
               diff["delta_L_cost20"]["sd"]),
            "Cost-20 always-ask replicates: plain %d/%d, "
            "age-weighted hl=30 %d/%d."
            % (agg[cell]["plain"]
               ["always_ask_cost20_replicates"], REPLICATES,
               agg[cell]["age_weighted_hl30"]
               ["always_ask_cost20_replicates"], REPLICATES),
            "",
        ]
        if cell.startswith("B_"):
            lines += [
                "**Ask-rate artefact warning:** the weighted arm "
                "transforms only the test side, so its margins "
                "shrink against a fresh-fitted threshold and the "
                "achieved ask rate (budget door %.3f, cost-20 "
                "door %.3f) is far above the plain arm's (%.3f / "
                "%.3f) and far above the 10%% budget. Its "
                "delta_L advantage is mostly asking more at "
                "cost-20 pricing, not a like-for-like budget "
                "improvement; the matched-ask comparison is "
                "scenario A, and AUROC is the threshold-free "
                "ranking comparison."
                % (agg[cell]["age_weighted_hl30"]
                   ["ask_rate_budget10"]["mean"],
                   agg[cell]["age_weighted_hl30"]
                   ["ask_rate_cost20"]["mean"],
                   agg[cell]["plain"]["ask_rate_budget10"]["mean"],
                   agg[cell]["plain"]["ask_rate_cost20"]["mean"]),
                "",
            ]
    tri = results["triage_aggregate"]
    lines += [
        "## Triage top-10% error (test, drifted gold)",
        "",
        "stale_triage (hl=30) %s vs plain triage %s; test error "
        "rate under drift %s. Top decile = %d cases."
        % (fmt(tri["stale_triage_top10_error"]),
           fmt(tri["plain_triage_top10_error"]),
           fmt(tri["test_error_rate_drift"]), tri["k"]),
        "",
        "## age_report (test, replicate 0, drifted gold)",
        "",
        markdown_age_report(results["age_report_replicate0"]),
        "## Expectations vs outcome (protocol, stated pre-run)",
        "",
        "- AUROC under drift: improved as expected, %+.3f "
        "paired (hl=30), in both scenarios (same test ranking)."
        % agg["A_age_labelled_cal_drift"]
        ["paired_diff_weighted_minus_plain"]
        ["age_weighted_hl30"]["auroc"]["mean"],
        "- Budget-door delta_L under drift: **not** improved in "
        "the matched-ask scenario A (%+.3f paired, sd %.3f) "
        "despite the AUROC gain; hl=60 did improve it "
        "slightly, hl=15 worsened it -- the pre-chosen 30d "
        "half-life is too aggressive for ages up to 120d under "
        "this drift, and AUROC gains need not land in the "
        "asked decile. Scenario B's budget delta_L is an "
        "ask-rate artefact (see warning above), not evidence."
        % (agg["A_age_labelled_cal_drift"]
           ["paired_diff_weighted_minus_plain"]
           ["age_weighted_hl30"]["delta_L_budget10"]["mean"],
           agg["A_age_labelled_cal_drift"]
           ["paired_diff_weighted_minus_plain"]
           ["age_weighted_hl30"]["delta_L_budget10"]["sd"]),
        "- Cost-20 door under drift degenerated: error rate "
        "%.3f makes always-asking cheapest at that price, so "
        "cost-20 delta_L prices always-asking in nearly every "
        "arm and says little about the signal."
        % agg["A_age_labelled_cal_drift"]["plain"]
        ["error_rate"]["mean"],
        "- No-drift cost: as expected and large. In scenario A "
        "control, weighting at hl=30 dropped AUROC by %.3f "
        "and worsened budget delta_L by %+.3f -- when age "
        "carries no error information, shrinking margins by "
        "age destroys ranking the gate already had."
        % (-agg["A_age_labelled_cal_no_drift"]
           ["paired_diff_weighted_minus_plain"]
           ["age_weighted_hl30"]["auroc"]["mean"],
           agg["A_age_labelled_cal_no_drift"]
           ["paired_diff_weighted_minus_plain"]
           ["age_weighted_hl30"]["delta_L_budget10"]["mean"]),
        "- age_report signature: as expected -- error rises "
        "by age bin while mean margin is flat (table above), "
        "and per-bin temperature rises with age.",
        "",
        "## Reading this honestly",
        "",
        "- The drift is assumed, not observed. Any drift whose "
        "error rate rises with age favours an age-aware ranking; "
        "these numbers price the mechanism under the stated "
        "drift (deliberately not the weighting formula: cap "
        "0.6, timescale 45d vs half-life 30d), they do not show "
        "that a real deployment drifts, or at what rate.",
        "- The no-drift controls price the false assumption: "
        "weighting spends asks on old-but-fine cases and, at "
        "matched ask rate, badly damages the error ranking.",
        "- Calibration in scenario A uses drifted labels across "
        "ages -- a deployment that can do that can also "
        "recalibrate per age bin (see age_report above). "
        "Scenario B shows weighting alone, against a "
        "fresh-fitted threshold, is a blunt ask-more dial: it "
        "does not respect a fitted ask budget, so deploy it "
        "only with the ask volume priced, or recalibrate the "
        "threshold on age-weighted calibration cases.",
        "- Confident-but-stale cases are undetectable per case "
        "here by construction (drifted gold is uniform over "
        "candidates); age weighting only asks more on old cases "
        "as a class.",
        "",
    ]
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write("\n".join(lines))


def main():
    rd = os.path.join(REPO, "experiments", "real-data-2026-12-22")
    logged = read_logged_scores(os.path.join(
        rd, "banking77", "data", "logged_top10_pooled.csv"))
    probs = [to_probabilities(c, "logits") for c in logged.cases]
    cal_probs, test_probs = probs[:CAL_N], probs[CAL_N:]
    cal_gold, test_gold = logged.gold[:CAL_N], logged.gold[CAL_N:]

    replicates, triage_reps = [], []
    age_report_rep0 = None
    for rep in range(REPLICATES):
        cells, triage_numbers, test_ages, test_gold_drift = \
            run_replicate(rep, cal_probs, cal_gold,
                          test_probs, test_gold)
        replicates.append(cells)
        triage_reps.append(triage_numbers)
        if rep == 0:
            age_report_rep0 = age_report(
                test_probs, test_gold_drift, test_ages,
                bins=[0, 30, 60, 90, 120])

    triage_aggregate = {"k": triage_reps[0]["k"]}
    for metric in ("stale_triage_top10_error",
                   "plain_triage_top10_error",
                   "test_error_rate_drift"):
        values = [r[metric] for r in triage_reps]
        triage_aggregate[metric] = {
            "mean": statistics.mean(values),
            "sd": statistics.stdev(values),
        }

    results = {
        "kind": "labelled simulation on real scores "
                "(not a real time-split)",
        "source": "BANKING77 logged_top10_pooled.csv "
                  "(experiments/real-data-2026-12-22), "
                  "softmax probabilities from NB logits, top-10",
        "n_cal": len(cal_probs),
        "n_test": len(test_probs),
        "replicates": REPLICATES,
        "seed_base": SEED,
        "age_distribution_days": "Uniform(0, 120), independent "
                                 "of scores and gold",
        "drift": "gold redrawn uniform over 10 candidates with "
                 "prob q(age)=0.6*(1-exp(-age/45d))",
        "half_lives_days": list(HALF_LIVES),
        "aggregate": aggregate(replicates),
        "triage_aggregate": triage_aggregate,
        "age_report_replicate0": age_report_rep0,
        "replicates_raw": replicates,
        "triage_replicates_raw": triage_reps,
    }
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    write_report(results)
    print("wrote results.json and REPORT.md")
    for cell in results["aggregate"]:
        diff = results["aggregate"][cell][
            "paired_diff_weighted_minus_plain"]["age_weighted_hl30"]
        print("%s: dAUROC %+.3f  dBudgetDL %+.3f  dCostDL %+.3f"
              % (cell, diff["auroc"]["mean"],
                 diff["delta_L_budget10"]["mean"],
                 diff["delta_L_cost20"]["mean"]))


if __name__ == "__main__":
    main()
