"""Staleness revival validation (2026-12-22).

Protocol frozen in PROTOCOL.md before implementation/validation.
Reuses the loaders, frozen TF-IDF logistic classifier and metrics
from experiments/validation-extension-2026-12-22/staleness/run.py
(cached data only) and rebuilds the identical scored periods for
Amazon Digital Music, arXiv abstracts and Reuters-21578.
Scored probabilities are cached under data/ (gitignored) so
reruns do not retrain. Writes results.json and REPORT.md here.
Run: python3 run.py
"""
import collections
import datetime
import importlib.util
import json
import math
import os
import random
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

import numpy as np  # noqa: E402

PRIOR_PATH = os.path.join(
    REPO, "experiments", "validation-extension-2026-12-22",
    "staleness", "run.py")
_spec = importlib.util.spec_from_file_location(
    "prior_staleness_run", PRIOR_PATH)
prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior)

from commit_or_ask.staleness import (  # noqa: E402
    age_weighted_cases, drift_diagnosis,
    gated_age_weighted_cases, period_shift_alarm,
    recalibration_plan)

warnings.filterwarnings("ignore")
SEED_BOOT = 20261222
N_BOOT = 2000
ASK_BUDGET = 0.10
COST = 20.0


def get_scored(name, spec):
    """Identical scored periods to the prior run, cached."""
    cache = os.path.join(DATA, name + "_scored.npz")
    periods = ["train", "cal_fresh", "cal_age", "test"]
    if os.path.exists(cache):
        blob = np.load(cache, allow_pickle=False)
        scored = {}
        for period in periods:
            scored[period] = {
                "probs": blob[period + "_probs"],
                "gold": [int(g) for g in blob[period + "_gold"]],
                "ages": blob[period + "_ages"],
                "dates": [datetime.datetime.fromisoformat(d)
                          for d in blob[period + "_dates"]],
            }
            scored[period]["cases"] = \
                scored[period]["probs"].tolist()
        return scored, "cached"
    labels, raw_periods, meta = spec["loader"]()
    ref, unit_days = spec["reference"], spec["unit_days"]

    def ages(rows):
        return np.array([(d - ref).total_seconds() / 86400
                         / unit_days for d, _, _ in rows])

    train = raw_periods["train"]
    vocab, idf = prior.build_vocab([t for _, _, t in train])
    X_train = prior.tfidf_matrix([t for _, _, t in train],
                                 vocab, idf)
    y_train = np.array([g for _, g, _ in train])
    W, b, fit_info = prior.fit_logistic(X_train, y_train,
                                        len(labels))
    scored, arrays = {}, {}
    for period, rows in raw_periods.items():
        X = prior.tfidf_matrix([t for _, _, t in rows],
                               vocab, idf)
        probs = prior.predict_probs(X, W, b)
        scored[period] = {
            "probs": probs,
            "gold": [g for _, g, _ in rows],
            "ages": ages(rows),
            "dates": [d for d, _, _ in rows],
            "cases": probs.tolist(),
        }
        arrays[period + "_probs"] = probs
        arrays[period + "_gold"] = np.array(scored[period]["gold"])
        arrays[period + "_ages"] = scored[period]["ages"]
        arrays[period + "_dates"] = np.array(
            [d.isoformat() for d in scored[period]["dates"]])
    np.savez_compressed(cache, **arrays)
    print(name, "trained/scored, vocab", len(vocab), fit_info,
          flush=True)
    return scored, "trained"


def wrong_of(s):
    return s["probs"].argmax(axis=1) != np.asarray(s["gold"])


def budget_threshold(margins, budget=ASK_BUDGET):
    """Gate's budget rule on margins (ties commit together)."""
    values, counts = np.unique(margins, return_counts=True)
    asked_before = np.concatenate(([0], np.cumsum(counts)[:-1]))
    fits = asked_before / len(margins) <= budget
    return float(values[fits][-1]) if fits.any() \
        else float(values[0] - 1e-9)


def threshold_numbers(margin, wrong, threshold):
    asked = margin < threshold
    return {"threshold": float(threshold),
            "ask_rate": float(asked.mean()),
            "delta_L": prior.delta_l(asked, wrong, COST)}


def bootstrap_delta_diff(margin, wrong, thr_a, thr_b):
    """Paired bootstrap CI for delta_L(thr_b) - delta_L(thr_a)."""
    rng = np.random.default_rng(SEED_BOOT)
    n = len(wrong)
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        w = wrong[idx]
        diffs.append(prior.delta_l(margin[idx] < thr_b, w, COST)
                     - prior.delta_l(margin[idx] < thr_a, w,
                                     COST))
    arr = np.array(diffs)
    return {"mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)),
                     float(np.percentile(arr, 97.5))],
            "n_boot": N_BOOT}


def analyse(name, spec):
    scored, scored_source = get_scored(name, spec)
    cal_fresh, cal_age, test = (scored["cal_fresh"],
                                scored["cal_age"],
                                scored["test"])
    half_life = 0.5 * float(np.median(test["ages"]))
    period_stats = {}
    for period, s in scored.items():
        margin = prior.margins_of(s["probs"])
        period_stats[period] = {
            "label": spec["period_labels"][period],
            "n": int(len(s["gold"])),
            "error_rate": float(wrong_of(s).mean()),
            "mean_margin": float(margin.mean()),
            "auroc": prior.auroc_from_margin(margin, wrong_of(s)),
            "age_median": float(np.median(s["ages"])),
        }
    test_margin = prior.margins_of(test["probs"])
    test_wrong = wrong_of(test)

    # (a) diagnosis + scheduling: cal_fresh -> cal_age, test future.
    plan = recalibration_plan(
        cal_fresh["cases"], cal_fresh["gold"],
        cal_age["cases"], cal_age["gold"],
        ask_budget=ASK_BUDGET, cost_ratio=COST)
    diag = plan["diagnosis"]
    stale_thr = diag["stale_threshold"]
    recal_thr = diag["recent_threshold"]
    stale_test = threshold_numbers(test_margin, test_wrong,
                                   stale_thr)
    recal_test = threshold_numbers(test_margin, test_wrong,
                                   recal_thr)
    recal_boot = bootstrap_delta_diff(test_margin, test_wrong,
                                      stale_thr, recal_thr)

    # (a) learning-curve check at sufficient_n on test.
    sufficient = plan["sufficient_n"]
    m = min(sufficient, len(cal_age["gold"]))
    cal_age_margin = prior.margins_of(cal_age["probs"])
    rng = random.Random(SEED_BOOT)
    lc_asks, lc_deltas = [], []
    for _ in range(20):
        idx = rng.sample(range(len(cal_age["gold"])), m)
        thr = budget_threshold(cal_age_margin[idx])
        numbers = threshold_numbers(test_margin, test_wrong, thr)
        lc_asks.append(numbers["ask_rate"])
        lc_deltas.append(numbers["delta_L"])
    learning_check = {
        "sufficient_n": sufficient,
        "sufficient_n_basis": plan["sufficient_n_basis"],
        "reachable_with_cal_age": bool(
            sufficient <= len(cal_age["gold"])),
        "m_used": m,
        "n_repeats": 20,
        "test_ask_rate_mean": float(np.mean(lc_asks)),
        "test_ask_rate_sd": float(np.std(lc_asks)),
        "test_ask_rate_min": float(np.min(lc_asks)),
        "test_ask_rate_max": float(np.max(lc_asks)),
        "test_delta_L_mean": float(np.mean(lc_deltas)),
        "test_delta_L_sd": float(np.std(lc_deltas)),
        "full_cal_age_test": recal_test,
    }

    # (b) gated weighting from cal_age window; oracle inside test.
    gated = gated_age_weighted_cases(
        cal_age["cases"], cal_age["gold"],
        [float(a) for a in cal_age["ages"]], half_life,
        ask_budget=ASK_BUDGET, cost_ratio=COST)
    oracle = gated_age_weighted_cases(
        test["cases"], test["gold"],
        [float(a) for a in test["ages"]], half_life,
        ask_budget=ASK_BUDGET, cost_ratio=COST)
    weighted_test_cases = age_weighted_cases(
        test["cases"], [float(a) for a in test["ages"]],
        half_life)
    weighted_test_margin = prior.margins_of(
        np.asarray(weighted_test_cases))
    plain_thr = budget_threshold(cal_age_margin)
    weighted_cal_margin = cal_age_margin * 0.5 ** (
        cal_age["ages"] / half_life)
    weighted_thr = budget_threshold(weighted_cal_margin)
    arms = {}
    for arm, margin, thr in (
            ("plain", test_margin, plain_thr),
            ("always_weighted", weighted_test_margin,
             weighted_thr),
            ("gated", weighted_test_margin
             if gated["decision"] == "apply" else test_margin,
             weighted_thr if gated["decision"] == "apply"
             else plain_thr)):
        arms[arm] = {
            "auroc": prior.auroc_from_margin(margin, test_wrong),
            "matched_ask10": prior.matched_ask(
                margin, test_wrong, ASK_BUDGET),
            "budget_door": threshold_numbers(margin, test_wrong,
                                             thr),
        }

    # (c) unlabelled alarm + split-half negative controls.
    def alarm_arm(ref_s, cur_s):
        out = period_shift_alarm(ref_s["cases"], cur_s["cases"],
                                 ask_budget=ASK_BUDGET)
        out["error_reference_gold_only"] = float(
            wrong_of(ref_s).mean())
        out["error_current_gold_only"] = float(
            wrong_of(cur_s).mean())
        out["error_diff_gold_only"] = (
            out["error_current_gold_only"]
            - out["error_reference_gold_only"])
        return out

    def split_half(s):
        halves = []
        for parity in (0, 1):
            idx = [i for i in range(len(s["gold"]))
                   if i % 2 == parity]
            halves.append({
                "probs": s["probs"][idx],
                "gold": [s["gold"][i] for i in idx],
                "ages": s["ages"][idx],
                "dates": [s["dates"][i] for i in idx],
                "cases": [s["cases"][i] for i in idx],
            })
        return halves

    fresh_a, fresh_b = split_half(cal_fresh)
    test_a, test_b = split_half(test)
    alarms = {
        "cal_fresh_to_cal_age": alarm_arm(cal_fresh, cal_age),
        "cal_fresh_to_test": alarm_arm(cal_fresh, test),
        "split_half_cal_fresh": alarm_arm(fresh_a, fresh_b),
        "split_half_test": alarm_arm(test_a, test_b),
    }

    # Diagnosis alone (same as plan's) kept explicit for report.
    diagnosis_only = drift_diagnosis(
        cal_fresh["cases"], cal_fresh["gold"],
        cal_age["cases"], cal_age["gold"],
        ask_budget=ASK_BUDGET, cost_ratio=COST)
    assert diagnosis_only["recommendation"] == \
        diag["recommendation"]

    return {
        "unit": spec["unit"],
        "scored_source": scored_source,
        "half_life_primary": half_life,
        "period_stats": period_stats,
        "plan": plan,
        "test_stale_threshold": stale_test,
        "test_recalibrated_threshold": recal_test,
        "test_recal_minus_stale_delta_L": (
            recal_test["delta_L"] - stale_test["delta_L"]),
        "test_recal_minus_stale_bootstrap": recal_boot,
        "learning_curve_check": learning_check,
        "gated_from_cal_age": {
            k: v for k, v in gated.items() if k != "cases"},
        "gated_oracle_inside_test": {
            k: v for k, v in oracle.items() if k != "cases"},
        "weighting_arms_test": arms,
        "alarms": alarms,
    }


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return clean(obj.item())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def fmt(x, digits=3):
    return "n/a" if x is None else "%.*f" % (digits, x)


def signed(x, digits=3):
    return "n/a" if x is None else "%+.*f" % (digits, x)


def write_report(results):
    lines = [
        "# Staleness revival validation (2026-12-22)",
        "",
        "Protocol frozen in PROTOCOL.md before implementation/"
        "validation. Same datasets, splits, frozen classifier "
        "and cached data as "
        "`experiments/validation-extension-2026-12-22/staleness/`"
        " (Amazon Digital Music, arXiv abstracts, Reuters-21578;"
        " train / cal_fresh / cal_age / test). Primary half-life "
        "= 0.5 x median test age, ask_budget=0.10, cost_ratio=20."
        " Diagnosis/gate/alarm never see test gold; test is the "
        "future period they are judged on (oracle gate inside "
        "test is labelled as such). Bootstrap: 2,000 paired test"
        " resamples, thresholds fixed.",
        "",
        "## Headline",
        "",
        "| dataset | (a) diagnosis -> schedule, sufficient_n "
        "| test recal-vs-stale dL (ask stale -> recal) "
        "| (b) gate from cal_age | test AUROC plain / always-"
        "weighted / gated | (c) alarm cal_fresh->test "
        "(error diff, gold only) |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        diag = r["plan"]["diagnosis"]
        arms = r["weighting_arms_test"]
        alarm = r["alarms"]["cal_fresh_to_test"]
        lines.append(
            "| %s | %s -> %s, %d (%s) | %s [%s, %s] (%.3f -> "
            "%.3f) | %s %s | %.3f / %.3f / %.3f | %s "
            "(KS %.3f, ask diff %s; error diff %s) |" % (
                name, diag["diagnosis"], r["plan"]["schedule"],
                r["plan"]["sufficient_n"],
                r["plan"]["sufficient_n_basis"],
                signed(r["test_recal_minus_stale_delta_L"]),
                signed(r["test_recal_minus_stale_bootstrap"]
                       ["ci95"][0]),
                signed(r["test_recal_minus_stale_bootstrap"]
                       ["ci95"][1]),
                r["test_stale_threshold"]["ask_rate"],
                r["test_recalibrated_threshold"]["ask_rate"],
                r["gated_from_cal_age"]["decision"],
                r["gated_from_cal_age"]["failed_conditions"],
                arms["plain"]["auroc"],
                arms["always_weighted"]["auroc"],
                arms["gated"]["auroc"],
                alarm["level"], alarm["ks_margin"],
                signed(alarm["ask_rate_diff_current_minus_reference"]),
                signed(alarm["error_diff_gold_only"])))
    lines += ["", "## Verdict (read with the per-dataset tables)",
              ""]
    for name, r in results.items():
        diag = r["plan"]["diagnosis"]
        gate = r["gated_from_cal_age"]
        gt = gate["gradient_test"]
        alarm = r["alarms"]["cal_fresh_to_test"]
        lc = r["learning_curve_check"]
        lines.append(
            "- **%s**: diagnosis %s (%s; triggers %s), schedule "
            "%s, sufficient_n %d (%s, reachable with cal_age: "
            "%s). Test recalibration delta_L diff %s, ask %.3f "
            "-> %.3f. Gate %s (failed %s; within-cal_age "
            "gradient %s, matched-ask diff %s, permutation "
            "p=%s). Alarm cal_fresh->test: %s (KS %.3f) while "
            "gold error diff was %s. Learning-curve check at "
            "m=%d: test ask %.3f (sd %.3f) vs full-cal_age ask "
            "%.3f, delta_L %.3f vs %.3f." % (
                name, diag["diagnosis"], diag["recommendation"],
                diag["triggers"], r["plan"]["schedule"],
                r["plan"]["sufficient_n"],
                r["plan"]["sufficient_n_basis"],
                lc["reachable_with_cal_age"],
                signed(r["test_recal_minus_stale_delta_L"]),
                r["test_stale_threshold"]["ask_rate"],
                r["test_recalibrated_threshold"]["ask_rate"],
                gate["decision"], gate["failed_conditions"],
                signed(gt["gradient_oldest_minus_youngest_quartile"]),
                signed(gt["matched_ask_delta_L_diff_weighted_minus_plain"]),
                fmt(gt["matched_ask_permutation_p"]),
                alarm["level"], alarm["ks_margin"],
                signed(alarm["error_diff_gold_only"]),
                lc["m_used"], lc["test_ask_rate_mean"],
                lc["test_ask_rate_sd"],
                lc["full_cal_age_test"]["ask_rate"],
                lc["test_delta_L_mean"],
                lc["full_cal_age_test"]["delta_L"]))

    for name, r in results.items():
        diag = r["plan"]["diagnosis"]
        lines += ["", "## %s (%s, half-life %.3g)" % (
            name, r["unit"], r["half_life_primary"]), "",
            "| period | n | error | mean margin | AUROC |",
            "|---|---|---|---|---|"]
        for period in ("train", "cal_fresh", "cal_age", "test"):
            s = r["period_stats"][period]
            lines.append("| %s (%s) | %d | %.3f | %.3f | %s |" % (
                period, s["label"], s["n"], s["error_rate"],
                s["mean_margin"], fmt(s["auroc"])))
        lines += [
            "",
            "### (a) Diagnosis cal_fresh -> cal_age, judged on test",
            "",
            "- Diagnosis: **%s**, recommendation **%s**, "
            "triggers %s. Error %.3f -> %.3f (diff %s, 95%% CI "
            "[%s, %s]); mean margin diff %s; AUROC diff %s."
            % (diag["diagnosis"], diag["recommendation"],
               diag["triggers"],
               diag["reference"]["error_rate"],
               diag["recent"]["error_rate"],
               signed(diag["error_rate_diff_recent_minus_reference"]),
               signed(diag["error_rate_diff_ci95"][0]),
               signed(diag["error_rate_diff_ci95"][1]),
               signed(diag["mean_margin_diff_recent_minus_reference"]),
               signed(diag["auroc_diff_recent_minus_reference"])),
            "- Stale threshold ask on cal_age %.3f vs budget "
            "0.10; recent delta_L stale %.3f, recalibrated "
            "in-sample %.3f, cross-fitted %.3f (benefit %s)."
            % (diag["ask_rate_recent_at_stale_threshold"],
               diag["delta_L_recent_stale_threshold"],
               diag["delta_L_recent_recalibrated_in_sample"],
               diag["delta_L_recent_recalibrated_cross_fitted"],
               signed(diag["delta_L_benefit_cross_fitted"])),
            "- Reasons: " + "; ".join(diag["reasons"]),
            "- Schedule **%s**; sufficient_n **%d** (%s); "
            "empirical %s, extrapolated %s, analytic floors %s; "
            "recent known-gold %d, shortfall %d."
            % (r["plan"]["schedule"], r["plan"]["sufficient_n"],
               r["plan"]["sufficient_n_basis"],
               r["plan"]["empirical_sufficient_n"],
               r["plan"]["extrapolated_sufficient_n"],
               r["plan"]["analytic_floors"],
               r["plan"]["recent_known_gold"],
               r["plan"]["shortfall"]),
            "",
            "| learning curve n_fit | mean |ask-budget| "
            "(complement) | p80 | mean delta_L complement | "
            "meets criterion |",
            "|---|---|---|---|---|",
        ]
        for point in r["plan"]["learning_curve"]:
            lines.append("| %d | %.3f | %.3f | %.3f | %s |" % (
                point["n_fit"], point["mean_abs_ask_deviation"],
                point["p80_abs_ask_deviation"],
                point["mean_delta_L_complement"],
                point["meets_criterion"]))
        lc = r["learning_curve_check"]
        lines += [
            "",
            "- Test (future): stale threshold ask %.3f, "
            "delta_L %.3f; recalibrated on cal_age ask %.3f, "
            "delta_L %.3f; diff %s, bootstrap 95%% CI [%s, %s]."
            % (r["test_stale_threshold"]["ask_rate"],
               r["test_stale_threshold"]["delta_L"],
               r["test_recalibrated_threshold"]["ask_rate"],
               r["test_recalibrated_threshold"]["delta_L"],
               signed(r["test_recal_minus_stale_delta_L"]),
               signed(r["test_recal_minus_stale_bootstrap"]
                      ["ci95"][0]),
               signed(r["test_recal_minus_stale_bootstrap"]
                      ["ci95"][1])),
            "- Learning-curve check at m=%d (sufficient_n %d, "
            "reachable %s; 20 subsamples of cal_age): test ask "
            "%.3f (sd %.3f, range %.3f-%.3f), delta_L %.3f "
            "(sd %.3f); full cal_age threshold test ask %.3f, "
            "delta_L %.3f."
            % (lc["m_used"], lc["sufficient_n"],
               lc["reachable_with_cal_age"],
               lc["test_ask_rate_mean"], lc["test_ask_rate_sd"],
               lc["test_ask_rate_min"], lc["test_ask_rate_max"],
               lc["test_delta_L_mean"], lc["test_delta_L_sd"],
               lc["full_cal_age_test"]["ask_rate"],
               lc["full_cal_age_test"]["delta_L"]),
            "",
            "### (b) Gated age weighting",
            "",
        ]
        for label, gate in (
                ("from cal_age window (deployable)",
                 r["gated_from_cal_age"]),
                ("oracle inside test window (diagnostic only)",
                 r["gated_oracle_inside_test"])):
            gt = gate["gradient_test"]
            lines.append(
                "- Gate %s: **%s**, failed %s. n_known %d, "
                "gradient oldest-youngest quartile %s (CI "
                "[%s, %s]), decay-weight ratio q25/q75 %.3f, "
                "matched-ask diff %s (permutation p=%s, "
                "permuted mean %s), AUROC diff %s (p=%s)."
                % (label, gate["decision"],
                   gate["failed_conditions"], gt["n_known_gold"],
                   signed(gt["gradient_oldest_minus_youngest_quartile"]),
                   signed(gt["gradient_ci95"][0]),
                   signed(gt["gradient_ci95"][1]),
                   gt["decay_weight_ratio_q25_over_q75"],
                   signed(gt["matched_ask_delta_L_diff_weighted_minus_plain"]),
                   fmt(gt["matched_ask_permutation_p"]),
                   signed(gt["permuted_matched_diff_mean"]),
                   signed(gt["auroc_diff_weighted_minus_plain"]),
                   fmt(gt["auroc_permutation_p"])))
        lines += [
            "",
            "| test arm | AUROC | matched-ask10 delta_L | "
            "budget-door ask | budget-door delta_L |",
            "|---|---|---|---|---|",
        ]
        for arm in ("plain", "always_weighted", "gated"):
            a = r["weighting_arms_test"][arm]
            lines.append("| %s | %.3f | %.3f | %.3f | %.3f |" % (
                arm, a["auroc"], a["matched_ask10"]["delta_L"],
                a["budget_door"]["ask_rate"],
                a["budget_door"]["delta_L"]))
        lines += [
            "",
            "### (c) Period-shift alarm (no gold used)",
            "",
            "| comparison | level | KS margin | ask ref -> cur "
            "| label-mix TV | gold error diff (evaluation only) |",
            "|---|---|---|---|---|---|",
        ]
        for arm, alarm in r["alarms"].items():
            lines.append(
                "| %s | %s | %.3f | %.3f -> %.3f | %s | %s |" % (
                    arm, alarm["level"], alarm["ks_margin"],
                    alarm["ask_rate_reference"],
                    alarm["ask_rate_current"],
                    fmt(alarm["label_mix_total_variation"]),
                    signed(alarm["error_diff_gold_only"])))

    lines += [
        "",
        "## Expectations vs outcome (protocol, stated pre-run)",
        "",
    ]
    for name, r in results.items():
        diag = r["plan"]["diagnosis"]
        lines.append(
            "- %s: diagnosis %s/%s; schedule %s, sufficient_n "
            "%d (%s); gate %s %s; alarm cal_fresh->test %s, "
            "split-half controls %s / %s." % (
                name, diag["diagnosis"], diag["recommendation"],
                r["plan"]["schedule"], r["plan"]["sufficient_n"],
                r["plan"]["sufficient_n_basis"],
                r["gated_from_cal_age"]["decision"],
                r["gated_from_cal_age"]["failed_conditions"],
                r["alarms"]["cal_fresh_to_test"]["level"],
                r["alarms"]["split_half_cal_fresh"]["level"],
                r["alarms"]["split_half_test"]["level"]))
    lines += [
        "",
        "Expectation check, plainly: the protocol expected the "
        "diagnosis to fire `recalibrate` on both primaries "
        "(Amazon allowed to fail its small shift). It fired on "
        "neither -- Amazon's cal_fresh->cal_age error diff was "
        "below materiality and arXiv's +0.026 diff had a CI "
        "including 0 because cal_fresh n=999 -- so as frozen, "
        "the diagnosis is conservative to the point of missing "
        "both primaries at the cal_age audit, even though "
        "recalibrating then would have helped Amazon on test "
        "and hurt arXiv. The gate abstained everywhere, as "
        "expected, avoiding the always-weighted harm. The "
        "alarm alarmed on arXiv and Reuters (error flat on "
        "Reuters) and only watched on Amazon (error up); "
        "split-half controls never alarmed but watched in "
        "3 of 6 cases, so the watch level is sensitive, "
        "especially where date-ordered halves are not iid "
        "(Reuters).",
        "",
        "## Reading this honestly",
        "",
        "- Diagnosis negative, not spun: `monitor` on both "
        "primaries means the frozen materiality+CI rule did "
        "not schedule the recalibration that, in hindsight, "
        "helped Amazon on test (-0.080 delta_L) -- and also "
        "did not schedule the one that hurt arXiv (+0.135). "
        "Cross-fitted in-window benefit pointed the right way "
        "on both (+0.057 Amazon, -0.124 arXiv) but was frozen "
        "as reported-not-a-trigger for the budget reason in "
        "the protocol; promoting it now would be tuning on "
        "the validation outcome, so it is recorded as a "
        "candidate for a future frozen protocol, not adopted.",
        "- The gate's apply path is exercised only by synthetic"
        " unit tests (tests/test_staleness_revival.py) unless a"
        " dataset above opened it; abstaining everywhere on"
        " real data shows harm avoided, not benefit captured.",
        "- Diagnosis and learning curve are in-window"
        " (cal_fresh -> cal_age); test is a further period, so"
        " recalibration restoring the cal_age level need not"
        " restore the test level, and delta_L at cost 20 can"
        " reward asking over budget where error is high."
        " Ask-rate restoration and delta_L are both reported;"
        " neither alone is the verdict.",
        "- The alarm uses no gold: a miss where error rose"
        " with flat margins, or a fire where error was flat,"
        " is the expected failure mode of an unlabelled"
        " distribution alarm, stated in its caveats, not a"
        " surprise to explain away.",
        "- Reuters test ages span days (prior report), so its"
        " gate/alarm numbers price a short-horizon secondary"
        " split, not pooled evidence with the primaries.",
        "- Bootstrap CIs hold thresholds fixed and resample"
        " test cases only; calibration/classifier uncertainty"
        " is excluded, as in the prior run.",
        "",
    ]
    return "\n".join(lines)


def main():
    results = {}
    for name, spec in prior.DATASETS.items():
        print("===", name, flush=True)
        results[name] = analyse(name, spec)
        diag = results[name]["plan"]["diagnosis"]
        print(name, diag["diagnosis"], diag["recommendation"],
              results[name]["plan"]["schedule"],
              "sufficient", results[name]["plan"]["sufficient_n"],
              "gate", results[name]["gated_from_cal_age"]
              ["decision"],
              results[name]["gated_from_cal_age"]
              ["failed_conditions"],
              "alarm", results[name]["alarms"]
              ["cal_fresh_to_test"]["level"], flush=True)
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(clean(results), fh, indent=1)
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write(write_report(results))
    print("wrote results.json and REPORT.md")


if __name__ == "__main__":
    main()
