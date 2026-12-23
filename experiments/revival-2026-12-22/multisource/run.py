"""Multisource revival validation: earned penalty, triage-only,
reliability-weighted sources, on BANKING77 / AG News / FEVER /
HotpotQA.

Protocol: PROTOCOL.md (frozen 2026-12-22, before this run).
Prior always-on penalty: helped BANKING77 (budget diff
-0.2016), not demonstrated AG News (+0.0037), FEVER (-0.0433,
dissent anti-predicts, AUROC 0.4026) or HotpotQA (+0.0143).
This run reuses the exact datasets, splits, sources and gate
of the prior runs (builders imported from their run.py files)
and adds: earned penalty (calibration criterion, abstain
otherwise), disagreement triage-only ranking, and
reliability weights from calibration accuracy. Same test sets
with prior results known: a guard-behaviour check, not
independent confirmation. $0, CPU; pyarrow only to read the
HotpotQA parquet.

Run:  python run.py
Writes results.json and REPORT.md next to this file.
"""
import importlib.util
import json
import math
import random
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
EXP = REPO / "experiments"

from commit_or_ask.multisource import (  # noqa: E402
    disagreement_report, disagreement_triage, earned_penalty,
    fuse_sources)

SEED = 20261222
T0 = time.time()

# Prior headline budget-door differences (always penalised
# minus margin-only), for the replication check in PROTOCOL.md.
PRIOR_BUDGET_DIFF = {
    "banking77": -0.2016,
    "agnews": 0.0037,
    "fever": -0.0433,
    "hotpotqa": 0.0143,
}


def log(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Prior experiment code, reused exactly: AG News / FEVER /
# HotpotQA builders and arm/bootstrap helpers from the
# validation extension; BANKING77 source classes from the
# original multisource run.
EXT = load_module(
    "multisource_extension",
    EXP / "validation-extension-2026-12-22" / "multisource"
    / "run.py")
BANK = load_module(
    "multisource_banking77",
    EXP / "multisource-2026-12-22" / "run.py")


def build_banking77():
    """Same split and sources as multisource-2026-12-22/run.py."""
    labels = json.loads((BANK.DATA / "categories.json").read_text())
    train_rows = BANK.read_split("train.csv")
    test_rows = BANK.read_split("test.csv")
    label_index = {lab: i for i, lab in enumerate(labels)}
    rng = random.Random(SEED)
    by_label = defaultdict(list)
    for row in train_rows:
        by_label[row[1]].append(row)
    classifier_train, calibration = [], []
    for lab in labels:
        rows = by_label[lab][:]
        rng.shuffle(rows)
        n_cal = max(1, round(0.2 * len(rows)))
        calibration.extend(rows[:n_cal])
        classifier_train.extend(rows[n_cal:])
    log("BANKING77: classifier-train %d calibration %d test %d"
        % (len(classifier_train), len(calibration),
           len(test_rows)))
    nb = BANK.NaiveBayes().fit(classifier_train, labels)
    knn = BANK.KnnTfidf(k=15).fit(classifier_train, labels)

    def source_scores(rows):
        return ([nb.scores(text) for text, _ in rows],
                [knn.probabilities(text) for text, _ in rows],
                [label_index[lab] for _, lab in rows])

    cal_a, cal_b, cal_gold = source_scores(calibration)
    test_a, test_b, test_gold = source_scores(test_rows)
    return {
        "key": "banking77",
        "title": "BANKING77 (77 intents)",
        "source_a": "Naive Bayes (unigrams+bigrams)",
        "source_b": "TF-IDF cosine kNN (k=15)",
        "n_classifier_train": len(classifier_train),
        "cal_a": cal_a, "test_a": test_a,
        "cal_b": cal_b, "test_b": test_b,
        "score_types": ["logits", "probabilities"],
        "cal_gold": cal_gold, "test_gold": test_gold,
        "gold_is_set": False,
        "setup": ("Same as experiments/multisource-2026-12-22: "
                  "NB + TF-IDF cosine kNN trained on 8,005 rows, "
                  "thresholds fitted on 1,998 calibration rows, "
                  "official test split (3,080)."),
    }


def paired_bootstrap(arm_cases, arm_correct, arm_gates,
                     comparisons, n_boot=2000):
    """Paired intervals for arm differences, thresholds frozen.

    Generalised from the prior runs: arms may commit different
    candidates (reliability weighting), so per-case loss is
    gate loss minus that arm's always-commit loss -- the
    delta_L the evaluate() numbers report -- and AUROC is
    each arm's margin AUROC against its own correctness.
    Same resamples for every comparison within a dataset.
    """
    names = list(arm_cases)
    margins = {name: np.array([EXT.margin(c)
                               for c in arm_cases[name]])
               for name in names}
    correct = {name: np.asarray(arm_correct[name], dtype=bool)
               for name in names}
    n = len(next(iter(correct.values())))
    losses = {}
    for name in names:
        gate = arm_gates[name]
        always = np.where(correct[name], 0.0, 20.0)
        losses[name] = {}
        for door, thr in (
                ("budget", gate.named_thresholds["ask_budget=0.1"]),
                ("price", gate.thresholds[20.0])):
            gate_loss = np.where(
                margins[name] < thr, 1.0,
                np.where(correct[name], 0.0, 20.0))
            losses[name][door] = gate_loss - always
    auroc = {name: EXT.auroc_from_margins(margins[name],
                                          correct[name])
             for name in names}
    rng = np.random.default_rng(SEED)
    boot = {pair: {"budget": [], "price": [], "auroc": []}
            for pair in comparisons}
    done = 0
    while done < n_boot:
        take = min(250, n_boot - done)
        idx = rng.integers(0, n, size=(take, n))
        for arm, base in comparisons:
            for door in ("budget", "price"):
                diff = losses[arm][door] - losses[base][door]
                boot[(arm, base)][door].extend(
                    diff[idx].mean(axis=1).tolist())
        for row in idx:
            sample_auroc = {
                name: EXT.auroc_from_margins(
                    margins[name][row], correct[name][row])
                for name in names}
            for arm, base in comparisons:
                if sample_auroc[arm] is not None \
                        and sample_auroc[base] is not None:
                    boot[(arm, base)]["auroc"].append(
                        sample_auroc[arm] - sample_auroc[base])
        done += take
    out = {}
    for arm, base in comparisons:
        entry = {}
        for key in ("budget", "price", "auroc"):
            values = sorted(boot[(arm, base)][key])
            if key == "auroc":
                diff = auroc[arm] - auroc[base]
            else:
                diff = float(
                    (losses[arm][key] - losses[base][key]).mean())
            entry[key] = {
                "diff": diff,
                "ci95": [values[int(0.025 * len(values))],
                         values[int(0.975 * len(values)) - 1]],
                "n_boot": len(values),
            }
        out["%s_minus_%s" % (arm, base)] = entry
    return out


def triage_metrics(test_fused, test_gold, gold_is_set):
    """Top-decile review ranking: disagreement vs margin."""
    n = len(test_gold)
    fused_correct = EXT.correctness(
        list(test_fused.fused_choices), test_gold, gold_is_set)
    base_error = 1.0 - sum(fused_correct) / n
    total_errors = sum(1 for ok in fused_correct if not ok)
    rows = disagreement_triage(test_fused, share=0.10)
    dis_idx = [row["index"] for row in rows]
    margins = [EXT.margin(case) for case in test_fused.cases]
    margin_idx = sorted(range(n),
                        key=lambda i: (margins[i], i))[:len(rows)]

    def describe(idx):
        errors = sum(1 for i in idx if not fused_correct[i])
        return {
            "n": len(idx),
            "error_rate": errors / len(idx) if idx else None,
            "error_capture": (errors / total_errors
                              if total_errors else None),
            "enrichment": ((errors / len(idx)) / base_error
                           if idx and base_error else None),
        }

    return {
        "share": 0.10,
        "base_error_rate": base_error,
        "disagreement_top": describe(dis_idx),
        "margin_top": describe(margin_idx),
    }


def verdict_word(diff, ci):
    if diff < 0 and ci[1] < 0:
        return "helps"
    if diff > 0 and ci[0] > 0:
        return "harms"
    return "not demonstrated"


def run_dataset(ds):
    log("== %s ==" % ds["title"])
    gold_is_set = ds["gold_is_set"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cal_eq = fuse_sources(
            [ds["cal_a"], ds["cal_b"]], fusion="mean_prob",
            score_types=ds["score_types"])
        test_eq = fuse_sources(
            [ds["test_a"], ds["test_b"]], fusion="mean_prob",
            score_types=ds["score_types"])
        # Declared reliability option on calibration only;
        # test fusion reuses the plain weights.
        cal_rel = fuse_sources(
            [ds["cal_a"], ds["cal_b"]], fusion="mean_prob",
            score_types=ds["score_types"],
            weights="reliability",
            calibration_gold=ds["cal_gold"])
        test_rel = fuse_sources(
            [ds["test_a"], ds["test_b"]], fusion="mean_prob",
            score_types=ds["score_types"],
            weights=cal_rel.weights)
    fusion_warnings = [str(w.message) for w in caught]
    earned_eq = earned_penalty(cal_eq, ds["cal_gold"])
    earned_rel = earned_penalty(cal_rel, ds["cal_gold"])
    log("  earned (equal weights): %s" % earned_eq.summary())
    log("  earned (reliability):   %s" % earned_rel.summary())
    log("  reliability weights %s from calibration accuracies %s"
        % (["%.4f" % w for w in cal_rel.weights],
           ["%.4f" % a for a in cal_rel.reliability.accuracies]))

    arm_defs = [
        ("margin_only", cal_eq.cases, test_eq.cases),
        ("always_penalised_s1",
         cal_eq.penalised(1.0), test_eq.penalised(1.0)),
        ("earned_penalty",
         earned_eq.apply(cal_eq), earned_eq.apply(test_eq)),
        ("reliability_margin_only", cal_rel.cases, test_rel.cases),
        ("reliability_earned",
         earned_rel.apply(cal_rel), earned_rel.apply(test_rel)),
    ]
    # Triage-only gate cases are the margin-only cases exactly.
    triage_cases = earned_penalty(
        cal_eq, ds["cal_gold"], mode="triage_only").apply(test_eq)
    assert triage_cases == test_eq.cases, \
        "triage-only changed gate cases"

    arms, gates, arm_cases, arm_correct = {}, {}, {}, {}
    for name, cal_cases, test_cases in arm_defs:
        arms[name], gates[name] = EXT.run_arm(
            name, cal_cases,
            EXT.gold_argument(cal_cases, ds["cal_gold"],
                              gold_is_set),
            test_cases,
            EXT.gold_argument(test_cases, ds["test_gold"],
                              gold_is_set))
        arm_cases[name] = test_cases
        arm_correct[name] = EXT.correctness(
            [EXT.choice(c) for c in test_cases],
            ds["test_gold"], gold_is_set)

    comparisons = [
        ("always_penalised_s1", "margin_only"),
        ("earned_penalty", "margin_only"),
        ("reliability_margin_only", "margin_only"),
        ("reliability_earned", "margin_only"),
        ("earned_penalty", "always_penalised_s1"),
    ]
    boot = paired_bootstrap(arm_cases, arm_correct, gates,
                            comparisons)
    # Bootstrap point diffs must equal evaluate() delta_L diffs.
    for arm, base in comparisons:
        for door in ("budget", "price"):
            arm_diff = (arms[arm][door + "_door"]["delta_L"]
                        - arms[base][door + "_door"]["delta_L"])
            boot_diff = boot["%s_minus_%s" % (arm, base)][door][
                "diff"]
            assert abs(arm_diff - boot_diff) < 1e-9, \
                (arm, base, door, arm_diff, boot_diff)
    for key, entry in boot.items():
        log("  %-42s budget %+.4f [%+.4f, %+.4f] price %+.4f "
            "auroc %+.4f"
            % (key, entry["budget"]["diff"],
               *entry["budget"]["ci95"], entry["price"]["diff"],
               entry["auroc"]["diff"]))

    replication_diff = boot[
        "always_penalised_s1_minus_margin_only"]["budget"]["diff"]
    replication = {
        "prior_budget_diff": PRIOR_BUDGET_DIFF[ds["key"]],
        "replication_budget_diff": replication_diff,
        "abs_difference": abs(
            replication_diff - PRIOR_BUDGET_DIFF[ds["key"]]),
        "within_0_001": abs(
            replication_diff - PRIOR_BUDGET_DIFF[ds["key"]]) <= 0.001,
    }
    log("  replication: prior %+.4f, this run %+.4f, within "
        "0.001: %s" % (replication["prior_budget_diff"],
                       replication_diff,
                       replication["within_0_001"]))

    test_report = disagreement_report(test_eq, gold=ds["test_gold"])
    result = {
        "key": ds["key"],
        "title": ds["title"],
        "source_a": ds["source_a"],
        "source_b": ds["source_b"],
        "setup": ds["setup"],
        "n_classifier_train": ds["n_classifier_train"],
        "n_calibration": len(ds["cal_gold"]),
        "n_test": len(ds["test_gold"]),
        "calibration": {
            "earned_equal_weights": earned_eq.to_dict(),
            "earned_reliability_weights": earned_rel.to_dict(),
            "reliability": cal_rel.reliability.to_dict(),
        },
        "test_descriptives": {
            "source_top_agreement_rate":
                test_report["pairwise_top_agreement"][0][1],
            "mean_disagreement": test_report["mean_disagreement"],
            "auroc_disagreement":
                test_report["auroc_disagreement"],
            "fused_error_rate_equal_weights":
                test_report["error_rate"],
            "fused_error_rate_reliability_weights":
                arms["reliability_margin_only"]["error_rate"],
        },
        "arms": arms,
        "comparisons": boot,
        "triage": triage_metrics(test_eq, ds["test_gold"],
                                 gold_is_set),
        "replication": replication,
        "fusion_warnings": fusion_warnings,
    }
    return result


def fmt(x, digits=4):
    return "n/a" if x is None else "%.*f" % (digits, x)


def signed(x, digits=4):
    return "n/a" if x is None else "%+.*f" % (digits, x)


def dataset_report(r):
    cal = r["calibration"]
    earned = cal["earned_equal_weights"]
    earned_rel = cal["earned_reliability_weights"]
    rel = cal["reliability"]
    desc = r["test_descriptives"]
    lines = [
        "## %s" % r["title"],
        "",
        r["setup"],
        "",
        "Calibration n=%d, test n=%d. Gate(score_type="
        "\"probabilities\", signal=\"margin\"), cost_ratio=20, "
        "ask_budget=0.10; thresholds, earned verdict and "
        "reliability weights from calibration only."
        % (r["n_calibration"], r["n_test"]),
        "",
        "### Calibration evidence (what the guard saw)",
        "",
        "- Earned penalty (equal weights): **%s**, effective "
        "strength %s. Calibration disagreement AUROC %s; fused "
        "error agree %s (n=%d) vs disagree %s (n=%d)."
        % (earned["verdict"], fmt(earned["strength"], 3),
           fmt(earned["auroc_disagreement"]),
           fmt(earned["error_rate_agree"]),
           earned["n_agree_known"],
           fmt(earned["error_rate_disagree"]),
           earned["n_disagree_known"]),
    ]
    for reason in earned["reasons"]:
        lines.append("  - %s" % reason)
    lines += [
        "- Reliability weights %s from calibration accuracies "
        "A %s (%d/%d), B %s (%d/%d)."
        % (["%.4f" % w for w in rel["weights"]],
           fmt(rel["accuracies"][0]), rel["n_correct"][0],
           rel["n_known"][0], fmt(rel["accuracies"][1]),
           rel["n_correct"][1], rel["n_known"][1]),
        "- Earned penalty on reliability fusion: **%s**, "
        "effective strength %s, calibration disagreement "
        "AUROC %s."
        % (earned_rel["verdict"], fmt(earned_rel["strength"], 3),
           fmt(earned_rel["auroc_disagreement"])),
        "",
        "### Test descriptives",
        "",
        "- Source top-choice agreement %s; mean disagreement "
        "%s; disagreement AUROC %s; fused error equal weights "
        "%s, reliability weights %s."
        % (fmt(desc["source_top_agreement_rate"]),
           fmt(desc["mean_disagreement"]),
           fmt(desc["auroc_disagreement"]),
           fmt(desc["fused_error_rate_equal_weights"]),
           fmt(desc["fused_error_rate_reliability_weights"])),
        "- Replication of prior always-on headline: prior "
        "budget diff %s, this run %s (within 0.001: %s)."
        % (signed(r["replication"]["prior_budget_diff"]),
           signed(r["replication"]["replication_budget_diff"]),
           r["replication"]["within_0_001"]),
        "",
        "### Arms (test; delta_L negative is good, cost 20)",
        "",
        "| arm | error | AUROC | budget delta_L (ask rate) | "
        "price delta_L (ask rate) |",
        "|---|---|---|---|---|",
    ]
    for name, arm in r["arms"].items():
        lines.append(
            "| %s | %s | %s | %s (%s) | %s (%s) |"
            % (name, fmt(arm["error_rate"]), fmt(arm["auroc"]),
               signed(arm["budget_door"]["delta_L"]),
               fmt(arm["budget_door"]["ask_rate"], 3),
               signed(arm["price_door"]["delta_L"]),
               fmt(arm["price_door"]["ask_rate"], 3)))
    lines += [
        "",
        "Triage-only gate cases are identical to margin_only "
        "(verified in the run); its ranking is measured below, "
        "not as a gate arm.",
        "",
        "### Comparisons (paired bootstrap, 2,000 resamples)",
        "",
        "| comparison | budget diff [95% CI] | verdict | "
        "price diff [95% CI] | AUROC diff [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for key, entry in r["comparisons"].items():
        budget = entry["budget"]
        word = verdict_word(budget["diff"], budget["ci95"])
        if key == "earned_penalty_minus_margin_only" \
                and earned["verdict"] == "abstain":
            word = "abstained -- margin-only preserved"
        lines.append(
            "| %s | %s [%s, %s] | %s | %s [%s, %s] | %s "
            "[%s, %s] |"
            % (key, signed(budget["diff"]),
               signed(budget["ci95"][0]),
               signed(budget["ci95"][1]), word,
               signed(entry["price"]["diff"]),
               signed(entry["price"]["ci95"][0]),
               signed(entry["price"]["ci95"][1]),
               signed(entry["auroc"]["diff"]),
               signed(entry["auroc"]["ci95"][0]),
               signed(entry["auroc"]["ci95"][1])))
    triage = r["triage"]
    lines += [
        "",
        "### Triage-only ranking (top 10% of test cases)",
        "",
        "Base fused error rate %s. Top decile by disagreement "
        "(n=%d): error rate %s, captures %s of all errors "
        "(enrichment %sx). Top decile by lowest fused margin: "
        "error rate %s, captures %s (enrichment %sx). Triage "
        "changes no scores and makes no gate decision; this "
        "prices it as a review queue only."
        % (fmt(triage["base_error_rate"]),
           triage["disagreement_top"]["n"],
           fmt(triage["disagreement_top"]["error_rate"]),
           fmt(triage["disagreement_top"]["error_capture"]),
           fmt(triage["disagreement_top"]["enrichment"], 2),
           fmt(triage["margin_top"]["error_rate"]),
           fmt(triage["margin_top"]["error_capture"]),
           fmt(triage["margin_top"]["enrichment"], 2)),
        "",
    ]
    degenerate = []
    for name, arm in r["arms"].items():
        for door in ("budget_door", "price_door"):
            if arm[door]["degeneracy"]:
                degenerate.append("- %s %s: %s"
                                  % (name, door,
                                     arm[door]["degeneracy"]))
    if degenerate:
        lines += ["Degenerate doors (reported, not hidden):",
                  ""] + degenerate + [""]
    return lines


def make_report(results):
    lines = [
        "# Multisource (conflicting evidence) revival: earned "
        "penalty, triage-only, reliability weights",
        "",
        "Protocol frozen before the run: `PROTOCOL.md`. Same "
        "four datasets, splits, sources and gate as the prior "
        "runs (always-on penalty budget diff: BANKING77 "
        "-0.2016 helped; AG News +0.0037, FEVER -0.0433 with "
        "dissent anti-predicting at AUROC 0.4026, HotpotQA "
        "+0.0143 -- not demonstrated). Earned penalty applies "
        "strength 1.0 only if calibration dissent predicts "
        "error (disagreement AUROC >= 0.55, disagree error "
        "above agree error, >= 30 known-gold cases per "
        "subset), else abstains at strength 0. Reliability "
        "weights are proportional to Laplace-smoothed "
        "calibration accuracy. Same test sets with prior "
        "results known: guard-behaviour check, not independent "
        "confirmation.",
        "",
        "## Summary",
        "",
        "| dataset | earned verdict (cal AUROC) | earned vs "
        "margin budget diff [95% CI] | reliability vs margin "
        "budget diff [95% CI] | triage top-decile enrichment "
        "(disagreement vs margin) |",
        "|---|---|---|---|---|",
    ]
    for r in results["datasets"]:
        earned = r["calibration"]["earned_equal_weights"]
        e = r["comparisons"]["earned_penalty_minus_margin_only"]
        rel = r["comparisons"][
            "reliability_margin_only_minus_margin_only"]
        triage = r["triage"]
        lines.append(
            "| %s | %s (%s) | %s [%s, %s] | %s [%s, %s] | %sx "
            "vs %sx |"
            % (r["title"], earned["verdict"],
               fmt(earned["auroc_disagreement"], 3),
               signed(e["budget"]["diff"]),
               signed(e["budget"]["ci95"][0]),
               signed(e["budget"]["ci95"][1]),
               signed(rel["budget"]["diff"]),
               signed(rel["budget"]["ci95"][0]),
               signed(rel["budget"]["ci95"][1]),
               fmt(triage["disagreement_top"]["enrichment"], 2),
               fmt(triage["margin_top"]["enrichment"], 2)))
    lines.append("")
    for r in results["datasets"]:
        lines += dataset_report(r)
    lines += [
        "## Reading (protocol decision rules)",
        "",
        "Per dataset, \"helps\"/\"harms\" need the budget-door "
        "difference negative/positive with its paired 95% "
        "interval excluding 0; an abstaining earned arm is "
        "exactly margin-only and is reported as abstention, "
        "never as helping. The earned penalty is a guard, not "
        "a new signal: where it applies it reproduces the "
        "always-on arm, where it abstains it reproduces "
        "margin-only. Its value, if any, is refusing to buy "
        "the penalty where calibration dissent does not "
        "predict error -- and its stated limit is that dissent "
        "predicting error does not imply the penalty beats "
        "the fused margin. Reliability weighting and triage "
        "are read under their own rules in PROTOCOL.md; "
        "negatives above stand as found.",
        "",
        "## Limits",
        "",
        "Same test sets as the prior runs, prior results known "
        "when the criterion (AUROC >= 0.55, subset >= 30) and "
        "the accuracy-proportional formula were chosen. Two "
        "correlated sources per dataset. Earned verdict, "
        "reliability weights and gate thresholds all come "
        "from the same calibration split; bootstrap holds all "
        "three fixed, so intervals exclude verdict-flip and "
        "calibration noise. Four datasets, four verdicts, no "
        "pooled headline.",
        "",
        "Reproduce: `python run.py` (builders imported from "
        "`../../multisource-2026-12-22/` and "
        "`../../validation-extension-2026-12-22/multisource/`; "
        "pyarrow needed only for the HotpotQA parquet).",
        "",
    ]
    return "\n".join(lines)


def main():
    datasets = []
    for builder in (build_banking77, EXT.build_agnews,
                    EXT.build_fever, EXT.build_hotpotqa):
        datasets.append(run_dataset(builder()))
    results = {
        "protocol": "PROTOCOL.md frozen 2026-12-22 before run",
        "seed": SEED,
        "datasets": datasets,
    }
    (HERE / "results.json").write_text(
        json.dumps(results, indent=2) + "\n")
    report = make_report(results)
    (HERE / "REPORT.md").write_text(report)
    # Re-read from disk and check headline numbers are present.
    saved = json.loads((HERE / "results.json").read_text())
    text = (HERE / "REPORT.md").read_text()
    for r in saved["datasets"]:
        for key, entry in r["comparisons"].items():
            needle = signed(entry["budget"]["diff"])
            assert needle in text, (r["key"], key, needle)
        assert r["calibration"]["earned_equal_weights"][
            "verdict"] in text
    log("wrote results.json and REPORT.md; report numbers "
        "verified against results.json")


if __name__ == "__main__":
    main()
