"""Score-free validation: hide scores, resample labels, gate on votes.

Protocol frozen in PROTOCOL.md before this run. Data are the logged
scores from experiments/real-data-2026-12-22/ and
experiments/hotpotqa/ (gitignored, re-downloadable via those
scripts). Writes results.json and REPORT.md here.
Run: python3 run.py
"""
import csv
import json
import math
import os
import random
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from commit_or_ask import (  # noqa: E402
    Gate, evaluate, fit_temperature, from_agreement, net_delta_l,
    read_logged_scores, text_signals,
)

warnings.filterwarnings("ignore")
SEED = 20261222
REPLICATES = 5


def load_sources():
    rd = os.path.join(REPO, "experiments", "real-data-2026-12-22")
    sources = {}

    r = read_logged_scores(os.path.join(
        rd, "banking77", "data", "logged_top10_pooled.csv"))
    sources["banking77"] = dict(
        cases=r.cases, gold=r.gold, labels=r.labels,
        cal_n=1998, score_type="logits",
        note="top-10 truncated NB logits")

    r = read_logged_scores(os.path.join(
        rd, "agnews", "data", "logged_scores.csv"))
    idx = list(range(len(r.cases)))
    random.Random(SEED).shuffle(idx)
    half = len(idx) // 2
    order = idx[:half] + idx[half:]
    sources["agnews"] = dict(
        cases=[r.cases[i] for i in order],
        gold=[r.gold[i] for i in order],
        labels=[r.labels[i] for i in order],
        cal_n=half, score_type="scores",
        note="centroid cosine scores, seeded half split",
        text_order=order)

    r = read_logged_scores(os.path.join(
        rd, "fever", "data", "logged_scores.csv"))
    sources["fever"] = dict(
        cases=r.cases, gold=r.gold, labels=r.labels,
        cal_n=1499, score_type="logits", note="NB logits")

    with open(os.path.join(REPO, "experiments", "hotpotqa", "data",
                           "hop2_cases.json")) as fh:
        hop2 = json.load(fh)
    idx = list(range(len(hop2)))
    random.Random(SEED).shuffle(idx)
    half = len(idx) // 2
    order = idx[:half] + idx[half:]
    sources["hotpotqa"] = dict(
        cases=[hop2[i]["scores"] if len(hop2[i]["scores"]) > 1
               else hop2[i]["scores"] + [min(hop2[i]["scores"]) - 1]
               for i in order],
        gold=[hop2[i]["gold"] for i in order],
        labels=[[str(j) for j in range(max(2, len(
            hop2[i]["scores"])))] for i in order],
        cal_n=half, score_type="scores",
        note="hop-2 TF-IDF scores, seeded half split")
    return sources


def softmax(scores, temperature=1.0):
    scaled = [s / temperature for s in scores]
    top = max(scaled)
    weights = [math.exp(s - top) for s in scaled]
    total = sum(weights)
    return [w / total for w in weights]


def draw_labels(probs, labels, n, rng):
    cumulative, acc = [], 0.0
    for p in probs:
        acc += p
        cumulative.append(acc)
    out = []
    for _ in range(n):
        u = rng.random()
        j = next(i for i, c in enumerate(cumulative) if u <= c)
        out.append(labels[j])
    return out


def gate_numbers(cal_cases, cal_gold, test_cases, test_gold,
                 score_type):
    gate = Gate(signal="margin", cost_ratio=20,
                score_type=score_type)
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
        "delta_L_budget10": budget["delta_L"],
        "ask_rate_budget10": budget["ask_rate"],
    }


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def run_source(name, src):
    cal_n = src["cal_n"]
    cal, test = src["cases"][:cal_n], src["cases"][cal_n:]
    cal_gold, test_gold = src["gold"][:cal_n], src["gold"][cal_n:]
    cal_labels = src["labels"][:cal_n]
    test_labels = src["labels"][cal_n:]
    out = {"note": src["note"], "n_cal": cal_n,
           "n_test": len(test), "score_type": src["score_type"]}
    out["score_based"] = gate_numbers(
        cal, cal_gold, test, test_gold, src["score_type"])

    # Gold as labels, for from_agreement. Known-wrong stays.
    def gold_labels(gold, labels):
        return [g if isinstance(g, str) else lab[g]
                for g, lab in zip(gold, labels)]

    cal_gold_lab = gold_labels(cal_gold, cal_labels)
    test_gold_lab = gold_labels(test_gold, test_labels)
    temperature = fit_temperature(cal, cal_gold)["temperature"]
    out["fitted_temperature"] = temperature

    for mode, temp in (("raw_softmax", 1.0),
                       ("calibrated_T", temperature)):
        cal_probs = [softmax(c, temp) for c in cal]
        test_probs = [softmax(c, temp) for c in test]
        for n_samples in (5, 10):
            rows = []
            for rep in range(REPLICATES):
                rng = random.Random(SEED + rep)
                cal_samples = [draw_labels(p, lab, n_samples, rng)
                               for p, lab in zip(cal_probs,
                                                 cal_labels)]
                test_samples = [draw_labels(p, lab, n_samples, rng)
                                for p, lab in zip(test_probs,
                                                  test_labels)]
                cal_ad = from_agreement(cal_samples,
                                        gold=cal_gold_lab)
                test_ad = from_agreement(test_samples,
                                         gold=test_gold_lab)
                nums = gate_numbers(cal_ad.cases, cal_ad.gold,
                                    test_ad.cases, test_ad.gold,
                                    "probabilities")
                nums["unanimous_share"] = sum(
                    1 for s in test_samples
                    if len(set(s)) == 1) / len(test_samples)
                rows.append(nums)
            cell = {k: mean(rows, k) for k in rows[0]}
            cell["net_delta_L_budget10"] = {
                str(cost): net_delta_l(cell["delta_L_budget10"],
                                       n_samples, cost)
                for cost in (0.01, 0.1, 1.0)}
            out["%s_n%d" % (mode, n_samples)] = cell
        # candidate="first": original = argmax label, rest sampled.
        cal_first = [lab[max(range(len(c)), key=lambda j: c[j])]
                     for c, lab in zip(cal, cal_labels)]
        test_first = [lab[max(range(len(c)), key=lambda j: c[j])]
                      for c, lab in zip(test, test_labels)]
        for n_samples in (5, 10):
            rows = []
            for rep in range(REPLICATES):
                rng = random.Random(SEED + rep)
                cal_samples = [
                    [first] + draw_labels(p, lab, n_samples - 1, rng)
                    for first, p, lab in zip(cal_first, cal_probs,
                                             cal_labels)]
                test_samples = [
                    [first] + draw_labels(p, lab, n_samples - 1, rng)
                    for first, p, lab in zip(test_first, test_probs,
                                             test_labels)]
                cal_ad = from_agreement(cal_samples,
                                        gold=cal_gold_lab,
                                        candidate="first")
                test_ad = from_agreement(test_samples,
                                         gold=test_gold_lab,
                                         candidate="first")
                nums = gate_numbers(cal_ad.cases, cal_ad.gold,
                                    test_ad.cases, test_ad.gold,
                                    "scores")
                nums["unanimous_share"] = sum(
                    1 for s in test_samples
                    if len(set(s)) == 1) / len(test_samples)
                rows.append(nums)
            cell = {k: mean(rows, k) for k in rows[0]}
            cell["net_delta_L_budget10"] = {
                str(cost): net_delta_l(cell["delta_L_budget10"],
                                       n_samples, cost)
                for cost in (0.01, 0.1, 1.0)}
            out["%s_first_n%d" % (mode, n_samples)] = cell
    return out


def auroc_of(values, errors):
    pairs = sorted(zip(values, errors))
    ranks, i = {}, 0
    vals = [p[0] for p in pairs]
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    n_pos = sum(errors)
    n_neg = len(errors) - n_pos
    if not n_pos or not n_neg:
        return None
    rank_pos = sum(ranks[k] for k, (_, e) in enumerate(pairs) if e)
    return (rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def weak_text(sources):
    rd = os.path.join(REPO, "experiments", "real-data-2026-12-22")
    out = {}

    def score(texts, cases, gold):
        errors = [max(range(len(c)), key=lambda j: c[j]) != g
                  for c, g in zip(cases, gold)
                  if isinstance(g, int)]
        keep = [i for i, g in enumerate(gold)
                if isinstance(g, int)]
        sigs = [text_signals(texts[i]) for i in keep]
        return {
            "n": len(keep),
            "auroc_weak_uncertainty": auroc_of(
                [s["weak_uncertainty"] for s in sigs], errors),
            "auroc_words": auroc_of(
                [s["words"] for s in sigs], errors),
            "mean_hedges": sum(s["hedge_count"] for s in sigs)
            / len(sigs),
        }

    with open(os.path.join(rd, "banking77", "data", "test.csv"),
              newline="", encoding="utf-8") as fh:
        texts = [row["text"] for row in csv.DictReader(fh)]
    src = sources["banking77"]
    out["banking77"] = score(texts, src["cases"][src["cal_n"]:],
                             src["gold"][src["cal_n"]:])

    texts = []
    with open(os.path.join(rd, "agnews", "data", "test.csv"),
              newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            texts.append(row[1] + " " + row[2])
    src = sources["agnews"]
    order = src["text_order"][src["cal_n"]:]
    out["agnews"] = score([texts[i] for i in order],
                          src["cases"][src["cal_n"]:],
                          src["gold"][src["cal_n"]:])

    with open(os.path.join(rd, "fever", "data",
                           "fever_sample.json")) as fh:
        fever = json.load(fh)
    # fever log order is cal_rows + test_rows from split_by_claim;
    # claim texts are not in that order in the cache, so the weak
    # signal is scored on the validation rows against their own
    # labels' majority baseline is meaningless -- instead score
    # claim length/hedging vs label==NOT ENOUGH INFO as a sanity
    # check only, labelled as such.
    rows = fever["validation"]
    errors = [r["label"] == "NOT ENOUGH INFO" for r in rows]
    sigs = [text_signals(r["claim"]) for r in rows]
    out["fever_claim_vs_nei"] = {
        "n": len(rows),
        "auroc_weak_uncertainty": auroc_of(
            [s["weak_uncertainty"] for s in sigs], errors),
        "auroc_words": auroc_of([s["words"] for s in sigs], errors),
        "note": "sanity check vs NOT ENOUGH INFO label, not vs "
                "model error (claim order in log != cache order)",
    }
    return out


def main():
    sources = load_sources()
    results = {name: run_source(name, src)
               for name, src in sources.items()}
    results["weak_text"] = weak_text(sources)
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    lines = [
        "# Score-free validation (2026-12-22)",
        "",
        "Protocol frozen in PROTOCOL.md before the run. Scores "
        "hidden; labels resampled from raw softmax and from "
        "temperature-calibrated softmax (T fitted on calibration "
        "only); vote shares gated as probabilities. Means over "
        "%d replicates. delta_L negative is good; budget door "
        "ask_budget=0.10 priced at cost_ratio=20." % REPLICATES,
        "",
    ]
    for name, r in results.items():
        if name == "weak_text":
            continue
        sb = r["score_based"]
        lines += [
            "## %s (%s; cal %d / test %d)" % (
                name, r["note"], r["n_cal"], r["n_test"]),
            "",
            "| signal | AUROC | err | dL cost20 | ask | "
            "dL budget10 | ask | unanimous |",
            "|---|---|---|---|---|---|---|---|",
            "| scores (hidden) | %.3f | %.3f | %.3f | %.3f | "
            "%.3f | %.3f | - |" % (
                sb["auroc"], sb["error_rate"],
                sb["delta_L_cost20"], sb["ask_rate_cost20"],
                sb["delta_L_budget10"], sb["ask_rate_budget10"]),
        ]
        for mode in ("raw_softmax", "calibrated_T"):
            for n in (5, 10):
                for suffix in ("", "_first"):
                    c = r["%s%s_n%d" % (mode, suffix, n)]
                    lines.append(
                        "| agreement %s%s n=%d | %.3f | %.3f | "
                        "%.3f | %.3f | %.3f | %.3f | %.3f |" % (
                            mode, suffix, n, c["auroc"],
                            c["error_rate"], c["delta_L_cost20"],
                            c["ask_rate_cost20"],
                            c["delta_L_budget10"],
                            c["ask_rate_budget10"],
                            c["unanimous_share"]))
        lines += [
            "",
            "Fitted temperature T=%.3g. Net budget-door delta_L "
            "(n=5, calibrated) at call cost 0.01/0.1/1.0 asks: "
            "%.3f / %.3f / %.3f." % (
                r["fitted_temperature"],
                r["calibrated_T_n5"]["net_delta_L_budget10"]["0.01"],
                r["calibrated_T_n5"]["net_delta_L_budget10"]["0.1"],
                r["calibrated_T_n5"]["net_delta_L_budget10"]["1.0"]),
            "",
        ]
    lines += ["## Weak text signal", ""]
    for name, w in results["weak_text"].items():
        lines.append(
            "- %s: n=%d, AUROC weak_uncertainty=%.3f, "
            "AUROC word count=%.3f%s" % (
                name, w["n"], w["auroc_weak_uncertainty"],
                w["auroc_words"],
                (" (%s)" % w["note"]) if "note" in w else ""))
    lines += [
        "",
        "Limits: this simulates stochastic resampling from a "
        "distribution derived from the hidden scores. It does "
        "not measure paraphrase/perturbation agreement on a live "
        "system, where perturbation strength sets the signal. "
        "Plurality-of-samples is the commit candidate, so error "
        "rates differ from argmax-of-scores by construction.",
        "",
    ]
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
