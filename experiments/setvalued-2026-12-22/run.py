"""Set-valued validation: gate the committed set, held-out.

Protocol frozen in PROTOCOL.md before this run. Data are cached
logged scores from experiments/real-data-2026-12-22/ and the
HotpotQA validation parquet in experiments/hotpotqa/data/
(gitignored, re-downloadable via those scripts). HotpotQA needs
pyarrow to read the parquet. Writes results.json and REPORT.md
here. Run: python3 run.py
"""
import importlib.util
import json
import os
import random
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from commit_or_ask import (  # noqa: E402
    SET_SIGNALS, SetGate, evaluate_setvalued, from_ranked_sets,
    read_logged_scores, set_is_wrong,
)

warnings.filterwarnings("ignore")
SEED = 20261222


def load_hotpotqa():
    """Top-k paragraph sets; TF-IDF hop-1 scores reused as-is
    from experiments/hotpotqa/run_hotpotqa.py."""
    spec = importlib.util.spec_from_file_location(
        "run_hotpotqa",
        os.path.join(REPO, "experiments", "hotpotqa",
                     "run_hotpotqa.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import pyarrow.parquet as pq
    table = pq.read_table(os.path.join(
        REPO, "experiments", "hotpotqa", "data",
        "validation.parquet"))
    rows = table.to_pylist()
    cases, gold_sets, labels = [], [], []
    for row in rows:
        question = module.Question(row)
        cand, scores = question.hop_scores(None)
        cases.append(scores)
        labels.append([question.titles[i] for i in cand])
        gold_sets.append([j for j, i in enumerate(cand)
                          if question.is_gold(i)])
    idx = list(range(len(cases)))
    random.Random(SEED).shuffle(idx)
    half = len(idx) // 2
    order = idx[:half] + idx[half:]
    return dict(
        cases=[cases[i] for i in order],
        gold_sets=[gold_sets[i] for i in order],
        labels=[labels[i] for i in order],
        cal_n=half, score_type="scores",
        note="TF-IDF question vs 10 paragraphs, seeded half split",
        gold_size_counts={
            str(size): sum(1 for g in gold_sets if len(g) == size)
            for size in sorted({len(g) for g in gold_sets})})


def load_logged(path, cal_n, score_type, note):
    result = read_logged_scores(path)
    gold_sets = [[g] if isinstance(g, int) else g
                 for g in result.gold]
    return dict(cases=result.cases, gold_sets=gold_sets,
                labels=result.labels, cal_n=cal_n,
                score_type=score_type, note=note)


def load_sources():
    rd = os.path.join(REPO, "experiments", "real-data-2026-12-22")
    return {
        "hotpotqa": load_hotpotqa(),
        "banking77": load_logged(
            os.path.join(rd, "banking77", "data",
                         "logged_top10_pooled.csv"),
            cal_n=1998, score_type="logits",
            note="top-10 truncated NB logits, split as logged"),
        "fever": load_logged(
            os.path.join(rd, "fever", "data", "logged_scores.csv"),
            cal_n=1499, score_type="logits",
            note="NB logits, 3 candidates, split as logged"),
    }


# (source, k, loss, primary?) -- frozen in PROTOCOL.md.
ARMS = [
    ("hotpotqa", 2, "missing", True),
    ("hotpotqa", 1, "any_false", False),
    ("hotpotqa", 3, "missing", False),
    ("banking77", 3, "missing", True),
    ("banking77", 5, "missing", False),
    ("fever", 2, "missing", True),
]


def auroc_of(confidences, wrong):
    """AUROC of low confidence predicting wrong (ties half)."""
    pairs = sorted(zip(confidences, wrong))
    ranks = {}
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    n_wrong = sum(wrong)
    n_right = len(wrong) - n_wrong
    if not n_wrong or not n_right:
        return None
    rank_wrong = sum(ranks[k] for k, (_, w) in enumerate(pairs) if w)
    return ((n_wrong * n_right + n_wrong * (n_wrong + 1) / 2
             - rank_wrong) / (n_wrong * n_right))


def run_arm(source_name, src, k, loss):
    cal_n = src["cal_n"]
    cal = from_ranked_sets(
        src["cases"][:cal_n], gold_sets=src["gold_sets"][:cal_n],
        labels=src["labels"][:cal_n], k=k)
    test = from_ranked_sets(
        src["cases"][cal_n:], gold_sets=src["gold_sets"][cal_n:],
        labels=src["labels"][cal_n:], k=k)
    out = {"source": source_name, "k": k, "loss": loss,
           "note": src["note"], "score_type": src["score_type"],
           "n_cal": cal_n, "n_test": len(test), "signals": {},
           "candidate_count_min_test":
               min(len(c.scores) for c in test),
           "candidate_count_max_test":
               max(len(c.scores) for c in test)}
    # Comparator: single-candidate top1-top2 margin (raw gap for
    # scores, probability gap otherwise via sorted scores here
    # is not the same scale -- use raw sorted gap only as a
    # ranking, which is all AUROC reads).
    wrong = []
    margin12 = []
    for case in test:
        w = set_is_wrong(case.committed, case.gold, loss)
        if w is None:
            continue
        ordered = sorted(case.scores, reverse=True)
        margin12.append(ordered[0] - ordered[1]
                        if len(ordered) > 1 else ordered[0])
        wrong.append(w)
    out["margin12_auroc"] = auroc_of(margin12, wrong)
    for signal in SET_SIGNALS:
        gate = SetGate(signal=signal, loss=loss, cost_ratio=20,
                       score_type=src["score_type"])
        gate.fit(cal, cost_ratios=[5], ask_budget=0.10)
        result = evaluate_setvalued(
            gate, test, cost_ratios=[5.0, 20.0],
            threshold_names=["ask_budget=0.1"],
            n_boot=1000, seed=0)
        budget = result["by_threshold"]["ask_budget=0.1"]
        price5 = result["by_cost_ratio"][5.0]
        price20 = result["by_cost_ratio"][20.0]
        out["signals"][signal] = {
            "auroc": result["auroc"],
            "wrong_set_rate": result[
                "wrong_set_rate_always_commit"],
            "budget_delta_L": budget["delta_L"],
            "budget_delta_L_ci": budget["delta_L_ci"],
            "budget_delta_vs_random":
                budget["delta_L_vs_random"],
            "budget_delta_vs_random_ci":
                budget["delta_L_vs_random_ci"],
            "budget_ask_rate": budget["ask_rate"],
            "budget_wrong_sets_per_100":
                budget["wrong_sets_per_100"],
            "price5_delta_L": price5["delta_L"],
            "price5_ask_rate": price5["ask_rate"],
            "price20_delta_L": price20["delta_L"],
            "price20_ask_rate": price20["ask_rate"],
            "price20_always_ask": price20["always_ask"],
        }
        out["set_diagnostics"] = result["set_diagnostics"]
        out["n_known_wrong_test"] = result["n_known_wrong"]
    return out


def fmt(value, digits=3):
    return "n/a" if value is None else "%.*f" % (digits, value)


def main():
    sources = load_sources()
    arms = []
    for source_name, k, loss, primary in ARMS:
        arm = run_arm(source_name, sources[source_name], k, loss)
        arm["primary"] = primary
        arms.append(arm)
    results = {"arms": arms,
               "hotpotqa_gold_size_counts":
                   sources["hotpotqa"]["gold_size_counts"]}
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)

    lines = [
        "# Set-valued validation (2026-12-22)",
        "",
        "Protocol frozen in PROTOCOL.md before the run. Budget "
        "door ask_budget=0.10 priced at cost_ratio=20 is the "
        "primary comparison; delta_L negative is good; CIs are "
        "95% bootstrap (1,000 resamples, threshold frozen). "
        "Primary signal predeclared: set_margin.",
        "",
    ]
    for arm in arms:
        lines += [
            "## %s top-%d, loss=%s%s (%s; cal %d / test %d)" % (
                arm["source"], arm["k"], arm["loss"],
                " [primary]" if arm["primary"] else " [secondary]",
                arm["note"], arm["n_cal"], arm["n_test"]),
            "",
            "Always-commit wrong-set rate %s; single-candidate "
            "top1-top2 margin AUROC vs wrong set %s; mean missing "
            "gold %s, mean false members %s, exact-set rate %s "
            "(recorded-gold cases)." % (
                fmt(arm["signals"]["set_margin"]["wrong_set_rate"]),
                fmt(arm["margin12_auroc"]),
                fmt(arm["set_diagnostics"]["mean_missing_gold"]),
                fmt(arm["set_diagnostics"]["mean_false_members"]),
                fmt(arm["set_diagnostics"]["exact_set_rate"])),
            "",
            "| signal | AUROC | budget dL [CI] | ask | wrong "
            "sets/100 | dL vs random [CI] | price5 dL (ask) | "
            "price20 dL (ask) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for signal in SET_SIGNALS:
            s = arm["signals"][signal]
            lines.append(
                "| %s | %s | %s [%s, %s] | %s | %s | %s [%s, %s] "
                "| %s (%s) | %s (%s)%s |" % (
                    signal, fmt(s["auroc"]),
                    fmt(s["budget_delta_L"]),
                    fmt(s["budget_delta_L_ci"][0]),
                    fmt(s["budget_delta_L_ci"][1]),
                    fmt(s["budget_ask_rate"]),
                    fmt(s["budget_wrong_sets_per_100"], 1),
                    fmt(s["budget_delta_vs_random"]),
                    fmt(s["budget_delta_vs_random_ci"][0]),
                    fmt(s["budget_delta_vs_random_ci"][1]),
                    fmt(s["price5_delta_L"]),
                    fmt(s["price5_ask_rate"]),
                    fmt(s["price20_delta_L"]),
                    fmt(s["price20_ask_rate"]),
                    " always-ask" if s["price20_always_ask"]
                    else ""))
        lines.append("")
    primary = {(a["source"], a["k"]): a for a in arms
               if a["primary"]}
    hp = primary[("hotpotqa", 2)]["signals"]
    bk = primary[("banking77", 3)]["signals"]
    fv = primary[("fever", 2)]["signals"]
    lines += [
        "## Interpretation (post-run)",
        "",
        "The predeclared primary signal failed where scores are "
        "saturated probabilities. set_margin AUROC %s on "
        "BANKING77 top-3 and %s on FEVER top-2 -- inverted: "
        "when the top candidate takes ~all the mass, weakest "
        "member and boundary gap are ~0, and larger values mean "
        "a flatter distribution, i.e. a harder case. Its budget "
        "door there is worse than random (BANKING77 dL %s, vs "
        "random %s; FEVER dL %s with CI including 0, vs random "
        "%s). Coverage (mass in set) won the budget door on all "
        "three primary arms (HotpotQA %s, BANKING77 %s, FEVER "
        "%s, all CIs excluding 0 and beating random), including "
        "HotpotQA cosines where set_margin had the best AUROC "
        "(%s vs coverage %s) but not the best budget saving. "
        "mean_member is coverage/k exactly on probability "
        "scales with fixed k (identical rows on BANKING77/"
        "FEVER), not a separate signal there. The single-"
        "candidate top1-top2 margin ranks wrong sets near "
        "chance on HotpotQA top-2 (%s) -- the second paragraph "
        "is invisible to it -- and well on BANKING77 (%s), "
        "where top-1 confidence proxies mass-in-top-3. Price "
        "doors at cost_ratio=20 ask ~everything wherever the "
        "wrong-set rate is high (HotpotQA ask %s), pricing "
        "always-asking; the budget door is the deployable "
        "comparison, as in prior runs. Design response, "
        "disclosed in PROTOCOL.md addendum 2: default signal "
        "is coverage, fit() warns on a calibration-inverted "
        "signal." % (
            fmt(bk["set_margin"]["auroc"]),
            fmt(fv["set_margin"]["auroc"]),
            fmt(bk["set_margin"]["budget_delta_L"]),
            fmt(bk["set_margin"]["budget_delta_vs_random"]),
            fmt(fv["set_margin"]["budget_delta_L"]),
            fmt(fv["set_margin"]["budget_delta_vs_random"]),
            fmt(hp["coverage"]["budget_delta_L"]),
            fmt(bk["coverage"]["budget_delta_L"]),
            fmt(fv["coverage"]["budget_delta_L"]),
            fmt(hp["set_margin"]["auroc"]),
            fmt(hp["coverage"]["auroc"]),
            fmt(primary[("hotpotqa", 2)]["margin12_auroc"]),
            fmt(primary[("banking77", 3)]["margin12_auroc"]),
            fmt(hp["coverage"]["price20_ask_rate"])),
        "",
    ]
    lines += [
        "HotpotQA gold-set sizes in the cached validation split: "
        "%s (paragraph indices whose title is a supporting "
        "title; duplicate titles can make a gold set larger "
        "than 2)." % json.dumps(
            results["hotpotqa_gold_size_counts"]),
        "",
        "Limits: TF-IDF is a weak retriever, NB logits are "
        "saturated, BANKING77 scores are a truncated top-10 "
        "(coverage mass renormalised over 10 of 77 candidates). "
        "HotpotQA top-2 cannot distinguish loss modes "
        "(|committed| = |gold| = 2 for nearly all cases: "
        "missing = any_false = exact there); exact/any_false as "
        "distinct modes get real-data evidence only from the "
        "HotpotQA top-1 any_false secondary arm, the rest is "
        "unit/synthetic. No source has variable-size multi-label "
        "gold. Ask resolves the set at reliability 1.0 in these "
        "numbers. Binary set loss: missing three gold members "
        "costs the same as missing one.",
        "",
    ]
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
