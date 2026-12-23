"""Anomaly-flag validation extension: AG News, FEVER, HotpotQA.

Protocol frozen in PROTOCOL.md before this run. Mirrors the
BANKING77 arms (experiments/anomaly-2026-12-22/): clean held-out
false positives by kind; 200 boosted copies (+10 primary, +3
sensitivity); 200 exact duplicates; 200 jittered duplicates
(sigma 0.01 primary, 0.1 sensitivity); library defaults
throughout, only score_type declared per source. Predeclared
raw-scale sensitivity arms on the two cosine-score sources
(boost +0.10/+0.03, jitter sigma 0.001). No scale arm (done on
BANKING77). Writes results.json and REPORT.md here.
Run: python3 run.py
"""
import collections
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from commit_or_ask import read_logged_scores  # noqa: E402
from commit_or_ask.anomaly import (  # noqa: E402
    ANOMALY_CAVEAT, ANOMALY_KINDS, anomaly_flags,
)

SEED = 20261222
N_INJECT = 200

ARM_ORDER = (
    "boosted_plus10", "boosted_plus3",
    "boosted_plus0.1_raw", "boosted_plus0.03_raw",
    "duplicated_exact",
    "jittered_sigma0.01", "jittered_sigma0.1",
    "jittered_sigma0.001",
)


def load_sources():
    rd = os.path.join(REPO, "experiments", "real-data-2026-12-22")
    sources = {}

    r = read_logged_scores(os.path.join(
        rd, "agnews", "data", "logged_scores.csv"))
    idx = list(range(len(r.cases)))
    random.Random(SEED).shuffle(idx)
    half = len(idx) // 2
    order = idx[:half] + idx[half:]
    sources["agnews"] = dict(
        cases=[r.cases[i] for i in order],
        labels=[r.labels[i] for i in order],
        cal_n=half, score_type="scores",
        data="AG News logged TF-IDF centroid cosine scores "
             "(not NB logits; NB was not logged), 4 candidates, "
             "scores rounded to 6 decimals in the log; seeded "
             "shuffle half/half (score-free split): reference "
             "%d, clean held-out %d" % (half, len(order) - half))

    r = read_logged_scores(os.path.join(
        rd, "fever", "data", "logged_scores.csv"))
    sources["fever"] = dict(
        cases=r.cases, labels=r.labels, cal_n=1499,
        score_type="logits",
        data="FEVER logged multinomial NB log-joint scores, "
             "3 candidates, full float precision; order as "
             "written (calibration block then test block): "
             "reference 1499, clean held-out %d"
             % (len(r.cases) - 1499))

    with open(os.path.join(REPO, "experiments", "hotpotqa",
                           "data", "hop2_cases.json")) as fh:
        hop2 = json.load(fh)
    hop2 = [c for c in hop2 if len(c["scores"]) >= 2]
    idx = list(range(len(hop2)))
    random.Random(SEED).shuffle(idx)
    half = len(idx) // 2
    order = idx[:half] + idx[half:]
    sources["hotpotqa"] = dict(
        cases=[hop2[i]["scores"] for i in order],
        labels=[[str(j) for j in range(len(hop2[i]["scores"]))]
                for i in order],
        cal_n=half, score_type="scores",
        data="HotpotQA hop-2 TF-IDF cosine scores after a gold "
             "hop-1 commit, positional slot labels (candidate "
             "identity not in file), 21 single-candidate cases "
             "excluded, 2-9 candidates (mostly 9); seeded "
             "shuffle half/half: reference %d, clean held-out %d"
             % (half, len(order) - half))
    return sources


def _centred_cosine(a, b):
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    va = [x - ma for x in a]
    vb = [x - mb for x in b]
    denom = math.sqrt(sum(x * x for x in va)
                      * sum(y * y for y in vb))
    if denom == 0:
        return 0.0
    return sum(x * y for x, y in zip(va, vb)) / denom


def rates(rows, indices):
    """Flag rate overall and by kind over the given row indices."""
    out = {"n": len(indices)}
    flagged = sum(1 for i in indices if rows[i]["flagged"])
    out["flagged"] = flagged
    out["flag_rate"] = flagged / len(indices) if indices else None
    out["by_kind"] = {}
    for kind in ANOMALY_KINDS:
        count = sum(1 for i in indices if kind in rows[i]["kinds"])
        out["by_kind"][kind] = {
            "count": count,
            "rate": count / len(indices) if indices else None}
    return out


def run_arm(name, clean_cases, clean_labels, reference, injected,
            injected_labels, score_type):
    cases = clean_cases + injected
    labels = clean_labels + injected_labels
    result = anomaly_flags(cases, labels=labels,
                           reference_cases=reference,
                           score_type=score_type)
    rows = result["rows"]
    n_clean = len(clean_cases)
    detection = rates(rows, list(range(n_clean, len(cases))))
    collateral = rates(rows, list(range(n_clean)))
    n_flagged = result["summary"]["n_flagged"]
    return {
        "arm": name,
        "n_batch": len(cases),
        "n_injected": len(injected),
        "detection": detection,
        "collateral_clean": collateral,
        "overall_flag_rate": result["summary"]["flag_rate"],
        "precision_among_flagged": (
            detection["flagged"] / n_flagged if n_flagged else None),
        "diagnostics": result["summary"]["diagnostics"],
        "warnings": result["summary"]["warnings"],
    }


def run_source(name, src):
    cal_n = src["cal_n"]
    reference = src["cases"][:cal_n]
    test_cases = src["cases"][cal_n:]
    test_labels = src["labels"][cal_n:]
    score_type = src["score_type"]
    out = {
        "data": src["data"],
        "score_type": score_type,
        "n_reference": cal_n,
        "n_test": len(test_cases),
        "candidate_counts": dict(sorted(collections.Counter(
            len(c) for c in src["cases"]).items())),
        "arms": {},
    }

    clean = anomaly_flags(test_cases, labels=test_labels,
                          reference_cases=reference,
                          score_type=score_type)
    out["reference_cuts"] = clean["summary"]["reference"]["cuts"]
    out["parameters"] = clean["summary"]["parameters"]
    out["arms"]["clean_held_out"] = {
        "arm": "clean_held_out",
        "n_batch": len(test_cases),
        "false_positive": rates(
            clean["rows"], list(range(len(test_cases)))),
        "diagnostics": clean["summary"]["diagnostics"],
        "warnings": clean["summary"]["warnings"],
    }
    print(name, "clean FP rate %.4f (%d/%d)" % (
        out["arms"]["clean_held_out"]["false_positive"]
        ["flag_rate"],
        out["arms"]["clean_held_out"]["false_positive"]
        ["flagged"], len(test_cases)), flush=True)

    def sources(offset):
        return random.Random(SEED + offset).sample(
            range(len(test_cases)), N_INJECT)

    def boosted(delta):
        injected, injected_labels = [], []
        for i in sources(1):
            case = list(test_cases[i])
            top = max(range(len(case)), key=lambda j: case[j])
            case[top] += delta
            injected.append(case)
            injected_labels.append(test_labels[i])
        return injected, injected_labels

    def jittered(sigma):
        # Post-run diagnostics (PROTOCOL.md addendum): direct
        # centred cosine copy vs its own original, separating
        # the cosine threshold from bucket/cap misses.
        rng = random.Random(SEED + 103)
        injected, injected_labels = [], []
        cosines, top2_kept = [], 0
        for i in sources(3):
            copy = [x + rng.gauss(0, sigma)
                    for x in test_cases[i]]
            injected.append(copy)
            injected_labels.append(test_labels[i])
            cosines.append(_centred_cosine(test_cases[i], copy))
            rank = lambda c: tuple(sorted(  # noqa: E731
                range(len(c)), key=lambda k: -c[k])[:2])
            top2_kept += rank(test_cases[i]) == rank(copy)
        diag = {
            "direct_cosine_ge_0.999": sum(
                1 for c in cosines if c >= 0.999),
            "direct_cosine_median": statistics.median(cosines),
            "top2_order_retained": top2_kept,
            "n": len(cosines),
        }
        return injected, injected_labels, diag

    def plain(pair):
        return pair[0], pair[1], None

    arms = [("boosted_plus10", plain(boosted(10.0))),
            ("boosted_plus3", plain(boosted(3.0)))]
    if score_type == "scores":
        arms += [("boosted_plus0.1_raw", plain(boosted(0.10))),
                 ("boosted_plus0.03_raw", plain(boosted(0.03)))]
    arms.append(("duplicated_exact", plain(
        ([list(test_cases[i]) for i in sources(2)],
         [test_labels[i] for i in sources(2)]))))
    arms += [("jittered_sigma0.01", jittered(0.01)),
             ("jittered_sigma0.1", jittered(0.1))]
    if score_type == "scores":
        arms.append(("jittered_sigma0.001", jittered(0.001)))

    for arm_name, (injected, injected_labels, diag) in arms:
        out["arms"][arm_name] = run_arm(
            arm_name, test_cases, test_labels, reference,
            injected, injected_labels, score_type)
        if diag is not None:
            out["arms"][arm_name]["post_run_diagnostics"] = diag
        print(name, arm_name, "detection %.3f collateral %.4f "
              "precision %s" % (
                  out["arms"][arm_name]["detection"]["flag_rate"],
                  out["arms"][arm_name]["collateral_clean"]
                  ["flag_rate"],
                  out["arms"][arm_name]
                  ["precision_among_flagged"]), flush=True)
    return out


def main():
    results = {
        "protocol": "PROTOCOL.md (frozen before run)",
        "seed": SEED,
        "n_inject_per_arm": N_INJECT,
        "caveat": ANOMALY_CAVEAT,
        "sources": {},
    }
    for name, src in load_sources().items():
        results["sources"][name] = run_source(name, src)
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write(render_report(results))
    print("wrote results.json and REPORT.md")


def _pct(rate):
    return "n/a" if rate is None else "%.1f%%" % (100 * rate)


SOURCE_TITLES = {
    "agnews": "AG News — centroid cosine scores, 4 candidates",
    "fever": "FEVER — NB logits, 3 candidates",
    "hotpotqa": "HotpotQA hop-2 — TF-IDF cosine scores, "
                "mostly 9 candidates",
}


def render_source(name, s):
    clean = s["arms"]["clean_held_out"]["false_positive"]
    lines = [
        "## %s" % SOURCE_TITLES[name],
        "",
        "%s. `score_type=\"%s\"`."
        % (s["data"], s["score_type"]),
        "",
        "Reference cuts (q=0.995):",
        "",
        "| candidates | basis | reference n | margin cut | "
        "top1 cut |",
        "|---|---|---|---|---|",
    ]
    for cut in s["reference_cuts"]:
        lines.append(
            "| %d | %s | %d | %.6g | %.6g |"
            % (cut["n_candidates"], cut["basis"],
               cut["n_reference"], cut["margin_cut"],
               cut["top1_cut"]))
    lines += [
        "",
        "Clean held-out: flagged %d of %d — **false-positive "
        "rate %s**."
        % (clean["flagged"], clean["n"], _pct(clean["flag_rate"])),
        "",
        "| kind | clean FP count | clean FP rate |",
        "|---|---|---|",
    ]
    for kind in ANOMALY_KINDS:
        entry = clean["by_kind"][kind]
        lines.append("| %s | %d | %s |"
                     % (kind, entry["count"], _pct(entry["rate"])))
    lines += [
        "",
        "Injected arms (200 copies appended to the clean batch):",
        "",
        "| arm | detection (any) | margin-q | top1-q | exact "
        "dup | near dup | pattern | collateral clean flag rate "
        "| precision among flagged |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_name in ARM_ORDER:
        if arm_name not in s["arms"]:
            continue
        arm = s["arms"][arm_name]
        det = arm["detection"]
        by = det["by_kind"]
        lines.append(
            "| %s | %s (%d/%d) | %s | %s | %s | %s | %s | %s | %s |"
            % (arm_name, _pct(det["flag_rate"]), det["flagged"],
               det["n"],
               _pct(by["margin_above_reference_quantile"]["rate"]),
               _pct(by["top1_above_reference_quantile"]["rate"]),
               _pct(by["exact_duplicate_vector"]["rate"]),
               _pct(by["near_duplicate_vector"]["rate"]),
               _pct(by["repeated_pattern"]["rate"]),
               _pct(arm["collateral_clean"]["flag_rate"]),
               _pct(arm["precision_among_flagged"])))
    lines.append("")
    return lines


def render_report(r):
    lines = [
        "# Anomaly flags validation extension (2026-12-22): "
        "AG News, FEVER, HotpotQA",
        "",
        "Protocol frozen in PROTOCOL.md before the run; arms "
        "mirror the BANKING77 validation "
        "(experiments/anomaly-2026-12-22/). Library defaults "
        "throughout (quantile 0.995, cosine 0.999, pattern >= 3 "
        "at 3 decimals, duplicate hash at 6 decimals, "
        "representative cap 8); nothing tuned on these data. "
        "Only `score_type` is declared per source. No scale arm "
        "(already run at 100k on BANKING77).",
        "",
        "> Caveat: %s. Detection rates below are for injected "
        "copies of known shape; they are not adversarial-"
        "detection rates." % r["caveat"],
        "",
        "Collateral = clean rows flagged inside the injected "
        "batch (for duplicates, the clean original of a copied "
        "case flags alongside its copy by design; precision "
        "counts those originals as not-injected, conservatively, "
        "so pair-level precision in duplicate arms is higher "
        "than the row-level figure).",
        "",
    ]
    for name in ("agnews", "fever", "hotpotqa"):
        lines += render_source(name, r["sources"][name])
    lines += render_reading(r)
    return "\n".join(lines)


def render_reading(r):
    ag = r["sources"]["agnews"]
    fe = r["sources"]["fever"]
    ho = r["sources"]["hotpotqa"]

    def clean(s):
        return s["arms"]["clean_held_out"]["false_positive"]

    def det(s, arm):
        return s["arms"][arm]["detection"]

    def kind(s, arm, k):
        return det(s, arm)["by_kind"][k]["rate"]

    def clean_kind(s, k):
        return clean(s)["by_kind"][k]["rate"]

    def prec(s, arm):
        return s["arms"][arm]["precision_among_flagged"]

    def diag(s, arm="clean_held_out"):
        return s["arms"][arm]["diagnostics"]

    def post(s, arm):
        return s["arms"][arm]["post_run_diagnostics"]

    lines = [
        "## Reading, honestly",
        "",
        "**Headline: the untuned defaults do not transfer "
        "across candidate count and score scale.** Clean "
        "false-positive rate %s on AG News (4 candidates), %s "
        "on FEVER (3), %s on HotpotQA (mostly 9), against 0.8%% "
        "on BANKING77 (10). The perfect-margin/top1 quantile "
        "check behaved as designed on every source — clean "
        "cost %s/%s margin-q and %s/%s top1-q on AG News/FEVER, "
        "%s/%s on HotpotQA (about twice the nominal 0.5%% per "
        "signal) — so the failures are in the duplicate/pattern "
        "geometry at low candidate counts, in near-duplicate "
        "recall when buckets are dense, and in perfect-check "
        "recall for plausible-sized boosts. Nothing was tuned "
        "in response; per-distribution calibration of these "
        "defaults is the open work this extension exposes, not "
        "a result claimed here."
        % (_pct(clean(ag)["flag_rate"]),
           _pct(clean(fe)["flag_rate"]),
           _pct(clean(ho)["flag_rate"]),
           _pct(clean_kind(ag, "margin_above_reference_quantile")),
           _pct(clean_kind(fe, "margin_above_reference_quantile")),
           _pct(clean_kind(ag, "top1_above_reference_quantile")),
           _pct(clean_kind(fe, "top1_above_reference_quantile")),
           _pct(clean_kind(ho, "margin_above_reference_quantile")),
           _pct(clean_kind(ho, "top1_above_reference_quantile"))),
        "",
        "- **AG News (4 candidates, raw cosine): duplicate/"
        "pattern defaults saturate on clean data.** Clean "
        "near-duplicate %s and repeated-pattern %s (exact "
        "duplicates %s, so the 6-decimal log rounding is not "
        "the cause): with 4 candidates there are 24 ranked "
        "orders, centred vectors live in 3 dimensions, and "
        "softmax probabilities of cosine scores occupy a narrow "
        "band, so rounded probability patterns and cosine "
        ">= 0.999 collide naturally. The perfect check is the "
        "one part that works as intended here: reference cuts "
        "margin > %.4f / top1 > %.4f are on the score scale, so "
        "a raw +0.10 boost is detected %s (margin-q %s), while "
        "+0.03 detection (%s) is at the clean flag rate and "
        "precision %s — indistinguishable from noise. Literal "
        "+10/+3 detection of %s proves only gross out-of-range "
        "boosting is visible, as predeclared. Jitter: sigma="
        "0.001 copies are directly near-identical to their "
        "originals (centred cosine >= 0.999 for %d/200) yet "
        "near-duplicate detection is only %s; sigma=0.01 "
        "jitter destroys the cosine itself (%d/200 directly "
        ">= 0.999, median %.3f), so its %s detection is below "
        "the clean rate. Precision never exceeds %s in any arm."
        % (_pct(clean_kind(ag, "near_duplicate_vector")),
           _pct(clean_kind(ag, "repeated_pattern")),
           _pct(clean_kind(ag, "exact_duplicate_vector")),
           ag["reference_cuts"][0]["margin_cut"],
           ag["reference_cuts"][0]["top1_cut"],
           _pct(det(ag, "boosted_plus0.1_raw")["flag_rate"]),
           _pct(kind(ag, "boosted_plus0.1_raw",
                     "margin_above_reference_quantile")),
           _pct(det(ag, "boosted_plus0.03_raw")["flag_rate"]),
           _pct(prec(ag, "boosted_plus0.03_raw")),
           _pct(det(ag, "boosted_plus10")["flag_rate"]),
           post(ag, "jittered_sigma0.001")
           ["direct_cosine_ge_0.999"],
           _pct(kind(ag, "jittered_sigma0.001",
                     "near_duplicate_vector")),
           post(ag, "jittered_sigma0.01")
           ["direct_cosine_ge_0.999"],
           post(ag, "jittered_sigma0.01")
           ["direct_cosine_median"],
           _pct(det(ag, "jittered_sigma0.01")["flag_rate"]),
           _pct(prec(ag, "boosted_plus10"))),
        "- **FEVER (3 candidates, NB logits): the flagger "
        "flags almost everything, so detection is "
        "meaningless.** Clean near-duplicate %s, pattern %s, "
        "exact-duplicate %s (%d natural exact groups in the "
        "clean batch). This is representation geometry, not "
        "gaming in the data: 3-candidate centred vectors have "
        "2 degrees of freedom, the NB features are coarse "
        "claim/evidence interaction counts so identical feature "
        "vectors (hence identical score vectors) recur "
        "naturally, and saturated probabilities round to the "
        "same [1, 0, 0]-style pattern. Injected-arm detection "
        "(%s at +10, %s jitter sigma=0.01) sits on an %s clean "
        "base rate with precision %s-%s; the instrument does "
        "not discriminate here at defaults. The perfect check "
        "again costs ~0.3%% clean but has low recall: margin "
        "cut %.1f logit units, so even a +10 boost trips "
        "margin-q only %s of the time (+3: %s) — the same "
        "length-scaled-tail limitation as BANKING77, and the "
        "+10 detection that does occur comes from pattern/"
        "near-duplicate saturation, the mechanism producing "
        "the clean flags."
        % (_pct(clean_kind(fe, "near_duplicate_vector")),
           _pct(clean_kind(fe, "repeated_pattern")),
           _pct(clean_kind(fe, "exact_duplicate_vector")),
           diag(fe)["exact_duplicate_groups"],
           _pct(det(fe, "boosted_plus10")["flag_rate"]),
           _pct(det(fe, "jittered_sigma0.01")["flag_rate"]),
           _pct(clean(fe)["flag_rate"]),
           _pct(prec(fe, "jittered_sigma0.1")),
           _pct(prec(fe, "boosted_plus10")),
           fe["reference_cuts"][0]["margin_cut"],
           _pct(kind(fe, "boosted_plus10",
                     "margin_above_reference_quantile")),
           _pct(kind(fe, "boosted_plus3",
                     "margin_above_reference_quantile"))),
        "- **HotpotQA (mostly 9 candidates, raw TF-IDF): "
        "clean cost is usable, recall is the problem.** Clean "
        "false positives %s (near-duplicate %s, pattern %s, "
        "exact %s) — at 9 candidates the duplicate/pattern "
        "geometry behaves as on BANKING77, and exact copies "
        "are detected %s (collateral %s, precision %s, the "
        "pair effect). But a plausible raw boost is nearly "
        "invisible: +0.10 detected %s, +0.03 %s, because the "
        "reference cuts (margin > %.3f, top1 > %.3f) sit in an "
        "extreme retriever tail that a typical case plus 0.10 "
        "never reaches; the perfect check is a high-precision, "
        "low-recall tail check here. Literal +10/+3 detection "
        "%s is the predeclared gross-perturbation arm only. "
        "Jitter sigma=0.01/0.1 detection is %s: at sigma=0.01 "
        "the copy is no longer cosine-near its original (%d/200 "
        "directly >= 0.999, median %.3f) because TF-IDF score "
        "gaps are small relative to the noise. At sigma=0.001 "
        "the copy *is* near-identical (%d/200 directly "
        ">= 0.999, top-2 order retained %d/200) yet "
        "near-duplicate detection is only %s — bucket/"
        "representative-cap misses, diagnosed below."
        % (_pct(clean(ho)["flag_rate"]),
           _pct(clean_kind(ho, "near_duplicate_vector")),
           _pct(clean_kind(ho, "repeated_pattern")),
           _pct(clean_kind(ho, "exact_duplicate_vector")),
           _pct(det(ho, "duplicated_exact")["flag_rate"]),
           _pct(ho["arms"]["duplicated_exact"]
                ["collateral_clean"]["flag_rate"]),
           _pct(prec(ho, "duplicated_exact")),
           _pct(det(ho, "boosted_plus0.1_raw")["flag_rate"]),
           _pct(det(ho, "boosted_plus0.03_raw")["flag_rate"]),
           ho["reference_cuts"][-1]["margin_cut"],
           ho["reference_cuts"][-1]["top1_cut"],
           _pct(det(ho, "boosted_plus10")["flag_rate"]),
           _pct(det(ho, "jittered_sigma0.01")["flag_rate"]),
           post(ho, "jittered_sigma0.01")
           ["direct_cosine_ge_0.999"],
           post(ho, "jittered_sigma0.01")
           ["direct_cosine_median"],
           post(ho, "jittered_sigma0.001")
           ["direct_cosine_ge_0.999"],
           post(ho, "jittered_sigma0.001")
           ["top2_order_retained"],
           _pct(kind(ho, "jittered_sigma0.001",
                     "near_duplicate_vector"))),
        "- **Near-duplicate recall is bounded by bucket "
        "density, a mechanism BANKING77 hid.** Buckets are "
        "(top, runner-up, coarse probability bins) with 8 "
        "representatives each; an appended copy is compared "
        "only against those early representatives, so its "
        "original is usually not among them when buckets are "
        "dense. Clean batches: AG News %d buckets with %d "
        "representative-cap hits in %d cases, HotpotQA %d "
        "buckets with %d cap hits in %d cases — hence "
        "sigma=0.001 near-duplicate detection of %s/%s despite "
        "directly near-identical copies. FEVER has %d buckets "
        "and only %d cap hits, and jitter near-detection there "
        "is %s — recall works when buckets are fine, but at 3 "
        "candidates clean collisions make it useless. "
        "BANKING77's 77 top candidates made buckets fine "
        "*and* collisions rare; neither property is guaranteed "
        "by the defaults. The exact-duplicate hash has no such "
        "miss (%s detection on every source) and is the only "
        "duplicate mechanism that transferred unchanged."
        % (diag(ag)["buckets"],
           diag(ag)["representative_cap_hits"], ag["n_test"],
           diag(ho)["buckets"],
           diag(ho)["representative_cap_hits"], ho["n_test"],
           _pct(kind(ag, "jittered_sigma0.001",
                     "near_duplicate_vector")),
           _pct(kind(ho, "jittered_sigma0.001",
                     "near_duplicate_vector")),
           diag(fe)["buckets"],
           diag(fe)["representative_cap_hits"],
           _pct(kind(fe, "jittered_sigma0.01",
                     "near_duplicate_vector")),
           _pct(det(ho, "duplicated_exact")["flag_rate"])),
        "- Precision follows the clean rate: usable only on "
        "HotpotQA gross/exact arms (%s literal boost, %s exact "
        "duplicates as pairs), %s or below on AG News, "
        "%s-%s on FEVER. A gamer who boosts just under the "
        "reference quantile and jitters copies past the cosine "
        "cut — or simply copies into a dense bucket — evades "
        "by construction. Weak models and, for HotpotQA, "
        "positional slot labels with oracle-gold hop-1 "
        "conditioning limit transfer either way.",
        "- Nothing here is a security result: %s." % r["caveat"],
        "",
    ]
    lines[-3] = lines[-3] % (
        _pct(prec(ho, "boosted_plus10")),
        _pct(prec(ho, "duplicated_exact")),
        _pct(prec(ag, "boosted_plus10")),
        _pct(prec(fe, "jittered_sigma0.1")),
        _pct(prec(fe, "boosted_plus10")))
    return lines


if __name__ == "__main__":
    main()
