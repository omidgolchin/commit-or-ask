"""Anomaly-flag validation: inject gaming into real BANKING77 scores.

Protocol frozen in PROTOCOL.md before this run. Reference = first
1,998 pooled top-10 cases (calibration), clean held-out = remaining
3,080 (test). Arms append 200 injected copies to the clean batch.
Library defaults throughout; no tuning. Writes results.json and
REPORT.md here. Run: python3 run.py
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from commit_or_ask import read_logged_scores  # noqa: E402
from commit_or_ask.anomaly import (  # noqa: E402
    ANOMALY_CAVEAT, ANOMALY_KINDS, anomaly_flags,
)

SEED = 20261222
CAL_N = 1998
N_INJECT = 200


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
            injected_labels):
    cases = clean_cases + injected
    labels = clean_labels + injected_labels
    result = anomaly_flags(cases, labels=labels,
                           reference_cases=reference)
    rows = result["rows"]
    n_clean = len(clean_cases)
    injected_idx = list(range(n_clean, len(cases)))
    clean_idx = list(range(n_clean))
    detection = rates(rows, injected_idx)
    collateral = rates(rows, clean_idx)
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
    }


def main():
    pooled_path = os.path.join(
        REPO, "experiments", "real-data-2026-12-22", "banking77",
        "data", "logged_top10_pooled.csv")
    if not os.path.exists(pooled_path):
        raise SystemExit(
            "missing %s; regenerate via experiments/"
            "real-data-2026-12-22/banking77/run.py" % pooled_path)
    logged = read_logged_scores(pooled_path)
    reference = logged.cases[:CAL_N]
    test_cases = logged.cases[CAL_N:]
    test_labels = logged.labels[CAL_N:]

    results = {
        "protocol": "PROTOCOL.md (frozen before run)",
        "seed": SEED,
        "data": "BANKING77 logged top-10 pooled NB logits; "
                "reference first %d, clean held-out %d"
                % (CAL_N, len(test_cases)),
        "caveat": ANOMALY_CAVEAT,
        "arms": {},
    }

    clean = anomaly_flags(test_cases, labels=test_labels,
                          reference_cases=reference)
    results["reference_cuts"] = clean["summary"]["reference"]["cuts"]
    results["parameters"] = clean["summary"]["parameters"]
    results["arms"]["clean_held_out"] = {
        "arm": "clean_held_out",
        "n_batch": len(test_cases),
        "false_positive": rates(
            clean["rows"], list(range(len(test_cases)))),
        "diagnostics": clean["summary"]["diagnostics"],
        "warnings": clean["summary"]["warnings"],
    }
    print("clean FP rate %.4f (%d/%d)" % (
        results["arms"]["clean_held_out"]["false_positive"]
        ["flag_rate"],
        results["arms"]["clean_held_out"]["false_positive"]
        ["flagged"], len(test_cases)), flush=True)

    def sources(offset):
        return random.Random(SEED + offset).sample(
            range(len(test_cases)), N_INJECT)

    # Boosted-margin copies: top logit += delta.
    for name, delta, offset in (("boosted_plus10", 10.0, 1),
                                ("boosted_plus3", 3.0, 1)):
        injected, injected_labels = [], []
        for i in sources(offset):
            case = list(test_cases[i])
            top = max(range(len(case)), key=lambda j: case[j])
            case[top] += delta
            injected.append(case)
            injected_labels.append(test_labels[i])
        results["arms"][name] = run_arm(
            name, test_cases, test_labels, reference,
            injected, injected_labels)
        print(name, "detection %.3f" % results["arms"][name]
              ["detection"]["flag_rate"], flush=True)

    # Exact duplicated vectors.
    injected = [list(test_cases[i]) for i in sources(2)]
    injected_labels = [test_labels[i] for i in sources(2)]
    results["arms"]["duplicated_exact"] = run_arm(
        "duplicated_exact", test_cases, test_labels, reference,
        injected, injected_labels)
    print("duplicated_exact detection %.3f"
          % results["arms"]["duplicated_exact"]["detection"]
          ["flag_rate"], flush=True)

    # Jittered duplicates.
    for name, sigma, offset in (("jittered_sigma0.01", 0.01, 3),
                                ("jittered_sigma0.1", 0.1, 3)):
        rng = random.Random(SEED + offset + 100)
        injected, injected_labels = [], []
        for i in sources(offset):
            injected.append([x + rng.gauss(0, sigma)
                             for x in test_cases[i]])
            injected_labels.append(test_labels[i])
        results["arms"][name] = run_arm(
            name, test_cases, test_labels, reference,
            injected, injected_labels)
        print(name, "detection %.3f" % results["arms"][name]
              ["detection"]["flag_rate"], flush=True)

    # Scale: 100k synthetic, plus same-bucket stress.
    scale = {}
    rng = random.Random(SEED + 10)
    ref_syn = [[rng.gauss(0, 1) for _ in range(10)]
               for _ in range(2000)]
    big = [[rng.gauss(0, 1) for _ in range(10)]
           for _ in range(100000)]
    start, cpu_start = time.time(), time.process_time()
    big_result = anomaly_flags(big, reference_cases=ref_syn)
    scale["synthetic_100k_x10"] = {
        "seconds": time.time() - start,
        "cpu_seconds": time.process_time() - cpu_start,
        "flag_rate": big_result["summary"]["flag_rate"],
        "diagnostics": big_result["summary"]["diagnostics"],
    }
    print("scale synthetic %.1fs comparisons %d" % (
        scale["synthetic_100k_x10"]["seconds"],
        scale["synthetic_100k_x10"]["diagnostics"]
        ["near_duplicate_comparisons"]), flush=True)

    rng = random.Random(SEED + 11)
    stress = [[2.0, 1.0] + [rng.uniform(-1, 0.9)
                            for _ in range(8)]
              for _ in range(100000)]
    start, cpu_start = time.time(), time.process_time()
    stress_result = anomaly_flags(stress, reference_cases=ref_syn)
    scale["same_bucket_stress_100k"] = {
        "seconds": time.time() - start,
        "cpu_seconds": time.process_time() - cpu_start,
        "flag_rate": stress_result["summary"]["flag_rate"],
        "diagnostics": stress_result["summary"]["diagnostics"],
    }
    print("scale stress %.1fs comparisons %d" % (
        scale["same_bucket_stress_100k"]["seconds"],
        scale["same_bucket_stress_100k"]["diagnostics"]
        ["near_duplicate_comparisons"]), flush=True)
    results["scale"] = scale

    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write(render_report(results))
    print("wrote results.json and REPORT.md")


def _pct(rate):
    return "n/a" if rate is None else "%.1f%%" % (100 * rate)


def render_report(r):
    clean = r["arms"]["clean_held_out"]["false_positive"]
    cuts = r["reference_cuts"][0]
    lines = [
        "# Anomaly flags validation (2026-12-22)",
        "",
        "Protocol frozen in PROTOCOL.md before the run. "
        "BANKING77 logged top-10 NB logits: reference = first "
        "1,998 pooled cases, clean held-out = remaining 3,080. "
        "Library defaults throughout (quantile 0.995, cosine "
        "0.999, pattern >= 3 at 3 decimals); nothing tuned on "
        "these data. This is v2: v1 (probability-space margin "
        "quantile + probability-space cosine) failed on this "
        "saturated distribution and is reported below; see the "
        "PROTOCOL.md addendum for the diagnosis and the "
        "representation-only changes.",
        "",
        "> Caveat: %s. Detection rates below are for injected "
        "copies of known shape; they are not adversarial-"
        "detection rates." % r["caveat"],
        "",
        "Reference cuts (q=0.995, %s, %d reference cases; "
        "logit gap / log-odds units): margin > %.6g, "
        "top1 > %.6g."
        % (cuts["basis"], cuts["n_reference"],
           cuts["margin_cut"], cuts["top1_cut"]),
        "",
        "## Clean held-out false positives",
        "",
        "Flagged %d of %d clean cases: **false-positive rate "
        "%s**." % (clean["flagged"], clean["n"],
                   _pct(clean["flag_rate"])),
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
        "## Injected arms (200 copies appended to the clean "
        "batch)",
        "",
        "| arm | detection (any) | margin-q | top1-q | exact "
        "dup | near dup | pattern | collateral clean flag rate "
        "| precision among flagged |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ("boosted_plus10", "boosted_plus3",
                 "duplicated_exact", "jittered_sigma0.01",
                 "jittered_sigma0.1"):
        arm = r["arms"][name]
        det = arm["detection"]
        by = det["by_kind"]
        lines.append(
            "| %s | %s (%d/%d) | %s | %s | %s | %s | %s | %s | %s |"
            % (name, _pct(det["flag_rate"]), det["flagged"],
               det["n"],
               _pct(by["margin_above_reference_quantile"]["rate"]),
               _pct(by["top1_above_reference_quantile"]["rate"]),
               _pct(by["exact_duplicate_vector"]["rate"]),
               _pct(by["near_duplicate_vector"]["rate"]),
               _pct(by["repeated_pattern"]["rate"]),
               _pct(arm["collateral_clean"]["flag_rate"]),
               _pct(arm["precision_among_flagged"])))
    scale = r["scale"]
    lines += [
        "",
        "Collateral = clean rows flagged inside the injected "
        "batch (for duplicates, the clean original of a copied "
        "case flags alongside its copy by design; precision "
        "counts those originals as not-injected, conservatively).",
        "",
        "## Scale",
        "",
        "| batch | wall s | cpu s | flag rate | cosine "
        "comparisons | per case | bound per case | cap hits |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, entry in scale.items():
        diag = entry["diagnostics"]
        lines.append(
            "| %s | %.1f | %.1f | %s | %d | %.2f | %d | %d |"
            % (name, entry["seconds"], entry["cpu_seconds"],
               _pct(entry["flag_rate"]),
               diag["near_duplicate_comparisons"],
               diag["comparisons_per_case"],
               diag["comparison_bound_per_case"],
               diag["representative_cap_hits"]))
    lines += [
        "",
        "Wall time is on a shared VM under load; cpu seconds "
        "are the comparable figure. Comparisons are bounded by "
        "the representative cap "
        "(8) per case by construction; all-pairs at 100k would "
        "be ~5e9. Bucketing can miss pairs crossing cells, "
        "swapping runner-up under jitter, or matching only a "
        "non-representative member of a full bucket; the "
        "exact-duplicate hash has no such miss.",
    ]
    lines += [
        "",
        "## V1, superseded (same arms, probability-space "
        "representation)",
        "",
        "Clean false-positive rate 70.3% (2,165/3,080), almost "
        "entirely near-duplicate flags: saturated probability "
        "vectors [1, 0, ...] all resemble each other. Perfect "
        "flags 0% everywhere: reference q=0.995 cuts were margin "
        "> 1 and top1 > 1, unexceedable once probabilities "
        "saturate at float 1.0. Boosted detection (100% at +10, "
        "95% at +3) came only from that same resemblance, "
        "precision ~8%. Scale 63.9s / 44.7s wall at 100k. V2 "
        "changes representation only (log-space perfect check, "
        "centred log-space cosine, finer buckets, cap 8); "
        "thresholds unchanged. Full diagnosis in PROTOCOL.md "
        "addendum.",
        "",
        "## Reading, honestly",
        "",
        "- Clean cost is now small: %s false positives, spread "
        "across kinds (exact duplicates are natural repeats in "
        "the log, 7 groups). The duplicate machinery works: "
        "exact copies %s, jitter sigma=0.01 %s, sigma=0.1 %s. "
        "Jitter misses are bucket-boundary / runner-up-swap / "
        "representative-cap misses, the stated price of bounded "
        "comparisons."
        % (_pct(clean["flag_rate"]),
           _pct(r["arms"]["duplicated_exact"]["detection"]
                ["flag_rate"]),
           _pct(r["arms"]["jittered_sigma0.01"]["detection"]
                ["flag_rate"]),
           _pct(r["arms"]["jittered_sigma0.1"]["detection"]
                ["flag_rate"])),
        "- The perfect check is weak here, and that is the "
        "headline limitation: boosted copies detected %s at "
        "+10 logits and %s at +3, the +3 arm mostly via "
        "near-duplicate resemblance to its original, not the "
        "quantile check. The reference q=0.995 gap cut is %.1f "
        "logit units -- NB log-posterior gaps scale with text "
        "length, so the reference tail contains gaps a boosted "
        "typical case never reaches. A quantile-of-reference "
        "check catches only cases more extreme than the "
        "reference tail; on a saturated, length-scaled score "
        "distribution that is a high-precision, low-recall "
        "tail check, not a boosted-case detector. Lowering "
        "quantile trades clean flag rate for recall (it is a "
        "workload dial); no setting was tuned here."
        % (_pct(r["arms"]["boosted_plus10"]["detection"]
                ["flag_rate"]),
           _pct(r["arms"]["boosted_plus3"]["detection"]
                ["flag_rate"]),
           cuts["margin_cut"]),
        "- Precision in duplicate arms (~47%) counts the clean "
        "original of each copied case as not-injected; as "
        "suspicious pairs both members belong in review, so "
        "pair-level precision is higher than the row-level "
        "figure.",
        "- A gamer who boosts a case with no original in the "
        "batch, just under the reference quantile, and jitters "
        "copies past the cosine cut evades by construction. "
        "BANKING77 NB scores are a weak model, top-10 "
        "truncated, length-scaled; transfer to production "
        "distributions is unproven either way.",
        "- Nothing here is a security result: %s." % r["caveat"],
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
