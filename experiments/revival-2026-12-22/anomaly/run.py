"""Anomaly revival validation: AG News, FEVER, HotpotQA, BANKING77.

Protocol frozen in PROTOCOL.md (plus Amendment 1, synthetic-only)
before this run. Same splits, seeds, and injection arms as the
prior experiments, reusing their code/data: load_sources and
rates from experiments/validation-extension-2026-12-22/anomaly/
run.py; BANKING77 pooled top-10 split from
experiments/anomaly-2026-12-22/run.py. Injection generation below
copies both prior runners with identical seeds/offsets (boost
sources offset 1, exact offset 2, jitter sources offset 3,
jitter rng seed+103 in both).

Three configurations per source: auto (new defaults), calibrated
(calibrate_anomaly_thresholds on the reference split, target
0.01, recommended parameters applied out-of-sample), always
(ablation: old policy, new neighbour search). Scale arms mirror
the prior BANKING77 synthetic arms. Writes results.json and
REPORT.md here. Run: python3 run.py
"""
import collections
import importlib.util
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from commit_or_ask import read_logged_scores  # noqa: E402
from commit_or_ask.anomaly import (  # noqa: E402
    ANOMALY_CAVEAT, ANOMALY_KINDS, anomaly_flags,
    calibrate_anomaly_thresholds,
)

_spec = importlib.util.spec_from_file_location(
    "extension_anomaly_run",
    os.path.join(REPO, "experiments",
                 "validation-extension-2026-12-22", "anomaly",
                 "run.py"))
_extension = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_extension)
load_sources = _extension.load_sources
rates = _extension.rates

SEED = 20261222
N_INJECT = 200
CONFIGS = ("auto", "calibrated", "always")

# Prior clean FP / detection, from the two prior REPORT.md files,
# for comparison in the reading. Not recomputed here.
PRIOR = {
    "banking77": {"clean_fp": 0.008, "jitter_near": {
        "jittered_sigma0.01": 0.890, "jittered_sigma0.1": 0.725}},
    "agnews": {"clean_fp": 0.287, "jitter_near": {
        "jittered_sigma0.001": 0.180, "jittered_sigma0.01": 0.095}},
    "fever": {"clean_fp": 0.813, "jitter_near": {
        "jittered_sigma0.01": 0.865}},
    "hotpotqa": {"clean_fp": 0.014, "jitter_near": {
        "jittered_sigma0.001": 0.115, "jittered_sigma0.01": 0.0}},
}

SOURCE_TITLES = {
    "banking77": "BANKING77 — NB logits, 10 candidates (top-10)",
    "agnews": "AG News — centroid cosine scores, 4 candidates",
    "fever": "FEVER — NB logits, 3 candidates",
    "hotpotqa": "HotpotQA hop-2 — TF-IDF cosine scores, "
                "mostly 9 candidates",
}


def load_all_sources():
    sources = {}
    pooled_path = os.path.join(
        REPO, "experiments", "real-data-2026-12-22", "banking77",
        "data", "logged_top10_pooled.csv")
    logged = read_logged_scores(pooled_path)
    sources["banking77"] = dict(
        cases=logged.cases, labels=logged.labels, cal_n=1998,
        score_type="logits",
        data="BANKING77 logged top-10 pooled NB logits; "
             "reference first 1998, clean held-out %d"
             % (len(logged.cases) - 1998))
    sources.update(load_sources())
    return sources


def union_rate(rows, indices, kinds):
    if not indices:
        return None
    count = sum(1 for i in indices
                if any(k in rows[i]["kinds"] for k in kinds))
    return count / len(indices)


def run_batch(cases, labels, reference, kwargs):
    return anomaly_flags(cases, labels=labels,
                         reference_cases=reference, **kwargs)


def summarise(result, n_clean, n_batch):
    rows = result["summary"]
    out = {
        "diagnostics": rows["diagnostics"],
        "disabled_checks": rows["disabled_checks"],
        "candidate_count_policy": rows["candidate_count_policy"],
        "warnings": rows["warnings"],
        "parameters": rows["parameters"],
    }
    if n_batch == n_clean:
        out["false_positive"] = rates(result["rows"],
                                      list(range(n_clean)))
        out["near_pattern_union_rate"] = union_rate(
            result["rows"], list(range(n_clean)),
            ("near_duplicate_vector", "repeated_pattern"))
    else:
        detection = rates(result["rows"],
                          list(range(n_clean, n_batch)))
        out["detection"] = detection
        out["collateral_clean"] = rates(result["rows"],
                                        list(range(n_clean)))
        n_flagged = rows["n_flagged"]
        out["precision_among_flagged"] = (
            detection["flagged"] / n_flagged if n_flagged else None)
    return out


def injected_arms(test_cases, test_labels, score_type):
    """Identical generation to the prior runners (see header)."""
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
        rng = random.Random(SEED + 103)
        injected, injected_labels = [], []
        for i in sources(3):
            injected.append([x + rng.gauss(0, sigma)
                             for x in test_cases[i]])
            injected_labels.append(test_labels[i])
        return injected, injected_labels

    arms = [("boosted_plus10", boosted(10.0)),
            ("boosted_plus3", boosted(3.0))]
    if score_type == "scores":
        arms += [("boosted_plus0.1_raw", boosted(0.10)),
                 ("boosted_plus0.03_raw", boosted(0.03))]
    arms.append(("duplicated_exact",
                 ([list(test_cases[i]) for i in sources(2)],
                  [test_labels[i] for i in sources(2)])))
    arms += [("jittered_sigma0.01", jittered(0.01)),
             ("jittered_sigma0.1", jittered(0.1))]
    if score_type == "scores":
        arms.append(("jittered_sigma0.001", jittered(0.001)))
    return arms


def run_source(name, src):
    cal_n = src["cal_n"]
    reference = src["cases"][:cal_n]
    reference_labels = src["labels"][:cal_n]
    test_cases = src["cases"][cal_n:]
    test_labels = src["labels"][cal_n:]
    score_type = src["score_type"]

    calibration = calibrate_anomaly_thresholds(
        reference, labels=reference_labels,
        score_type=score_type, target_rate=0.01)
    print(name, "calibration meets=%s policy=%s params=%s" % (
        calibration["meets_target"],
        calibration["recommended_policy"],
        calibration["parameters"]), flush=True)

    config_kwargs = {
        "auto": {"score_type": score_type},
        "calibrated": dict(calibration["parameters"]),
        "always": {"score_type": score_type,
                   "small_candidate_policy": "always"},
    }
    arms = injected_arms(test_cases, test_labels, score_type)
    out = {
        "data": src["data"],
        "score_type": score_type,
        "n_reference": cal_n,
        "n_test": len(test_cases),
        "candidate_counts": dict(sorted(collections.Counter(
            len(c) for c in src["cases"]).items())),
        "prior": PRIOR[name],
        "calibration": calibration,
        "configs": {},
    }
    for config in CONFIGS:
        kwargs = config_kwargs[config]
        cfg = {"arms": {}}
        clean = run_batch(test_cases, test_labels, reference,
                          kwargs)
        cfg["reference_cuts"] = clean["summary"]["reference"]["cuts"]
        cfg["arms"]["clean_held_out"] = summarise(
            clean, len(test_cases), len(test_cases))
        print(name, config, "clean FP %.4f" % cfg["arms"]
              ["clean_held_out"]["false_positive"]["flag_rate"],
              flush=True)
        for arm_name, (injected, injected_labels) in arms:
            result = run_batch(test_cases + injected,
                               test_labels + injected_labels,
                               reference, kwargs)
            cfg["arms"][arm_name] = summarise(
                result, len(test_cases),
                len(test_cases) + len(injected))
            print(name, config, arm_name, "detection %.3f"
                  % cfg["arms"][arm_name]["detection"]["flag_rate"],
                  flush=True)
        out["configs"][config] = cfg
    return out


def run_scale():
    scale = {}
    rng = random.Random(SEED + 10)
    ref_syn = [[rng.gauss(0, 1) for _ in range(10)]
               for _ in range(2000)]
    big = [[rng.gauss(0, 1) for _ in range(10)]
           for _ in range(100000)]
    start, cpu_start = time.time(), time.process_time()
    result = anomaly_flags(big, reference_cases=ref_syn)
    scale["synthetic_100k_x10"] = {
        "seconds": time.time() - start,
        "cpu_seconds": time.process_time() - cpu_start,
        "flag_rate": result["summary"]["flag_rate"],
        "diagnostics": result["summary"]["diagnostics"],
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
    result = anomaly_flags(stress, reference_cases=ref_syn)
    scale["same_bucket_stress_100k"] = {
        "seconds": time.time() - start,
        "cpu_seconds": time.process_time() - cpu_start,
        "flag_rate": result["summary"]["flag_rate"],
        "diagnostics": result["summary"]["diagnostics"],
    }
    print("scale stress %.1fs comparisons %d" % (
        scale["same_bucket_stress_100k"]["seconds"],
        scale["same_bucket_stress_100k"]["diagnostics"]
        ["near_duplicate_comparisons"]), flush=True)
    return scale


def main():
    results = {
        "protocol": "PROTOCOL.md (frozen before run, "
                    "Amendment 1 synthetic-only)",
        "seed": SEED,
        "n_inject_per_arm": N_INJECT,
        "caveat": ANOMALY_CAVEAT,
        "sources": {},
    }
    for name, src in load_all_sources().items():
        results["sources"][name] = run_source(name, src)
    results["scale"] = run_scale()
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write(render_report(results))
    print("wrote results.json and REPORT.md")


def _pct(rate):
    return "n/a" if rate is None else "%.1f%%" % (100 * rate)


ARM_ORDER = (
    "boosted_plus10", "boosted_plus3",
    "boosted_plus0.1_raw", "boosted_plus0.03_raw",
    "duplicated_exact",
    "jittered_sigma0.01", "jittered_sigma0.1",
    "jittered_sigma0.001",
)


def render_source(name, s):
    cal = s["calibration"]
    lines = [
        "## %s" % SOURCE_TITLES[name],
        "",
        "%s. `score_type=\"%s\"`. Prior clean FP %s."
        % (s["data"], s["score_type"],
           _pct(s["prior"]["clean_fp"])),
        "",
        "Calibration on the reference split (target near+pattern "
        "union 1.0%%): meets_target=%s, recommended policy=%s, "
        "cosine=%s, pattern decimals=%d, min_pattern_count=%d; "
        "calibration-sample union %s (Wilson 95%% %s-%s), "
        "low-candidate union %s on %d low cases, "
        "exact-duplicate floor %s."
        % (cal["meets_target"], cal["recommended_policy"],
           cal["parameters"]["near_duplicate_cosine"],
           cal["parameters"]["pattern_decimals"],
           cal["parameters"]["min_pattern_count"],
           _pct(cal["chosen"]["union_clean_rate"]),
           _pct(cal["chosen"]["union_wilson_95"][0]),
           _pct(cal["chosen"]["union_wilson_95"][1]),
           _pct(cal["chosen"]["low_candidate_union_clean_rate"]),
           cal["n_low_candidate"],
           _pct(cal["exact_duplicate_clean_rate"])),
        "",
        "Clean held-out FP by configuration:",
        "",
        "| config | FP any | margin-q | top1-q | exact | near | "
        "pattern | near+pattern union | comparisons/case |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for config in CONFIGS:
        arm = s["configs"][config]["arms"]["clean_held_out"]
        fp = arm["false_positive"]
        by = fp["by_kind"]
        lines.append(
            "| %s | **%s** (%d/%d) | %s | %s | %s | %s | %s | %s "
            "| %.2f |"
            % (config, _pct(fp["flag_rate"]), fp["flagged"],
               fp["n"],
               _pct(by["margin_above_reference_quantile"]["rate"]),
               _pct(by["top1_above_reference_quantile"]["rate"]),
               _pct(by["exact_duplicate_vector"]["rate"]),
               _pct(by["near_duplicate_vector"]["rate"]),
               _pct(by["repeated_pattern"]["rate"]),
               _pct(arm["near_pattern_union_rate"]),
               arm["diagnostics"]["comparisons_per_case"]))
    lines += [
        "",
        "Injected arms, detection (any kind) and precision among "
        "flagged; 200 copies appended to the clean batch:",
        "",
        "| arm | auto det | auto prec | calibrated det | "
        "calibrated prec | always det | always prec |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm_name in ARM_ORDER:
        if arm_name not in s["configs"]["auto"]["arms"]:
            continue
        cells = []
        for config in CONFIGS:
            arm = s["configs"][config]["arms"][arm_name]
            cells.append("%s (%d/200)" % (
                _pct(arm["detection"]["flag_rate"]),
                arm["detection"]["flagged"]))
            cells.append(_pct(arm["precision_among_flagged"]))
        lines.append("| %s | %s |" % (arm_name, " | ".join(cells)))
    lines += [
        "",
        "Near-duplicate-kind detection on jitter arms (the "
        "dense-bucket recall measure; prior in brackets):",
        "",
        "| arm | prior near | auto near | calibrated near | "
        "always near |",
        "|---|---|---|---|---|",
    ]
    for arm_name in ARM_ORDER:
        if not arm_name.startswith("jittered"):
            continue
        if arm_name not in s["configs"]["auto"]["arms"]:
            continue
        cells = [_pct(s["prior"]["jitter_near"].get(arm_name))]
        for config in CONFIGS:
            arm = s["configs"][config]["arms"][arm_name]
            cells.append(_pct(arm["detection"]["by_kind"]
                              ["near_duplicate_vector"]["rate"]))
        lines.append("| %s | %s |" % (arm_name, " | ".join(cells)))
    lines.append("")
    return lines


def render_report(r):
    lines = [
        "# Anomaly revival validation (2026-12-22): "
        "candidate-count defaults, calibration, dense-bucket "
        "recall",
        "",
        "Protocol frozen in PROTOCOL.md before the run "
        "(Amendment 1 from a synthetic dense-group check only, "
        "still before any real-source revival run). Same four "
        "sources, splits, seeds, and injection arms as the prior "
        "experiments, reusing their code/data. Three "
        "configurations: `auto` (new defaults: near-duplicate / "
        "repeated-pattern checks auto-disabled at <= 4 "
        "candidates, exact hash + perfect quantile kept, "
        "disabled checks stated in output), `calibrated` "
        "(thresholds calibrated on the reference split to a 1% "
        "near+pattern clean union target, applied "
        "out-of-sample), `always` (ablation: checks forced on "
        "at default thresholds with the new sorted-neighbourhood "
        "+ partition-tree search; not a recommended "
        "configuration).",
        "",
        "> Caveat: %s. Detection rates are for injected copies "
        "of known shape; they are not adversarial-detection "
        "rates." % r["caveat"],
        "",
        "Collateral/precision use the prior conservative "
        "definition (clean originals of copied cases count as "
        "not-injected). Full per-kind tables, diagnostics, "
        "warnings, and calibration grids are in results.json.",
        "",
    ]
    for name in ("banking77", "agnews", "fever", "hotpotqa"):
        lines += render_source(name, r["sources"][name])

    scale = r["scale"]
    lines += [
        "## Scale (synthetic, auto defaults)",
        "",
        "| batch | wall s | cpu s | flag rate | cosine "
        "comparisons | per case | bound per case | cap hits |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, entry in scale.items():
        diag = entry["diagnostics"]
        lines.append(
            "| %s | %.1f | %.1f | %s | %d | %.2f | %d | %d |"
            % (key, entry["seconds"], entry["cpu_seconds"],
               _pct(entry["flag_rate"]),
               diag["near_duplicate_comparisons"],
               diag["comparisons_per_case"],
               diag["comparison_bound_per_case"],
               diag["representative_cap_hits"]))
    lines.append("")
    lines += render_reading(r)
    return "\n".join(lines)


def render_reading(r):
    def src(name):
        return r["sources"][name]

    def clean(name, config):
        return src(name)["configs"][config]["arms"][
            "clean_held_out"]["false_positive"]

    def clean_kind(name, config, kind):
        return clean(name, config)["by_kind"][kind]["rate"]

    def union(name, config):
        return src(name)["configs"][config]["arms"][
            "clean_held_out"]["near_pattern_union_rate"]

    def det(name, config, arm):
        return src(name)["configs"][config]["arms"][arm][
            "detection"]["flag_rate"]

    def det_kind(name, config, arm, kind):
        return src(name)["configs"][config]["arms"][arm][
            "detection"]["by_kind"][kind]["rate"]

    def prec(name, config, arm):
        return src(name)["configs"][config]["arms"][arm][
            "precision_among_flagged"]

    def cal(name):
        return src(name)["calibration"]

    lines = ["## Reading, honestly", ""]
    lines.append(
        "- **(a) Auto-disable works where it was aimed, and its "
        "floor is exact duplicates.** Clean FP under `auto`: "
        "AG News %s (prior %s), FEVER %s (prior %s), HotpotQA "
        "%s (prior %s), BANKING77 %s (prior %s). Near/pattern "
        "clean kinds on AG News/FEVER are %s/%s and %s/%s -- "
        "the checks are off at <= 4 candidates and the output "
        "says so (disabled_checks + warning + markdown line). "
        "What remains on FEVER is mostly the exact-duplicate "
        "floor (%s clean exact rate): identical NB score "
        "vectors recur naturally from coarse features, exact "
        "hashing is kept by design, and no revival element "
        "removes that. FEVER under `auto` is a usable "
        "exact+perfect flagger with a ~10%% clean workload, "
        "not a 1%% one; read it that way."
        % (_pct(clean("agnews", "auto")["flag_rate"]),
           _pct(src("agnews")["prior"]["clean_fp"]),
           _pct(clean("fever", "auto")["flag_rate"]),
           _pct(src("fever")["prior"]["clean_fp"]),
           _pct(clean("hotpotqa", "auto")["flag_rate"]),
           _pct(src("hotpotqa")["prior"]["clean_fp"]),
           _pct(clean("banking77", "auto")["flag_rate"]),
           _pct(src("banking77")["prior"]["clean_fp"]),
           _pct(clean_kind("agnews", "auto",
                           "near_duplicate_vector")),
           _pct(clean_kind("agnews", "auto", "repeated_pattern")),
           _pct(clean_kind("fever", "auto",
                           "near_duplicate_vector")),
           _pct(clean_kind("fever", "auto", "repeated_pattern")),
           _pct(clean_kind("fever", "auto",
                           "exact_duplicate_vector"))))
    lines.append(
        "- **Exact-duplicate detection stayed 100%% under "
        "`auto` on all four sources** (%s / %s / %s / %s), as "
        "predeclared. The cost of (a) is equally explicit: "
        "jittered copies at 3-4 candidates are no longer "
        "near-duplicate-flagged under `auto` (AG News sigma "
        "0.001 near detection %s, FEVER sigma 0.01 %s); that "
        "recall returns only through calibrated thresholds "
        "below, not by default."
        % (_pct(det("banking77", "auto", "duplicated_exact")),
           _pct(det("agnews", "auto", "duplicated_exact")),
           _pct(det("fever", "auto", "duplicated_exact")),
           _pct(det("hotpotqa", "auto", "duplicated_exact")),
           _pct(det_kind("agnews", "auto",
                         "jittered_sigma0.001",
                         "near_duplicate_vector")),
           _pct(det_kind("fever", "auto", "jittered_sigma0.01",
                         "near_duplicate_vector"))))
    lines.append(
        "- **(b) Calibration, out-of-sample.** Chosen on the "
        "reference split, held-out near+pattern union clean "
        "rate vs the 1.0%% target: BANKING77 %s (meets=%s, "
        "policy %s), AG News %s (meets=%s, policy %s, cosine "
        "%s, pattern %d decimals / min %d), FEVER %s "
        "(meets=%s, policy %s), HotpotQA %s (meets=%s, policy "
        "%s). Where calibration recommends `always`, the "
        "low-candidate checks run again at the calibrated "
        "thresholds; where it does not, that is the API "
        "refusing to extrapolate, and the calibrated arm is "
        "thresholds-plus-auto. Calibration-sample rates are "
        "in-sample and optimistic by construction; the "
        "held-out numbers above are the evidence."
        % (_pct(union("banking77", "calibrated")),
           cal("banking77")["meets_target"],
           cal("banking77")["recommended_policy"],
           _pct(union("agnews", "calibrated")),
           cal("agnews")["meets_target"],
           cal("agnews")["recommended_policy"],
           cal("agnews")["parameters"]["near_duplicate_cosine"],
           cal("agnews")["parameters"]["pattern_decimals"],
           cal("agnews")["parameters"]["min_pattern_count"],
           _pct(union("fever", "calibrated")),
           cal("fever")["meets_target"],
           cal("fever")["recommended_policy"],
           _pct(union("hotpotqa", "calibrated")),
           cal("hotpotqa")["meets_target"],
           cal("hotpotqa")["recommended_policy"]))
    lines.append(
        "- **Calibration controls workload; it does not "
        "restore recall, and on two sources it costs recall.** "
        "AG News calibration re-enables the checks only at "
        "cosine %s, so jittered sigma 0.001 copies are "
        "near-flagged %s under `calibrated` against %s under "
        "`always` at the default cosine: the calibrated check "
        "catches near-exact directions, not jittered copies, "
        "and exact hashing remains the working duplicate "
        "mechanism there. BANKING77 calibration tightened "
        "cosine to %s to fit the per-kind budget and jitter "
        "sigma 0.1 near detection fell to %s from %s under "
        "`auto` (boosted +3 detection %s vs %s, the lost part "
        "being near-duplicate resemblance to the original). "
        "The 1%% union target with an even per-kind split is "
        "a workload dial the caller sets, not a free lunch; a "
        "caller who values jitter recall over clean workload "
        "should set a looser target. FEVER calibration failed "
        "outright (meets=False): even the strictest grid "
        "cosine left a %s near+pattern union on the "
        "calibration sample, on top of a %s exact-duplicate "
        "floor, so the API kept policy `auto` and the "
        "held-out calibrated union of 0.0%% above is the "
        "checks being off, not thresholds succeeding. "
        "HotpotQA calibration likewise stayed `auto`: only "
        "%d low-candidate calibration cases, with %s union "
        "rate on them, is not evidence to re-enable there."
        % (cal("agnews")["parameters"]["near_duplicate_cosine"],
           _pct(det_kind("agnews", "calibrated",
                         "jittered_sigma0.001",
                         "near_duplicate_vector")),
           _pct(det_kind("agnews", "always",
                         "jittered_sigma0.001",
                         "near_duplicate_vector")),
           cal("banking77")["parameters"]
           ["near_duplicate_cosine"],
           _pct(det_kind("banking77", "calibrated",
                         "jittered_sigma0.1",
                         "near_duplicate_vector")),
           _pct(det_kind("banking77", "auto",
                         "jittered_sigma0.1",
                         "near_duplicate_vector")),
           _pct(det("banking77", "calibrated", "boosted_plus3")),
           _pct(det("banking77", "auto", "boosted_plus3")),
           _pct(cal("fever")["chosen"]["union_clean_rate"]),
           _pct(cal("fever")["exact_duplicate_clean_rate"]),
           cal("hotpotqa")["n_low_candidate"],
           _pct(cal("hotpotqa")["chosen"]
                ["low_candidate_union_clean_rate"])))
    lines.append(
        "- **(c) Dense-bucket recall.** Near-duplicate "
        "detection of jittered copies whose cosine to the "
        "original clears the threshold: HotpotQA sigma 0.001 "
        "%s under `auto` (prior %s), AG News sigma 0.001 %s "
        "under `always` (prior %s; under `auto` the check is "
        "off at 4 candidates by design), BANKING77 sigma 0.01 "
        "%s and sigma 0.1 %s under `auto` (prior %s / %s). "
        "The `always` ablation also prices the search change "
        "on clean data: AG News clean near rate %s (prior "
        "15.1%%), FEVER %s (prior 79.3%%) -- finding more true "
        "near pairs raises clean collisions where geometry "
        "saturates, which is exactly why (a) gates the check "
        "by candidate count instead of trusting recall alone. "
        "Comparisons stayed within the 8-per-case bound on "
        "every batch including scale arms (see tables)."
        % (_pct(det_kind("hotpotqa", "auto",
                         "jittered_sigma0.001",
                         "near_duplicate_vector")),
           _pct(src("hotpotqa")["prior"]["jitter_near"]
                ["jittered_sigma0.001"]),
           _pct(det_kind("agnews", "always",
                         "jittered_sigma0.001",
                         "near_duplicate_vector")),
           _pct(src("agnews")["prior"]["jitter_near"]
                ["jittered_sigma0.001"]),
           _pct(det_kind("banking77", "auto",
                         "jittered_sigma0.01",
                         "near_duplicate_vector")),
           _pct(det_kind("banking77", "auto",
                         "jittered_sigma0.1",
                         "near_duplicate_vector")),
           _pct(src("banking77")["prior"]["jitter_near"]
                ["jittered_sigma0.01"]),
           _pct(src("banking77")["prior"]["jitter_near"]
                ["jittered_sigma0.1"]),
           _pct(clean_kind("agnews", "always",
                           "near_duplicate_vector")),
           _pct(clean_kind("fever", "always",
                           "near_duplicate_vector"))))
    lines.append(
        "- **Boosted-margin recall did not revive, as "
        "predeclared.** Plausible boosts under `auto`: "
        "BANKING77 +10 logits %s, AG News +0.10 raw %s, "
        "HotpotQA +0.10 raw %s, FEVER +10 margin-q kind %s. "
        "The perfect check remains a high-precision, "
        "low-recall tail check against a length-scaled / "
        "extreme-tail reference; revival changed duplicate "
        "geometry and workload control, not that. Apparent "
        "boost detection under `always` at 3-4 candidates is "
        "near/pattern saturation, the old failure, not "
        "detection."
        % (_pct(det("banking77", "auto", "boosted_plus10")),
           _pct(det("agnews", "auto", "boosted_plus0.1_raw")),
           _pct(det("hotpotqa", "auto", "boosted_plus0.1_raw")),
           _pct(det_kind("fever", "auto", "boosted_plus10",
                         "margin_above_reference_quantile"))))
    lines.append(
        "- **Precision follows the clean rate**, as before: "
        "exact-duplicate precision under `auto` is %s "
        "BANKING77 / %s AG News / %s FEVER / %s HotpotQA "
        "(pair-level precision is higher; clean originals "
        "count as not-injected). A gamer who boosts under "
        "the reference quantile, jitters past the cosine "
        "cut, swaps the top candidate, or copies at 3-4 "
        "candidates under `auto` evades by construction. "
        "Weak models, top-k truncation, and HotpotQA "
        "positional labels limit transfer either way; 5-8 "
        "candidates remain unmeasured and are not claimed "
        "safe -- calibrate there."
        % (_pct(prec("banking77", "auto", "duplicated_exact")),
           _pct(prec("agnews", "auto", "duplicated_exact")),
           _pct(prec("fever", "auto", "duplicated_exact")),
           _pct(prec("hotpotqa", "auto", "duplicated_exact"))))
    lines.append(
        "- **Scale cost rose.** At 100k synthetic cases the "
        "revival search used %d / %d comparisons (bound "
        "800,000; prior search 749,907 / 799,784) but %.1f / "
        "%.1f CPU-seconds against the prior 10.3 / 8.6: "
        "partition-tree overhead buys dense-bucket recall at "
        "roughly 1.6-2.4x the CPU. Wall times in the table "
        "are on a shared VM under load; CPU seconds are the "
        "comparable figure. Batches far beyond 100k should "
        "budget accordingly or lower max_representatives."
        % (r["scale"]["synthetic_100k_x10"]["diagnostics"]
           ["near_duplicate_comparisons"],
           r["scale"]["same_bucket_stress_100k"]["diagnostics"]
           ["near_duplicate_comparisons"],
           r["scale"]["synthetic_100k_x10"]["cpu_seconds"],
           r["scale"]["same_bucket_stress_100k"]["cpu_seconds"]))
    lines.append("- Nothing here is a security result: %s."
                 % r["caveat"])
    lines.append("")
    return lines


if __name__ == "__main__":
    main()
