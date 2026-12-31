"""Assurance bundle validation (2026-12-30).

Protocol, fixed before running:
(a) Guarantee coverage simulation, known truth: margin
    m ~ U(0,1), P(correct|m) = 0.55 + 0.45 m, so true
    selective risk at threshold t is 0.225(1-t) and true
    wrong-commit rate is 0.225(1-t)^2. n_cal=500, 2000 reps,
    delta=0.10. LTT wrong-commit alpha=0.01 and selective
    alpha=0.05: fraction of reps whose chosen threshold's
    TRUE risk exceeds alpha must be <= delta (MC error
    reported). CRC alpha=0.01: mean true wrong-commit rate
    over reps must be <= alpha. Point-estimate ceiling
    (existing Gate door) violation rate reported as the
    comparison the certificate is buying insurance against.
(b) Real sources already in repo (BANKING77 / AG News /
    FEVER claim-only, weak hand-rolled NB, same construction
    as narrowing-2026-12-30): predicted test cases split
    half calibration / half held-out (seed 0). Same alphas
    for every source: selective 0.02, wrong-commit 0.01,
    delta 0.10. Held-out rates at the chosen threshold,
    recalibrator race (top1 prob vs correctness, held-out
    log-loss identity vs chosen), AURC, sensitivity
    break-evens. Negatives (nothing certifies, identity
    wins, gate pays nowhere) are results, not failures to
    hide.
"""
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "..", "src"))
from commit_or_ask import (  # noqa: E402
    Gate, apply_recalibrator, aurc_report, certified_threshold,
    crc_threshold, recalibrate, sensitivity_curves,
)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())  # noqa: E731


def make_cases(rng, n):
    cases, gold = [], []
    for _ in range(n):
        m = rng.random()
        correct = rng.random() < 0.55 + 0.45 * m
        cases.append([(1 + m) / 2, (1 - m) / 2])
        gold.append(0 if correct else 1)
    return cases, gold


def coverage_simulation(reps=2000, n=500, seed=0):
    rng = random.Random(seed)
    out = {}
    for metric, alpha, true_risk in (
            ("wrong_commit_rate", 0.01,
             lambda t: 0.225 * (1 - t) ** 2 if t < 1 else 0.0),
            ("selective_risk", 0.05,
             lambda t: 0.225 * (1 - t) if t < 1 else None)):
        violations = none = 0
        asks, insurance = [], []
        point_violations = 0
        for _ in range(reps):
            cases, gold = make_cases(rng, n)
            r = certified_threshold(
                cases, gold, alpha=alpha, delta=0.10,
                metric=metric, score_type="probabilities")
            if r["chosen"] is None:
                none += 1
            else:
                if true_risk(r["chosen_threshold"]) > alpha:
                    violations += 1
                asks.append(r["chosen"]["ask_rate"])
                insurance.append(r["insurance_extra_ask_rate"])
            point_t = r["point_estimate_threshold"]
            point_true = true_risk(min(point_t, 1.0))
            if point_true is not None and point_true > alpha:
                point_violations += 1
        rate = violations / reps
        out[metric] = {
            "alpha": alpha, "delta": 0.10, "reps": reps, "n": n,
            "violations": violations,
            "violation_rate": rate,
            "violation_rate_mc_se": math.sqrt(
                rate * (1 - rate) / reps),
            "none_certified": none,
            "mean_ask_rate_chosen": (sum(asks) / len(asks)
                                     if asks else None),
            "mean_insurance_extra_ask_rate": (
                sum(insurance) / len(insurance)
                if insurance else None),
            "point_estimate_violation_rate":
                point_violations / reps,
        }
    # Amendment (labelled, after first run): selective arm at
    # n=500 certified nothing in 2000/2000 reps -- coverage
    # vacuous. Same alpha/delta at n=5000, 500 reps, to check
    # the guarantee where certification is feasible. The
    # n=500 negative stays in the results above.
    viol = none = 0
    asks = []
    for _ in range(500):
        cases, gold = make_cases(rng, 5000)
        r = certified_threshold(
            cases, gold, alpha=0.05, delta=0.10,
            metric="selective_risk", score_type="probabilities")
        if r["chosen"] is None:
            none += 1
        else:
            if 0.225 * (1 - r["chosen_threshold"]) > 0.05:
                viol += 1
            asks.append(r["chosen"]["ask_rate"])
    out["selective_risk_n5000_amendment"] = {
        "alpha": 0.05, "delta": 0.10, "reps": 500, "n": 5000,
        "violations": viol, "violation_rate": viol / 500,
        "none_certified": none,
        "mean_ask_rate_chosen": (sum(asks) / len(asks)
                                 if asks else None),
    }
    crc_true, crc_asks = [], []
    for _ in range(reps):
        cases, gold = make_cases(rng, n)
        c = crc_threshold(cases, gold, alpha=0.01,
                          score_type="probabilities")
        t = c["chosen_threshold"]
        crc_true.append(0.225 * (1 - t) ** 2 if t < 1 else 0.0)
        if c["chosen"]:
            crc_asks.append(c["chosen"]["ask_rate"])
    mean_true = sum(crc_true) / reps
    out["crc_wrong_commit_rate"] = {
        "alpha": 0.01, "reps": reps, "n": n,
        "mean_true_rate": mean_true,
        "mean_true_rate_mc_se": math.sqrt(
            sum((x - mean_true) ** 2 for x in crc_true)
            / (reps - 1) / reps),
        "mean_ask_rate_chosen": (sum(crc_asks) / len(crc_asks)
                                 if crc_asks else None),
    }
    return out


class NB:
    """Same weak hand-rolled NB as narrowing validation."""

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        df = Counter()
        docs = [tok(t) for t in texts]
        for d in docs:
            df.update(set(d))
        self.vocab = {w for w, c in df.items() if c >= 2}
        self.counts = {c: Counter() for c in self.classes}
        self.tot = Counter()
        self.prior = Counter(labels)
        for d, y in zip(docs, labels):
            f = [w for w in d if w in self.vocab]
            self.counts[y].update(f)
            self.tot[y] += len(f)
        return self

    def predict_proba(self, texts):
        V = len(self.vocab)
        out = []
        for t in texts:
            f = [w for w in tok(t) if w in self.vocab]
            scores = []
            for c in self.classes:
                s = math.log(self.prior[c]
                             / sum(self.prior.values()))
                den = self.tot[c] + V
                s += sum(math.log((self.counts[c][w] + 1) / den)
                         for w in f)
                scores.append(s)
            m = max(scores)
            e = [math.exp(s - m) for s in scores]
            out.append([x / sum(e) for x in e])
        return out


def held_out_rates(cases, gold, threshold):
    committed = wrong = 0
    for scores, g in zip(cases, gold):
        order = sorted(range(len(scores)),
                       key=lambda i: -scores[i])
        margin = scores[order[0]] - scores[order[1]]
        if margin >= threshold:
            committed += 1
            if order[0] != g:
                wrong += 1
    n = len(cases)
    return {
        "ask_rate": 1 - committed / n,
        "wrong_commit_rate": wrong / n,
        "selective_risk": (wrong / committed
                           if committed else None),
        "committed": committed,
    }


def logloss(probs, gold):
    eps = 1e-15
    return -sum(y * math.log(min(max(p, eps), 1 - eps))
                + (1 - y) * math.log(min(max(1 - p, eps),
                                          1 - eps))
                for p, y in zip(probs, gold)) / len(gold)


def real_source(name, train, test):
    (tx, ty), (ex, ey) = train, test
    model = NB().fit(tx, ty)
    probs = model.predict_proba(ex)
    gold = [model.classes.index(y) for y in ey]
    idx = list(range(len(probs)))
    random.Random(0).shuffle(idx)
    half = len(idx) // 2
    cal = [idx[:half], ]
    cal_cases = [probs[i] for i in idx[:half]]
    cal_gold = [gold[i] for i in idx[:half]]
    test_cases = [probs[i] for i in idx[half:]]
    test_gold = [gold[i] for i in idx[half:]]
    del cal
    out = {"dataset": name, "n_calibration": len(cal_cases),
           "n_test": len(test_cases)}
    for metric, alpha in (("selective_risk", 0.02),
                          ("wrong_commit_rate", 0.01)):
        r = certified_threshold(
            cal_cases, cal_gold, alpha=alpha, delta=0.10,
            metric=metric, score_type="probabilities")
        entry = {
            "alpha": alpha,
            "chosen_threshold": r["chosen_threshold"],
            "only_always_ask": r["only_always_ask"],
            "insurance_extra_ask_rate":
                r["insurance_extra_ask_rate"],
            "point_estimate_threshold":
                r["point_estimate_threshold"],
        }
        if r["chosen"] is not None:
            entry["calibration"] = {
                k: r["chosen"][k] for k in
                ("ask_rate", "wrong_commit_rate",
                 "selective_risk")}
            entry["held_out"] = held_out_rates(
                test_cases, test_gold, r["chosen_threshold"])
        out["certified_" + metric] = entry
    crc = crc_threshold(cal_cases, cal_gold, alpha=0.01,
                        score_type="probabilities")
    out["crc_wrong_commit_rate"] = {
        "alpha": 0.01,
        "chosen_threshold": crc["chosen_threshold"],
        "only_always_ask": crc["only_always_ask"],
        "held_out": held_out_rates(
            test_cases, test_gold, crc["chosen_threshold"]),
    }
    # Recalibrator race on top1 probability vs correctness.
    def top1_correct(cases, golds):
        ps, ys = [], []
        for scores, g in zip(cases, golds):
            choice = max(range(len(scores)),
                         key=lambda i: scores[i])
            ps.append(scores[choice])
            ys.append(int(choice == g))
        return ps, ys
    cal_p, cal_y = top1_correct(cal_cases, cal_gold)
    test_p, test_y = top1_correct(test_cases, test_gold)
    race = recalibrate(cal_p, cal_y)
    out["recalibrate"] = {
        "chosen": race["method"],
        "cv_logloss": {m: race["cv"][m]["logloss"]
                       for m in race["cv"]},
        "held_out_logloss_identity": logloss(test_p, test_y),
        "held_out_logloss_chosen": logloss(
            apply_recalibrator(test_p, race), test_y),
    }
    gate = Gate(score_type="probabilities")
    out["aurc"] = aurc_report(gate, test_cases, test_gold)
    sens = sensitivity_curves(cal_cases, cal_gold,
                              test_cases, test_gold,
                              score_type="probabilities")
    out["sensitivity"] = {
        "break_even_cost_ratios_at_reliability_1":
            sens["by_reliability"][1.0][
                "break_even_cost_ratios"],
        "break_even_reliabilities_at_cost_ratio_20":
            sens["by_cost_ratio"][20.0][
                "break_even_reliabilities"],
        "delta_L_cost20_rel1":
            sens["by_reliability"][1.0]["delta_L"][20.0],
    }
    return out


def load_csv(path, tc, lc):
    rows = list(csv.DictReader(
        open(path, encoding="utf-8", errors="ignore")))
    return [r[tc] for r in rows], [r[lc] for r in rows]


def main():
    results = {"coverage_simulation": coverage_simulation(),
               "real_sources": []}
    b = f"{ROOT}/experiments/real-data-2026-12-22/banking77/data"
    results["real_sources"].append(real_source(
        "BANKING77",
        load_csv(f"{b}/train.csv", "text", "category"),
        load_csv(f"{b}/test.csv", "text", "category")))

    def load_ag(path, limit):
        rows = list(csv.reader(
            open(path, encoding="utf-8", errors="ignore")))[:limit]
        return [r[1] + " " + r[2] for r in rows], \
            [r[0] for r in rows]
    a = f"{ROOT}/experiments/real-data-2026-12-22/agnews/data"
    results["real_sources"].append(real_source(
        "AG News", load_ag(f"{a}/train.csv", 20000),
        load_ag(f"{a}/test.csv", 7600)))
    fever = json.load(open(
        f"{ROOT}/experiments/real-data-2026-12-22/fever/data/"
        "fever_sample.json"))
    fx = lambda rows: ([r.get("claim", "") for r in rows],  # noqa
                       [r.get("label", "") for r in rows])
    results["real_sources"].append(real_source(
        "FEVER claim-only", fx(fever["train"][:4000]),
        fx(fever["test"][:2000])))
    def sanitize(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            return "inf" if obj > 0 else "-inf"
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj
    results = sanitize(results)
    path = os.path.join(os.path.dirname(__file__),
                        "results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
