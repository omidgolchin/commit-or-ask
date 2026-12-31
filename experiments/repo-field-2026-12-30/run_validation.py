"""Repo-field-study improvements validation (2026-12-30).

Protocol, fixed before running:
(a) Real sources (BANKING77 / AG News / FEVER claim-only, same
    weak hand-rolled NB construction as assurance validation):
    scalar log = top1 probability + top-pick correctness on the
    predicted test set. Incumbent constants 0.75 and 0.80 (the
    field-study shapes), cost ratio 20. Audit splits calibration/
    test itself (seed 0). Report discrimination verdict, priced
    threshold, held-out incumbent vs priced mean loss + bootstrap
    CI, asks/wrong per 100. Negatives (incumbent not beaten,
    abstention) are results.
(b) Simulated incumbent logs, labelled synthetic: Kitsune-like
    verbalised 0-100 with incumbent 75; Coral-like 0.8 with
    per-row error costs (1 in 20 cases costs 100, rest 5);
    RAG-like score with no discrimination (correctness
    independent of score) -- audit must abstain.
(c) Queue ordering: on each real source's test half, reviewing
    the top 10% by expected-loss order vs uncertainty order vs
    recency (log order): realised loss avoided per reviewed case
    (wrong-and-reviewed saves error_cost 20, review costs 1).
    Expected-loss uses calibration-binned p_error; uncertainty
    uses lowest top1 prob. Same budget, same cases.
(d) Overturn tracking: committed band with true overturn rate
    0.05, assurance sample n=100 labelled, 2000 reps: Wilson 95%
    interval coverage of 0.05, verdict rates at alpha=0.02/0.10.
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
    assurance_sample, audit_scalar_log, expected_loss_queue,
    from_scalar_log, track_overturns,
)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())  # noqa: E731


class NB:
    """Same weak hand-rolled NB as assurance validation."""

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


def scalar_rows(probs, gold):
    rows = []
    for i, (scores, g) in enumerate(zip(probs, gold)):
        choice = max(range(len(scores)), key=lambda j: scores[j])
        rows.append({"id": i, "score": scores[choice],
                     "correct": int(choice == g)})
    return rows


def real_source(name, train, test):
    (tx, ty), (ex, ey) = train, test
    model = NB().fit(tx, ty)
    probs = model.predict_proba(ex)
    gold = [model.classes.index(y) for y in ey]
    rows = scalar_rows(probs, gold)
    out = {"dataset": name, "n": len(rows), "audits": {}}
    for incumbent in (0.75, 0.80):
        r = audit_scalar_log(rows, incumbent_threshold=incumbent,
                             cost_ratio=20.0)
        out["audits"][str(incumbent)] = {
            "verdict": r["discrimination"]["verdict"],
            "auroc": r["discrimination"]["auroc"],
            "confident_quartile_error": r["discrimination"][
                "error_rate_most_confident_quartile"],
            "priced_threshold": r["priced_threshold"],
            "incumbent_mean_loss":
                r["table"]["incumbent"]["mean_loss"],
            "priced_mean_loss": r["table"]["priced"]["mean_loss"],
            "difference": r["difference"][
                "priced_minus_incumbent_mean_loss"],
            "difference_ci": r["difference"]["bootstrap_95"],
            "incumbent_asks_per_100":
                r["table"]["incumbent"]["asks_per_100"],
            "priced_asks_per_100":
                r["table"]["priced"]["asks_per_100"],
            "incumbent_wrong_per_100":
                r["table"]["incumbent"]["wrong_commits_per_100"],
            "priced_wrong_per_100":
                r["table"]["priced"]["wrong_commits_per_100"],
        }
    # (c) queue ordering at 10% review budget, audit's own split
    # replicated: calibration = first half of seeded shuffle.
    parsed = from_scalar_log(rows)["rows"]
    order = list(range(len(parsed)))
    random.Random(0).shuffle(order)
    cut = len(parsed) // 2
    calibration = [parsed[i] for i in sorted(order[:cut])]
    test_rows = [parsed[i] for i in sorted(order[cut:])]
    budget = max(1, int(0.10 * len(test_rows)))

    def realised(reviewed):
        return sum((20.0 if not r["correct"] else 0.0) - 1.0
                   for r in reviewed) / len(reviewed)

    expected = expected_loss_queue(
        test_rows, calibration_rows=calibration, limit=budget)
    by_id = {r["id"]: r for r in test_rows}
    uncertainty = sorted(test_rows, key=lambda r: r["score"])[:budget]
    recency = test_rows[:budget]
    out["queue_ordering_10pct"] = {
        "budget": budget,
        "expected_loss_realised_saving_per_review":
            realised([by_id[r["id"]] for r in expected]),
        "uncertainty_realised_saving_per_review":
            realised(uncertainty),
        "recency_realised_saving_per_review": realised(recency),
    }
    return out


def simulated():
    out = {}
    rng = random.Random(11)
    kitsune = []
    for i in range(2000):
        score = rng.random()
        kitsune.append({
            "id": i, "score": round(100 * score),
            "correct": int(rng.random() < 0.45 + 0.55 * score),
            "route": "commit" if score >= 0.75 else "review"})
    r = audit_scalar_log(kitsune, incumbent_threshold=75)
    out["kitsune_like_75"] = {
        "scale": r["score_scale"], "verdict":
            r["discrimination"]["verdict"],
        "priced_threshold": r["priced_threshold"],
        "incumbent_mean_loss": r["table"]["incumbent"]["mean_loss"],
        "priced_mean_loss": r["table"]["priced"]["mean_loss"],
        "difference_ci": r["difference"]["bootstrap_95"],
    }
    rng = random.Random(12)
    coral = []
    for i in range(2000):
        score = rng.random()
        coral.append({
            "id": i, "score": score,
            "correct": int(rng.random() < 0.5 + 0.5 * score),
            "error_cost": 100 if i % 20 == 0 else 5,
            "ask_cost": 1})
    r = audit_scalar_log(coral, incumbent_threshold=0.8)
    out["coral_like_0.8_per_row_costs"] = {
        "verdict": r["discrimination"]["verdict"],
        "priced_threshold": r["priced_threshold"],
        "incumbent_mean_loss": r["table"]["incumbent"]["mean_loss"],
        "priced_mean_loss": r["table"]["priced"]["mean_loss"],
        "difference_ci": r["difference"]["bootstrap_95"],
        "queue_top_error_costs":
            [q["error_cost"] for q in r["queue"][:10]],
    }
    rng = random.Random(13)
    rag = [{"id": i, "score": rng.random(),
            "correct": int(rng.random() < 0.7)}
           for i in range(2000)]
    r = audit_scalar_log(rag, incumbent_threshold=0.30)
    out["rag_like_no_discrimination"] = {
        "verdict": r["discrimination"]["verdict"],
        "auroc": r["discrimination"]["auroc"],
        "recommendation_prefix": r["recommendation"][:60],
    }
    return out


def overturn_coverage(reps=2000, n_band=5000, n_sample=100,
                      true_rate=0.05, seed=0):
    rng = random.Random(seed)
    covered = 0
    verdicts = {0.02: Counter(), 0.10: Counter()}
    for _ in range(reps):
        band = [{"id": i, "score": 0.9,
                 "correct": rng.random() >= true_rate}
                for i in range(n_band)]
        sample = assurance_sample(band, threshold=0.75,
                                  n=n_sample, seed=rng.randrange(10**9))
        outcomes = {r["id"]: r["correct"] for r in sample}
        report = track_overturns(sample, outcomes)
        lo, hi = report["wilson_95"]
        covered += 1 if lo <= true_rate <= hi else 0
        for alpha in verdicts:
            verdicts[alpha][track_overturns(
                sample, outcomes, alpha=alpha)["verdict"]] += 1
    return {
        "true_rate": true_rate, "reps": reps, "n_sample": n_sample,
        "wilson_coverage": covered / reps,
        "verdicts_alpha_0.02": dict(verdicts[0.02]),
        "verdicts_alpha_0.10": dict(verdicts[0.10]),
    }


def queue_heterogeneous(reps=200, n=2000, seed=21):
    """Amendment (labelled, after first run): under uniform costs
    expected-loss order is a monotone transform of uncertainty
    order and ties it exactly on all three real sources -- the
    ordering only differs when error costs differ per case.
    Coral-like log: 1 in 20 cases error_cost 100, rest 5.
    Review top 10% by expected-loss vs uncertainty vs recency;
    realised saving per review, mean over reps."""
    rng = random.Random(seed)
    totals = Counter()
    for _ in range(reps):
        rows = []
        for i in range(n):
            score = rng.random()
            rows.append({
                "id": i, "score": score,
                "correct": rng.random() < 0.5 + 0.5 * score,
                "error_cost": 100.0 if i % 20 == 0 else 5.0,
                "ask_cost": 1.0})
        calibration, test_rows = rows[:n // 2], rows[n // 2:]
        budget = int(0.10 * len(test_rows))

        def realised(reviewed):
            return sum((r["error_cost"] if not r["correct"]
                        else 0.0) - 1.0
                       for r in reviewed) / len(reviewed)
        expected = expected_loss_queue(
            test_rows, calibration_rows=calibration, limit=budget)
        by_id = {r["id"]: r for r in test_rows}
        totals["expected_loss"] += realised(
            [by_id[r["id"]] for r in expected])
        totals["uncertainty"] += realised(
            sorted(test_rows, key=lambda r: r["score"])[:budget])
        totals["recency"] += realised(test_rows[:budget])
    return {"reps": reps, "budget_share": 0.10,
            "mean_realised_saving_per_review":
                {k: v / reps for k, v in totals.items()}}


def load_csv(path, tc, lc):
    rows = list(csv.DictReader(
        open(path, encoding="utf-8", errors="ignore")))
    return [r[tc] for r in rows], [r[lc] for r in rows]


def main():
    results = {"real_sources": [], "simulated": simulated(),
               "overturn_coverage": overturn_coverage(),
               "queue_heterogeneous_amendment":
                   queue_heterogeneous()}
    b = f"{ROOT}/experiments/real-data-2026-12-22/banking77/data"
    results["real_sources"].append(real_source(
        "BANKING77",
        load_csv(f"{b}/train.csv", "text", "category"),
        load_csv(f"{b}/test.csv", "text", "category")))

    def load_ag(path, limit):
        rows = list(csv.reader(
            open(path, encoding="utf-8", errors="ignore")))[:limit]
        return [r[1] + " " + r[2] for r in rows], [r[0] for r in rows]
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
    path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
