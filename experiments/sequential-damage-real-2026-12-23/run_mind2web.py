"""Mind2Web accounting evaluation of the sequential damage term.

Protocol: PROTOCOL_B.md (frozen 2026-12-23). Primary contrast:
library `estimated` (err*(1+damage)) minus `estimated_error`
(err-only), matched ask budget, paired test episodes, bootstrap
clustered by website. Accounting only: an ask is assumed to
resolve the step correctly; recorded later steps are not
repaired. Scores are constructed TF-IDF cosines (query =
confirmed_task + gold action history; candidate = element text
+ frozen attribute subset), fitted on the calibration split only.

Usage: python3 run_mind2web.py <extracted.jsonl> <extract_stats.json>
Writes/merges results.json and per_episode_losses.json next to
this script (key "mind2web").
"""
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from commit_or_ask.sequential import SequentialGate, make_episode, \
    evaluate_sequential  # noqa: E402

SEED = 20261223
COST = 20.0
ATTR_KEYS = ("aria_label", "placeholder", "title", "alt", "value",
             "name", "id", "role", "type")
TOKEN = re.compile(r"[a-z0-9]{2,}")


def tokens(text):
    return TOKEN.findall((text or "").lower())


def candidate_text(cand):
    parts = [cand.get("tag") or "", cand.get("text") or ""]
    attrs = cand.get("attributes") or {}
    for key in ATTR_KEYS:
        if attrs.get(key):
            parts.append(str(attrs[key]))
    return " ".join(parts)


def episode_steps(row):
    """Kept steps as (query, candidate_texts); count dropped."""
    steps, dropped = [], 0
    for t, act in enumerate(row["actions"]):
        if not act["pos"]:
            dropped += 1
            continue
        query = row["confirmed_task"] + " " + " ".join(
            (row["action_reprs"] or [])[:t])
        cands = [candidate_text(act["pos"][0])] + [
            candidate_text(c) for c in act["neg"]]
        steps.append((query, cands))
    return steps, dropped


def scan(path):
    """Pass A: ids/websites + drop counts, no texts retained."""
    meta, dropped_steps, dropped_eps = [], 0, 0
    with open(path) as fh:
        for line in fh:
            row = json.loads(line)
            steps, dropped = episode_steps(row)
            dropped_steps += dropped
            if len(steps) < 2:
                dropped_eps += 1
                continue
            meta.append({"annotation_id": row["annotation_id"],
                         "website": row["website"],
                         "domain": row["domain"]})
    return meta, dropped_steps, dropped_eps


def fit_idf(path, cal_ids):
    """Pass B: vocabulary/IDF from calibration texts only."""
    df = Counter()
    n_docs = 0
    token_cache = {}
    with open(path) as fh:
        for line in fh:
            row = json.loads(line)
            if row["annotation_id"] not in cal_ids:
                continue
            steps, _ = episode_steps(row)
            if len(steps) < 2:
                continue
            for query, cands in steps:
                for text in [query] + cands:
                    n_docs += 1
                    uniq = token_cache.get(text)
                    if uniq is None:
                        uniq = frozenset(tokens(text))
                        if len(token_cache) < 600000:
                            token_cache[text] = uniq
                    for tok in uniq:
                        df[tok] += 1
    return {tok: math.log((1 + n_docs) / (1 + c)) + 1.0
            for tok, c in df.items() if c >= 2}


def tfidf_vec(text, idf, cache):
    vec = cache.get(text)
    if vec is not None:
        return vec
    counts = Counter(t for t in tokens(text) if t in idf)
    vec = {t: (1.0 + math.log(c)) * idf[t] for t, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    vec = {t: v / norm for t, v in vec.items()}
    if len(cache) < 600000:
        cache[text] = vec
    return vec


def score_all(path, cal_ids, idf):
    """Pass C: score every kept episode; retain scores only."""
    cal, test = [], []
    cache = {}
    with open(path) as fh:
        for line in fh:
            row = json.loads(line)
            steps_raw, _ = episode_steps(row)
            if len(steps_raw) < 2:
                continue
            steps = []
            for query, cands in steps_raw:
                q = tfidf_vec(query, idf, cache)
                scores = []
                for text in cands:
                    vec = tfidf_vec(text, idf, cache)
                    if len(vec) < len(q):
                        s = sum(v * q.get(t, 0.0)
                                for t, v in vec.items())
                    else:
                        s = sum(v * vec.get(t, 0.0)
                                for t, v in q.items())
                    scores.append(s)
                top = max(range(len(scores)),
                          key=lambda i: scores[i])
                ordered = sorted(scores, reverse=True)
                steps.append({
                    "scores": scores, "correct": (top == 0),
                    "margin": ordered[0] - (ordered[1]
                                            if len(ordered) > 1
                                            else 0.0)})
            ep = {"website": row["website"],
                  "domain": row["domain"],
                  "annotation_id": row["annotation_id"],
                  "steps": steps}
            (cal if row["annotation_id"] in cal_ids
             else test).append(ep)
    return cal, test


def auroc(pairs):
    """AUROC of margin predicting correct; pairs=(margin, correct)."""
    pos = [m for m, c in pairs if c]
    neg = [m for m, c in pairs if not c]
    if not pos or not neg:
        return None
    ordered = sorted(pairs)
    rank_sum, i = 0.0, 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        rank_sum += avg_rank * sum(1 for k in range(i, j)
                                   if ordered[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (
        len(pos) * len(neg))


def episode_losses(gate, episodes, policies, propagation=0.0):
    out = {p: [] for p in policies}
    for ep in episodes:
        total = len(ep["steps"])
        for policy in policies:
            loss = asks = wrong = 0.0
            for t, step in enumerate(ep["steps"]):
                remaining = total - 1 - t
                if step["margin"] < gate.threshold(policy, remaining):
                    asks += 1
                    loss += 1.0
                elif not step["correct"]:
                    wrong += 1
                    loss += COST * (1.0 + propagation * remaining)
            out[policy].append({"loss": loss, "asks": asks,
                                "wrong_commits": wrong,
                                "n_steps": total,
                                "website": ep["website"]})
    return out


def boot_ci(diffs_by_cluster, n_boot=2000, seed=SEED):
    """Cluster bootstrap of the episode-mean difference."""
    clusters = list(diffs_by_cluster.values())
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        picked = [clusters[rng.randrange(len(clusters))]
                  for _ in clusters]
        total = sum(sum(c) for c in picked)
        n = sum(len(c) for c in picked)
        means.append(total / n)
    means.sort()
    sd = (sum((m - sum(means) / len(means)) ** 2
              for m in means) / len(means)) ** 0.5
    return {"ci95": [means[int(0.025 * n_boot)],
                     means[min(n_boot - 1, int(0.975 * n_boot))]],
            "boot_sd": sd}


def contrast(losses, a, b, clustered=True):
    diffs = [x["loss"] - y["loss"]
             for x, y in zip(losses[a], losses[b])]
    by_cluster = defaultdict(list)
    for row, d in zip(losses[a], diffs):
        by_cluster[row["website"] if clustered
                   else len(by_cluster)].append(d)
    boot = boot_ci(by_cluster)
    mean = sum(diffs) / len(diffs)
    sd = (sum((d - mean) ** 2 for d in diffs) / len(diffs)) ** 0.5
    return {"delta_per_episode": mean, "paired_sd": sd,
            "ci95_cluster_website" if clustered else "ci95_episode":
                boot["ci95"],
            "boot_sd": boot["boot_sd"],
            "mde80": 2.8 * boot["boot_sd"]}


def summarise(losses):
    out = {}
    for policy, rows in losses.items():
        n = len(rows)
        steps = sum(r["n_steps"] for r in rows)
        out[policy] = {
            "loss_per_episode": sum(r["loss"] for r in rows) / n,
            "ask_rate": sum(r["asks"] for r in rows) / steps,
            "wrong_commits_per_episode":
                sum(r["wrong_commits"] for r in rows) / n,
        }
    return out


def run_budget(cal_eps, test_eps, budget, propagation=0.0):
    gate = SequentialGate(signal="margin", cost_ratio=COST,
                          propagation=propagation,
                          answer_reliability=1.0, score_type="scores")
    cal_lib = [make_episode([s["scores"] for s in ep["steps"]],
                            golds=[0] * len(ep["steps"]))
               for ep in cal_eps]
    gate.fit(cal_lib, ask_budget=budget)
    policies = ("never_ask", "independent", "allocated",
                "estimated", "estimated_error")
    losses = episode_losses(gate, test_eps, policies,
                            propagation=propagation)
    result = {
        "budget": budget, "propagation": propagation,
        "fit_info": gate.fit_info,
        "cal_weights_by_remaining": {
            str(r): {"err": gate.estimated_error_rates[r],
                     "damage": gate.estimated_damage[r],
                     "damage_known":
                         gate.estimated_damage_known[r],
                     "weight_err_damage": gate.estimated_weights[r],
                     "weight_err_only":
                         gate.estimated_error_weights[r],
                     "n_steps": gate.estimated_step_counts[r]}
            for r in sorted(gate.estimated_weights)},
        "test_policies": summarise(losses),
        "primary_estimated_minus_estimated_error":
            contrast(losses, "estimated", "estimated_error"),
        "primary_unclustered_sensitivity":
            contrast(losses, "estimated", "estimated_error",
                     clustered=False),
        "estimated_minus_independent":
            contrast(losses, "estimated", "independent"),
        "estimated_error_minus_independent":
            contrast(losses, "estimated_error", "independent"),
    }
    return gate, losses, result


def main():
    extracted, stats_path = sys.argv[1], sys.argv[2]
    extract_stats = json.load(open(stats_path))
    meta, dropped_steps, dropped_eps = scan(extracted)
    meta.sort(key=lambda e: e["annotation_id"])
    rng = random.Random(SEED)
    order = list(range(len(meta)))
    rng.shuffle(order)
    cal_ids = {meta[i]["annotation_id"]
               for i in order[:len(order) // 2]}
    print("episodes kept", len(meta), "cal", len(cal_ids),
          "test", len(meta) - len(cal_ids),
          "dropped steps", dropped_steps,
          "dropped episodes", dropped_eps, flush=True)
    idf = fit_idf(extracted, cal_ids)
    print("vocab", len(idf), flush=True)
    cal, test = score_all(extracted, cal_ids, idf)
    print("scored cal", len(cal), "test", len(test), flush=True)

    def signal_stats(eps):
        pairs = [(s["margin"], s["correct"])
                 for ep in eps for s in ep["steps"]]
        return {"n_episodes": len(eps), "n_steps": len(pairs),
                "mean_steps": len(pairs) / len(eps),
                "top1_accuracy": sum(c for _, c in pairs) / len(pairs),
                "margin_auroc": auroc(pairs),
                "mean_candidates": sum(len(s["scores"])
                                       for ep in eps
                                       for s in ep["steps"]) / len(pairs)}

    results = {"extract_stats": {k: v for k, v in
                                 extract_stats.items()
                                 if k not in ("websites", "domains")},
               "dropped_steps_no_pos": dropped_steps,
               "dropped_episodes_lt2_steps": dropped_eps,
               "cal_signal": signal_stats(cal),
               "test_signal": signal_stats(test),
               "n_test_websites": len({e["website"] for e in test}),
               "budgets": {}}
    per_episode = {}
    for budget in (0.15, 0.10, 0.25):
        gate, losses, res = run_budget(cal, test, budget)
        results["budgets"][str(budget)] = res
        per_episode[str(budget)] = losses
        print("budget", budget, "primary",
              res["primary_estimated_minus_estimated_error"],
              "ask rates est/err",
              res["test_policies"]["estimated"]["ask_rate"],
              res["test_policies"]["estimated_error"]["ask_rate"],
              flush=True)
        if budget == 0.15:
            # Cross-check own accounting vs library evaluate_sequential.
            test_lib = [make_episode(
                [s["scores"] for s in ep["steps"]],
                golds=[0] * len(ep["steps"])) for ep in test]
            lib = evaluate_sequential(gate, test_lib, n_boot=0)
            results["library_crosscheck_budget_0.15"] = {
                "estimated_vs_estimated_error":
                    lib["estimated_vs_estimated_error"]["delta"],
                "policies": lib["policies"],
                "achieved_ask_rates": lib["achieved_ask_rates"]}
    _, _, res_prop = run_budget(cal, test, 0.15, propagation=0.5)
    results["sensitivity_propagation_0.5_budget_0.15"] = res_prop

    mean_steps = results["test_signal"]["mean_steps"]
    results["sesoi_per_episode"] = 0.01 * mean_steps
    prim = results["budgets"]["0.15"][
        "primary_estimated_minus_estimated_error"]
    results["signal_floor_passed"] = bool(
        results["test_signal"]["top1_accuracy"] >= 0.05 and
        (results["test_signal"]["margin_auroc"] or 0) >= 0.55)
    # Degenerate guard: a zero ask rate / failed signal floor
    # makes MDE meaningless (0), not "powered".
    results["pilot_label"] = bool(
        prim["mde80"] > results["sesoi_per_episode"]
        or not results["signal_floor_passed"]
        or results["budgets"]["0.15"]["test_policies"]
        ["estimated"]["ask_rate"] == 0.0)

    for name, payload in (("results.json", results),
                          ("per_episode_losses.json", per_episode)):
        path = os.path.join(HERE, name)
        merged = {}
        if os.path.exists(path):
            merged = json.load(open(path))
        merged["mind2web"] = payload
        with open(path, "w") as fh:
            json.dump(merged, fh, indent=1)
    print(json.dumps({"test_signal": results["test_signal"],
                      "primary": prim,
                      "sesoi_per_episode":
                          results["sesoi_per_episode"],
                      "pilot_label": results["pilot_label"],
                      "signal_floor_passed":
                          results["signal_floor_passed"]}, indent=1))


if __name__ == "__main__":
    main()
