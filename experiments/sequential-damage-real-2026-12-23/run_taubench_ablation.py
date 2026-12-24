"""τ-bench accounting ablation: err*(1+damage) vs err-only.

Protocol: PROTOCOL_B.md (frozen 2026-12-23), secondary arm.
Construction replicates sequential-three Exp 2 exactly (frozen
PROTOCOL_2_taubench_observational_2026-12-21.md; code adapted
from ../sequential-three/run_exp2.py): write-tool steps only,
exact name+kwargs gold match, cross-fitted logistic confidence
by task, cal/test split by task (seed 20261222), position-third
buckets, reward-based damage. The only addition is the missing
`estimated_error` (err-only) arm with identical budget-quantile
construction. Accounting only; no causal ask effect.

Usage: python3 run_taubench_ablation.py <trajectories_dir> \
           <results_taubench.json> <per_episode_taubench.json>
Meant to run sandboxed over the downloaded trajectory JSONs.
"""
import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

WRITE_PREFIX = ("return_", "modify_", "exchange_", "cancel_",
                "update_", "book_", "send_certificate")


def norm_kwargs(k):
    if isinstance(k, str):
        try:
            k = json.loads(k)
        except Exception:
            return k
    return json.dumps(k, sort_keys=True, default=str)


def load_episodes(traj_dir):
    episodes = []
    for f in sorted(glob.glob(os.path.join(traj_dir, "*.json"))):
        model = os.path.basename(f).replace(".json", "")
        domain = "retail" if "retail" in f else "airline"
        for ep in json.load(open(f)):
            gold = [(a["name"], norm_kwargs(a.get("kwargs", {})))
                    for a in ep["info"]["task"]["actions"]]
            remaining = list(gold)
            steps, calls = [], []
            for m in ep["traj"]:
                for tc in (m.get("tool_calls") or []):
                    fn = tc.get("function", {})
                    calls.append((fn.get("name"), fn.get("arguments")))
            write = [c for c in calls
                     if c[0] and c[0].startswith(WRITE_PREFIX)]
            prior_wrong = 0
            for i, (name, args) in enumerate(write):
                key = (name, norm_kwargs(
                    args if args is not None else {}))
                correct = key in remaining
                if correct:
                    remaining.remove(key)
                steps.append({
                    "tool": name, "correct": bool(correct), "idx": i,
                    "frac": i / max(1, len(write) - 1)
                            if len(write) > 1 else 0.0,
                    "remaining": len(write) - 1 - i,
                    "prior_wrong": prior_wrong})
                if not correct:
                    prior_wrong += 1
            episodes.append({"task_id": f"{domain}-{ep['task_id']}",
                             "domain": domain, "model": model,
                             "reward": ep["reward"], "steps": steps,
                             "n_calls": len(calls)})
    return episodes


def train_logreg(X, y, iters=300, lr=0.5, l2=1.0):
    d = len(X[0])
    w = [0.0] * d
    means = [sum(x[j] for x in X) / len(X) for j in range(d)]
    sds = [(sum((x[j] - means[j]) ** 2 for x in X) / len(X)) ** 0.5
           or 1.0 for j in range(d)]
    means[0] = 0
    sds[0] = 1
    Xn = [[(x[j] - means[j]) / sds[j] for j in range(d)] for x in X]
    for _ in range(iters):
        grad = [0.0] * d
        for x, yi in zip(Xn, y):
            z = sum(wj * xj for wj, xj in zip(w, x))
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for j in range(d):
                grad[j] += (p - yi) * x[j]
        for j in range(d):
            grad[j] = (grad[j] / len(Xn) + (l2 / len(Xn)) * w[j]
                       if j else grad[j] / len(Xn))
            w[j] -= lr * grad[j]
    return w, means, sds


def predict(model, x):
    w, means, sds = model
    z = sum(w[j] * (x[j] - means[j]) / sds[j] for j in range(len(w)))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def bucket(s, n):
    return min(2, int(3 * s["idx"] / max(1, n)))


def est_weights(cal):
    out = []
    for b in range(3):
        steps = [(e, s) for e in cal for s in e["steps"]
                 if bucket(s, len(e["steps"])) == b]
        err = (1 - sum(s["correct"] for e, s in steps) / len(steps)
               if steps else 0)
        with_wrong = [e for e in cal if any(
            not s["correct"] and bucket(s, len(e["steps"])) == b
            for s in e["steps"])]
        without = [e for e in cal if not any(
            not s["correct"] and bucket(s, len(e["steps"])) == b
            for s in e["steps"])]
        p1 = (1 - sum(e["reward"] for e in with_wrong) /
              len(with_wrong) if with_wrong else 0)
        p0 = (1 - sum(e["reward"] for e in without) / len(without)
              if without else 0)
        damage = max(0.0, p1 - p0)
        out.append({"bucket": b, "err": err, "damage": damage,
                    "weight": err * (1 + damage),
                    "weight_err_only": err, "n_steps": len(steps)})
    return out


def quantile(a, budget):
    a = sorted(a)
    k = int(round(budget * len(a)))
    if k <= 0:
        return a[0] - 1e-9
    if k >= len(a):
        return float("inf")
    return (a[k - 1] + a[k]) / 2


def main():
    traj_dir, results_path, per_ep_path = sys.argv[1:4]
    episodes_all = load_episodes(traj_dir)
    print("episodes", len(episodes_all), "with write steps",
          sum(bool(e["steps"]) for e in episodes_all),
          "write steps",
          sum(len(e["steps"]) for e in episodes_all))
    episodes = [e for e in episodes_all if e["steps"]]

    tools = [t for t, c in Counter(
        s["tool"] for e in episodes for s in e["steps"]
    ).most_common(12)]

    def feats(e, s):
        return ([1.0, s["idx"], s["frac"], s["remaining"],
                 s["prior_wrong"],
                 1.0 if e["domain"] == "retail" else 0.0,
                 1.0 if "sonnet" in e["model"] else 0.0] +
                [1.0 if s["tool"] == t else 0.0 for t in tools])

    tasks = sorted(set(e["task_id"] for e in episodes))
    rng = random.Random(20261221)
    rng.shuffle(tasks)
    fold = {t: i % 5 for i, t in enumerate(tasks)}
    for f in range(5):
        tr = [(feats(e, s), 1.0 if s["correct"] else 0.0)
              for e in episodes if fold[e["task_id"]] != f
              for s in e["steps"]]
        model = train_logreg([x for x, y in tr], [y for x, y in tr])
        for e in episodes:
            if fold[e["task_id"]] == f:
                for s in e["steps"]:
                    s["conf"] = predict(model, feats(e, s))

    pairs = sorted((s["conf"], s["correct"])
                   for e in episodes for s in e["steps"])
    pos = [c for c, y in pairs if y]
    neg = [c for c, y in pairs if not y]
    rank_of = [0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        for k in range(i, j):
            rank_of[k] = (i + 1 + j) / 2
        i = j
    rp = sum(r for r, (c, y) in zip(rank_of, pairs) if y)
    auroc = ((rp - len(pos) * (len(pos) + 1) / 2) /
             (len(pos) * len(neg)) if pos and neg else None)

    rng = random.Random(20261222)
    t2 = tasks[:]
    rng.shuffle(t2)
    cal_tasks = set(t2[:len(t2) // 2])
    cal = [e for e in episodes if e["task_id"] in cal_tasks]
    test = [e for e in episodes if e["task_id"] not in cal_tasks]

    def evaluate(budget, reliability=1.0):
        ew = est_weights(cal)
        w = [x["weight"] or 1e-9 for x in ew]
        w_err = [x["weight_err_only"] or 1e-9 for x in ew]
        cal_steps = [(e, s) for e in cal for s in e["steps"]]
        ind = quantile([s["conf"] for e, s in cal_steps], budget)
        pw_raw = [1 + 0.5 * s["remaining"] for e, s in cal_steps]
        mean_pw = sum(pw_raw) / len(pw_raw)
        base_p = quantile(
            [s["conf"] / ((1 + 0.5 * s["remaining"]) / mean_pw)
             for e, s in cal_steps], budget)
        base_e = quantile(
            [s["conf"] / w[bucket(s, len(e["steps"]))]
             for e, s in cal_steps], budget)
        base_err = quantile(
            [s["conf"] / w_err[bucket(s, len(e["steps"]))]
             for e, s in cal_steps], budget)

        def loss(e, policy):
            L = asks = wrong = 0.0
            for s in e["steps"]:
                b = bucket(s, len(e["steps"]))
                if policy == "never":
                    asked = False
                elif policy == "independent":
                    asked = s["conf"] < ind
                elif policy == "position":
                    asked = s["conf"] < base_p * (
                        (1 + 0.5 * s["remaining"]) / mean_pw)
                elif policy == "estimated":
                    asked = s["conf"] < base_e * w[b]
                elif policy == "estimated_error":
                    asked = s["conf"] < base_err * w_err[b]
                if asked:
                    asks += 1
                    L += 1 + (1 - reliability) * 20
                elif not s["correct"]:
                    wrong += 1
                    L += 20
            return L, asks, wrong

        per, summary = {}, {}
        for pol in ("never", "independent", "position",
                    "estimated", "estimated_error"):
            rows = [loss(e, pol) for e in test]
            per[pol] = rows
            summary[pol] = {
                "loss_per_episode":
                    sum(r[0] for r in rows) / len(rows),
                "ask_rate": sum(r[1] for r in rows) /
                            sum(len(e["steps"]) for e in test),
                "wrong_per_episode":
                    sum(r[2] for r in rows) / len(rows)}

        def diff(a, b, seed):
            d = [x[0] - y[0] for x, y in zip(per[a], per[b])]
            by = defaultdict(list)
            for e, di in zip(test, d):
                by[e["task_id"]].append(di)
            clusters = list(by.values())
            rng_b = random.Random(seed)
            means = []
            for _ in range(2000):
                samp = [clusters[rng_b.randrange(len(clusters))]
                        for _ in clusters]
                flat = [x for c in samp for x in c]
                means.append(sum(flat) / len(flat))
            means.sort()
            mu = sum(d) / len(d)
            sd = (sum((x - mu) ** 2 for x in d) / len(d)) ** 0.5
            boot_sd = (sum((m - sum(means) / len(means)) ** 2
                           for m in means) / len(means)) ** 0.5
            return {"delta": mu, "ci": [means[50], means[1949]],
                    "sd_paired": sd, "boot_sd": boot_sd,
                    "mde80_cluster": 2.8 * boot_sd,
                    "mde_task_level_approx":
                        2.8 * sd / math.sqrt(len(clusters))}

        return {"budget": budget, "reliability": reliability,
                "estimated_weights": ew,
                "thresholds": {"independent": ind,
                               "position_base": base_p,
                               "estimated_base": base_e,
                               "estimated_error_base": base_err},
                "summary": summary,
                "primary_estimated_minus_estimated_error":
                    diff("estimated", "estimated_error", 11),
                "estimated_vs_independent":
                    diff("estimated", "independent", 1),
                "estimated_error_vs_independent":
                    diff("estimated_error", "independent", 12),
                "estimated_vs_position":
                    diff("estimated", "position", 2),
                "position_vs_independent":
                    diff("position", "independent", 3),
                "_per": {k: [{"loss": r[0], "asks": r[1],
                              "wrong_commits": r[2],
                              "n_steps": len(e["steps"]),
                              "task_id": e["task_id"]}
                             for r, e in zip(v, test)]
                         for k, v in per.items()}}

    results = {
        "experiment": "taubench_err_only_ablation",
        "n_episodes_all": len(episodes_all),
        "n_episodes": len(episodes), "n_tasks": len(tasks),
        "n_cal_episodes": len(cal), "n_test_episodes": len(test),
        "write_steps": sum(len(e["steps"]) for e in episodes),
        "step_correct_rate":
            sum(s["correct"] for e in episodes for s in e["steps"]) /
            sum(len(e["steps"]) for e in episodes),
        "mean_write_steps_per_episode":
            sum(len(e["steps"]) for e in episodes) / len(episodes),
        "signal_auroc_conf_predicts_correct": auroc,
        "arms": {}}
    per_episode = {}
    for budget in (0.15, 0.10, 0.25):
        ev = evaluate(budget)
        per_episode[str(budget)] = ev.pop("_per")
        results["arms"][f"budget_{budget}"] = ev
    ev = evaluate(0.15, reliability=0.85)
    ev.pop("_per")
    results["arms"]["budget_0.15_noisy85"] = ev
    with open(results_path, "w") as fh:
        json.dump(results, fh, indent=1)
    with open(per_ep_path, "w") as fh:
        json.dump(per_episode, fh, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
