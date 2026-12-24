"""Arm A: sequential damage weighting on real 3-4 hop QA (MuSiQue-Ans).

Protocol: PROTOCOL_A.md (frozen before runs). $0/CPU, stdlib+numpy.
Data (not committed): MuSiQue-Ans v1.0 train+dev jsonl in --data-dir
(default /tmp/musique), CC BY 4.0 upstream (Trivedi et al. 2022),
fetched from HF mirror bdsaglam/musique pinned revision
22873a405dd809893b22ada0b499299fb612d2df. See PROTOCOL_A.md.
Interactive TF-IDF retrieval generalised from
experiments/hotpotqa/run_hotpotqa.py + sequential-three/common.py:
query conditioned on committed picks, margin gate, oracle ask,
flat wrong-hop cost 20, budget-quantile thresholds, buckets by
steps remaining after current hop.
"""
import argparse, hashlib, json, math, os, random, re
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = re.compile(r"[a-z0-9]+")
COST = 20.0
BUDGETS = (0.15, 0.10, 0.25)
VARIANTS = ("V1_standard", "V2_chain_only", "V3_title_only")


def tokens(text):
    return TOK.findall(text.lower())


class Question:
    def __init__(self, row):
        self.id = row["id"]
        self.question = row["question"]
        paras = sorted(row["paragraphs"], key=lambda p: p["idx"])
        self.titles = [p["title"] for p in paras]
        self.texts = [p["paragraph_text"] for p in paras]
        self.gold = {i for i, p in enumerate(paras) if p["is_supporting"]}
        self.hops = len(self.gold)
        self.q_tf = Counter(tokens(self.question))
        self.doc_tf = [Counter(tokens(t + " " + x))
                       for t, x in zip(self.titles, self.texts)]
        self.title_tf = [Counter(tokens(t)) for t in self.titles]
        self._cache = {}

    def _query_tf(self, variant, committed):
        if variant == "V2_chain_only" and committed:
            return self.doc_tf[committed[-1]]
        q = Counter(self.q_tf)
        for i in committed:
            q.update(self.title_tf[i] if variant == "V3_title_only"
                     else self.doc_tf[i])
        return q

    def hop_scores(self, variant, committed):
        """(candidate idxs, TF-IDF cosines) given committed tuple."""
        key = (variant, committed)
        if key in self._cache:
            return self._cache[key]
        cand = [i for i in range(len(self.titles)) if i not in committed]
        docs = [(self.title_tf[i] if variant == "V3_title_only"
                 else self.doc_tf[i]) for i in cand]
        df = Counter()
        for tf in docs:
            for t in tf:
                df[t] += 1
        n = len(docs)
        idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        default_idf = math.log(1 + n) + 1.0

        def vec(tf):
            v = {t: (1 + math.log(c)) * idf.get(t, default_idf)
                 for t, c in tf.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            return {t: x / norm for t, x in v.items()}

        qv = vec(self._query_tf(variant, committed))
        scores = []
        for tf in docs:
            dv = vec(tf)
            # iterate smaller dict
            if len(qv) < len(dv):
                scores.append(sum(x * dv.get(t, 0.0) for t, x in qv.items()))
            else:
                scores.append(sum(qv.get(t, 0.0) * x for t, x in dv.items()))
        out = (cand, scores)
        self._cache[key] = out
        return out


def margin(scores):
    s = sorted(scores, reverse=True)
    return s[0] - (s[1] if len(s) > 1 else 0.0)


def top_pick(cand, scores):
    return cand[max(range(len(scores)), key=lambda k: scores[k])]


def logged(q, variant):
    """Always-commit path: [(margin, correct, r)] per hop."""
    committed, rows = (), []
    for hop in range(q.hops):
        cand, scores = q.hop_scores(variant, committed)
        pick = top_pick(cand, scores)
        rows.append((margin(scores), pick in q.gold, q.hops - 1 - hop))
        committed = committed + (pick,)
    return rows


def weights_from_cal(cal, variant):
    rows = [logged(q, variant) for q in cal]
    buckets = sorted({r for row in rows for _, _, r in row})
    err, damage, counts = {}, {}, {}
    for r in buckets:
        cells = [c for row in rows for _, c, rr in row if rr == r]
        err[r] = 1 - sum(cells) / len(cells)
        counts[r] = len(cells)
        if r == 0:
            damage[r] = 0.0
            continue
        g = defaultdict(lambda: [0, 0])  # curr correct -> [next wrong, n]
        for row in rows:
            for h, (_, c, rr) in enumerate(row):
                if rr == r:
                    b = g[bool(c)]
                    b[0] += (not row[h + 1][1])
                    b[1] += 1
        p_wrong_given_correct = g[True][0] / g[True][1]
        p_wrong_given_wrong = g[False][0] / g[False][1]
        damage[r] = max(0.0, p_wrong_given_wrong - p_wrong_given_correct)
    return rows, {"err": err, "damage": damage, "bucket_counts": counts}


def quantile_threshold(adjusted, budget):
    a = sorted(adjusted)
    n = len(a)
    k = int(round(budget * n))
    if k <= 0:
        return a[0] - 1e-9
    if k >= n:
        return float("inf")
    return (a[k - 1] + a[k]) / 2.0


def fit_thresholds(cal_rows, info, budget):
    flat = [(m, r) for row in cal_rows for m, _, r in row]
    arms = {"never_ask": None,
            "independent": quantile_threshold([m for m, _ in flat], budget)}
    weight_sets = {
        "position": {r: 1 + 0.5 * r for r in info["err"]},
        "err_only": dict(info["err"]),
        "err_damage": {r: info["err"][r] * (1 + info["damage"][r])
                       for r in info["err"]},
    }
    for name, w in weight_sets.items():
        base = quantile_threshold([m / w[r] for m, r in flat], budget)
        arms[name] = {r: base * w[r] for r in w}
    return arms, weight_sets


def run_episode(q, variant, thresholds):
    loss = asks = wrong = 0.0
    committed, picks = (), []
    asks_by_r = defaultdict(int)
    for hop in range(q.hops):
        r = q.hops - 1 - hop
        cand, scores = q.hop_scores(variant, committed)
        pick = top_pick(cand, scores)
        if thresholds is None:
            asked = False
        elif isinstance(thresholds, dict):
            asked = margin(scores) < thresholds[r]
        else:
            asked = margin(scores) < thresholds
        if asked:
            asks += 1
            asks_by_r[r] += 1
            loss += 1.0
            golds = [(scores[k], cand[k]) for k in range(len(cand))
                     if cand[k] in q.gold]
            if golds:
                pick = max(golds)[1]
        if pick not in q.gold:
            wrong += 1
            loss += COST
        picks.append(pick)
        committed = committed + (pick,)
    return {"loss": loss, "asks": asks, "wrong": wrong,
            "all_gold": all(p in q.gold for p in picks),
            "asks_by_r": dict(asks_by_r)}


def boot_ci(diffs, seed=0, n_boot=5000):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(0, n_boot, 250):
        idx = rng.integers(0, len(d), size=(250, len(d)))
        means.append(d[idx].mean(axis=1))
    m = np.concatenate(means)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def evaluate(test, variant, arms, seed0=0):
    per = {name: [run_episode(q, variant, thr) for q in test]
           for name, thr in arms.items()}
    n = len(test)
    steps = sum(q.hops for q in test)
    mean_steps = steps / n
    sesoi_ep = 0.01 * mean_steps
    summary = {}
    for name, rows in per.items():
        by_r = defaultdict(int)
        for row in rows:
            for r, c in row["asks_by_r"].items():
                by_r[r] += c
        summary[name] = {
            "loss_per_episode": sum(x["loss"] for x in rows) / n,
            "ask_rate": sum(x["asks"] for x in rows) / steps,
            "asks_by_r_rate": {str(r): by_r[r] / n for r in sorted(by_r)},
            "wrong_per_episode": sum(x["wrong"] for x in rows) / n,
            "all_gold_rate": sum(x["all_gold"] for x in rows) / n,
        }
    contrasts = {}
    for j, (a, b) in enumerate((("err_damage", "err_only"),
                                ("err_only", "independent"),
                                ("err_damage", "independent"),
                                ("position", "independent"))):
        d = [x["loss"] - y["loss"] for x, y in zip(per[a], per[b])]
        sd = float(np.std(d))
        contrasts[f"{a}_minus_{b}"] = {
            "delta": float(np.mean(d)),
            "delta_per_step": float(np.mean(d)) / mean_steps,
            "ci": boot_ci(d, seed=seed0 + j),
            "sd_paired": sd,
            "mde80": 2.8 * sd / math.sqrt(n),
            "mde80_per_step": 2.8 * sd / math.sqrt(n) / mean_steps,
            "required_n_for_sesoi": (2.8 * sd / sesoi_ep) ** 2,
            "ask_rate_diff": summary[a]["ask_rate"] - summary[b]["ask_rate"],
        }
    return {"n_test": n, "mean_steps": mean_steps, "sesoi_episode": sesoi_ep,
            "arms": summary, "contrasts": contrasts}, per


def base_stats(test, variant):
    rows = [logged(q, variant) for q in test]
    by_hop = defaultdict(lambda: [0, 0])
    trans = defaultdict(lambda: [0, 0])  # curr correct -> [next correct, n]
    for row in rows:
        for h, (_, c, _) in enumerate(row):
            by_hop[h][0] += c
            by_hop[h][1] += 1
            if h + 1 < len(row):
                b = trans[bool(c)]
                b[0] += row[h + 1][1]
                b[1] += 1
    return {
        "accuracy_by_hop": {str(h): by_hop[h][0] / by_hop[h][1]
                            for h in sorted(by_hop)},
        "next_correct_given_correct": trans[True][0] / trans[True][1],
        "next_correct_given_wrong": trans[False][0] / trans[False][1],
        "n_transitions_correct": trans[True][1],
        "n_transitions_wrong": trans[False][1],
        "all_gold_never": sum(all(c for _, c, _ in row) for row in rows) / len(rows),
    }


def stratified_split(questions, seed=20261223):
    rng = random.Random(seed)
    by_hops = defaultdict(list)
    for q in questions:
        by_hops[q.hops].append(q)
    cal, test = [], []
    for hops in sorted(by_hops):
        qs = by_hops[hops][:]
        rng.shuffle(qs)
        half = len(qs) // 2
        cal += qs[:half]
        test += qs[half:]
    return cal, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/tmp/musique")
    args = ap.parse_args()
    files = ["musique_ans_v1.0_train.jsonl", "musique_ans_v1.0_dev.jsonl"]
    hashes, rows, seen = {}, [], set()
    n_dup = 0
    for f in files:
        path = os.path.join(args.data_dir, f)
        hashes[f] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        with open(path) as fh:
            for line in fh:
                row = json.loads(line)
                if row["id"] in seen:
                    n_dup += 1
                    continue
                seen.add(row["id"])
                rows.append(row)
    questions = [Question(r) for r in rows if r.get("answerable", True)]
    primary = [q for q in questions if q.hops in (3, 4)
               and len(q.titles) >= 10]
    two_hop = [q for q in questions if q.hops == 2 and len(q.titles) >= 10]
    cal, test = stratified_split(primary)
    cal2, test2 = stratified_split(two_hop)
    out = {
        "experiment": "arm_a_sequential_damage_musique_3_4hop",
        "protocol": "PROTOCOL_A.md",
        "data": {"files": files, "sha256": hashes,
                 "source": "HF bdsaglam/musique @ "
                           "22873a405dd809893b22ada0b499299fb612d2df",
                 "licence_upstream": "CC BY 4.0 (MuSiQue authors)",
                 "n_rows_pooled": len(rows), "n_duplicate_ids": n_dup,
                 "n_answerable": len(questions)},
        "population": {
            "primary_3_4hop": len(primary),
            "by_hops": {str(h): sum(q.hops == h for q in primary)
                        for h in (3, 4)},
            "n_cal": len(cal), "n_test": len(test),
            "test_by_hops": {str(h): sum(q.hops == h for q in test)
                             for h in (3, 4)},
            "two_hop_pool": len(two_hop),
            "two_hop_n_cal": len(cal2), "two_hop_n_test": len(test2)},
        "variants": {},
    }
    print(json.dumps(out["population"], indent=1), flush=True)
    for vi, variant in enumerate(VARIANTS):
        cal_rows, info = weights_from_cal(cal, variant)
        vent = {"calibration": {
                    "err_by_r": {str(r): v for r, v in info["err"].items()},
                    "damage_by_r": {str(r): v
                                    for r, v in info["damage"].items()},
                    "bucket_counts": {str(r): v for r, v in
                                      info["bucket_counts"].items()}},
                "base_test_never_ask": base_stats(test, variant),
                "budgets": {}}
        for bi, budget in enumerate(BUDGETS):
            arms, wsets = fit_thresholds(cal_rows, info, budget)
            ev, per = evaluate(test, variant, arms, seed0=100 * vi + 10 * bi)
            ev["thresholds"] = {k: ({str(r): v for r, v in t.items()}
                                    if isinstance(t, dict) else t)
                                for k, t in arms.items()}
            ev["weights"] = {k: {str(r): v for r, v in w.items()}
                             for k, w in wsets.items()}
            # 4-hop-only subset, same thresholds (protocol secondary b)
            test4 = [q for q in test if q.hops == 4]
            ev4, _ = evaluate(test4, variant, arms,
                              seed0=1000 + 100 * vi + 10 * bi)
            ev["subset_4hop_only"] = ev4
            vent["budgets"][str(budget)] = ev
            c = ev["contrasts"]["err_damage_minus_err_only"]
            print(f"{variant} budget {budget}: damage-err "
                  f"delta={c['delta']:+.4f} ci={[round(x,4) for x in c['ci']]} "
                  f"askdiff={c['ask_rate_diff']:+.4f} sd={c['sd_paired']:.3f} "
                  f"err={ {r: round(v,3) for r,v in info['err'].items()} } "
                  f"dmg={ {r: round(v,3) for r,v in info['damage'].items()} }",
                  flush=True)
            if variant == "V1_standard" and budget == 0.15:
                with open(os.path.join(HERE, "per_episode_primary.json"),
                          "w") as fh:
                    json.dump({k: [x["loss"] for x in v]
                               for k, v in per.items()}, fh)
        out["variants"][variant] = vent
    # Secondary (a): 2-hop, own cal/test split, V1 only.
    cal_rows, info = weights_from_cal(cal2, "V1_standard")
    two = {"calibration": {
               "err_by_r": {str(r): v for r, v in info["err"].items()},
               "damage_by_r": {str(r): v for r, v in info["damage"].items()}},
           "base_test_never_ask": base_stats(test2, "V1_standard"),
           "budgets": {}}
    for bi, budget in enumerate(BUDGETS):
        arms, _ = fit_thresholds(cal_rows, info, budget)
        ev, _ = evaluate(test2, "V1_standard", arms, seed0=2000 + 10 * bi)
        two["budgets"][str(budget)] = ev
        c = ev["contrasts"]["err_damage_minus_err_only"]
        print(f"2hop V1 budget {budget}: damage-err delta={c['delta']:+.4f} "
              f"ci={[round(x,4) for x in c['ci']]}", flush=True)
    out["secondary_2hop_V1"] = two
    with open(os.path.join(HERE, "results_a.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote results_a.json")


if __name__ == "__main__":
    main()
