"""Sequential commit-or-ask on HotpotQA dev (distractor).

Protocol: PROTOCOL_2026-12-21.md (frozen before run).
Data: HotpotQA (Yang et al. 2018), CC BY-SA 4.0, HF hotpotqa/hotpot_qa
validation parquet in data/. Needs pyarrow to read parquet.
"""
import json, math, os, random, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

TOK = re.compile(r"[a-z0-9]+")
def tokens(text):
    return TOK.findall(text.lower())

def tfidf_scores(query, docs):
    """Cosine of query vs each doc; idf over docs; sublinear tf."""
    doc_tf = [Counter(tokens(d)) for d in docs]
    df = Counter()
    for tf in doc_tf:
        for t in tf:
            df[t] += 1
    n = len(docs)
    idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
    def vec(tf):
        v = {t: (1 + math.log(c)) * idf.get(t, math.log(1 + n) + 1.0)
             for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}
    qv = vec(Counter(tokens(query)))
    scores = []
    for tf in doc_tf:
        dv = vec(tf)
        scores.append(sum(qv.get(t, 0.0) * x for t, x in dv.items()))
    return scores

def margin(scores):
    s = sorted(scores, reverse=True)
    return s[0] - (s[1] if len(s) > 1 else 0.0)

class Question:
    def __init__(self, row):
        self.id = row["id"]; self.question = row["question"]
        self.type = row["type"]; self.level = row["level"]
        self.titles = list(row["context"]["title"])
        self.texts = [" ".join(s) for s in row["context"]["sentences"]]
        self.gold = set(row["supporting_facts"]["title"])
        self._cache = {}
    def hop_scores(self, committed_idx):
        """Scores over remaining candidates. committed_idx None = hop1."""
        if committed_idx in self._cache:
            return self._cache[committed_idx]
        if committed_idx is None:
            query = self.question
            cand = list(range(len(self.titles)))
        else:
            query = (self.question + " " + self.titles[committed_idx]
                     + " " + self.texts[committed_idx])
            cand = [i for i in range(len(self.titles)) if i != committed_idx]
        docs = [self.titles[i] + " " + self.texts[i] for i in cand]
        scores = tfidf_scores(query, docs)
        out = (cand, scores)
        self._cache[committed_idx] = out
        return out
    def is_gold(self, idx):
        return self.titles[idx] in self.gold

def top_pick(cand, scores):
    j = max(range(len(scores)), key=lambda k: scores[k])
    return cand[j]

def oracle_pick(q, cand, scores, committed_idx):
    """Higher-scored remaining gold; None if no gold remains."""
    golds = [(scores[k], cand[k]) for k in range(len(cand))
             if q.is_gold(cand[k])]
    return max(golds)[1] if golds else None

def logged_steps(q):
    """Always-commit log: (margin, correct, remaining) per hop."""
    cand, scores = q.hop_scores(None)
    pick1 = top_pick(cand, scores)
    rows = [(margin(scores), q.is_gold(pick1), 1)]
    cand2, scores2 = q.hop_scores(pick1)
    pick2 = top_pick(cand2, scores2)
    rows.append((margin(scores2), q.is_gold(pick2), 0))
    return rows

def fit_thresholds(cal, budget, propagation=0.5):
    rows = [r for q in cal for r in logged_steps(q)]
    def quantile_threshold(adjusted):
        a = sorted(adjusted); n = len(a)
        k = int(round(budget * n))
        if k <= 0: return a[0] - 1e-9
        if k >= n: return float("inf")
        return (a[k - 1] + a[k]) / 2.0
    ind = quantile_threshold([m for m, _, _ in rows])
    base = quantile_threshold(
        [m / (1 + propagation * rem) for m, _, rem in rows])
    alloc = {rem: base * (1 + propagation * rem) for rem in (0, 1)}
    return ind, alloc

def run_episode(q, policy, ind, alloc, budget, cost_ratio=20.0,
                reliability=1.0, rng=None, oracle_ask_hops=frozenset()):
    """Interactive 2-hop run. Returns loss/asks/wrong/both_gold."""

    loss = asks = wrong = 0.0
    committed = None
    picks = []
    for hop in (0, 1):
        remaining = 1 - hop
        cand, scores = q.hop_scores(committed)
        pick = top_pick(cand, scores)
        m = margin(scores)
        if policy == "never_ask":
            asked = False
        elif policy == "oracle":
            asked = hop in oracle_ask_hops
        elif policy == "independent":
            asked = m < ind
        elif policy == "allocated":
            asked = m < alloc[remaining]
        else:
            raise ValueError(policy)
        if asked:
            asks += 1
            loss += 1.0
            resolved = reliability >= 1.0 or rng.random() < reliability
            if resolved:
                op = oracle_pick(q, cand, scores, committed)
                if op is not None:
                    pick = op
            # unresolved: commit top pick; wrong charged below
            if not q.is_gold(pick):
                wrong += 1
                loss += cost_ratio
        elif not q.is_gold(pick):
            wrong += 1
            loss += cost_ratio
        picks.append(pick)
        committed = pick
    both_gold = all(q.is_gold(p) for p in picks)
    return {"loss": loss, "asks": asks, "wrong": wrong,
            "both_gold": both_gold, "picks": picks}

def bootstrap_ci(diffs, n_boot=2000, seed=0):
    rng = random.Random(seed); n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n
                   for _ in range(n_boot))
    return [means[int(0.025 * n_boot)],
            means[min(n_boot - 1, int(0.975 * n_boot))]]

def evaluate(test, ind, alloc, budget, reliability=1.0, seed=7):
    policies = ("never_ask", "independent", "allocated", "oracle")
    # Oracle budget allocated globally (addendum 2026-12-21):
    # prioritise hop-1 wrong, then hop-2 wrong, on never-ask paths.
    total_asks = int(round(budget * 2 * len(test)))
    wrong_by_hop = {0: [], 1: []}
    for i, q in enumerate(test):
        cand, scores = q.hop_scores(None)
        p1 = top_pick(cand, scores)
        cand2, scores2 = q.hop_scores(p1)
        p2 = top_pick(cand2, scores2)
        for h, p in ((0, p1), (1, p2)):
            if not q.is_gold(p):
                wrong_by_hop[h].append(i)
    oracle_plan = {i: set() for i in range(len(test))}
    for h in (0, 1):
        for i in wrong_by_hop[h]:
            if total_asks <= 0:
                break
            oracle_plan[i].add(h); total_asks -= 1
    per = {}
    for pol in policies:
        rng = random.Random(seed)  # common random numbers across policies
        per[pol] = [run_episode(q, pol, ind, alloc, budget,
                                reliability=reliability, rng=rng,
                                oracle_ask_hops=oracle_plan[i])
                    for i, q in enumerate(test)]
    n = len(test)
    summary = {}
    for pol in policies:
        rows = per[pol]
        summary[pol] = {
            "loss_per_episode": sum(r["loss"] for r in rows) / n,
            "ask_rate": sum(r["asks"] for r in rows) / (2 * n),
            "wrong_per_episode": sum(r["wrong"] for r in rows) / n,
            "both_gold_rate": sum(r["both_gold"] for r in rows) / n,
        }
    def diff(a, b, s=0):
        d = [x["loss"] - y["loss"] for x, y in zip(per[a], per[b])]
        return {"delta": sum(d) / n, "ci": bootstrap_ci(d, seed=s),
                "sd_paired": (sum((x - sum(d)/n) ** 2 for x in d) / n) ** 0.5}
    return {"summary": summary,
            "allocated_vs_independent": diff("allocated", "independent", 1),
            "independent_vs_never": diff("independent", "never_ask", 2),
            "allocated_vs_never": diff("allocated", "never_ask", 3),
            "oracle_vs_never": diff("oracle", "never_ask", 4),
            "_per": per}

def main():
    import pyarrow.parquet as pq
    here = os.path.dirname(os.path.abspath(__file__))
    table = pq.read_table(os.path.join(here, "data", "validation.parquet"))
    rows = table.to_pylist()
    questions = [Question(r) for r in rows]
    rng = random.Random(20261221)
    idx = list(range(len(questions))); rng.shuffle(idx)
    half = len(idx) // 2
    cal = [questions[i] for i in idx[:half]]
    test = [questions[i] for i in idx[half:]]

    # Base retriever accuracy (never-ask) + propagation measurement.
    hop1_correct = hop2_correct = 0
    hop2_given_hop1 = defaultdict(lambda: [0, 0])
    for q in test:
        cand, scores = q.hop_scores(None)
        p1 = top_pick(cand, scores); c1 = q.is_gold(p1)
        cand2, scores2 = q.hop_scores(p1)
        p2 = top_pick(cand2, scores2); c2 = q.is_gold(p2)
        hop1_correct += c1; hop2_correct += c2
        bucket = hop2_given_hop1[bool(c1)]
        bucket[0] += c2; bucket[1] += 1
    base = {
        "hop1_accuracy": hop1_correct / len(test),
        "hop2_accuracy": hop2_correct / len(test),
        "hop2_given_hop1_correct": hop2_given_hop1[True][0] / hop2_given_hop1[True][1],
        "hop2_given_hop1_wrong": hop2_given_hop1[False][0] / hop2_given_hop1[False][1],
        "n_hop1_correct": hop2_given_hop1[True][1],
        "n_hop1_wrong": hop2_given_hop1[False][1],
    }

    results = {"n_total": len(questions), "n_cal": len(cal),
               "n_test": len(test), "base_retriever_test": base,
               "arms": {}}
    for budget in (0.15, 0.10, 0.25):
        ind, alloc = fit_thresholds(cal, budget)
        ev = evaluate(test, ind, alloc, budget)
        ev.pop("_per")
        results["arms"][f"budget_{budget}"] = {
            "thresholds": {"independent": ind, "allocated": alloc}, **ev}
    # Noisy ask arm at primary budget.
    ind, alloc = fit_thresholds(cal, 0.15)
    ev = evaluate(test, ind, alloc, 0.15, reliability=0.85)
    ev.pop("_per")
    results["arms"]["budget_0.15_noisy85"] = ev

    # Dose-response by type and level at primary budget.
    for key_name, keyfn in (("type", lambda q: q.type),
                            ("level", lambda q: q.level)):
        groups = defaultdict(list)
        for q in test:
            groups[keyfn(q)].append(q)
        out = {}
        for name, qs in sorted(groups.items()):
            ev = evaluate(qs, ind, alloc, 0.15)
            out[name] = {"n": len(qs),
                         "allocated_vs_independent":
                             ev["allocated_vs_independent"],
                         "ask_rate_independent":
                             ev["summary"]["independent"]["ask_rate"],
                         "ask_rate_allocated":
                             ev["summary"]["allocated"]["ask_rate"]}
        results[f"by_{key_name}"] = out

    with open(os.path.join(here, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
