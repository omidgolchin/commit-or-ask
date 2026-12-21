"""Shared machinery for sequential-three experiments. Reuses prior HotpotQA code."""
import json, math, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hotpotqa"))
import run_hotpotqa as H  # noqa

def load_split():
    import pyarrow.parquet as pq
    table = pq.read_table(os.path.join(HERE, "..", "hotpotqa", "data", "validation.parquet"))
    questions = [H.Question(r) for r in table.to_pylist()]
    rng = random.Random(20261221)
    idx = list(range(len(questions))); rng.shuffle(idx)
    half = len(idx)//2
    return [questions[i] for i in idx[:half]], [questions[i] for i in idx[half:]]

def logged(q):
    """(margin, correct) per hop on always-commit path."""
    cand, scores = q.hop_scores(None); p1 = H.top_pick(cand, scores)
    cand2, scores2 = q.hop_scores(p1); p2 = H.top_pick(cand2, scores2)
    return [(H.margin(scores), q.is_gold(p1)), (H.margin(scores2), q.is_gold(p2))]

def quantile_threshold(adjusted, budget):
    a = sorted(adjusted); n = len(a); k = int(round(budget*n))
    if k <= 0: return a[0]-1e-9
    if k >= n: return float("inf")
    return (a[k-1]+a[k])/2.0

def estimated_weights(cal):
    rows = [logged(q) for q in cal]
    err = [1-sum(r[h][1] for r in rows)/len(rows) for h in (0,1)]
    # downstream damage of hop1 error on hop2
    g = defaultdict(lambda: [0,0])
    for r in rows:
        b = g[bool(r[0][1])]; b[0] += (not r[1][1]); b[1] += 1
    p_wrong_given_correct = g[True][0]/g[True][1]
    p_wrong_given_wrong = g[False][0]/g[False][1]
    d1 = max(0.0, p_wrong_given_wrong - p_wrong_given_correct)
    w = [err[0]*(1+d1), err[1]*1.0]
    return {"err": err, "damage_hop1": d1,
            "p_hop2wrong_given_hop1correct": p_wrong_given_correct,
            "p_hop2wrong_given_hop1wrong": p_wrong_given_wrong,
            "weights": w, "n_cal": len(cal)}

def fit_all(cal, budget):
    rows = [logged(q) for q in cal]
    flat = [(m, h) for r in rows for h,(m,c) in enumerate(r)]
    ind = quantile_threshold([m for m,h in flat], budget)
    # position-allocated (original): weight 1+0.5*remaining
    pw = [1.5, 1.0]
    base = quantile_threshold([m/pw[h] for m,h in flat], budget)
    pos = [base*pw[h] for h in (0,1)]
    ew = estimated_weights(cal); w = ew["weights"]
    base_e = quantile_threshold([m/w[h] for m,h in flat], budget)
    est = [base_e*w[h] for h in (0,1)]
    return {"independent": ind, "position": pos, "estimated": est,
            "estimated_info": ew}

def run_episode(q, thresholds, cost_ratio=20.0, reliability=1.0, rng=None):
    """thresholds: None=never, scalar=independent, [t1,t2]=per-hop."""
    loss=asks=wrong=0.0; committed=None; picks=[]; asks_by_hop=[0,0]
    for hop in (0,1):
        cand, scores = q.hop_scores(committed)
        pick = H.top_pick(cand, scores); m = H.margin(scores)
        if thresholds is None: asked=False
        elif isinstance(thresholds,(list,tuple)): asked = m < thresholds[hop]
        else: asked = m < thresholds
        if asked:
            asks+=1; asks_by_hop[hop]+=1; loss+=1.0
            if reliability>=1.0 or rng.random()<reliability:
                op = H.oracle_pick(q,cand,scores,committed)
                if op is not None: pick=op
        if not q.is_gold(pick):
            wrong+=1; loss+=cost_ratio
        picks.append(pick); committed=pick
    return {"loss":loss,"asks":asks,"wrong":wrong,
            "both_gold":all(q.is_gold(p) for p in picks),
            "asks_by_hop":asks_by_hop,"picks":picks}

def bootstrap_ci(diffs, n_boot=2000, seed=0):
    rng=random.Random(seed); n=len(diffs)
    means=sorted(sum(rng.choices(diffs,k=n))/n for _ in range(n_boot))
    return [means[int(0.025*n_boot)], means[min(n_boot-1,int(0.975*n_boot))]]

def evaluate(test, thr, budget, reliability=1.0, seed=7):
    pols = {"never_ask":None, "independent":thr["independent"],
            "position":thr["position"], "estimated":thr["estimated"]}
    per={}
    for name,t in pols.items():
        rng=random.Random(seed)
        per[name]=[run_episode(q,t,reliability=reliability,rng=rng) for q in test]
    n=len(test); summary={}
    for name,rows in per.items():
        summary[name]={
          "loss_per_episode":sum(r["loss"] for r in rows)/n,
          "ask_rate":sum(r["asks"] for r in rows)/(2*n),
          "asks_by_hop_rate":[sum(r["asks_by_hop"][h] for r in rows)/n for h in (0,1)],
          "wrong_per_episode":sum(r["wrong"] for r in rows)/n,
          "both_gold_rate":sum(r["both_gold"] for r in rows)/n}
    def diff(a,b,s=0):
        d=[x["loss"]-y["loss"] for x,y in zip(per[a],per[b])]
        mu=sum(d)/n
        return {"delta":mu,"ci":bootstrap_ci(d,seed=s),
                "sd_paired":(sum((x-mu)**2 for x in d)/n)**0.5,
                "mde_80":2.8*((sum((x-mu)**2 for x in d)/n)**0.5)/math.sqrt(n)}
    return {"summary":summary,
      "estimated_vs_independent":diff("estimated","independent",1),
      "estimated_vs_position":diff("estimated","position",2),
      "position_vs_independent":diff("position","independent",3),
      "independent_vs_never":diff("independent","never_ask",4),
      "estimated_vs_never":diff("estimated","never_ask",5),
      "_per":per}

def base_stats(test):
    rows=[logged(q) for q in test]
    g=defaultdict(lambda:[0,0])
    for r in rows:
        b=g[bool(r[0][1])]; b[0]+=r[1][1]; b[1]+=1
    return {"hop1_accuracy":sum(r[0][1] for r in rows)/len(rows),
      "hop2_accuracy":sum(r[1][1] for r in rows)/len(rows),
      "hop2_given_hop1_correct":g[True][0]/g[True][1],
      "hop2_given_hop1_wrong":g[False][0]/g[False][1],
      "both_gold_never":sum(r[0][1] and r[1][1] for r in rows)/len(rows)}
