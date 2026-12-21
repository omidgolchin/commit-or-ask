import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

cal, test = load_split()
results = {"experiment":"1_estimated_weight_tfidf","n_cal":len(cal),"n_test":len(test),
           "base_test":base_stats(test),"arms":{}}
for budget in (0.15,0.10,0.25):
    thr = fit_all(cal,budget); ev = evaluate(test,thr,budget); per=ev.pop("_per")
    results["arms"][f"budget_{budget}"]={"thresholds":{k:v for k,v in thr.items() if k!="estimated_info"},
        "estimated_info":thr["estimated_info"],**ev}
    if budget==0.15:
        # save per-episode losses for independent verification
        with open(os.path.join(HERE,"exp1_per_episode.json"),"w") as f:
            json.dump({k:[r["loss"] for r in v] for k,v in per.items()},f)
thr=fit_all(cal,0.15); ev=evaluate(test,thr,0.15,reliability=0.85); ev.pop("_per")
results["arms"]["budget_0.15_noisy85"]=ev
with open(os.path.join(HERE,"exp1_results.json"),"w") as f: json.dump(results,f,indent=2)
print(json.dumps(results,indent=2))
