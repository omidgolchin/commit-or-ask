import json, os
HERE=os.path.dirname(os.path.abspath(__file__))
per=json.load(open(os.path.join(HERE,"exp1_per_episode.json")))
res=json.load(open(os.path.join(HERE,"exp1_results.json")))
for a,b,key in [("estimated","independent","estimated_vs_independent"),
                ("estimated","position","estimated_vs_position")]:
    d=[x-y for x,y in zip(per[a],per[b])]
    print(key, sum(d)/len(d), "reported", res["arms"]["budget_0.15"][key]["delta"])
    assert abs(sum(d)/len(d)-res["arms"]["budget_0.15"][key]["delta"])<1e-12
print("verify ok")
