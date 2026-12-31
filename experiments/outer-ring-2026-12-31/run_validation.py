import random, json, sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__),'..','..','src'))
from commit_or_ask import Case, Expert, LiveMonitor, assign_experts, congestion_priced_queue, design_ask, evaluate_correct_later, route_to_expert
rng=random.Random(7)  # 2000 cases, k=4 candidates, error=20
def batch(n,shift=0.0,k=4):
 out=[]
 for i in range(n):
  w=[rng.expovariate(1) for _ in range(k)]; w[0]*=3
  t=sum(w); probs=[x/t for x in w]
  if shift: probs=[min(max(p-shift/k,0.01),0.99) for p in probs]; t=sum(probs); probs=[p/t for p in probs]
  gold=rng.choices(range(k),weights=probs)[0]
  order=sorted(range(k),key=lambda j:-probs[j])
  # relabel so candidate0 is top
  scores=tuple(probs[j] for j in order); g=order.index(gold)
  out.append(Case(id=i,candidates=tuple(str(j) for j in range(k)),scores=scores,gold=g,score_type='probabilities'))
 return out
cases=batch(2000)
# ask design vs always choose_all / always confirm (expected loss, declared prices)
qc={"confirm_top":0.5,"choose_top2":1.0,"choose_topk":1.5,"choose_all":2.0}
rel={"confirm_top":0.98,"choose_top2":0.95,"choose_topk":0.92,"choose_all":0.90}
tot={"designed":0,"always_all":0,"always_confirm":0,"commit":0}
for c in cases:
 o=design_ask(c,error_cost=20,question_costs=qc,reliabilities=rel)
 losses={x['shape']:x['expected_loss'] for x in o['options']}
 tot['designed']+=min(losses.values()); tot['always_all']+=losses['choose_all']
 tot['always_confirm']+=losses['confirm_top']; tot['commit']+=losses['commit']
ask={k:round(v/len(cases),4) for k,v in tot.items()}
# experts vs cheapest-only / best-only
experts=[Expert('operator',reliability=0.90,price=1,capacity=400),
 Expert('senior',reliability=0.97,price=2.5,capacity=200),
 Expert('big-model',reliability=0.99,price=4,kind='model',latency_minutes=2)]
assigned=assign_experts(cases,experts,error_cost=20,latency_price_per_minute=0.1)
exp={'routed_mean_loss':round(assigned['total_expected_loss']/len(cases),4),
 'commit_mean_loss':round(assigned['total_commit_expected_loss']/len(cases),4)}
# congestion vs fixed price admission (same capacity, gross gain)
rows=[{'id':c.id,'expected_loss_avoided':(1-max(c.scores))*20,'review_minutes':rng.choice([5,10,15])} for c in cases[:500]]
q=congestion_priced_queue(rows,capacity_minutes=1000,base_ask_cost=1,slope=1,power=2)
fixed=sorted(rows,key=lambda r:-r['expected_loss_avoided']/r['review_minutes'])
used=net=0
for r in fixed:
 if used+r['review_minutes']<=1000 and r['expected_loss_avoided']>1:
  used+=r['review_minutes']; net+=r['expected_loss_avoided']-1
cong={'congestion_net_gain':round(q['total_net_gain'],2),'fixed_price_net_gain_same_capacity':round(net,2),
 'admitted':len(q['queue']),'shadow_price_per_minute':round(q['shadow_price_per_minute'],4) if q['shadow_price_per_minute'] else None}
# correct later
cl=evaluate_correct_later(cases,error_cost=20,ask_cost=1,answer_reliability=0.95,flag_cost=0.1,correction_cost=2,correction_success=0.9,residual_harm=20)
# monitor false alarm / detection, 20 reps each
fa=det=0
for s in range(20):
 m=LiveMonitor(batch(500),threshold=0.7)
 if m.observe(batch(300))['status'] in ('alarm','recalibrate'): fa+=1
 m=LiveMonitor(batch(500),threshold=0.7)
 if m.observe(batch(300,shift=0.3))['status'] in ('alarm','recalibrate'): det+=1
res={'label':'synthetic simulation, declared prices, seed 7; expected-loss models as documented, not field evidence',
 'ask_design_mean_expected_loss':ask,'experts':exp,'congestion':cong,
 'correct_later_mean_loss':{k:round(v,4) for k,v in cl['mean_loss'].items()},
 'correct_later_differences':cl['differences'],
 'monitor':{'false_alarm_of_20':fa,'shift_detected_of_20':det}}
print(json.dumps(res,indent=2))
open(os.path.join(os.path.dirname(__file__),'results.json'),'w').write(json.dumps(res,indent=2))
