import json, os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import run_hotpotqa as H
from tokenizers import Tokenizer
import onnxruntime as ort
MODEL_DIR=os.environ.get("MINILM_MODEL_DIR", os.path.expanduser(
    "~/.cache/huggingface/hub/models--sentence-transformers--"
    "all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"))
_tok=Tokenizer.from_file(MODEL_DIR+"/tokenizer.json")
_tok.no_padding(); _tok.enable_truncation(64)
_opts=ort.SessionOptions(); _opts.intra_op_num_threads=4
_sess=ort.InferenceSession(MODEL_DIR+"/onnx/model.onnx",_opts,providers=["CPUExecutionProvider"])
def encode(texts):
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    inv=np.empty(len(texts),dtype=int); inv[order]=np.arange(len(texts))
    texts=[texts[i] for i in order]; outs=[]
    os.makedirs(os.path.join(HERE,"emb_chunks"),exist_ok=True)
    for c in range(0,len(texts),6400):
        chunk_file=os.path.join(HERE,"emb_chunks",f"chunk_{c//6400}.npy")
        if os.path.exists(chunk_file):
            outs.append(np.load(chunk_file)); print("cached",c,flush=True); continue
        chunk_outs=[]
        for b in range(c,min(c+6400,len(texts)),128):
            batch=texts[b:b+128]; enc=[_tok.encode(t[:256]) for t in batch]
            L=max(len(e.ids) for e in enc)
            ids=np.zeros((len(enc),L),dtype=np.int64); mask=np.zeros_like(ids)
            for i,e in enumerate(enc):
                ids[i,:len(e.ids)]=e.ids; mask[i,:len(e.ids)]=[1 if x else 0 for x in e.ids]
            h=_sess.run(None,{"input_ids":ids,"attention_mask":mask,
                              "token_type_ids":np.zeros_like(ids)})[0]
            m=mask[...,None].astype(np.float32); v=(h*m).sum(1)/m.sum(1)
            chunk_outs.append(v/np.linalg.norm(v,axis=1,keepdims=True))
        chunk=np.vstack(chunk_outs); np.save(chunk_file,chunk); outs.append(chunk)
        print("encoded",min(c+6400,len(texts)),"/",len(texts),flush=True)
    return np.vstack(outs)[inv]

cal,test=load_split(); allq=cal+test
cache=os.path.join(HERE,"minilm_emb_cache.npz")
# Build text list: per question docs, hop1 query, hop2 queries per committed idx
texts=[]; index={}
def add(t):
    if t not in index: index[t]=len(texts); texts.append(t)
    return index[t]
for q in allq:
    q._doc_idx=[add(q.titles[i]+" "+q.texts[i]) for i in range(len(q.titles))]
    q._q1_idx=add(q.question)
    q._q2_idx=[add(q.question+" "+q.titles[i]+" "+q.texts[i]) for i in range(len(q.titles))]
print("unique texts",len(texts),flush=True)
if os.path.exists(cache):
    E=np.load(cache)["E"]
    assert len(E)==len(texts), (len(E),len(texts))
else:
    E=encode(texts); np.savez_compressed(cache,E=E)
for q in allq:
    q._doc_emb=E[q._doc_idx]; q._cache={}
    def hop_scores(committed_idx, q=q):
        if committed_idx in q._cache: return q._cache[committed_idx]
        if committed_idx is None:
            cand=list(range(len(q.titles))); qv=E[q._q1_idx]
        else:
            cand=[i for i in range(len(q.titles)) if i!=committed_idx]
            qv=E[q._q2_idx[committed_idx]]
        scores=[float(q._doc_emb[i]@qv) for i in cand]
        q._cache[committed_idx]=(cand,scores); return cand,scores
    q.hop_scores=hop_scores

results={"experiment":"3_minilm_estimated_weight","n_cal":len(cal),"n_test":len(test),
         "base_test":base_stats(test),"arms":{}}
for budget in (0.15,0.10,0.25):
    thr=fit_all(cal,budget); ev=evaluate(test,thr,budget); per=ev.pop("_per")
    results["arms"][f"budget_{budget}"]={"thresholds":{k:v for k,v in thr.items() if k!="estimated_info"},
        "estimated_info":thr["estimated_info"],**ev}
    if budget==0.15:
        json.dump({k:[r["loss"] for r in v] for k,v in per.items()},
                  open(os.path.join(HERE,"exp3_per_episode.json"),"w"))
thr=fit_all(cal,0.15); ev=evaluate(test,thr,0.15,reliability=0.85); ev.pop("_per")
results["arms"]["budget_0.15_noisy85"]=ev
json.dump(results,open(os.path.join(HERE,"exp3_results.json"),"w"),indent=2)
print(json.dumps(results,indent=2))
