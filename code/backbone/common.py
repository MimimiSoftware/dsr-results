import os, json, pickle, hashlib, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    with open(p,'rb') as f:return pickle.load(f)

def filters(arrays, nr):
    out={'rhs':defaultdict(set),'lhs':defaultdict(set)}
    for a in arrays:
        for s,r,o,t in a:
            out['rhs'][(int(s),int(r),int(t))].add(int(o))
            out['lhs'][(int(o),int(r)+nr,int(t))].add(int(s))
    return {d:{k:sorted(v) for k,v in x.items()} for d,x in out.items()}

def directions(a,nr):
    b=a[:,[2,1,0,3]].copy(); b[:,1]+=nr
    return np.concatenate([a,b])

def rank_scores(scores,targets,known):
    scores=scores.clone()
    target=scores[torch.arange(len(scores),device=scores.device),targets].clone()
    for i,fl in enumerate(known):
        if fl:scores[i,fl]=-torch.inf
    # Optimistic ties; target itself never counts, even if absent from filter.
    return 1+(scores>target[:,None]).sum(1)

@torch.no_grad()
def evaluate(model,a,skip,nr,batch=256):
    model.eval(); dev=next(model.parameters()).device; rr=[]
    for side,queries in zip(['rhs','lhs'],np.split(directions(a,nr),2)):
        for j in range(0,len(queries),batch):
            q=torch.from_numpy(queries[j:j+batch]).long().to(dev)
            scores=model.get_queries(q)@model.get_rhs(0,model.sizes[0])
            known=[skip[side].get((int(s),int(r),int(t)),[]) for s,r,_,t in queries[j:j+batch]]
            rr.append(rank_scores(scores,q[:,2],known).cpu().numpy())
    return np.concatenate(rr)

def metrics(r):return dict(zip(['mrr','h1','h3','h10'],[float(np.mean(1./r)),float(np.mean(r<=1)),float(np.mean(r<=3)),float(np.mean(r<=10))]))

def atomic_json(path,obj):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');tmp.replace(path)
