import argparse, json, os, time, random
from pathlib import Path
import numpy as np
import torch
from common import *
from models import TeRDy,TCompoundE,build_backbone
from regularizers import N3,Lambda3,OmegaTNT

HP={'GDELT':dict(rank=6000,lr=.05,batch=2000,emb=.0001,time=.01,freq=1.),'ICEWS14':dict(rank=6000,lr=.02,batch=4000,emb=.005,time=.005,freq=.0005),'ICEWS05-15':dict(rank=8000,lr=.008,batch=6000,emb=.002,time=.1,freq=.0005)}
# Per-dataset hyperparameters exactly as the TCompoundE authors report them in the
# README of github.com/nk-ruiying/TCompoundE ("Reproducing results of TCompoundE"):
#   ICEWS14    --emb_reg 0.01  --time_reg 0.01 --learning_rate 0.01 --rank 6000 --batch_size 4000 --max_epochs 400
#   ICEWS05-15 --emb_reg 0.002 --time_reg 0.1  --learning_rate 0.08 --rank 8000 --batch_size 6000 --max_epochs 100
#   GDELT      --emb_reg 0.001 --time_reg 0.001 --learning_rate 0.35 --rank 6000 --batch_size 2000 --max_epochs 50
# (no frequency regulariser in TCompoundE, hence freq=0)
TNT_HP={'ICEWS14':dict(rank=6000,lr=.1,batch=4000,emb=.01,time=.01,freq=0.),
        'ICEWS05-15':dict(rank=8000,lr=.08,batch=6000,emb=.002,time=.1,freq=0.),
        'GDELT':dict(rank=6000,lr=.35,batch=2000,emb=.001,time=.001,freq=0.)}
# phase F of docs/TNTComplEx第三骨干_实验计划_20261126.md: the authors'
# small configuration, used only to check that the implementation reproduces
# their published 0.620 on ICEWS14 before spending GPU on full-scale runs.
TNT_FID=dict(rank=100,lr=.1,batch=1000,emb=.01,time=.01,freq=0.)
PAPER_TCE={'ICEWS14':dict(rank=6000,lr=.01,batch=4000,emb=.01,time=.01,freq=0.),
           'ICEWS05-15':dict(rank=8000,lr=.08,batch=6000,emb=.002,time=.1,freq=0.),
           'GDELT':dict(rank=6000,lr=.35,batch=2000,emb=.001,time=.001,freq=0.)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--dataset',choices=list(HP),required=True);ap.add_argument('--model',choices=['TeRDy','TCompoundE','TNTComplEx'],required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--max-epochs',type=int,default=400);ap.add_argument('--min-epochs',type=int,default=100);ap.add_argument('--patience',type=int,default=10);ap.add_argument('--valid-every',type=int,default=5);ap.add_argument('--min-delta',type=float,default=.0001);ap.add_argument('--resume',action='store_true');ap.add_argument('--rank',type=int,default=0);ap.add_argument('--hp-profile',choices=['preset','paper','tnt_fid'],default='preset',help='preset = the fixed rank-2000 capacity preset used for earlier runs; paper = the per-dataset hyperparameters from the TCompoundE README');args=ap.parse_args()
    torch.set_num_threads(8);seed_all(args.seed);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    hp=HP[args.dataset].copy()
    if args.model=='TCompoundE':
        # 'preset' = the single fixed capacity preset used by every earlier TCompoundE run;
        # 'paper'  = per-dataset values copied verbatim from the TCompoundE README.
        hp.update(**(PAPER_TCE[args.dataset] if args.hp_profile=='paper' else dict(rank=2000,lr=.1,batch=1000,emb=.005,time=.005,freq=0.)))
    if args.model=='TNTComplEx':hp.update(TNT_FID if args.hp_profile=='tnt_fid' else TNT_HP[args.dataset])
    if args.rank:hp['rank']=args.rank  # explicit --rank wins over both presets
    dd=Path(args.data)/args.dataset;tr=read(dd/'train.pickle').astype('int64');va=read(dd/'valid.pickle').astype('int64');meta=json.loads((dd/'metadata_clean.json').read_text());sizes=tuple(meta['sizes']);nr=sizes[1]//2
    # Never load test facts or test filters in training.
    skip=read(dd/'validation_filter.pickle')
    if args.smoke:tr=tr[:256];va=va[:64];hp.update(rank=32,batch=64);args.max_epochs=2;args.min_epochs=1;args.valid_every=1
    config={**vars(args),'hp':hp,'sizes':sizes,'data_hashes':meta['sha256'],'code_hashes':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},'torch':torch.__version__,'numpy':np.__version__,'gpu':torch.cuda.get_device_name(0)}
    if (out/'config.json').exists() and not args.resume:raise RuntimeError('Existing run requires --resume; refusing overwrite')
    atomic_json(out/'config.json',config)
    model=build_backbone(args.model,sizes,hp['rank']).cuda();opt=torch.optim.Adagrad(model.parameters(),lr=hp['lr']);er=(OmegaTNT(hp['emb']) if args.model=='TNTComplEx' else N3(hp['emb']));tt=Lambda3(hp['time']);train=torch.from_numpy(directions(tr,nr));best=-1.;anchor=-1.;bad=0;start=0
    if args.resume and (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['epoch'];best=ck['best'];anchor=ck['anchor'];bad=ck['bad'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);np.random.set_state(ck['np_rng']);random.setstate(ck['py_rng'])
    t0=time.time();reason='epoch_cap'
    for ep in range(start,args.max_epochs):
        model.train();perm=torch.randperm(len(train));loss_sum=0.;n=0
        for j in range(0,len(train),hp['batch']):
            b=train[perm[j:j+hp['batch']]].cuda();res=model(b);pred,factors,tvec=res[:3];loss=torch.nn.functional.cross_entropy(pred,b[:,2])+er(factors)+tt(tvec)
            if len(res)==4:loss=loss+hp['freq']*res[3]
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss; run invalid')
            opt.zero_grad();loss.backward()
            for param in model.parameters():
                if param.grad is not None:
                    grad=param.grad.coalesce().values() if param.grad.is_sparse else param.grad
                    if not torch.isfinite(grad).all():raise FloatingPointError('Nonfinite gradient; run invalid')
            opt.step();loss_sum+=loss.item()*len(b);n+=len(b)
        rec={'epoch':ep+1,'loss':loss_sum/n,'elapsed_seconds':time.time()-t0,'peak_cuda_bytes':torch.cuda.max_memory_allocated()}
        if (ep+1)%args.valid_every==0 or ep+1==args.max_epochs:
            rr=evaluate(model,va,skip,nr);v=metrics(rr);rec['valid']=v
            if v['mrr']>best:
                best=v['mrr'];torch.save(model.state_dict(),out/'best.pt');np.save(out/'best_valid_ranks.npy',rr);atomic_json(out/'best.json',{'epoch':ep+1,'metrics':v,'checkpoint_sha256':sha(out/'best.pt')})
            if v['mrr']>anchor+args.min_delta:anchor=v['mrr'];bad=0
            else:bad+=1
            state={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':ep+1,'best':best,'anchor':anchor,'bad':bad,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'np_rng':np.random.get_state(),'py_rng':random.getstate()}
            torch.save(state,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        with (out/'curve.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        print(json.dumps(rec),flush=True)
        if ep+1>=args.min_epochs and bad>=args.patience:reason='validation_plateau';break
    atomic_json(out/'training_done.json',{'reason':reason,'convergence_verified':reason=='validation_plateau','epochs':ep+1,'best_mrr':best,'elapsed_seconds':time.time()-t0,'smoke':args.smoke})

if __name__=='__main__':main()
