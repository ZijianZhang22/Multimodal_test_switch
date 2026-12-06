#!/usr/bin/env python3
"""Official Rosetta embeddings, missing-edge bridge and classification comparison.

No CIFAR labels used to fit or select a method. Report all fixed candidates.
Official zero-pair baseline sees disjoint COCO halves. Bridge has additional
observed auxiliary pairs, so it is NOT a fully unsupervised comparison.
"""
from __future__ import annotations
import argparse,csv,json,time,hashlib,os
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from sklearn.decomposition import PCA
from huggingface_hub import HfApi,hf_hub_download
from unpaired_rosetta import WassersteinProcrustes
from unpaired_rosetta.embeddings import load_rows,num_rows
from unpaired_rosetta.evaluation import disjoint_split,midranks
from unpaired_rosetta.randomness import Randomness,SEEDS

HUB="schnaus/unpaired-rosetta-embeddings"
TRAIN="coco_train2014"; VAL="coco_val2014"; TEST="CIFAR-10"
X="dinov2_vit-b14@224_mean"
Y="qwen3-8b-gen_69445574b3021b8a2733e87d8603d769"
PROMPTS="language_b953684b7ed3a62cbea9fe4e30935ee2"
PIVOTS={"mpnet":("language","mpnet"),"dinog":("vision","dinov2_vit-g14@224_mean")}

def unit(x):return normalize(x.float(),dim=-1,eps=1e-12)
def centered(x,m):return unit(x-m)
def polar(c):
    u,_,v=torch.linalg.svd(c,full_matrices=False);return u@v
def ridge(x,y,reg):
    # Dual formulation when anchors < features, exact scaled primal ridge.
    lam=reg*max(float(x.square().sum()/x.shape[1]),1e-12)
    if len(x)<x.shape[1]:
        return x.T@torch.linalg.solve(x@x.T+lam*torch.eye(len(x),device=x.device),y)
    return torch.linalg.solve(x.T@x+lam*torch.eye(x.shape[1],device=x.device),x.T@y)
def mapfit(x,y,method,reg):
    return polar(x.T@y) if method=="orthogonal" else ridge(x,y,reg)

def atomic_json(p,obj):
    q=p.with_suffix(".tmp");q.write_text(json.dumps(obj,indent=2));q.replace(p)
def csvwrite(p,rows):
    if not rows:return
    q=p.with_suffix(".tmp")
    with q.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    q.replace(p)
def paths_for(a):
    files={"xt":f"embeddings/{TRAIN}/vision/{X}.pt","yt":f"embeddings/{TRAIN}/language/{Y}.pt",
      "xc":f"embeddings/{TEST}/vision/{X}.pt","yc":f"embeddings/{TEST}/{PROMPTS}/{Y}.pt",
      "labels":f"embeddings/{TEST}/labels.pt"}
    for p in a.pivots:
        m,n=PIVOTS[p];files[p]=f"embeddings/{TRAIN}/{m}/{n}.pt"
    if a.retrieval:
        files.update(xv=f"embeddings/{VAL}/vision/{X}.pt",yv=f"embeddings/{VAL}/language/{Y}.pt")
    api=HfApi();p=a.out/"hub_revision.json"
    rev=json.loads(p.read_text())["revision"] if p.exists() else api.repo_info(HUB,repo_type="dataset").sha
    names=set(api.list_repo_files(HUB,repo_type="dataset",revision=rev))
    if not set(files.values())<=names:raise FileNotFoundError(str(set(files.values())-names))
    atomic_json(p,{"revision":rev,"files":files})
    return {k:Path(hf_hub_download(HUB,v,repo_type="dataset",revision=rev,cache_dir=str(a.cache))) for k,v in files.items()},rev

def rows(path,ix,chunk=512):
    # Official reduce_texts, but chunked so 21-caption Qwen tensors never expand in full.
    return torch.cat([load_rows(path,ix[j:j+chunk]) for j in range(0,len(ix),chunk)])
def pca_fit(x,d,seed):
    if d==0:return lambda v:centered(v,x.mean(0))
    if d>min(x.shape):raise ValueError("PCA dim exceeds available fit data")
    # Training-only PCA; deterministic fixed fit subset.
    m=PCA(n_components=d,svd_solver="randomized",random_state=seed%2**32)
    m.fit(x.numpy());mean=torch.from_numpy(m.mean_).float();p=torch.from_numpy(m.components_.T.copy()).float()
    return lambda v:unit((v-mean)@p)
def standard(s):
    return (s-s.mean(1,keepdim=True))/s.std(1,keepdim=True,unbiased=False).clamp_min(1e-6)

class Common:
    def __init__(self,px,py,A,B):self.px,self.py,self.A,self.B=px,py,A,B
    def features(self,x,y):return unit(self.px(x)@self.A),unit(self.py(y)@self.B)
    def similarity(self,x,y):
        x,y=self.features(x,y);return x@y.T
class Fusion:
    def __init__(self,models,weights):self.models,self.weights=models,weights
    def similarity(self,x,y):
        return sum(w*standard(m.similarity(x,y)) for m,w in zip(self.models,self.weights))

def classify(model,xc,yc,labels,seed):
    # Match official shuffles and top-k semantics, including all 50k official CIFAR rows.
    rng=Randomness(seed+2718)
    ox=rng.permutation(len(xc));oy=rng.permutation(len(yc))
    pred=[]
    for j in range(0,len(ox),4096):
        s=model.similarity(xc[ox[j:j+4096]],yc[oy])
        pred.append(oy[s.topk(5,dim=1).indices.cpu()])
    p=torch.cat(pred);p=p[torch.argsort(ox)]
    hit=p[:,0]==labels
    return {"CIFAR-10_top1":float(hit.float().mean()),"CIFAR-10_top5":float((p==labels[:,None]).any(1).float().mean())},p[:,0]
def retrieve(model,x,y,seed):
    rng=Randomness(seed+2719);ox=rng.permutation(len(x));oy=rng.permutation(len(y))
    partner=torch.argsort(oy)[ox];r=[]
    for j in range(0,len(x),512):
        s=model.similarity(x[ox[j:j+512]],y[oy]).double().cpu()
        z=partner[j:j+len(s)];r.append(midranks(s,s[torch.arange(len(s)),z]))
    r=torch.cat(r)
    return {"foscttm":float(((r-1)/(len(y)-1)).mean()),"mean_rank":float(r.mean()),
            **{f"R@{k}":float((r<=k).double().mean()) for k in (1,5,10)}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("/workspace/rosetta_bridge_official"))
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_hf_cache"))
    p.add_argument("--mode",choices=["pilot","paper"],default="pilot")
    p.add_argument("--seeds",type=int,nargs="+",default=None)
    p.add_argument("--budgets",type=int,nargs="+",default=[100,500,1000])
    p.add_argument("--dims",type=int,nargs="+",default=[256,512,0],help="0 = native dimensions")
    p.add_argument("--regs",type=float,nargs="+",default=[.01,.1,1.,5.])
    p.add_argument("--pivots",nargs="+",choices=list(PIVOTS),default=list(PIVOTS))
    p.add_argument("--retrieval",action="store_true",help="also download huge COCO val embeddings")
    p.add_argument("--val-n",type=int,default=2000)
    p.add_argument("--few-pair",action="store_true",help="official GeoWarP with equal total direct pairs at largest budget")
    p.add_argument("--threads",type=int,default=8);p.add_argument("--workers",type=int,default=1)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    g=torch.Generator().manual_seed(1);u=unit(torch.randn(80,8,generator=g));v=unit(torch.randn(80,12,generator=g))
    assert ridge(u,v,1).shape==(8,12) and polar(u.T@v).shape==(8,12)
    assert ridge(v[:5],u[:5],1).shape==(12,8)
    assert Common(unit,unit,torch.eye(8),torch.eye(8)).similarity(u,u).shape==(80,80)
    print("Synthetic shape checks passed",flush=True)
    if a.self_test:return
    a.out.mkdir(parents=True,exist_ok=True);a.cache.mkdir(parents=True,exist_ok=True)
    if a.seeds is None:a.seeds=SEEDS if a.mode=="paper" else SEEDS[:1]
    if not a.budgets or min(a.budgets)<2 or min(a.regs)<=0:raise ValueError("Invalid budgets or regs")
    paths,rev=paths_for(a)
    opts=dict(num_clusters=30,num_restarts=30,batch_size=10000,num_iterations=100) if a.mode=="paper" else dict(num_clusters=20,num_restarts=5,batch_size=2048,num_iterations=20)
    ntrain=None if a.mode=="paper" else 8000
    if a.mode=="pilot" and 2*max(a.budgets)>ntrain:raise ValueError("Budget exceeds pilot pools")
    cfg={"hub":HUB,"revision":rev,"official_code":os.environ.get("ROSETTA_CODE_SHA","unknown"),"mode":a.mode,
       "seeds":a.seeds,"budgets":a.budgets,"dims":a.dims,"regs":a.regs,"pivots":a.pivots,"few_pair":a.few_pair,
       "retrieval":a.retrieval,"val_n":a.val_n,"official_options":opts,"train_size_per_side":ntrain,
       "script_sha":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       "notes":"Official CIFAR rows and 18 templates; bridge uses disjoint auxiliary pairs on each leg; no CIFAR labels used to fit/select. Grid exploratory. Direct reference uses equal total observed pairs. Multi-pivot reuses same IDs but doubles number of observed auxiliary pairs. Fusion is score-level row-standardized, not a single map."}
    cf=a.out/"protocol.json"
    if cf.exists() and json.loads(cf.read_text())!=cfg:raise ValueError("Protocol changed; choose another --out")
    atomic_json(cf,cfg)
    (a.out/"COMPLETE").unlink(missing_ok=True)
    n=num_rows(paths["xt"])
    if any(num_rows(paths[k])!=n for k in ["yt",*a.pivots]):raise ValueError("Official train row counts differ")
    xc=rows(paths["xc"],torch.arange(num_rows(paths["xc"])))
    yc=load_rows(paths["yc"]);labels=torch.load(paths["labels"],map_location="cpu",weights_only=True).long().reshape(-1)
    if len(xc)!=len(labels) or len(yc)!=10 or int(labels.max())>=10 or int(labels.min())<0:raise ValueError("CIFAR mismatch")
    print("Official data",n,"CIFAR",len(xc),"dimensions",xc.shape[1],yc.shape[1],flush=True)
    xv=yv=None
    if a.retrieval:
        nv=num_rows(paths["xv"])
        if nv!=num_rows(paths["yv"]):raise ValueError("Val mismatch")
        ix=Randomness(742).subset(nv,min(nv,a.val_n))
        xv,yv=rows(paths["xv"],ix),rows(paths["yv"],ix)
    results=[];allpred={};diffs=[]
    for seed in a.seeds:
        rng=Randomness(seed);ix,iy=disjoint_split(n,rng,ntrain)
        if min(len(ix),len(iy))<max(a.budgets):raise ValueError("Insufficient rows")
        # Reproduce official RNG stream: disjoint split above, then fit with that same stream.
        tx,ty=rows(paths["xt"],ix),rows(paths["yt"],iy)
        maxb=max(a.budgets);ax,ay=ix[:maxb],iy[:maxb]
        if set(ax.tolist())&set(ay.tolist()):raise AssertionError("Aux edges overlap")
        # Fit PCA on unpaired train rows, same preprocessing for every bridge condition.
        pca_n=min(8000,len(tx),len(ty))
        px={d:pca_fit(tx[:pca_n],d,seed) for d in a.dims}
        py={d:pca_fit(ty[:pca_n],d,seed) for d in a.dims}
        aux={}
        for name in a.pivots:
            raw=rows(paths[name],torch.cat([ax,ay]))
            # Pivot PCA from independent IDs not used as bridge pairs.
            exclude=set(ax.tolist())|set(ay.tolist())
            pool=torch.tensor([i for i in ix.tolist()+iy.tolist() if i not in exclude][:pca_n])
            fit=rows(paths[name],pool)
            aux[name]={d:pca_fit(fit,d,seed)(raw) for d in a.dims}
            del fit,raw
        preds={}
        def emit(model,name,budget=0,dim=0,reg=0,pivot="none",direct=0,aux_pairs=0,weight=0):
            key=f"{seed}|{name}|{budget}|{dim}|{reg}|{pivot}|{weight}"
            metrics,pred=classify(model,xc,yc,labels,seed)
            if a.retrieval:metrics.update(retrieve(model,xv,yv,seed))
            row=dict(seed=seed,method=name,budget_per_leg=budget,dim=dim,reg=reg,pivot=pivot,
              direct_pairs=direct,auxiliary_pairs=aux_pairs,bridge_weight=weight,**metrics)
            results.append(row);preds[key]=pred.numpy();allpred[key]=pred.numpy()
            print(row,flush=True);csvwrite(a.out/"metrics.csv",results)
            return key
        # Official reference, cached only for an exact protocol.
        mp=a.out/f"geowarp_{seed}.pt";geo=WassersteinProcrustes(**opts,num_workers=a.workers,num_threads=a.threads,verbose=True)
        if mp.exists():
            q=torch.load(mp,map_location="cpu",weights_only=True)
            geo.weight,geo.mean_x,geo.mean_y=q["weight"],q["mean_x"],q["mean_y"]
        else:
            print("Fit official GeoWarP",seed,opts,flush=True)
            geo.fit(tx,ty,None,None,rng)
            tmp=mp.with_suffix(".tmp");torch.save(dict(weight=geo.weight,mean_x=geo.mean_x,mean_y=geo.mean_y),tmp);tmp.replace(mp)
        baseline=emit(geo,"official_geowarp_zero")
        # Strong native directional reference using pseudo matches only (no target pair IDs).
        # Use disjoint train halves. Mutual nearest neighbor + fixed top confidence.
        nx=min(4096,len(tx),len(ty))
        s=geo.similarity(tx[:nx],ty[:nx])
        jj=s.argmax(1);ii=s.argmax(0);i=torch.arange(nx);keep=i[ii[jj]==i]
        if len(keep)>=20:
            keep=keep[s[keep,jj[keep]].argsort(descending=True)[:1000]]
            xx=centered(tx[keep],geo.mean_x);yy=centered(ty[jj[keep]],geo.mean_y)
            # Mapping both sides into a compact common Y subspace from pseudo anchors.
            basis=pca_fit(ty[:pca_n],256,seed);target=basis(ty[jj[keep]])
            for reg in [.1,1.]:
                A=ridge(xx,target,reg);B=ridge(yy,target,reg)
                model=Common(lambda x:centered(x,geo.mean_x),lambda y:centered(y,geo.mean_y),A,B)
                emit(model,"geowarp_pseudo_ridge",len(keep),256,reg)
                emit(Fusion([geo,model],[.5,.5]),"geowarp_pseudo_fusion",len(keep),256,reg,weight=.5)
        del s
        # Equal-budget direct pairs intentionally allowed only in the direct controls.
        direct_ix=torch.cat([ax,ay]);dx=rows(paths["xt"],direct_ix);dy=rows(paths["yt"],direct_ix)
        for d in a.dims:
            ex=px[d](tx[:maxb]);ey=py[d](ty[:maxb])
            for b in a.budgets:
                both=torch.cat([torch.arange(b),torch.arange(maxb,maxb+b)])
                for method,reg in [("orthogonal",0),*[("ridge",r) for r in a.regs]]:
                    # Direct common reference: transform X into Y, Y identity.
                    A=mapfit(px[d](dx[both]),py[d](dy[both]),method,reg)
                    model=Common(px[d],py[d],A,torch.eye(A.shape[1]))
                    emit(model,"direct_"+method,b,d,reg,direct=2*b)
                    candidates=[]
                    for name in a.pivots:
                        pv=aux[name][d];pa,pb=pv[:b],pv[maxb:maxb+b]
                        A=mapfit(ex[:b],pa,method,reg);B=mapfit(ey[:b],pb,method,reg)
                        model=Common(px[d],py[d],A,B);candidates.append(model)
                        emit(model,"bridge_"+method,b,d,reg,name,aux_pairs=2*b)
                        for w in [.25,.5,.75]:
                            emit(Fusion([geo,model],[1-w,w]),"geo_bridge_"+method,b,d,reg,name,aux_pairs=2*b,weight=w)
                        # One pre-specified shuffled control at largest budget, d=256.
                        if b==maxb and d==256 and (method=="orthogonal" or reg==1.):
                            perm=torch.roll(torch.arange(b),1)
                            wrong=Common(px[d],py[d],mapfit(ex[:b],pa[perm],method,reg),B)
                            emit(wrong,"wrong_"+method,b,d,reg,name,aux_pairs=2*b)
                    if len(candidates)>1:
                        m=Fusion(candidates,[1/len(candidates)]*len(candidates))
                        emit(m,"multipivot_"+method,b,d,reg,"all",aux_pairs=2*b*len(candidates))
                        emit(Fusion([geo,m],[.5,.5]),"geo_multipivot_"+method,b,d,reg,"all",aux_pairs=2*b*len(candidates),weight=.5)
        if a.few_pair:
            r=Randomness(seed);disjoint_split(n,r,ntrain)
            direct=rows(paths["xt"],direct_ix),rows(paths["yt"],direct_ix)
            few=WassersteinProcrustes(**opts,num_workers=a.workers,num_threads=a.threads,verbose=True)
            few.fit(tx,ty,*direct,r)
            emit(few,"official_geowarp_equal_direct",maxb,direct=2*maxb)
        # Paired test-item bootstrap: exploratory, unadjusted.
        ref=(preds[baseline]==labels.numpy()).astype(float)
        for key,pr in preds.items():
            delta=(pr==labels.numpy()).astype(float)-ref
            # For +/-1 deltas multinomial bootstrap gives same distribution as resampling rows.
            counts=np.bincount((delta+1).astype(int),minlength=3)/len(delta)
            boot=np.random.default_rng(seed).multinomial(len(delta),counts,size=2000)
            draw=(boot[:,2]-boot[:,0])/len(delta)*100
            diffs.append(dict(key=key,delta_pp=float(delta.mean()*100),ci_low=float(np.quantile(draw,.025)),ci_high=float(np.quantile(draw,.975))))
        csvwrite(a.out/"paired_vs_geo.csv",diffs)
        np.savez_compressed(a.out/"predictions.npz",labels=labels.numpy(),**allpred)
        del tx,ty,aux,px,py,dx,dy,geo
    (a.out/"COMPLETE").touch();print("COMPLETE",flush=True)
if __name__=="__main__":main()
