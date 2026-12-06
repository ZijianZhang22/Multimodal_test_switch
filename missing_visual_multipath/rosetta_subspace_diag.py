#!/usr/bin/env python3
"""Frozen bridge diagnostics. No target labels for fitting or reliability estimation.
CIFAR-10 is discovery; CIFAR-100/ImageNet-100 are new downstream evaluations.
Primary overlap: top-64 right singular subspaces of two observed edge cross-covariances.
"""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from huggingface_hub import hf_hub_download
from rosetta_official_bridge import (HUB,TRAIN,X,Y,PROMPTS,SEEDS,Randomness,disjoint_split,
    rows,load_rows,num_rows,pca_fit,Common,mapfit,classify,atomic_json,csvwrite,unit)
from confirm_rosetta85 import REV,DISCOVERY

def topbasis(x,p,k):
    c=x.T@p
    eig,v=torch.linalg.eigh(c.T@c)
    return v[:,-k:],eig.clamp_min(0).flip(0).sqrt()
def overlap(a,b):
    return float((a.T@b).square().sum()/a.shape[1])
def edge_score(x,p,w):
    x=unit(x@w);p=unit(p)
    sim=x@p.T
    return float(sim.diag().mean()),float((sim.argmax(1)==torch.arange(len(x))).float().mean())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("/workspace/rosetta_subspace_diag"))
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_hf_cache"))
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--extra-seeds",type=int,default=0)
    p.add_argument("--datasets",nargs="+",choices=["CIFAR-10","CIFAR-100","ImageNet-100"],default=["CIFAR-10","CIFAR-100"])
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--export-anchors",action="store_true")
    a=p.parse_args();torch.set_num_threads(a.threads)
    seeds=list(dict.fromkeys(a.seeds+list(range(2026120600,2026120600+a.extra_seeds))))
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=dict(revision=REV,seeds=seeds,datasets=a.datasets,reg=1.,budget_per_leg=500,
       train_per_side=8000,reserve_per_side=1000,overlap_primary_k=64,overlap_secondary_k=[32,128],
       script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       base_sha=hashlib.sha256(Path(__file__).with_name("rosetta_official_bridge.py").read_bytes()).hexdigest(),
       torch_version=str(torch.__version__),export_anchors=a.export_anchors,
       note="No parameter selection. Fixed k=64 primary diagnostic; additional k descriptive. All seeds share evaluation items. Edge validation uses only observed auxiliary edges, never paired DINO-B/Qwen target rows except explicit direct controls. CIFAR-100 and ImageNet-100 are independent downstream benchmarks, not independent COCO train sets.")
    cp=a.out/"protocol.json"
    if cp.exists() and json.loads(cp.read_text())!=cfg:raise ValueError("Protocol changed; choose a new --out")
    atomic_json(cp,cfg);(a.out/"COMPLETE").unlink(missing_ok=True)
    def get(s):
        return Path(hf_hub_download(HUB,s,repo_type="dataset",revision=REV,cache_dir=str(a.cache)))
    xt=get(f"embeddings/{TRAIN}/vision/{X}.pt")
    yt=get(f"embeddings/{TRAIN}/language/{Y}.pt")
    pt=get(f"embeddings/{TRAIN}/language/mpnet.pt")
    n=num_rows(xt);assert n==num_rows(yt)==num_rows(pt)
    tests={}
    for ds in a.datasets:
        prompt_dir="language" if ds=="ImageNet-100" else PROMPTS
        xp=get(f"embeddings/{ds}/vision/{X}.pt")
        x=rows(xp,torch.arange(num_rows(xp)))
        y=load_rows(get(f"embeddings/{ds}/{prompt_dir}/{Y}.pt"))
        z=load_rows(get(f"embeddings/{ds}/{prompt_dir}/mpnet.pt"))
        labels=torch.load(get(f"embeddings/{ds}/labels.pt"),map_location="cpu",weights_only=True).long().reshape(-1)
        assert len(x)==len(labels) and len(y)==len(z) and labels.min()>=0 and labels.max()<len(y)
        tests[ds]=(x,y,z,labels)
        print("dataset",ds,len(x),len(y),flush=True)
    metrics=[];diagnostics=[];preds={}
    for seed in seeds:
        print("SEED",seed,flush=True)
        ix,iy=disjoint_split(n,Randomness(seed),8000)
        tx,ty=rows(xt,ix),rows(yt,iy)
        ax,ay=ix[:1000],iy[:1000];excluded=set(ax.tolist())|set(ay.tolist())
        pool=torch.tensor([i for i in ix.tolist()+iy.tolist() if i not in excluded][:8000])
        assert len(pool)==8000 and not set(ix.tolist())&set(iy.tolist())
        px,py=pca_fit(tx,0,seed),pca_fit(ty,0,seed)
        pp=pca_fit(rows(pt,pool),0,seed)
        pv=pp(rows(pt,torch.cat([ax,ay])))
        b=500;pa,pb=pv[:b],pv[1000:1000+b];ex,ey=px(tx[:b]),py(ty[:b])
        # Both cross-covariances have right singular directions in the SAME MPNet coordinates.
        va,sa=topbasis(ex,pa,128);vb,sb=topbasis(ey,pb,128)
        diag=dict(seed=seed,discovery=(seed==DISCOVERY))
        for k in [32,64,128]:
            diag[f"overlap_{k}"]=overlap(va[:,-k:],vb[:,-k:])
            diag[f"random_overlap_expectation_{k}"]=k/pa.shape[1]
        for prefix,s in [("visual",sa),("text",sb)]:
            q=s.square();q=q/q.sum().clamp_min(1e-12)
            diag[prefix+"_energy64"]=float(q[:64].sum())
            diag[prefix+"_effective_rank"]=float(torch.exp(-(q*q.clamp_min(1e-12).log()).sum()))
        ao=mapfit(ex,pa,"orthogonal",0);ar=mapfit(ex,pa,"ridge",1.)
        bo=mapfit(ey,pb,"orthogonal",0);br=mapfit(ey,pb,"ridge",1.)
        # Validation labels are only observed auxiliary-edge row correspondences.
        for name,x,pv2,w in [
            ("visual",px(tx[1000:1500]),pp(rows(pt,ix[1000:1500])),ar),
            ("text",py(ty[1000:1500]),pp(rows(pt,iy[1000:1500])),br)]:
            diag[name+"_heldout_cosine"],diag[name+"_heldout_r1"]=edge_score(x,pv2,w)
        diag["edge_r1_product"]=diag["visual_heldout_r1"]*diag["text_heldout_r1"]
        diagnostics.append(diag);csvwrite(a.out/"diagnostics.csv",diagnostics)
        if a.export_anchors:
            np.savez_compressed(a.out/f"anchors_{seed}.npz",visual=ex.numpy(),text=ey.numpy(),
                pivot_visual=pa.numpy(),pivot_text=pb.numpy(),visual_ids=ax[:b].numpy(),text_ids=ay[:b].numpy())
        # Fixed 2x2 isolates which leg benefits from Ridge.
        candidates=[]
        for an,A in [("orth",ao),("ridge",ar)]:
            for bn,B in [("orth",bo),("ridge",br)]:
                candidates.append((f"bridge_{an}_{bn}",Common(px,py,A,B),"qwen"))
        I=torch.eye(pa.shape[1])
        candidates.extend([("mpnet_direct_ridge",Common(px,pp,ar,I),"mpnet"),
                           ("mpnet_direct_orth",Common(px,pp,ao,I),"mpnet")])
        # Keep same MPNet prompt and image map. Change only prompt geometry.
        # Top subspace of Qwen->MPNet cross-covariance vs random equal rank.
        k=64;v=vb[:,-k:]
        rand=torch.randn((len(v),k),generator=torch.Generator().manual_seed(seed))
        rand=torch.linalg.qr(rand,mode="reduced").Q
        # A common soft filter B^T B is a diagnostic, not a trained new method.
        soft=br.T@br
        candidates.extend([
            ("mpnet_text_subspace64",Common(px,pp,ar,v@v.T),"mpnet"),
            ("mpnet_random_subspace64",Common(px,pp,ar,rand@rand.T),"mpnet"),
            ("mpnet_text_softfilter",Common(px,pp,ar,soft),"mpnet")])
        # Project BOTH mapped endpoints to shared overlap subspace.
        va64=va[:,-k:];vb64=vb[:,-k:]
        uu,ss,vh=torch.linalg.svd(va64.T@vb64,full_matrices=False)
        # Bisectors of principal vectors; continuous overlap weights, fixed.
        shared=unit((va64@uu+vb64@vh.T).T).T
        # Not all bisectors orthogonal under numerical error; QR gives projection basis.
        shared=torch.linalg.qr(shared,mode="reduced").Q
        candidates.append(("bridge_shared64",Common(px,py,ar@shared,br@shared),"qwen"))
        # Direct references use exact same observed-pair budget and same regularization.
        # This explicit control is separate from missing-edge models.
        for count,ids in [(500,ax[:b]),(1000,torch.cat([ax[:b],ay[:b]]))]:
            dx=px(rows(xt,ids));dy=py(rows(yt,ids));dp=pp(rows(pt,ids))
            for method,reg in [("orthogonal",0.),("ridge",.1),("ridge",1.)]:
                D=mapfit(dx,dy,method,reg)
                candidates.append((f"qwen_direct_{count}_{method}_{reg}",Common(px,py,D,torch.eye(D.shape[1])),"qwen"))
            if count==1000:
                for method,reg in [("orthogonal",0.),("ridge",1.)]:
                    D=mapfit(dx,dp,method,reg)
                    candidates.append((f"mpnet_direct_1000_{method}",Common(px,pp,D,I),"mpnet"))
        for ds,(x,y,z,lab) in tests.items():
            for name,model,endpoint in candidates:
                scores,pr=classify(model,x,y if endpoint=="qwen" else z,lab,seed)
                row=dict(seed=seed,dataset=ds,method=name,endpoint=endpoint,
                         top1=scores["CIFAR-10_top1"],top5=scores["CIFAR-10_top5"])
                metrics.append(row);preds[f"{seed}|{ds}|{name}"]=pr.numpy()
                print(row,flush=True)
            csvwrite(a.out/"metrics.csv",metrics)
        np.savez_compressed(a.out/"predictions.npz",**preds,**{f"labels_{d}":x[3].numpy() for d,x in tests.items()})
    summary=[];corr=[]
    for ds in tests:
        for method in sorted({r["method"] for r in metrics}):
            for group in ["all","excluding_discovery"]:
                vals=[r for r in metrics if r["dataset"]==ds and r["method"]==method and (group=="all" or r["seed"]!=DISCOVERY)]
                if not vals:continue
                summary.append(dict(dataset=ds,method=method,group=group,n=len(vals),
                   top1_mean=float(np.mean([r["top1"] for r in vals])),
                   top1_sd=float(np.std([r["top1"] for r in vals],ddof=1)) if len(vals)>1 else None,
                   top5_mean=float(np.mean([r["top5"] for r in vals]))))
        base={r["seed"]:r["top1"] for r in metrics if r["dataset"]==ds and r["method"]=="bridge_orth_orth"}
        target={r["seed"]:r["top1"] for r in metrics if r["dataset"]==ds and r["method"]=="bridge_ridge_ridge"}
        for group in ["all","excluding_discovery"]:
            dd=[r for r in diagnostics if group=="all" or r["seed"]!=DISCOVERY]
            if len(dd)<3:continue
            for feature in ["overlap_64","overlap_32","overlap_128","edge_r1_product","visual_heldout_r1","text_heldout_r1"]:
                xx=[r[feature] for r in dd]
                for outcome in ["accuracy","ridge_gain"]:
                    yy=[target[r["seed"]]-(base[r["seed"]] if outcome=="ridge_gain" else 0) for r in dd]
                    stat=spearmanr(xx,yy)
                    corr.append(dict(dataset=ds,group=group,feature=feature,outcome=outcome,n=len(dd),
                        spearman=float(stat.statistic),p_nominal=float(stat.pvalue)))
    csvwrite(a.out/"summary.csv",summary);csvwrite(a.out/"correlations.csv",corr)
    (a.out/"COMPLETE").touch();print("COMPLETE",flush=True)
if __name__=="__main__":main()
