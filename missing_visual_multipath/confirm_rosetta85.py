#!/usr/bin/env python3
"""Frozen confirmation of the exploratory 85.168% result; no parameter search."""
import argparse, json, hashlib, os
from pathlib import Path
import numpy as np
import torch
from scipy.stats import t
from huggingface_hub import hf_hub_download
from rosetta_official_bridge import (
    HUB, TRAIN, TEST, X, Y, PROMPTS, SEEDS, Randomness, disjoint_split,
    rows, load_rows, num_rows, pca_fit, Common, mapfit, classify, atomic_json, csvwrite,
)
REV="b39767e18cdb5031020a0e1c4b8d9fba6ae13453"
DISCOVERY=734796314
EXPECTED={"bridge_ridge":.85168,"bridge_orthogonal":.82664,
          "direct_qwen_orthogonal":.84730,"direct_qwen_ridge":.80298}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("/workspace/rosetta_confirm85"))
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_hf_cache"))
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--threads",type=int,default=8)
    a=p.parse_args();torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=dict(revision=REV,seeds=a.seeds,discovery=DISCOVERY,train_per_side=8000,
             reserve_per_side=1000,budget_per_leg=500,dim=0,ridge_reg=1.,
             direct_ridge_reg=.1,official_code=os.environ.get("ROSETTA_CODE_SHA","unknown"),
             torch_version=str(torch.__version__),
             script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             base_script_sha=hashlib.sha256(Path(__file__).with_name("rosetta_official_bridge.py").read_bytes()).hexdigest(),
             note="Fixed exploratory winner. Four other seeds are new training splits, not independent CIFAR test sets. MPNet direct changes classifier text encoder; compare as a practical control, not identical endpoint task.")
    cp=a.out/"protocol.json"
    if cp.exists() and json.loads(cp.read_text())!=cfg:raise ValueError("Protocol differs: choose a new --out")
    atomic_json(cp,cfg);(a.out/"COMPLETE").unlink(missing_ok=True)
    files=dict(xt=f"embeddings/{TRAIN}/vision/{X}.pt",yt=f"embeddings/{TRAIN}/language/{Y}.pt",
               pt=f"embeddings/{TRAIN}/language/mpnet.pt",xc=f"embeddings/{TEST}/vision/{X}.pt",
               yc=f"embeddings/{TEST}/{PROMPTS}/{Y}.pt",pc=f"embeddings/{TEST}/{PROMPTS}/mpnet.pt",
               labels=f"embeddings/{TEST}/labels.pt")
    paths={}
    for k,v in files.items():
        print("Loading",k,v,flush=True)
        paths[k]=Path(hf_hub_download(HUB,v,repo_type="dataset",revision=REV,cache_dir=str(a.cache)))
    n=num_rows(paths["xt"]);assert n==num_rows(paths["yt"])==num_rows(paths["pt"])
    xc=rows(paths["xc"],torch.arange(num_rows(paths["xc"])))
    yc,pc=load_rows(paths["yc"]),load_rows(paths["pc"])
    labels=torch.load(paths["labels"],map_location="cpu",weights_only=True).long().reshape(-1)
    assert len(xc)==len(labels)==50000 and len(yc)==len(pc)==10
    results=[];diffs=[];allpred={};reports=[]
    for seed in a.seeds:
        print("SEED",seed,flush=True)
        ix,iy=disjoint_split(n,Randomness(seed),8000)
        tx,ty=rows(paths["xt"],ix),rows(paths["yt"],iy)
        # Preserve EXACT original centering pool, including excluded 1000 IDs per side.
        ax,ay=ix[:1000],iy[:1000];excluded=set(ax.tolist())|set(ay.tolist())
        pool=torch.tensor([i for i in ix.tolist()+iy.tolist() if i not in excluded][:8000])
        assert len(pool)==8000 and not set(ax.tolist())&set(ay.tolist())
        px,py=pca_fit(tx,0,seed),pca_fit(ty,0,seed)
        pp=pca_fit(rows(paths["pt"],pool),0,seed)
        pv=pp(rows(paths["pt"],torch.cat([ax,ay])))
        b=500;pa,pb=pv[:b],pv[1000:1000+b]
        ex,ey=px(tx[:b]),py(ty[:b])
        ids=torch.cat([ax[:b],ay[:b]])
        dx,dy=px(rows(paths["xt"],ids)),py(rows(paths["yt"],ids))
        dp=pp(rows(paths["pt"],ids))
        pred={}
        def emit(name,model,prompts,visual_pairs,text_pairs,endpoint_pairs,reg):
            metrics,z=classify(model,xc,prompts,labels,seed)
            row=dict(seed=seed,method=name,visual_aux_pairs=visual_pairs,text_aux_pairs=text_pairs,
                     direct_endpoint_pairs=endpoint_pairs,reg=reg,**metrics)
            results.append(row);pred[name]=z.numpy();allpred[f"{seed}|{name}"]=z.numpy()
            print(row,flush=True);csvwrite(a.out/"metrics.csv",results)
        for method,reg in [("ridge",1.),("orthogonal",0.)]:
            A=mapfit(ex,pa,method,reg);B=mapfit(ey,pb,method,reg)
            emit("bridge_"+method,Common(px,py,A,B),yc,500,500,0,reg)
            emit("direct_mpnet_500_"+method,Common(px,pp,A,torch.eye(A.shape[1])),pc,500,0,0,reg)
            D=mapfit(dx,dp,method,reg)
            emit("direct_mpnet_1000_"+method,Common(px,pp,D,torch.eye(D.shape[1])),pc,1000,0,0,reg)
        for method,reg in [("orthogonal",0.),("ridge",.1)]:
            D=mapfit(dx,dy,method,reg)
            emit("direct_qwen_"+method,Common(px,py,D,torch.eye(D.shape[1])),yc,0,0,1000,reg)
        # Frozen shuffled auxiliary control; same training rows and regularization.
        A=mapfit(ex,pa.roll(1,0),"ridge",1.)
        B=mapfit(ey,pb,"ridge",1.)
        emit("wrong_bridge_ridge",Common(px,py,A,B),yc,500,500,0,1.)
        yy=labels.numpy();ref=(pred["bridge_ridge"]==yy).astype(np.int8)
        for name,z in pred.items():
            delta=ref-(z==yy).astype(np.int8)
            counts=np.bincount(delta+1,minlength=3)/len(delta)
            boot=np.random.default_rng(seed).multinomial(len(delta),counts,size=10000)
            q=(boot[:,2]-boot[:,0])/len(delta)*100
            diffs.append(dict(seed=seed,comparison=name,bridge_minus_comparison_pp=100*float(delta.mean()),
                              ci_low=float(np.quantile(q,.025)),ci_high=float(np.quantile(q,.975))))
        csvwrite(a.out/"paired_differences.csv",diffs)
        if seed==DISCOVERY:
            for name,expected in EXPECTED.items():
                actual=float((pred[name]==yy).mean())
                reports.append(dict(method=name,expected=expected,actual=actual,delta_pp=100*(actual-expected),
                                    within_0_05pp=abs(actual-expected)<=.0005))
            atomic_json(a.out/"discovery_reproduction.json",reports)
        np.savez_compressed(a.out/"predictions.npz",labels=yy,**allpred)
        del tx,ty,px,py,pp,pv,ex,ey,dx,dy,dp
    summary=[]
    for group in ("all_seeds","new_seeds_only"):
        chosen=[r for r in results if group=="all_seeds" or r["seed"]!=DISCOVERY]
        for name in sorted({r["method"] for r in chosen}):
            vals=np.array([100*r["CIFAR-10_top1"] for r in chosen if r["method"]==name])
            summary.append(dict(group=group,method=name,n_seeds=len(vals),mean_top1_pct=float(vals.mean()),
                                std_top1_pp=float(vals.std(ddof=1)) if len(vals)>1 else None,
                                min_top1_pct=float(vals.min()),max_top1_pct=float(vals.max())))
    csvwrite(a.out/"summary.csv",summary)
    paired=[]
    for group in ("all_seeds","new_seeds_only"):
        for name in sorted({r["comparison"] for r in diffs}):
            vals=np.array([r["bridge_minus_comparison_pp"] for r in diffs if r["comparison"]==name and (group=="all_seeds" or r["seed"]!=DISCOVERY)])
            if len(vals)==0:continue
            m=float(vals.mean());sd=float(vals.std(ddof=1)) if len(vals)>1 else None
            hw=float(t.ppf(.975,len(vals)-1)*sd/np.sqrt(len(vals))) if len(vals)>1 else None
            paired.append(dict(group=group,comparison=name,n_seeds=len(vals),mean_delta_pp=m,sd_delta_pp=sd,
                              wins=int((vals>0).sum()),ci_low=m-hw if hw is not None else None,
                              ci_high=m+hw if hw is not None else None))
    csvwrite(a.out/"seed_level_differences.csv",paired)
    (a.out/"COMPLETE").touch();print("COMPLETE",flush=True)
if __name__=="__main__":main()
