#!/usr/bin/env python3
"""Frozen modality-constrained OEAA: multi-seed, nested pair budgets.
Default evaluation excludes the 1,000 CIFAR-10 discovery images (seed 0).
Observed-edge CSLS MRR selector is unchanged; visual map fixed to orthogonal
for MC_OEAA. No target labels are used for selection. Oracle is retrospective.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","PIVOT_THREADS"):
    os.environ[key]=os.environ.get("OEAA_THREADS","4")
import argparse,itertools,json,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from run_oeaa_cifar import select_geometry,self_test
from run_pivot_fusion import METHODS,fit

def write_csv(path,rows):
    import pandas as pd
    tmp=path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("/workspace/oeaa_constrained_v2"))
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2,3,4])
    p.add_argument("--budgets",nargs="+",type=int,default=[100,300,500,1000])
    p.add_argument("--eval-set",choices=["heldout","discovery","all"],default="heldout")
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if min(a.budgets)<20 or min(a.seeds)<0 or a.batch<1 or len(set(a.seeds))!=len(a.seeds) or len(set(a.budgets))!=len(a.budgets):
        p.error("Invalid or duplicate seeds/budgets")
    import pandas as pd
    import torch
    from bridge_downstream import ROOT,data,classification,read_npz,apply_pca,class_scores
    torch.set_num_threads(int(os.environ.get("OEAA_THREADS","4")))
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=dict(seeds=a.seeds,budgets=a.budgets,eval_set=a.eval_set,dim=256,
        visual_rule="orth",text_rule="original OEAA CSLS MRR",discovery_seed=0,
        discovery_n=1000,test_n=10000,source="Flickr8K frozen CLIP protocol",
        candidates=list(METHODS),hashes={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
        for f in [Path(__file__).name,"run_oeaa_cifar.py","run_pivot_fusion.py","bridge_downstream.py"]})
    proto=a.out/"protocol.json"
    if proto.exists() and json.loads(proto.read_text())!=cfg:raise ValueError("Protocol changed; choose a different --out")
    proto.write_text(json.dumps(cfg,indent=2))
    (a.out/"COMPLETE").unlink(missing_ok=True)
    # Preprocessing is identical across seeds/budgets in bridge_downstream.data:
    # PCA fits fixed feature pools. Only bank/pair permutations change.
    # Feature cache shared across every condition within this run.
    feature_dir=a.out/"features_full"
    feature_dir.mkdir(exist_ok=True)
    prep=SimpleNamespace(work=ROOT/"visual_anchor/real_work_clip_native",
        language_work=ROOT/"multilingual_rosetta/work",flickr_cache=a.flickr_cache,
        out=feature_dir,seed=0,pairs=max(a.budgets),dim=256,dims=[256],
        batch=a.batch,device=a.device,epochs=8,prefix=10,
        decoder="openai-community/gpt2",cifar_n=10000,generation_n=300)
    bundle=data(prep)
    raw,z,pc,ip,v,eb,ef,et,fitids,ids,_,_,d=bundle
    if max(a.budgets)>len(ids["pair"]) or max(a.budgets)>len(v)//2:
        raise ValueError("Budget exceeds disjoint observed pools")
    # Always call classification: validates raw feature signature on reuse.
    # Its original fixed-baseline metrics are ancillary, not used for selection.
    classification(prep,bundle)
    q=read_npz(feature_dir/"classification_features.npz")
    indices=np.asarray(q["indices"]);assert np.array_equal(indices,np.arange(10000))
    discovery=np.random.default_rng(784).choice(10000,1000,replace=False)
    is_discovery=np.isin(indices,discovery)
    mask={"heldout":~is_discovery,"discovery":is_discovery,"all":np.ones(len(indices),dtype=bool)}[a.eval_set]
    assert int(mask.sum())=={"heldout":9000,"discovery":1000,"all":10000}[a.eval_set]
    xt=apply_pca(ip,q["image"][mask])
    prompts={l:apply_pca(pc[l],q[l]) for l in z}
    labels=q["labels"][mask]
    metrics=[];decisions=[];gridrows=[];predictions={}
    fixed=("orth","ridge_1")
    for seed in a.seeds:
        order=np.random.default_rng(seed+45711).permutation(len(v))
        tx=np.random.default_rng(seed+60703).permutation(len(ids["pair"]))
        for n in a.budgets:
            j,k=order[:n],order[len(order)//2:len(order)//2+n];t=tx[:n]
            assert len(j)==len(k)==len(t)==n and not np.intersect1d(j,k).size
            assert not set(np.asarray(ids["pair"])[t])&set(np.asarray(ids["bank"])[k])
            V={pivot:select_geometry(v[k],z[pivot]["bank"][k],seed+11) for pivot in z}
            for lang,pivot in itertools.permutations(z,2):
                vmaps,vm,vr=V[pivot]
                tmaps,tm,tr=select_geometry(z[lang]["pair"][t],z[pivot]["pair"][t],seed+29)
                meta=dict(seed=seed,budget=n,language=lang,pivot=pivot,eval_set=a.eval_set,n_test=len(labels))
                decisions.append(dict(meta,visual_map=vm,text_map=tm,constrained_visual_map="orth",
                    **{"visual_"+m:s for m,s in vr.items()},**{"text_"+m:s for m,s in tr.items()}))
                candidates={f"{m1}__{m2}":(m1,m2) for m1,m2 in itertools.product(fixed,repeat=2)}
                candidates.update(OEAA=(vm,tm),MC_OEAA=("orth",tm))
                grid={}
                for m1,m2 in itertools.product(METHODS,repeat=2):
                    pred=class_scores(xt@vmaps[m1],prompts[lang]@tmaps[m2]).argmax(1)
                    acc=float((pred==labels).mean())
                    grid[m1,m2]=(acc,pred)
                    gridrows.append(dict(meta,visual_map=m1,text_map=m2,accuracy=acc))
                candidates["ORACLE"]=max(grid,key=lambda key:grid[key][0])
                def emit(name,m1,m2,acc,pred,total,target):
                    metrics.append(dict(meta,method=name,visual_map=m1,text_map=m2,
                        accuracy=acc,total_pairs=total,target_pairs=target,oracle=name=="ORACLE"))
                    predictions[f"{seed}|{n}|{lang}|{pivot}|{name}"]=pred.astype(np.int16)
                for name,(m1,m2) in candidates.items():
                    acc,pred=grid[m1,m2];emit(name,m1,m2,acc,pred,2*n,0)
                for count,ix in [(n,j),(2*n,np.r_[j,k])]:
                    for m in fixed:
                        D=fit(z[lang]["bank"][ix],v[ix],m)
                        pred=class_scores(xt,prompts[lang]@D).argmax(1)
                        emit(f"DIRECT_{m}_{'n' if count==n else '2n'}",m,"none",
                            float((pred==labels).mean()),pred,count,count)
            write_csv(a.out/"metrics.csv",metrics)
            write_csv(a.out/"geometry_selection.csv",decisions)
            write_csv(a.out/"grid.csv",gridrows)
            df=pd.DataFrame(metrics)
            # Aggregate within seed first: six paths share the same test images.
            sm=df.groupby(["seed","budget","method"],as_index=False).accuracy.mean()
            sm["accuracy_pct"]=100*sm.pop("accuracy")
            sm.to_csv(a.out/"per_seed.csv",index=False)
            sm.groupby(["budget","method"]).accuracy_pct.agg(["mean","std","count"]).to_csv(a.out/"summary.csv")
            wide=sm.pivot(index=["seed","budget"],columns="method",values="accuracy_pct")
            diffs=[]
            for ref in ["OEAA","orth__orth","orth__ridge_1","ridge_1__orth","ridge_1__ridge_1","ORACLE"]:
                for (s,b),delta in (wide.MC_OEAA-wide[ref]).items():
                    diffs.append(dict(seed=s,budget=b,comparison=ref,delta_pp=delta))
            write_csv(a.out/"paired_seed_deltas.csv",diffs)
            dd=pd.DataFrame(diffs)
            dd.groupby(["budget","comparison"]).delta_pp.agg(["mean","std","count"]).to_csv(a.out/"delta_summary.csv")
            tmp=a.out/"predictions.partial.npz"
            np.savez_compressed(tmp,labels=labels,indices=indices[mask],**predictions)
            tmp.replace(a.out/"predictions.npz")
            print("COMPLETE condition",seed,n,flush=True)
    (a.out/"COMPLETE").touch()
    print(pd.read_csv(a.out/"summary.csv").to_string(index=False),flush=True)
    print("COMPLETE MC OEAA",flush=True)

if __name__=="__main__":main()
