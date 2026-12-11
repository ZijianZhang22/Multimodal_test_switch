#!/usr/bin/env python3
"""OEAA on the original CLIP CIFAR-10 missing-image-edge classification protocol.
The observed-edge selector is identical to run_pivot_fusion.py. CIFAR labels
are used only for final evaluation and the explicitly retrospective oracle.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]=os.environ.get("OEAA_THREADS","4")
import argparse,itertools,shutil,csv,json,hashlib
from pathlib import Path
import numpy as np
from run_pivot_fusion import make_edge,fit,METHODS

def select_geometry(x,pivot,seed):
    maps,rel,selected=make_edge(x,pivot,np.arange(len(x)),seed)
    for m in METHODS:
        if m not in maps:maps[m]=fit(x,pivot,m)
    return maps,selected,rel

def self_test():
    rng=np.random.default_rng(4)
    x=rng.normal(size=(100,8))
    q=np.linalg.qr(rng.normal(size=(8,8)))[0]
    maps,selected,rel=select_geometry(x,x@q,0)
    assert selected in METHODS and set(maps)==set(METHODS)
    np.testing.assert_allclose(maps["orth"],q,atol=1e-8)
    print("Synthetic geometry selector passed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--pairs",type=int,default=1000)
    p.add_argument("--device",default="cuda")
    p.add_argument("--out",type=Path,default=Path("/workspace/oeaa_classification"))
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--clip-source",type=Path,default=Path("/workspace/bridge_downstream"))
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if a.pairs<20:p.error("Need at least 20 observed pairs per edge")
    import pandas as pd
    import torch
    from bridge_downstream import ROOT,data,classification,read_npz,apply_pca,class_scores
    torch.set_num_threads(int(os.environ.get("OEAA_THREADS","4")))
    a.work=ROOT/"visual_anchor/real_work_clip_native"
    a.language_work=ROOT/"multilingual_rosetta/work"
    out=a.out/f"seed_{a.seed}"
    a.out=out/"features"
    a.dim=256;a.dims=[256];a.epochs=8;a.prefix=10
    a.decoder="openai-community/gpt2";a.cifar_n=1000;a.generation_n=300
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=dict(seed=a.seed,pairs=a.pairs,dim=a.dim,cifar_n=a.cifar_n,
        geometry_candidates=list(METHODS),selector="observed-edge 20% holdout, chance-corrected bidirectional CSLS MRR, refit all pairs",
        target_labels="evaluation only; oracle explicitly retrospective",script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        selector_sha=hashlib.sha256(Path(__file__).with_name("run_pivot_fusion.py").read_bytes()).hexdigest())
    proto=out/"protocol.json"
    if proto.exists() and json.loads(proto.read_text())!=cfg:raise ValueError("Protocol changed: use a new --out")
    proto.write_text(json.dumps(cfg,indent=2))
    (out/"COMPLETE").unlink(missing_ok=True)
    bundle=data(a)
    raw,z,pc,ip,v,eb,ef,et,fitids,ids,j,k,d=bundle
    old=a.clip_source/"classification_features.npz"
    cache=a.out/"classification_features.npz"
    if old.is_file() and a.seed==0 and not cache.exists():
        shutil.copy2(old,cache)
    if not (a.out/"CLASSIFICATION_COMPLETE").exists() or not cache.exists():
        classification(a,bundle)
    q=read_npz(cache)
    xt=apply_pca(ip,q["image"])
    prompts={l:apply_pca(pc[l],q[l]) for l in z}
    tx=np.random.default_rng(a.seed+60703).permutation(len(ids["pair"]))
    n=min(a.pairs,len(tx));t=tx[:n]
    if n!=a.pairs:raise ValueError("Insufficient text pair IDs")
    if set(np.asarray(ids["pair"])[t]) & set(np.asarray(ids["bank"])[k[:n]]):
        raise ValueError("Observed edge overlap")
    rows=[];selection=[];gridrows=[];predictions={}
    labels=q["labels"]
    def evaluate(A,B,lang):
        scores=class_scores(xt@A,prompts[lang]@B)
        pred=scores.argmax(1)
        return float((pred==labels).mean()),pred
    fixed=("orth","ridge_1")
    for lang in z:
        for pivot in z:
            if lang==pivot:continue
            xv,pv=v[k[:n]],z[pivot]["bank"][k[:n]]
            xl,pl=z[lang]["pair"][t],z[pivot]["pair"][t]
            # Freeze adaptive choices before any target classification evaluation.
            V,vm,vr=select_geometry(xv,pv,a.seed+11)
            T,tm,tr=select_geometry(xl,pl,a.seed+29)
            meta=dict(seed=a.seed,language=lang,pivot=pivot)
            selection.append(dict(meta,visual_map=vm,text_map=tm,
                **{"visual_"+m:s for m,s in vr.items()},
                **{"text_"+m:s for m,s in tr.items()}))
            grid={}
            for m1,m2 in itertools.product(METHODS,repeat=2):
                acc,pred=evaluate(V[m1],T[m2],lang)
                grid[m1,m2]=(acc,pred)
                gridrows.append(dict(meta,visual_map=m1,text_map=m2,accuracy=acc,selected=(m1,m2)==(vm,tm)))
                predictions[f"{lang}_{pivot}_grid_{m1}__{m2}"]=pred
            oracle=max(grid,key=lambda key:grid[key][0])
            candidates={f"{m1}__{m2}":(m1,m2) for m1,m2 in itertools.product(fixed,repeat=2)}
            candidates.update(OEAA=(vm,tm),ORACLE=oracle)
            for method,(m1,m2) in candidates.items():
                acc,pred=grid[m1,m2]
                key=f"{lang}_{pivot}_{method}"
                predictions[key]=pred
                rows.append(dict(meta,method=method,visual_map=m1,text_map=m2,total_pairs=2*n,target_pairs=0,accuracy=acc,oracle=method=="ORACLE"))
                print(key,round(acc*100,2),flush=True)
            # Explicit matched-budget direct supervision is a separate reference.
            for count,ix in [(n,j[:n]),(2*n,np.r_[j[:n],k[:n]])]:
                for m in fixed:
                    D=fit(z[lang]["bank"][ix],v[ix],m)
                    pred=class_scores(xt,prompts[lang]@D).argmax(1)
                    method=f"DIRECT_{m}_{'n' if count==n else '2n'}"
                    predictions[f"{lang}_{pivot}_{method}"]=pred
                    rows.append(dict(meta,method=method,visual_map=m,text_map="none",total_pairs=count,target_pairs=count,accuracy=float((pred==labels).mean()),oracle=False))
    df=pd.DataFrame(rows);df.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(selection).to_csv(out/"geometry_selection.csv",index=False)
    pd.DataFrame(gridrows).to_csv(out/"grid.csv",index=False)
    np.savez_compressed(out/"predictions.npz",labels=labels,indices=q["indices"],**predictions)
    summary=df.groupby("method")["accuracy"].agg(["mean","std","count"])
    summary[["mean","std"]]*=100
    summary.to_csv(out/"summary.csv")
    print(summary,flush=True)
    # Verify the original fixed methods reproduce the unchanged replay.
    original=pd.read_csv(a.out/"classification_metrics.csv")
    original=original[original.condition=="missing_image"]
    checks=[]
    for method,old_method in [("orth__orth","orthogonal"),("ridge_1__ridge_1","ridge_common")]:
        left=df[df.method==method]
        right=original[original.method==old_method]
        joined=left.merge(right,on=["language","pivot"],suffixes=("_new","_old"))
        if len(joined)!=len(left):raise ValueError("Original classification paths differ")
        for _,r in joined.iterrows():
            checks.append(dict(language=r.language,pivot=r.pivot,method=method,old_accuracy=r.accuracy_old,new_accuracy=r.accuracy_new,delta_pp=100*(r.accuracy_new-r.accuracy_old)))
    pd.DataFrame(checks).to_csv(out/"reproduction.csv",index=False)
    # Per-path paired bootstrap intervals. Same test scenes across paths.
    diffs=[]
    for (lang,pivot),g in df.groupby(["language","pivot"]):
        ref=predictions[f"{lang}_{pivot}_OEAA"]==labels
        for method in g.method:
            if method=="OEAA":continue
            delta=ref.astype(int)-(predictions[f"{lang}_{pivot}_{method}"]==labels).astype(int)
            prob=np.bincount(delta+1,minlength=3)/len(delta)
            b=np.random.default_rng(a.seed+901).multinomial(len(delta),prob,size=5000)
            boot=100*(b[:,2]-b[:,0])/len(delta)
            diffs.append(dict(language=lang,pivot=pivot,comparison=method,delta_pp=float(100*delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    pd.DataFrame(diffs).to_csv(out/"paired_differences.csv",index=False)
    (out/"COMPLETE").touch()
    print("COMPLETE OEAA CIFAR",flush=True)

if __name__=="__main__":main()
