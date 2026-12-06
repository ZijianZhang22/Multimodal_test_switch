#!/usr/bin/env python3
"""Geometry correction on existing Flickr8K/XM3600/FLORES caches.
Fixed hyperparameters; no target-edge calibration in zero-direct conditions.
All evaluation uses same-image or parallel-sentence diagonal relevance.
"""
from __future__ import annotations
import argparse,itertools,json,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from modal_validation import (ROOT, LANGS, load_flickr, audit, signature, digest,
    unit, polar, cov, derange, fitpca, apply_pca, save_csv, save_npz, freeze_config, hybrid)
from audio_target_retrieval import read_npz, read_json
from audio_stronger import ridge, cca, invsqrt, csls, ranks

METRICS=(1,5,10)

def orth(x,y): return polar(cov(x,y))

def whiten(x,ref,reg=.1):
    # All covariance estimates come from designated source training pools.
    return unit(x@invsqrt(cov(ref,ref),reg))

def score(x,y,A,B):
    return unit(x@A)@unit(y@B).T

def evaluate(x,y,m):
    A,B,C,D=m
    # Separate reverse map for a nonorthogonal path. No inverse-by-transpose.
    f=score(x,y,A,B); r=score(x,y,C,D)
    return np.stack([ranks(csls(f))[0],ranks(csls(r))[1]])

def common(A,B):return A,B,A,B

def direct_models(x,y):
    d=x.shape[1]; I=np.eye(d)
    yield "orthogonal",0.,common(orth(x,y),I)
    for reg in (.01,.1,1.):
        yield "ridge_directional",reg,(ridge(x,y,reg),I,I,ridge(y,x,reg))
        A,B=cca(x,y,reg)
        yield "regularized_cca",reg,common(A,B)

def bridge_models(x,v,y,w,refx,refy,refv):
    # x-v and y-w are separate observed edges; v,w share pivot coordinates.
    d=x.shape[1]; I=np.eye(d)
    A,B=orth(x,v),orth(y,w)
    yield "orthogonal",0.,common(A,B)
    for reg in (.01,.1,1.):
        a,b=ridge(x,v,reg),ridge(y,w,reg)
        yield "ridge_common",reg,common(a,b)
        yield "ridge_directional",reg,(a@ridge(w,y,reg),I,I,b@ridge(v,x,reg))
    # One common pivot metric, never independently rotate two CCA spaces.
    Hx=invsqrt(cov(refx,refx),.1); Hy=invsqrt(cov(refy,refy),.1); Hv=invsqrt(cov(refv,refv),.1)
    X,V,Y,W=unit(x@Hx),unit(v@Hv),unit(y@Hy),unit(w@Hv)
    yield "whitened_orthogonal",.1,common(Hx@orth(X,V),Hy@orth(Y,W))
    # Regularized correlation in a fixed pivot coordinate system.
    # Unlike pairwise CCA, the pivot basis is not rotated per edge.
    yield "whitened_crosscov",.1,common(Hx@cov(X,V),Hy@cov(Y,W))

def prior_ridge(x,y,prior,reg=.1,weight=.5):
    g=cov(x,x); lam=reg*max(np.trace(g)/len(g),1e-12)
    return np.linalg.solve(g+lam*np.eye(len(g)),cov(x,y)+weight*lam*prior)

def self_test():
    rng=np.random.default_rng(5)
    x=unit(rng.normal(size=(100,8))); q=polar(rng.normal(size=(8,8))); t=polar(rng.normal(size=(8,8)))
    y=x@q; v=x@t; j=np.arange(40);k=np.arange(40,80)
    for name,reg,m in bridge_models(x[j],v[j],y[k],v[k],x[:80],y[:80],v[:80]):
        rr=evaluate(x[80:],y[80:],m)
        assert rr.shape==(2,20) and np.isfinite(rr).all(),name
        if name=="orthogonal": assert (rr==1).all()
    print("Synthetic geometry checks passed",flush=True)

def load_xm(a):
    root=a.source/"xm3600"; fl=a.source/"flores"
    if not (root/"COMPLETE").exists() or not (fl/"COMPLETE").exists():
        raise RuntimeError("Need completed XM3600 and FLORES stages")
    cfg=read_json(root/"protocol.json"); fc=read_json(fl/"protocol.json")
    cache=a.cache/"xm3600"; cap=cache/"captions.zip"
    if digest(cap)!=cfg["provenance"]["caption_sha"]:raise ValueError("XM captions checksum mismatch")
    with zipfile.ZipFile(cap) as z:
        names=[n for n in z.namelist() if n.endswith("captions.jsonl")]
        if len(names)!=1:raise ValueError("XM caption archive mismatch")
        with z.open(names[0]) as f: all_ids=[str(json.loads(row)["image/key"]) for row in f if row.strip()]
    idx={v:i for i,v in enumerate(all_ids)}
    if len(idx)!=3600:raise ValueError("XM ID mismatch")
    ids={k:np.asarray(v).astype(str) for k,v in cfg["ids"].items()}
    lock=cfg["models"]; raw={}; flores={}
    for l in LANGS:
        d=read_npz(cache/(l+"_text.npz"))
        expected=signature({"caption_sha":cfg["provenance"]["caption_sha"],"ids":all_ids,"lock":lock,"lang":l,"pooling":"v1"})
        if str(d["signature"])!=expected:raise ValueError("XM text signature "+l)
        raw[l]={k:d["embedding"][[idx[i] for i in v]] for k,v in ids.items()}
        f=read_npz(a.cache/"flores"/(l+".npz"))
        if str(f["signature"])!=signature({"parquet_sha":fc["source_sha"],"lock":lock,"lang":l,"pooling":"v1"}):raise ValueError("FLORES signature "+l)
        if len(f["embedding"])!=1012:raise ValueError("FLORES length mismatch")
        flores[l]=f["embedding"]
    im=read_npz(cache/"image_bank.npz")
    if str(im["signature"])!=signature({"archive":cfg["provenance"]["image_sha"],"ids":ids["bank"].tolist(),"lock":lock}):raise ValueError("XM image signature")
    ib=im["embedding"];audit(raw,ib,ids)
    return raw,ib,ids,flores,cfg

def load_flickr_cache(a):
    for f in (a.work/"features.npz",a.work/"model_revisions.json",a.language_work/"de_features.npz",a.language_work/"fr_features.npz",ROOT/"flickr8k_mt_joint/data/flickr_mt_visual_bank.npz",a.flickr_cache/"extra1500/flickr_mt_visual_bank.npz",a.flickr_cache/"fr_bank.npz"):
        if not f.is_file():raise FileNotFoundError("Missing existing cache "+str(f))
    raw,ib,ids,prov,_,ifit=load_flickr(SimpleNamespace(work=a.work,language_work=a.language_work,dims=a.dims,cache=a.flickr_cache,device="cpu",batch=24))
    audit(raw,ib,ids)
    src=a.source/"audio"/"protocol.json"
    if src.is_file():
        cfg=read_json(src)
        if cfg["provenance"]!=prov:raise ValueError("Flickr provenance changed")
    elif getattr(a,"allow_missing_audio_protocol",False):
        print("NOTICE: historical audio protocol absent; using validated Flickr caches, ID audit and current source digests",flush=True)
    else:
        raise FileNotFoundError(src)
    d=read_npz(a.work/"features.npz")
    if not np.array_equal(d["i_test_ids"].astype(str),ids["test"]):raise ValueError("Image test ID mismatch")
    return raw,ib,ids,ifit,d["i_test"],prov

def run(a):
    fr,fi,fid,ffit,fitest,fp=load_flickr_cache(a)
    xm,xi,xid,fl,xc=load_xm(a)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    freeze_config(out,{"dims":a.dims,"seeds":a.seeds,"budgets":a.budgets,"text_budgets":a.text_budgets,
        "bootstrap":a.bootstrap,"flickr":fp,"xm_protocol_sha":digest(a.source/"xm3600/protocol.json"),
        "flores_protocol_sha":digest(a.source/"flores/protocol.json"),"script_sha":digest(Path(__file__)),
        "notes":"Fixed regularizers; no target validation, no test selection. Report entire grid. Same original seed-0 full-bank split and disjoint text PCA for language-language. Missing-image experiments use new disjoint two-leg splits, not exact legacy multipath protocol. Whiteners use designated train pools without target pair labels; FLORES never fitted."})
    rows=[]; ci=[]
    def emit(meta,targets,m,refs=None):
        res={}
        for ds,(x,y) in targets.items():
            rr=evaluate(x,y,m);res[ds]=rr
            for i,dr in enumerate((meta["left"]+"->"+meta["right"],meta["right"]+"->"+meta["left"])):
                row=dict(meta,dataset=ds,direction=dr,n_test=len(x))
                rows.append(dict(row,**{f"R@{k}":float((rr[i]<=k).mean()) for k in METRICS}))
                if refs and ds in refs:
                    for k in METRICS:
                        delta=(rr[i]<=k).astype(float)-(refs[ds][i]<=k).astype(float)
                        boot=np.random.default_rng(meta["seed"]+991).choice(delta,(a.bootstrap,len(delta))).mean(1)*100
                        ci.append(dict(row,metric=f"R@{k}",reference="orthogonal_same_protocol",delta_pp=float(100*delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
        return res
    def compare(meta,targets,models):
        base=None
        for method,reg,m in models:
            r=emit(dict(meta,method=method,reg=reg),targets,m,base)
            if base is None:base=r
    def flush():
        save_csv(out/"retrieval.csv",rows);save_csv(out/"paired_differences.csv",ci)
    for ds,raw,ib,ids,imgfit,extra in (("flickr8k",fr,fi,fid,ffit,None),("xm3600",xm,xi,xid,xi,fl)):
        for dim in a.dims:
            ip=fitpca(imgfit,dim);v=apply_pca(ip,ib)
            for seed in a.seeds:
                order=np.random.default_rng(seed+7109).permutation(len(ids["pool"]))
                half=len(order)//2; ia,ibp=order[:half],order[half:2*half]
                ix=np.random.default_rng(seed+45711).permutation(len(v))
                tx=np.random.default_rng(seed+60703).permutation(len(ids["pair"]))
                for left,right in itertools.combinations(raw,2):
                    pa=fitpca(raw[left]["pool"][ia],dim);pb=fitpca(raw[right]["pool"][ibp],dim)
                    x={k:apply_pca(pa,z) for k,z in raw[left].items()}
                    y={k:apply_pca(pb,z) for k,z in raw[right].items()}
                    targets={ds:(x["test"],y["test"])}
                    if extra is not None:targets["flores"]=(apply_pca(pa,extra[left]),apply_pca(pb,extra[right]))
                    meta=dict(train_dataset=ds,seed=seed,dim=dim,left=left,right=right,pivot="image")
                    xr=x["pool"][ia];yr=y["pool"][ibp]
                    for n in a.budgets:
                        if n>len(tx):continue
                        compare(dict(meta,condition="direct_text",pairs_per_side=0,direct_pairs=n,edge_pairs=n,shuffle=-1),targets,direct_models(x["pair"][tx[:n]],y["pair"][tx[:n]]))
                    for n in a.budgets:
                        if 2*n>len(v):continue
                        j,k=ix[:n],ix[len(v)//2:len(v)//2+n]
                        assert not np.intersect1d(j,k).size
                        za,zb,vi,vk=x["bank"][j],y["bank"][k],v[j],v[k]
                        m=dict(meta,condition="visual_disjoint",pairs_per_side=n,direct_pairs=0,edge_pairs=2*n,shuffle=-1)
                        compare(m,targets,bridge_models(za,vi,zb,vk,xr,yr,v))
                        # Wrong correspondences preserve all marginal distributions.
                        wj=vi[derange(n,seed+11000)];wk=vk[derange(n,seed+11001)]
                        compare(dict(m,condition="wrong_disjoint",shuffle=0),targets,bridge_models(za,wj,zb,wk,xr,yr,v))
                        # Explicitly distinguish n direct pairs vs 2n auxiliary edge pairs.
                        if 2*n<=len(tx):
                            compare(dict(m,condition="direct_equal_budget",pairs_per_side=0,direct_pairs=2*n),targets,direct_models(x["pair"][tx[:2*n]],y["pair"][tx[:2*n]]))
                        for p in a.text_budgets:
                            if p>len(tx):continue
                            u,t=x["pair"][tx[:p]],y["pair"][tx[:p]]
                            I=np.eye(dim);o=hybrid(x["bank"],y["bank"],v,j,k,u,t)
                            models=[("orthogonal",0.,common(o,I))]
                            for reg in (.01,.1,1.):
                                f=ridge(za,vi,reg)@ridge(vk,zb,reg)
                                r=ridge(zb,vk,reg)@ridge(vi,za,reg)
                                models.append(("ridge_prior",reg,(prior_ridge(u,t,f,reg),I,I,prior_ridge(t,u,r,reg))))
                            compare(dict(m,condition="hybrid_disjoint",direct_pairs=p,edge_pairs=2*n+p),targets,models)
                    flush()
                    print(ds,dim,seed,left,right,"complete",flush=True)
    # Missing image edge: text links use the separate pair split; pivot-image links use bank.
    for dim in a.dims:
        ip=fitpca(ffit,dim);v=apply_pca(ip,fi);it=apply_pca(ip,fitest)
        for seed in a.seeds:
            pc={l:fitpca(fr[l]["pool"],dim) for l in fr}
            z={l:{k:apply_pca(pc[l],x) for k,x in fr[l].items()} for l in fr}
            tx=np.random.default_rng(seed+60703).permutation(len(fid["pair"]))
            ix=np.random.default_rng(seed+45711).permutation(len(fid["bank"]))
            for left in fr:
                targets={"flickr8k":(z[left]["test"],it)}
                for n in a.budgets:
                    if n>min(len(tx),len(ix)):continue
                    meta=dict(train_dataset="flickr8k",seed=seed,dim=dim,left=left,right="image",
                        condition="missing_image",pairs_per_side=n,direct_pairs=0,edge_pairs=2*n,shuffle=-1)
                    for pivot in fr:
                        if pivot==left:continue
                        compare(dict(meta,pivot=pivot),targets,bridge_models(z[left]["pair"][tx[:n]],z[pivot]["pair"][tx[:n]],v[ix[:n]],z[pivot]["bank"][ix[:n]],z[left]["pool"],v,z[pivot]["pool"]))
                    # Direct supervised reference; not part of zero-target-edge experiment.
                    for m in (n,2*n):
                        if m>len(ix):continue
                        compare(dict(meta,pivot="none",condition="direct_image",pairs_per_side=0,direct_pairs=m,edge_pairs=m),targets,direct_models(z[left]["bank"][ix[:m]],v[ix[:m]]))
                flush()
                print("missing_image",dim,seed,left,"complete",flush=True)
    import pandas as pd
    df=pd.DataFrame(rows)
    groups=["train_dataset","dataset","dim","left","right","pivot","condition","method","reg","pairs_per_side","direct_pairs","edge_pairs","direction","shuffle"]
    df.groupby(groups,as_index=False)[["R@1","R@5","R@10"]].mean().to_csv(out/"summary.csv",index=False)
    (out/"COMPLETE").touch()
    print("COMPLETE geometry correction",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("/workspace/rosetta_modal_validation_d256"))
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_modal_validation_cache"))
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--out",type=Path,default=Path("/workspace/geometry_correction"))
    p.add_argument("--dims",nargs="+",type=int,default=[256])
    p.add_argument("--seeds",nargs="+",type=int,default=[0])
    p.add_argument("--budgets",nargs="+",type=int,default=[50,100,200,400,500,600,1000])
    p.add_argument("--text-budgets",nargs="+",type=int,default=[10,50])
    p.add_argument("--bootstrap",type=int,default=250)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if min(a.dims)<2 or max(a.dims)>=400 or min(a.budgets)<2 or min(a.text_budgets)<1 or a.bootstrap<1:p.error("Invalid settings")
    run(a)
if __name__=="__main__":main()
