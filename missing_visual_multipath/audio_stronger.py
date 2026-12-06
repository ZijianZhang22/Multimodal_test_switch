#!/usr/bin/env python3
"""Stronger frozen-feature audio retrieval: train-only spectral methods,
validation-selected transfer, and fully paired multi-way references.

No encoder downloads or test-based hyperparameter selection. Validation uses
200 separately held-out target pairs by default; report that supervision cost.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from audio_target_retrieval import get_data, multi_bridge, LANGS, TARGET
from modal_validation import ROOT, unit, polar, cov, digest, save_npz, save_csv, freeze_config

def invsqrt(g, reg):
    vals, vec = np.linalg.eigh((g+g.T)*.5)
    scale=max(float(np.trace(g))/len(g),1e-12)
    return (vec / np.sqrt(np.maximum(vals,0)+reg*scale)) @ vec.T

def ridge(x,y,reg):
    g=cov(x,x)
    return np.linalg.solve(g+reg*max(np.trace(g)/len(g),1e-12)*np.eye(len(g)),cov(x,y))

def cca(x,y,reg,cross=None):
    a=invsqrt(cov(x,x),reg)
    b=invsqrt(cov(y,y),reg)
    u,s,vt=np.linalg.svd(a@(cov(x,y) if cross is None else cross)@b,full_matrices=False)
    # Discard numerical null directions; use correlation-weighted shared coordinates.
    rank=max(1,min(len(x),len(s),int(np.sum(s>max(s[0]*1e-7,1e-12)))))
    wt=np.sqrt(np.maximum(s[:rank],0))
    return a@u[:,:rank]*wt,b@vt.T[:,:rank]*wt

def gpa(views, iters=10):
    z=views[0].copy()
    for _ in range(iters):
        ws=[polar(cov(x,z)) for x in views]
        z=sum(x@w for x,w in zip(views,ws))/len(views)
    return [polar(cov(x,z)) for x in views]

def gcca(views,reg=.1):
    # Regularized MAXVAR GCCA: shared scores from the sum of ridge hat matrices.
    # SVD of the concatenated whitened views avoids an n x n eigensolve.
    factors=[invsqrt(cov(x,x),reg) for x in views]
    joined=np.concatenate([x@f for x,f in zip(views,factors)],axis=1)
    u,s,_=np.linalg.svd(joined,full_matrices=False)
    rank=min(views[0].shape[1],len(s),max(1,len(u)-1))
    z=u[:,:rank]*np.sqrt(len(u))
    return [ridge(x,z,reg) for x in views]

def model(a,b):
    return (a,b)

def csls(s):
    k=min(10,*s.shape)
    r=np.partition(s,-k,axis=1)[:,-k:].mean(1)
    c=np.partition(s,-k,axis=0)[-k:,:].mean(0)
    return 2*s-r[:,None]-c[None,:]

def scores(x,y,m):
    a,b=m
    return unit(x@a)@unit(y@b).T

def ranks(s):
    # Stable tie-breaking, same-image diagonal relevance, both directions.
    diag=s.diagonal()
    ids=np.arange(len(diag))
    tie=ids[None,:]<ids[:,None]
    return np.stack([1+((s>diag[:,None])|((s==diag[:,None])&tie)).sum(1),
                     1+((s.T>diag[:,None])|((s.T==diag[:,None])&tie)).sum(1)])

def measures(r):
    return {f"R@{k}":float((r<=k).mean()) for k in (1,5,10)}

def val_score(r):
    # Predeclared equal average over directions, emphasizing R@1 and R@10.
    return float(.5*(r<=1).mean()+.5*(r<=10).mean())

def candidate(name,d,reg,m,extra=None):
    return dict(name=name,dim=d,reg=reg,m=m,extra=extra or {})

def direct_models(x,y,d):
    I=np.eye(d)
    yield candidate("orthogonal",d,0,model(polar(cov(x,y)),I))
    for reg in (.01,.1,1.):
        yield candidate("ridge_forward",d,reg,model(ridge(x,y,reg),I))
        yield candidate("ridge_reverse",d,reg,model(I,ridge(y,x,reg)))
        yield candidate("regularized_cca",d,reg,cca(x,y,reg))

def bridge_models(bank,source,order,n,aux,d):
    x,y=bank[source][order[:n]],bank[TARGET][order[:n]]
    c=cov(x,y); I=np.eye(d)
    scale=max(np.linalg.norm(c,"fro")/np.sqrt(d),1e-12)
    others=tuple(l for l in LANGS if l!=source)
    pivots=others+(("image",) if source!="image" else ())
    groups=[(v,) for v in pivots]+[pivots]
    for group in dict.fromkeys(groups):
        if aux<4*len(group): continue
        w=multi_bridge(bank,source,group,order[n:n+aux])
        # A candidate may choose no transfer via the separate direct-only pool.
        for weight in (.1,.5,2.):
            extra={"pivots":list(group),"weight":weight}
            yield candidate("orthogonal_transfer",d,weight,model(polar(c+weight*scale*w),I),extra)
            # Ridge towards a bridge rather than towards zero.
            reg=.1
            g=cov(x,x); lam=reg*max(np.trace(g)/d,1e-12)
            wr=np.linalg.solve(g+lam*np.eye(d),c+weight*lam*w)
            yield candidate("ridge_prior_transfer",d,reg,model(wr,I),extra)
            yield candidate("cca_prior_transfer",d,.1,cca(x,y,.1,c+weight*scale*w),extra)

def select(candidates,bank,source,val,rows,meta):
    best=None; score=-1.
    for item in candidates:
        bk=bank[item["dim"]]
        r=ranks(csls(scores(bk[source][val],bk[TARGET][val],item["m"])))
        q=val_score(r)
        rows.append(dict(meta,method=item["name"],dim=item["dim"],reg=item["reg"],
                         hyper=json.dumps(item["extra"],sort_keys=True),score=q,**measures(r)))
        if q>score:
            best=item; score=q
    if best is None: raise RuntimeError("Empty candidate set")
    best=dict(best); best["val_score"]=score
    return best

def self_test():
    rng=np.random.default_rng(12)
    x=unit(rng.normal(size=(150,12))); q=polar(rng.normal(size=(12,12))); y=x@q
    for item in direct_models(x[:80],y[:80],12):
        r=ranks(csls(scores(x[80:],y[80:],item["m"])))
        assert np.isfinite(r).all()
        assert (r==1).mean()>.95, item["name"]
    ws=gpa([x,y,x@q.T]); assert (ranks(csls(scores(x,y,(ws[0],ws[1]))))==1).all()
    ws=gcca([x,y,x@q.T]); assert (ranks(csls(scores(x,y,(ws[0],ws[1]))))==1).all()
    print("Synthetic direct, GPA and GCCA tests passed",flush=True)

def run(a):
    raw,test_raw,bid,tid,p,old=get_data(a)
    if max(a.dims)>old["dim"]: raise ValueError("Frozen PCA only has "+str(old["dim"])+" dimensions")
    out=a.out or a.root/"audio_stronger"
    out.mkdir(parents=True,exist_ok=True)
    maps=out/"maps";maps.mkdir(exist_ok=True)
    freeze_config(out,{"dims":a.dims,"budgets":a.budgets,"seeds":a.seeds,"val_pairs":a.val_pairs,
        "aux_pairs":a.aux_pairs,"bootstrap":a.bootstrap,"source_pca_sha":digest(a.root/"audio/pca.npz"),
        "source_protocol_sha":digest(a.root/"audio/protocol.json"),"script_sha":digest(Path(__file__)),
        "notes":"Frozen source PCA includes unlabeled training-bank data including validation IDs. No test fit. All adaptive choices use labeled validation pairs held out from supervised mapping fit. Report validation supervision separately. Full GPA/GCCA use complete matched views (spanning-tree edge-equivalent n*(views-1), not equal target-edge budget)."})
    # Undo no PCA: use nested prefixes of the original PCA then renormalize.
    banks={d:{l:unit(v[:,:d]) for l,v in raw.items()} for d in a.dims}
    tests={d:{l:unit(v[:,:d]) for l,v in test_raw.items()} for d in a.dims}
    rows=[]; val_rows=[]; ci=[]; splits=[]
    for seed in a.seeds:
        rng=np.random.default_rng(seed+55271)
        order=rng.permutation(len(bid)); val=order[-a.val_pairs:]; train=order[:-a.val_pairs]
        if max(a.budgets)+a.aux_pairs>len(train): raise ValueError("Not enough train bank IDs")
        assert not np.intersect1d(val,train).size
        splits.append({"seed":seed,"train_ids":json.dumps(bid[train].tolist()),
            "val_ids":json.dumps(bid[val].tolist()),"test_ids":json.dumps(tid.tolist())})
        for source in (*LANGS,"image"):
            for n in a.budgets:
                meta=dict(seed=seed,source=source,direct_pairs=n,val_target_pairs=a.val_pairs)
                # All direct candidates have n fit pairs. No auxiliary data.
                direct_pool=[]
                for d in a.dims:
                    bk=banks[d]
                    direct_pool.extend(direct_models(bk[source][train[:n]],bk[TARGET][train[:n]],d))
                base=select(direct_pool,banks_for_selection(banks),source,val,val_rows,dict(meta,design="direct"))
                # evaluate the old 256D orthogonal on exactly the same fit IDs.
                d0=max(a.dims)
                ref=next(i for i in direct_pool if i["dim"]==d0 and i["name"]=="orthogonal")
                chosen=[("orthogonal_reference",ref,n,0),("direct_selected",base,n,0)]
                # Fixed direct budget and extra disjoint supervision; compare to
                # same-direct baseline and all-direct equal-total-budget baseline.
                aux_pool=[]
                for d in a.dims:
                    aux_pool.extend(bridge_models(banks[d],source,train,n,a.aux_pairs,d))
                aux=select(aux_pool,banks_for_selection(banks),source,val,val_rows,dict(meta,design="fixed_direct_transfer"))
                chosen.append(("fixed_direct_hybrid",aux,n,a.aux_pairs))
                # Explicit fallback to direct based exclusively on val.
                adaptive=aux if aux["val_score"]>base["val_score"] else base
                chosen.append(("adaptive_fixed_direct",adaptive,n,a.aux_pairs if adaptive is aux else 0))
                total=n+a.aux_pairs
                extra_pool=[]
                for d in a.dims:
                    bk=banks[d]
                    extra_pool.extend(direct_models(bk[source][train[:total]],bk[TARGET][train[:total]],d))
                extra=select(extra_pool,banks_for_selection(banks),source,val,val_rows,dict(meta,design="equal_total_direct"))
                chosen.append(("direct_equal_total",extra,total,0))
                # Equal total budget n: half direct, half auxiliary.
                half=n//2
                eq_pool=[]
                for d in a.dims: eq_pool.extend(bridge_models(banks[d],source,train,half,n-half,d))
                if eq_pool:
                    eq=select(eq_pool,banks_for_selection(banks),source,val,val_rows,dict(meta,design="equal_budget_transfer"))
                    chosen.append(("equal_budget_hybrid",eq,half,n-half))
                # Complete matched multi-view reference; more paired edges.
                complete=[]
                for d in a.dims:
                    bk=banks[d]; names=[source,TARGET]+[l for l in (*LANGS,"image") if l!=source]
                    views=[bk[l][train[:n]] for l in names]
                    for label,fun in (("GPA_full",gpa),("GCCA_full",gcca)):
                        ws=fun(views)
                        complete.append(candidate(label,d,0,model(ws[0],ws[1])))
                for label in ("GPA_full","GCCA_full"):
                    best=select([i for i in complete if i["name"]==label],banks_for_selection(banks),source,val,val_rows,dict(meta,design=label))
                    chosen.append((label,best,n,3*n))
                results={}
                for label,item,direct,aux_n in chosen:
                    d=item["dim"]; bk=banks[d]; te=tests[d]
                    A,B=item["m"]
                    mr=ranks(csls(scores(te[source],te[TARGET],(A,B))))
                    results[label]=mr
                    # Train seen and unseen queries ranked against SAME full train-fit gallery.
                    # Exclude validation rows from this gallery entirely.
                    fit_r=ranks(csls(scores(bk[source][train],bk[TARGET][train],(A,B))))
                    used=direct+aux_n if label not in ("GPA_full","GCCA_full") else direct
                    if label in ("GPA_full","GCCA_full"): used=direct
                    split_r={"test":mr,"fit_direct_queries":fit_r[:,:direct],
                        "fit_unused_queries":fit_r[:,used:],
                        "validation":ranks(csls(scores(bk[source][val],bk[TARGET][val],(A,B))))}
                    rowmeta=dict(meta,condition=label,method=item["name"],dim=d,reg=item["reg"],
                        hyper=json.dumps(item["extra"],sort_keys=True),fit_direct_pairs=direct,
                        fit_aux_edge_pairs=aux_n,fit_edge_pairs=direct+aux_n,val_score=item.get("val_score",""))
                    for split,rr in split_r.items():
                        if not rr.shape[1]: continue
                        for k,dr in enumerate((source+"-speech","speech-"+source)):
                            rows.append(dict(rowmeta,split=split,direction=dr,n_queries=rr.shape[1],
                                n_gallery=len(tid) if split=="test" else (len(val) if split=="validation" else len(train)),
                                **measures(rr[k])))
                    save_npz(maps/f"{seed}_{source}_{n}_{label}.npz",A=A,B=B,dim=np.asarray(d))
                    print(seed,source,n,label,item["name"],"dim",d,"test",measures(mr),flush=True)
                for label,ref_label in (("direct_selected","orthogonal_reference"),
                  ("fixed_direct_hybrid","direct_selected"),("adaptive_fixed_direct","direct_selected"),
                  ("fixed_direct_hybrid","direct_equal_total"),("equal_budget_hybrid","direct_selected")):
                    if label not in results: continue
                    r,rr=results[label],results[ref_label]
                    for i,dr in enumerate((source+"-speech","speech-"+source)):
                        for k in (1,5,10):
                            delta=(r[i]<=k).astype(float)-(rr[i]<=k).astype(float)
                            boot=np.random.default_rng(seed+991).choice(delta,(a.bootstrap,len(delta))).mean(1)*100
                            ci.append(dict(meta,condition=label,reference=ref_label,direction=dr,metric=f"R@{k}",
                                delta_pp=float(delta.mean()*100),ci_low=float(np.quantile(boot,.025)),
                                ci_high=float(np.quantile(boot,.975))))
                save_csv(out/"retrieval.csv",rows);save_csv(out/"validation_grid.csv",val_rows)
                save_csv(out/"paired_differences.csv",ci);save_csv(out/"splits.csv",splits)
    (out/"COMPLETE").touch()
    print("COMPLETE audio_stronger",flush=True)

# Adapt selection to dimension-specific features without copying all arrays.
def banks_for_selection(banks):
    return banks

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/rosetta_modal_validation_d256"))
    p.add_argument("--out",type=Path)
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_modal_validation_cache"))
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--dims",type=int,nargs="+",default=[32,64,128,256])
    p.add_argument("--budgets",type=int,nargs="+",default=[10,50,100,200,500,1000])
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--val-pairs",type=int,default=200)
    p.add_argument("--aux-pairs",type=int,default=400)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    self_test()
    if a.self_test:return
    if min(a.budgets)<10 or min(a.dims)<2 or a.val_pairs<20 or a.aux_pairs<12 or a.bootstrap<1:
        p.error("Invalid experiment parameters")
    run(a)

if __name__=="__main__":main()
