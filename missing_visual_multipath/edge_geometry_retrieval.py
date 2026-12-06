#!/usr/bin/env python3
"""Edge-specific geometry in existing multilingual retrieval caches.
Frozen 2x2 orth/ridge(reg=1); no target-edge tuning. Observed-edge diagnostic
pairs are additional reserved supervision, not used in any fitted map.
"""
import argparse,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from geometry_correction import (ROOT,load_flickr_cache,load_xm,fitpca,apply_pca,
    unit,orth,ridge,evaluate,common,freeze_config,digest,save_csv)

def models(x,p,y,q):
    return {("orth","orth"):common(orth(x,p),orth(y,q)),
            ("orth","ridge"):common(orth(x,p),ridge(y,q,1.)),
            ("ridge","orth"):common(ridge(x,p,1.),orth(y,q)),
            ("ridge","ridge"):common(ridge(x,p,1.),ridge(y,q,1.))}
def edge_r1(x,p,W):
    s=unit(x@W)@unit(p).T
    return float(np.mean(s.argmax(1)==np.arange(len(x))))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=Path("/workspace/rosetta_modal_validation_d256"))
    ap.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_modal_validation_cache"))
    ap.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    ap.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    ap.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    ap.add_argument("--out",type=Path,default=Path("/workspace/edge_geometry_retrieval"))
    ap.add_argument("--dims",type=int,nargs="+",default=[256])
    ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2,3,4])
    ap.add_argument("--budgets",type=int,nargs="+",default=[100,400])
    ap.add_argument("--heldout",type=int,default=100)
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    g=np.random.default_rng(9);x=unit(g.normal(size=(100,8)));p=unit(g.normal(size=(100,8)))
    for key,m in models(x[:40],p[:40],x[40:80],p[40:80]).items():
        assert evaluate(x[80:],x[80:],m).shape==(2,20),key
    if a.self_test:print("synthetic smoke passed");return
    assert min(a.budgets)>1 and a.heldout>1
    a.allow_missing_audio_protocol=True
    audio_protocol_present=(a.source/'audio'/'protocol.json').is_file()
    fr,fi,fid,ffit,fitest,fp=load_flickr_cache(a)
    xm,xi,xid,fl,xc=load_xm(a)
    freeze_config(a.out,dict(dims=a.dims,seeds=a.seeds,budgets=a.budgets,heldout=a.heldout,reg=1.,
        flickr=fp,historical_audio_protocol_checked=audio_protocol_present,xm_protocol_sha=digest(a.source/"xm3600/protocol.json"),
        flores_protocol_sha=digest(a.source/"flores/protocol.json"),script_sha=digest(Path(__file__)),
        note="Same geometry_correction preprocessing and CSLS. Additional disjoint observed-edge validation pairs used for diagnostics only. No target-pair tuning. Evaluation reports both directions; correlation descriptive, dependent routes/seeds."))
    results=[];diagnostics=[];effects=[];skipped=[]
    def flush():
        for name,z in [("metrics",results),("edge_diagnostics",diagnostics),("effects",effects),("skipped",skipped)]:
            if z:save_csv(a.out/(name+".csv"),z)
    def case(meta,x,p,y,q,hx,hp,hy,hq,targets):
        mm=models(x,p,y,q)
        A,B,_,_=mm["orth","orth"];C,D,_,_=mm["ridge","ridge"]
        diag=dict(meta,left_orth_r1=edge_r1(hx,hp,A),right_orth_r1=edge_r1(hy,hq,B),
                  left_ridge_r1=edge_r1(hx,hp,C),right_ridge_r1=edge_r1(hy,hq,D))
        diagnostics.append(diag)
        for ds,(xt,yt) in targets.items():
            rr={key:evaluate(xt,yt,m) for key,m in mm.items()}
            for i,dr in enumerate([meta["left"]+"->"+meta["right"],meta["right"]+"->"+meta["left"]]):
                row=dict(meta,dataset=ds,direction=dr,n_test=len(xt))
                for key,r in rr.items():
                    results.append(dict(row,left_map=key[0],right_map=key[1],
                        **{f"R@{k}":float((r[i]<=k).mean()) for k in [1,5,10]}))
                for k in [1,5,10]:
                    z={key:float((r[i]<=k).mean()) for key,r in rr.items()}
                    oo,ro,orr,rrr=z["orth","orth"],z["ridge","orth"],z["orth","ridge"],z["ridge","ridge"]
                    effects.append(dict(row,metric=f"R@{k}",left_gain_pp=100*((ro-oo)+(rrr-orr))/2,
                        right_gain_pp=100*((orr-oo)+(rrr-ro))/2,interaction_pp=100*(rrr-ro-orr+oo),
                        left_gain_at_orth_pp=100*(ro-oo),right_gain_at_orth_pp=100*(orr-oo),
                        left_strength=diag["left_orth_r1"],right_strength=diag["right_orth_r1"],
                        left_edge_gain=diag["left_ridge_r1"]-diag["left_orth_r1"],
                        right_edge_gain=diag["right_ridge_r1"]-diag["right_orth_r1"]))
    h=a.heldout
    for ds,raw,im,ids,imgfit,extra in [("flickr8k",fr,fi,fid,ffit,None),("xm3600",xm,xi,xid,xi,fl)]:
        for dim in a.dims:
            ip=fitpca(imgfit,dim);v=apply_pca(ip,im)
            for seed in a.seeds:
                order=np.random.default_rng(seed+7109).permutation(len(ids["pool"]))
                half=len(order)//2;ia,ib=order[:half],order[half:2*half]
                ix=np.random.default_rng(seed+45711).permutation(len(v));mid=len(v)//2
                for left,right in itertools.combinations(raw,2):
                    pa=fitpca(raw[left]["pool"][ia],dim);pb=fitpca(raw[right]["pool"][ib],dim)
                    x={k:apply_pca(pa,z) for k,z in raw[left].items()}
                    y={k:apply_pca(pb,z) for k,z in raw[right].items()}
                    targets={ds:(x["test"],y["test"])}
                    if extra is not None:targets["flores"]=(apply_pca(pa,extra[left]),apply_pca(pb,extra[right]))
                    for n in a.budgets:
                        meta=dict(train_dataset=ds,seed=seed,dim=dim,left=left,right=right,pivot="image",
                            left_type="text_image",right_type="text_image",pairs_per_leg=n,diagnostic_pairs_per_leg=h)
                        if n+h>min(mid,len(v)-mid):
                            skipped.append(dict(meta,reason="insufficient disjoint bank"));continue
                        j,jh=ix[:n],ix[n:n+h];k,kh=ix[mid:mid+n],ix[mid+n:mid+n+h]
                        assert len(np.unique(np.r_[j,jh,k,kh]))==2*(n+h)
                        case(meta,x["bank"][j],v[j],y["bank"][k],v[k],x["bank"][jh],v[jh],y["bank"][kh],v[kh],targets)
                    flush();print(ds,seed,left,right,"complete",flush=True)
    for dim in a.dims:
        ip=fitpca(ffit,dim);v=apply_pca(ip,fi);it=apply_pca(ip,fitest)
        pc={l:fitpca(fr[l]["pool"],dim) for l in fr}
        z={l:{k:apply_pca(pc[l],u) for k,u in fr[l].items()} for l in fr}
        for seed in a.seeds:
            tx=np.random.default_rng(seed+60703).permutation(len(fid["pair"]))
            ix=np.random.default_rng(seed+45711).permutation(len(fid["bank"]))
            for left in fr:
                for pivot in fr:
                    if left==pivot:continue
                    for n in a.budgets:
                        meta=dict(train_dataset="flickr8k",seed=seed,dim=dim,left=left,right="image",pivot=pivot,
                            left_type="text_text",right_type="image_text",pairs_per_leg=n,diagnostic_pairs_per_leg=h)
                        if n+h>min(len(tx),len(ix)):
                            skipped.append(dict(meta,reason="insufficient edge pairs"));continue
                        j,jh=tx[:n],tx[n:n+h];k,kh=ix[:n],ix[n:n+h]
                        case(meta,z[left]["pair"][j],z[pivot]["pair"][j],v[k],z[pivot]["bank"][k],
                            z[left]["pair"][jh],z[pivot]["pair"][jh],v[kh],z[pivot]["bank"][kh],
                            {"flickr8k":(z[left]["test"],it)})
                    flush();print("missing_image",seed,left,pivot,"complete",flush=True)
    df=pd.DataFrame(effects);cor=[]
    # Aggregate both directions and seeds at route/budget level to avoid treating duplicated edge diagnostics as independent.
    for (ds,metric),f in df.groupby(["dataset","metric"]):
        rows=[]
        for side in ["left","right"]:
            g=f[["train_dataset","dim","left","right","pivot","pairs_per_leg",side+"_type",side+"_strength",side+"_edge_gain",side+"_gain_pp"]].copy()
            g.columns=["train_dataset","dim","left","right","pivot","pairs_per_leg","edge_type","strength","edge_gain","gain_pp"]
            g["side"]=side;rows.append(g)
        g=pd.concat(rows).groupby(["train_dataset","dim","left","right","pivot","pairs_per_leg","side","edge_type"],as_index=False)[["strength","edge_gain","gain_pp"]].mean()
        for typ,z in [("all",g),*list(g.groupby("edge_type"))]:
            if len(z)<3:continue
            for feature in ["strength","edge_gain"]:
                r=spearmanr(z[feature],z.gain_pp)
                cor.append(dict(dataset=ds,metric=metric,edge_type=typ,feature=feature,n_route_legs=len(z),rho=float(r.statistic),p_nominal=float(r.pvalue)))
    if cor:save_csv(a.out/"correlations.csv",cor)
    df.groupby(["train_dataset","dataset","left_type","right_type","pairs_per_leg","metric"],as_index=False)[["left_gain_pp","right_gain_pp","interaction_pp"]].mean().to_csv(a.out/"effect_summary.csv",index=False)
    flush();(a.out/"COMPLETE").touch();print("COMPLETE",flush=True)
if __name__=="__main__":main()
