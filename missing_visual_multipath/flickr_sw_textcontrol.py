#!/usr/bin/env python3
"""Flickr8K-only missing-edge extension with Swahili and equal-pair English pivots.
Reuses the original Flickr8K feature splits and image PCA. No audio/XM dependency.
Swahili is translated English, not native authored. Equal-edge-count control
for the final bridge protocol, not an exact reproduction of the original OT B5.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(key,"4")
import argparse,itertools,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from geometry_correction import (ROOT,load_flickr,audit,fitpca,apply_pca,orth,ridge,
    common,evaluate,hybrid,prior_ridge,derange,digest,freeze_config,save_csv,save_npz)
from modal_validation import revision_lock,text_encode,signature

def captions(work,ids):
    from prepare_real import parse_captions
    en=parse_captions((work/"raw"/"flickr8kenc.caption.txt").read_text(encoding="utf-8"))
    return {k:[en[(str(i),0)] for i in vv] for k,vv in ids.items()}

def translate_sw(texts,lock,a):
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    path=a.new_cache/"sw_translations.json"
    rev=lock["revisions"]["mt"]; model_id=lock["models"]["mt"]
    if path.exists():
        z=json.loads(path.read_text())
        if z["revision"]!=rev:raise ValueError("Translation revision mismatch")
        done=z["texts"]
    else:done={}
    todo=list(dict.fromkeys(t for seq in texts.values() for t in seq if t not in done))
    if todo:
        tok=AutoTokenizer.from_pretrained(model_id,revision=rev,src_lang="eng_Latn")
        model=AutoModelForSeq2SeqLM.from_pretrained(model_id,revision=rev).eval().to(a.device)
        lang=tok.convert_tokens_to_ids("swh_Latn")
        if lang==tok.unk_token_id:raise ValueError("NLLB missing swh_Latn")
        for j in range(0,len(todo),a.batch):
            batch=todo[j:j+a.batch]
            inputs=tok(batch,padding=True,truncation=True,max_length=128,return_tensors="pt").to(a.device)
            with torch.inference_mode():
                gen=model.generate(**inputs,forced_bos_token_id=lang,num_beams=3,max_new_tokens=130)
            zz=tok.batch_decode(gen,skip_special_tokens=True)
            if len(zz)!=len(batch) or not all(t.strip() for t in zz):raise ValueError("Invalid translation")
            done.update(zip(batch,zz))
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps({"revision":rev,"texts":done},ensure_ascii=False));tmp.replace(path)
            if j%(a.batch*10)==0 or j+a.batch>=len(todo):
                print("Swahili translation",min(j+a.batch,len(todo)),len(todo),flush=True)
        del model,tok
        if torch.cuda.is_available():torch.cuda.empty_cache()
    return {k:[done[t] for t in seq] for k,seq in texts.items()}

def feature_cache(path,lang,texts,ids,lock,a):
    sig=signature({"lang":lang,"texts":texts,"ids":{k:v.tolist() for k,v in ids.items()},
                   "lock":lock,"pooling":"modal_validation_v1"})
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            if str(f["signature"])!=sig:raise ValueError("Stale cache "+str(path))
            out={k:f[k].copy() for k in texts}
    else:
        keys=list(texts);alltext=[t for k in keys for t in texts[k]]
        vec=text_encode(lang,alltext,lock,a)
        out={};i=0
        for k in keys:
            n=len(texts[k]);out[k]=vec[i:i+n];i+=n
        save_npz(path,signature=np.asarray(sig),**out)
    for k,v in out.items():
        if v.ndim!=2 or len(v)!=len(ids[k]) or not np.isfinite(v).all():raise ValueError("Bad feature "+lang+" "+k)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--new-cache",type=Path,default=Path("/workspace/flickr_sw_textcontrol_cache"))
    p.add_argument("--out",type=Path,default=Path("/workspace/flickr_sw_textcontrol"))
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--budgets",type=int,nargs="+",default=[50,100,200,400,500,600,1000])
    p.add_argument("--text-budgets",type=int,nargs="+",default=[10,50])
    p.add_argument("--dim",type=int,default=256)
    p.add_argument("--device",default="cuda");p.add_argument("--batch",type=int,default=32)
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--sw-only",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        rng=np.random.default_rng(7);x=rng.normal(size=(40,8));v=x.copy()
        z=orth(x[:15],v[:15]);r=evaluate(x[30:],x[30:],common(z,z))
        assert r.shape==(2,10) and (r==1).all()
        print("Math smoke test passed");return
    import torch
    torch.set_num_threads(4)
    if a.device.startswith("cuda") and not torch.cuda.is_available():raise RuntimeError("CUDA not available")
    a.new_cache.mkdir(parents=True,exist_ok=True)
    a.flickr_cache.mkdir(parents=True,exist_ok=True)
    raw,images,ids,prov,_,image_fit=load_flickr(SimpleNamespace(
        work=a.work,language_work=a.language_work,dims=[a.dim],cache=a.flickr_cache,
        device=a.device,batch=a.batch))
    audit(raw,images,ids)
    english=captions(a.work,ids)
    lock=revision_lock(a.new_cache/"model_lock.json",{"sw":"intfloat/multilingual-e5-base",
        "en":"sentence-transformers/all-MiniLM-L6-v2","mt":"facebook/nllb-200-distilled-600M"})
    sw=translate_sw(english,lock,a)
    raw["sw"]=feature_cache(a.new_cache/"sw_features.npz","sw",sw,ids,lock,a)
    audit(raw,images,ids)
    # Same scene/caption IDs as the image bank. No extra bilingual supervision
    # enters the bridge; the MiniLM pivot is an independently encoded English text.
    # Fit English pivot PCA on exactly the image-fit IDs (old bank+bridge).
    with np.load(a.work/"features.npz",allow_pickle=False) as d:
        fit_ids=d["i_fit_ids"].astype(str)
        en_ids=np.concatenate([d["e_bank_ids"],d["e_bridge_ids"]]).astype(str)
        en_vec=np.vstack([d["e_bank"],d["e_bridge"]])
        if len(set(en_ids))!=len(en_ids) or set(en_ids)!=set(ids["bank"]):raise ValueError("English bank ID mismatch")
        pos={s:i for i,s in enumerate(en_ids)}
        clip_bank=en_vec[[pos[s] for s in ids["bank"]]]
        clip_fit=en_vec[[pos[s] for s in fit_ids]]
    idx={s:i for i,s in enumerate(ids["bank"])}
    fit_index=[idx[s] for s in fit_ids]
    mini=feature_cache(a.new_cache/"english_minilm.npz","en",{"bank":english["bank"]},{"bank":ids["bank"]},lock,a)["bank"]
    assert len(image_fit)==len(fit_index)
    dim=a.dim
    pivots={"image":apply_pca(fitpca(image_fit,dim),images),
            "english_minilm":apply_pca(fitpca(mini[fit_index],dim),mini),
            "english_clip":apply_pca(fitpca(clip_fit,dim),clip_bank)}
    freeze_config(a.out,dict(seeds=a.seeds,budgets=a.budgets,text_budgets=a.text_budgets,dim=dim,
        sw_only=a.sw_only,provenance=prov,models=lock,script_sha=digest(Path(__file__)),
        sw_sha=digest(a.new_cache/"sw_features.npz"),english_sha=digest(a.new_cache/"english_minilm.npz"),
        bootstrap=a.bootstrap,ids={k:v.tolist() for k,v in ids.items()},
        note="English pivot is a matched auxiliary-text control, not original OT B5. CLIP text is jointly pretrained with vision; MiniLM provides text-only pivot. German/French/Swahili share translated English source captions. No target pair fitting in zero-direct bridge; translated data and encoder pretraining not globally unsupervised. Same bank and held-out IDs across all conditions. Direct extra text on bank is a separate matched annotation-count reference."))
    rows=[];comparisons=[]
    for seed in a.seeds:
        order=np.random.default_rng(seed+7109).permutation(len(ids["pool"]))
        half=len(order)//2;ia,ib=order[:half],order[half:2*half]
        ix=np.random.default_rng(seed+45711).permutation(len(images))
        tx=np.random.default_rng(seed+60703).permutation(len(ids["pair"]))
        for left,right in itertools.combinations(raw,2):
            if a.sw_only and "sw" not in (left,right):continue
            pa,pb=fitpca(raw[left]["pool"][ia],dim),fitpca(raw[right]["pool"][ib],dim)
            x={k:apply_pca(pa,v) for k,v in raw[left].items()};y={k:apply_pca(pb,v) for k,v in raw[right].items()}
            I=np.eye(dim);meta=dict(seed=seed,left=left,right=right,dim=dim)
            def emit(condition,pivot,method,n,p,model,actual_pairs=None):
                r=evaluate(x["test"],y["test"],model)
                for i,d in enumerate([left+"->"+right,right+"->"+left]):
                    rows.append(dict(meta,condition=condition,pivot=pivot,method=method,
                        pairs_per_leg=n,direct_pairs=p,total_pairs=2*n+p if actual_pairs is None else actual_pairs,
                        direction=d,n_test=len(r[i]),**{f"R@{k}":float((r[i]<=k).mean()) for k in [1,5,10]}))
                return r
            def comp(n,p,method,name,refname,r,ref):
                for k in [1,5,10]:
                    # Resample scene IDs jointly in both directions.
                    delta=((r<=k).astype(float)-(ref<=k).astype(float)).mean(0)*100
                    boot=np.random.default_rng(seed+991).choice(delta,(a.bootstrap,len(delta))).mean(1)
                    comparisons.append(dict(meta,pairs_per_leg=n,direct_pairs=p,method=method,
                        comparison=name,reference=refname,metric=f"R@{k}",delta_pp=float(delta.mean()),
                        ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
            direct={}
            for p0 in a.text_budgets:
                if p0>len(tx):raise ValueError("Not enough pair IDs")
                u,t=x["pair"][tx[:p0]],y["pair"][tx[:p0]]
                direct[p0]=emit("direct_base","none","orthogonal",0,p0,common(orth(u,t),I))
                emit("direct_base","none","ridge_directional",0,p0,(ridge(u,t,1.),I,I,ridge(t,u,1.)))
            for n in a.budgets:
                if 2*n>len(ix):continue
                j,k=ix[:n],ix[len(ix)//2:len(ix)//2+n]
                assert not np.intersect1d(j,k).size
                results={}
                for p0 in [0]+a.text_budgets:
                    if p0:
                        u,t=x["pair"][tx[:p0]],y["pair"][tx[:p0]]
                    for pname,v in pivots.items():
                        for method in ["orthogonal","ridge_common"]:
                            A,B=orth(x["bank"][j],v[j]),orth(y["bank"][k],v[k])
                            if method=="ridge_common":
                                A,B=ridge(x["bank"][j],v[j],1.),ridge(y["bank"][k],v[k],1.)
                            if p0==0:model=common(A,B)
                            elif method=="orthogonal":model=common(hybrid(x["bank"],y["bank"],v,j,k,u,t),I)
                            else:
                                f=A@ridge(v[k],y["bank"][k],1.)
                                rev=B@ridge(v[j],x["bank"][j],1.)
                                model=(prior_ridge(u,t,f,1.),I,I,prior_ridge(t,u,rev,1.))
                            mname="ridge_prior" if p0 and method=="ridge_common" else method
                            results[pname,p0,method]=emit("bridge" if not p0 else "hybrid",pname,mname,n,p0,model)
                            # Shuffled image control in zero/direct hybrid conditions.
                            if pname=="image":
                                wrong=v.copy()
                                wrong[j]=v[j[derange(n,seed+11000)]]
                                wrong[k]=v[k[derange(n,seed+11001)]]
                                if method=="orthogonal":
                                    bad=common(orth(x["bank"][j],wrong[j]),orth(y["bank"][k],wrong[k])) if not p0 else common(hybrid(x["bank"],y["bank"],wrong,j,k,u,t),I)
                                else:
                                    aa,bb=ridge(x["bank"][j],wrong[j],1.),ridge(y["bank"][k],wrong[k],1.)
                                    bad=common(aa,bb) if not p0 else (prior_ridge(u,t,aa@ridge(wrong[k],y["bank"][k],1.),1.),I,I,prior_ridge(t,u,bb@ridge(wrong[j],x["bank"][j],1.),1.))
                                emit("wrong_bridge" if not p0 else "wrong_hybrid",pname,mname,n,p0,bad)
                    # Alternative: spend the same additional 2n annotations on direct bilingual pairs
                    # at the same bank scenes, rather than on the two pivot edges.
                    both=np.r_[j,k];uu=x["bank"][both];tt=y["bank"][both]
                    if p0:uu=np.vstack([u,uu]);tt=np.vstack([t,tt])
                    dr=emit("direct_equal_total","none","orthogonal",0,2*n+p0,common(orth(uu,tt),I))
                    emit("direct_equal_total","none","ridge_directional",0,2*n+p0,(ridge(uu,tt,1.),I,I,ridge(tt,uu,1.)))
                    for method in ["orthogonal","ridge_common"]:
                        r=results["image",p0,method]
                        for pname in ["english_minilm","english_clip"]:
                            comp(n,p0,method,"image",pname,r,results[pname,p0,method])
                        comp(n,p0,method,"image","direct_equal_total_orthogonal",r,dr)
                print(left,right,seed,n,"complete",flush=True)
                save_csv(a.out/"metrics.csv",rows);save_csv(a.out/"paired_differences.csv",comparisons)
    df=pd.DataFrame(rows)
    groups=["left","right","dim","condition","pivot","method","pairs_per_leg","direct_pairs","total_pairs","direction"]
    df.groupby(groups)[["R@1","R@5","R@10"]].agg(["mean","std","count"]).to_csv(a.out/"summary.csv")
    pd.DataFrame(comparisons).groupby(["left","right","pairs_per_leg","direct_pairs","method","comparison","reference","metric"])["delta_pp"].agg(["mean","std","count"]).to_csv(a.out/"comparison_summary.csv")
    (a.out/"COMPLETE").touch();print("COMPLETE",flush=True)
if __name__=="__main__":main()
