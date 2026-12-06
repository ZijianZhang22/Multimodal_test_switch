#!/usr/bin/env python3
"""Frozen Flickr8K audio-pivot maps -> FLORES and XM3600 text retrieval.
No target data used for fitting. Reconstruct unsaved source-only controls.
"""
import argparse, itertools, json, zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from modal_validation import (
    ROOT, TEXT_MODELS, FLORES_COLS, FLORES_REPO, unit, digest, signature,
    load_flickr, audit, fit_bridge, hybrid, map_pair, record, save_results,
    save_npz, freeze_config, text_encode, hits
)

LANGS=("zh","de","fr")

def read_npz(p):
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k].copy() for k in f.files}

def read_json(p):
    return json.loads(p.read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("/workspace/rosetta_modal_validation_d256"))
    ap.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_modal_validation_cache"))
    ap.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    ap.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    ap.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--batch",type=int,default=24)
    a=ap.parse_args()
    import torch
    torch.set_num_threads(1)
    src=a.root/"audio"; xm=a.root/"xm3600"; fl=a.root/"flores"; out=a.root/"audio_cross_dataset"
    for stage in (src,xm,fl):
        if not (stage/"COMPLETE").exists(): raise RuntimeError("Missing completed stage "+str(stage))
    cfg=read_json(src/"protocol.json"); xc=read_json(xm/"protocol.json"); fc=read_json(fl/"protocol.json")
    dim,seed=int(cfg["dim"]),int(cfg["seed"])
    lock=xc["models"]
    original=read_json(a.work/"model_revisions.json")
    if original["models"]["l"]!=lock["models"]["zh"] or original["revisions"]["l"]!=lock["revisions"]["zh"]:
        raise ValueError("Flickr and XM Chinese model revisions differ; re-encode target texts using source checkpoint")
    for l in ("de","fr"):
        if lock["models"][l]!=TEXT_MODELS[l]: raise ValueError("Model mismatch "+l)
    # Original German/French preparation was not revision-pinned. Verify actual
    # source embeddings against the target checkpoint on the first 24 paired captions.
    from prepare_real import parse_captions
    en=parse_captions((a.work/"raw/flickr8kenc.caption.txt").read_text(encoding="utf-8"))
    provenance={}
    for l in ("de","fr"):
        z=read_npz(a.language_work/(l+"_features.npz"))
        meta=json.loads(str(z["metadata"]))
        if meta["encoder"]!=lock["models"][l]: raise ValueError("Source encoder mismatch "+l)
        translations=read_json(a.language_work/l/"translations.json")
        ids=z["l_pair_ids"].astype(str)[:24]
        texts=[translations[en[(i,0)]] for i in ids]
        fresh=text_encode(l,texts,lock,a)
        old=z["l_pair"][:len(ids)]
        cosine=(unit(fresh)*unit(old)).sum(1)
        relative=np.linalg.norm(fresh-old,axis=1)/np.maximum(np.linalg.norm(old,axis=1),1e-12)
        provenance[l]={"n":len(ids),"min_cosine":float(cosine.min()),"max_relative_l2":float(relative.max())}
        print("Encoder compatibility",l,provenance[l],flush=True)
        if cosine.min()<.9999 or relative.max()>.015:
            raise ValueError("Source encoder output differs from target cache for "+l)
    p=read_npz(src/"pca.npz")
    def project(l,z):
        return unit((np.asarray(z,dtype=np.float64)-p[l+"_mean"])@p[l+"_proj"])
    raw,ib,ids,prov,_,_=load_flickr(SimpleNamespace(work=a.work,language_work=a.language_work,
         dims=[dim],cache=a.flickr_cache,device=a.device,batch=a.batch))
    audit(raw,ib,ids)
    if prov!=cfg["provenance"]: raise ValueError("Flickr feature provenance changed")
    speech=read_npz(a.cache/"speech_features.npz")
    speech_sig=signature({"archive_md5":"9d078f1f150c26e864aa64d1d733779a","model":cfg["speech_model"],
       "ids":np.r_[ids["bank"],ids["test"]].tolist(),"caption_index":0,
       "pooling":"masked_mean_last_hidden","rate":16000})
    if str(speech["signature"])!=speech_sig: raise ValueError("Speech cache signature mismatch")
    nb=len(ids["bank"]); keep_b=speech["available"][:nb].astype(bool); keep_t=speech["available"][nb:].astype(bool)
    if not np.array_equal(ids["bank"][keep_b],p["bank_ids"].astype(str)) or not np.array_equal(ids["test"][keep_t],p["test_ids"].astype(str)):
        raise ValueError("Source PCA ID mismatch")
    banks={l:project(l,raw[l]["bank"][keep_b]) for l in LANGS}
    banks["speech"]=project("speech",speech["embedding"][:nb][keep_b])
    source={l:project(l,raw[l]["test"][keep_t]) for l in LANGS}
    pairs={l:project(l,raw[l]["pair"]) for l in LANGS}
    targets={"flickr_test":source}
    # Cache signature and exact test ordering checks.
    data={}
    for l in LANGS:
        f=read_npz(a.cache/"flores"/(l+".npz"))
        if str(f["signature"])!=signature({"parquet_sha":fc["source_sha"],"lock":lock,"lang":l,"pooling":"v1"}):
            raise ValueError("FLORES cache signature mismatch "+l)
        if len(f["embedding"])!=1012: raise ValueError("FLORES length mismatch")
        data[l]=project(l,f["embedding"])
    targets["flores_devtest"]=data
    cap=a.cache/"xm3600"/"captions.zip"
    if digest(cap)!=xc["provenance"]["caption_sha"]: raise ValueError("XM caption archive changed")
    with zipfile.ZipFile(cap) as z:
        names=[n for n in z.namelist() if n.endswith("captions.jsonl")]
        if len(names)!=1: raise ValueError("Unexpected XM caption archive")
        with z.open(names[0]) as f: xi=[str(json.loads(row)["image/key"]) for row in f if row.strip()]
    index={k:i for i,k in enumerate(xi)}
    test_ids=xc["ids"]["test"]
    if len(test_ids)!=1000 or len(index)!=3600: raise ValueError("XM split mismatch")
    ix=[index[k] for k in test_ids]
    data={}
    for l in LANGS:
        f=read_npz(a.cache/"xm3600"/(l+"_text.npz"))
        if str(f["signature"])!=signature({"caption_sha":xc["provenance"]["caption_sha"],"ids":xi,"lock":lock,"lang":l,"pooling":"v1"}):
            raise ValueError("XM cache signature mismatch "+l)
        data[l]=project(l,f["embedding"][ix])
    targets["xm3600_test"]=data
    # Targets above are used only for evaluation, never in computing W.
    freeze_config(out,{"dim":dim,"seed":seed,"source_protocol_sha":digest(src/"protocol.json"),
        "source_pca_sha":digest(src/"pca.npz"),"flores_protocol_sha":digest(fl/"protocol.json"),
        "xm_protocol_sha":digest(xm/"protocol.json"),"compatibility":provenance,
        "target_fit":False,"targets":{k:len(v["zh"]) for k,v in targets.items()},
        "note":"Audio as source training pivot; target datasets contain text, not speech. XM exact-image duplication across datasets not audited.",
        "script_sha":digest(Path(__file__))})
    order=p["order"]; half=len(order)//2
    tx=np.random.default_rng(seed+60703).permutation(len(ids["pair"]))
    rows=[]; ci=[]; original_rows=pd.read_csv(src/"retrieval.csv")
    def ev(la,lb,name,n,t,w,shuffle=-1,refw=None,edge=None):
        for stage,ds in targets.items():
            x,y=ds[la],ds[lb]
            ref=None if refw is None else {la+"-"+lb:hits(x@refw,y),lb+"-"+la:hits(y,x@refw)}
            result=record(rows,ci,stage,la,lb,name,n,t,w,x,y,seed,500,
                    shuffle=shuffle,ref=ref,edge_pairs=edge)
            if stage=="flickr_test":
                m=original_rows[(original_rows.language_a==la)&(original_rows.language_b==lb)&
                    (original_rows.condition==name)&(original_rows.pairs_per_side==n)&
                    (original_rows.direct_text_pairs==t)&(original_rows.shuffle==shuffle)]
                if len(m):
                    for direction,metrics in result.items():
                        r=m[m.direction==direction]
                        if len(r)!=1: raise ValueError("Original retrieval row mismatch")
                        for metric,v in metrics.items():
                            if abs(float(r.iloc[0][metric])-float(v.mean()))>1e-8:
                                raise ValueError("Source retrieval reproduction failed: "+str((la,lb,name,n,t,shuffle,direction,metric)))
    maps=out/"source_maps"; maps.mkdir(exist_ok=True)
    for la,lb in itertools.combinations(LANGS,2):
        for t in (10,50,100,200,400,500,1000):
            if t>len(tx): continue
            w=map_pair(pairs[la][tx[:t]],pairs[lb][tx[:t]])
            ev(la,lb,"text_only",0,t,w,edge=t)
        for n in cfg["budgets"]:
            n=int(n)
            if n>half: continue
            j,k=order[:n],order[half:half+n]
            orig={name:read_npz(src/"maps"/f"{la}-{lb}_{name}_{n}.npz")["W"] for name in
                 ("speech_disjoint","image_disjoint","joint_full","joint_equal_budget")}
            wa=orig["speech_disjoint"]
            np.testing.assert_allclose(wa,fit_bridge(banks[la],banks[lb],banks["speech"],j,k),atol=1e-8,rtol=1e-7)
            for name,w in orig.items():
                ev(la,lb,name,n,0,w,refw=orig["image_disjoint"] if name.startswith("joint") else None,
                   edge=4*n if name=="joint_full" else 2*n)
            for r in range(int(cfg["shuffles"])):
                w=fit_bridge(banks[la],banks[lb],banks["speech"],j,k,11000+2*r+seed)
                ev(la,lb,"wrong_speech",n,0,w,shuffle=r,refw=wa,edge=2*n)
            for t in (10,50,100,200,400,500,1000):
                if t>len(tx): continue
                w=hybrid(banks[la],banks[lb],banks["speech"],j,k,pairs[la][tx[:t]],pairs[lb][tx[:t]])
                ev(la,lb,"speech_hybrid",n,t,w,refw=wa,edge=2*n+t)
                save_npz(maps/f"{la}-{lb}_speech_hybrid_{n}_{t}.npz",W=w)
        save_results(out,rows,ci)
    df=pd.DataFrame(rows)
    group=["stage","condition","pairs_per_side","direct_text_pairs"]
    df.groupby(group,as_index=False)[["R@1","R@5","R@10"]].mean().to_csv(out/"summary.csv",index=False)
    (out/"COMPLETE").touch()
    print("COMPLETE audio_cross_dataset",flush=True)

if __name__=="__main__": main()
