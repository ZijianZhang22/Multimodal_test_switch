#!/usr/bin/env python3
"""256D pilot: Flickr speech bridges, XM3600 human captions, FLORES transfer.

All mappings are trained on disjoint train IDs, never on evaluation examples.
The Flickr speech corpus is English read captions, not environmental audio.
FLORES uses the frozen XM3600 maps without fitting or recentering on FLORES.
"""
from __future__ import annotations
import argparse, hashlib, io, itertools, json, math, subprocess, sys, tarfile, zipfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
from reverse_visual_extended import unit, polar, cov, hits, derange, save_npz, save_csv, digest, load_flickr, audit, repo_imports
repo_imports()
from core import PCA

LANGS=("zh","de","fr","sw")
TEXT_MODELS={"zh":"shibing624/text2vec-base-chinese","de":"deepset/gbert-base",
             "fr":"camembert-base","sw":"intfloat/multilingual-e5-base"}
AUDIO_MODEL="facebook/hubert-base-ls960"
AUDIO_URL="https://groups.csail.mit.edu/sls/downloads/flickraudio/downloads/flickr_audio.tar.gz"
AUDIO_MD5="9d078f1f150c26e864aa64d1d733779a"
FLORES_REPO="yash9439/flores200"
FLORES_COLS={"zh":"zho_Hans","de":"deu_Latn","fr":"fra_Latn","sw":"swh_Latn"}

def signature(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def cached(path,sig,fn):
    sig=signature(sig)
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            if str(f["signature"])!=sig: raise ValueError("Incompatible cache "+str(path))
            x=f["embedding"].copy()
    else:
        x=np.asarray(fn(),dtype=np.float32)
        save_npz(path,signature=np.asarray(sig),embedding=x)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError("Invalid cache "+str(path))
    return x

def freeze_config(out, cfg):
    out.mkdir(parents=True,exist_ok=True)
    p=out/"protocol.json"
    if p.exists() and json.loads(p.read_text())!=cfg:
        raise ValueError("Output protocol differs; select a new output directory")
    p.write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    (out/"COMPLETE").unlink(missing_ok=True)

def revision_lock(path,models):
    from huggingface_hub import model_info
    if path.exists():
        lock=json.loads(path.read_text())
        if lock["models"]!=models: raise ValueError("Model lock mismatch "+str(path))
    else:
        lock={"models":models,"revisions":{l:model_info(m).sha for l,m in models.items()}}
        path.write_text(json.dumps(lock,indent=2))
    return lock

def text_encode(lang,texts,lock,a):
    from transformers import AutoTokenizer,AutoModel
    import torch
    model_id=lock["models"][lang]; rev=lock["revisions"][lang]
    if lang=="zh":
        from sentence_transformers import SentenceTransformer
        m=SentenceTransformer(model_id,revision=rev,device=a.device,trust_remote_code=False)
        m.max_seq_length=128
        z=m.encode(texts,batch_size=a.batch,convert_to_numpy=True,normalize_embeddings=False,show_progress_bar=True)
        del m
        return z
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev)
    m=AutoModel.from_pretrained(model_id,revision=rev).eval().to(a.device)
    if lang=="sw": texts=["query: "+s for s in texts]
    chunks=[]
    with torch.inference_mode():
        for j in range(0,len(texts),a.batch):
            t=tok(texts[j:j+a.batch],padding=True,truncation=True,max_length=128,return_tensors="pt").to(a.device)
            x=m(**t).last_hidden_state.float(); mask=t["attention_mask"].unsqueeze(-1)
            chunks.append(((x*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().numpy())
    del m,tok
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print("Encoded",lang,len(texts),flush=True)
    return np.concatenate(chunks)

def fitpca(raw,d):
    return PCA(d).fit(np.asarray(raw,dtype=np.float64))

def apply_pca(p,x):
    return p.transform(np.asarray(x,dtype=np.float64))

def map_pair(x,y):
    if x.shape!=y.shape or len(x)==0: raise ValueError("Unaligned pair arrays")
    return polar(cov(x,y))

def fit_bridge(a,b,v,j,k,wrong=None):
    if np.intersect1d(j,k).size: raise AssertionError("Bridge IDs overlap")
    jj,kk=j,k
    if wrong is not None:
        jj=j[derange(len(j),wrong)]; kk=k[derange(len(k),wrong+1)]
    return map_pair(a[j],v[jj])@map_pair(b[k],v[kk]).T

def hybrid(a,b,v,j,k,x,y,weight=.1):
    az=cov(a[j],v[j]); ad=cov(b[k],v[k]); c=cov(x,y)
    w,z=polar(az),polar(ad)
    for _ in range(5):
        w=polar(az+weight*c@z); z=polar(ad+weight*c.T@w)
    return w@z.T

def record(rows,ci,stage,la,lb,condition,n,p,w,x,y,seed,bootstrap,shuffle=-1,ref=None,edge_pairs=None,shared=0):
    # Exact inverse only for the orthogonal maps used here.
    z=x@w
    results={la+"-"+lb:hits(z,y),lb+"-"+la:hits(y,z)}
    meta={"stage":stage,"language_a":la,"language_b":lb,"condition":condition,
          "pairs_per_side":n,"direct_text_pairs":p,"shuffle":shuffle,
          "shared_anchor_ids":shared,"edge_pair_total":edge_pairs if edge_pairs is not None else 2*n+p}
    for direction,metrics in results.items():
        rows.append(dict(meta,direction=direction,n_test=len(x),**{m:float(v.mean()) for m,v in metrics.items()}))
        if ref is not None:
            for m,v in metrics.items():
                diff=v.astype(float)-ref[direction][m].astype(float)
                rng=np.random.default_rng(seed+991)
                boot=diff[rng.integers(len(diff),size=(bootstrap,len(diff)))].mean(1)*100
                ci.append(dict(meta,direction=direction,metric=m,delta_pp=float(100*diff.mean()),
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    print(stage,la,lb,condition,n,p,shuffle,
          *(round(100*results[la+"-"+lb][m].mean(),2) for m in ("R@1","R@5","R@10")),flush=True)
    return results

def save_results(out,rows,ci):
    save_csv(out/"retrieval.csv",rows); save_csv(out/"paired_differences.csv",ci)

def file_md5(p):
    h=hashlib.md5()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def audio_archive(a):
    if a.audio_archive is not None:
        p=a.audio_archive
    else:
        p=a.cache/"flickr_audio.tar.gz"
        if not p.exists():
            part=p.with_suffix(".gz.partial")
            cmd=["curl","-fL","--retry","3","-C","-","-o",str(part),AUDIO_URL]
            try: subprocess.run(cmd,check=True)
            except subprocess.CalledProcessError:
                # Some servers reject Range. Start a clean download once.
                part.unlink(missing_ok=True)
                subprocess.run(["curl","-fL","--retry","3","-o",str(part),AUDIO_URL],check=True)
            part.replace(p)
    if not p.is_file(): raise FileNotFoundError(p)
    if file_md5(p)!=AUDIO_MD5: raise ValueError("Audio archive MD5 differs from MIT release: "+str(p))
    return p

def audio_features(a,ids):
    # Read only one recording per scene, from the official archive.
    # Never extract arbitrary archive paths. Cache wave files by safe basename.
    import re
    import torch
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor,HubertModel
    archive=audio_archive(a)
    lock=revision_lock(a.cache/"audio_model.json",{"speech":AUDIO_MODEL})
    sig={"archive_md5":AUDIO_MD5,"model":lock,"ids":ids.tolist(),"caption_index":0,
         "pooling":"masked_mean_last_hidden","rate":16000}
    fp=a.cache/"speech_features.npz"
    if fp.exists():
        with np.load(fp,allow_pickle=False) as f:
            if str(f["signature"])!=signature(sig): raise ValueError("Speech feature cache mismatch")
            return f["embedding"].copy(),f["available"].astype(bool),lock
    wavdir=a.cache/"flickr_wav0"; wavdir.mkdir(exist_ok=True)
    wanted=set(ids.tolist())
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+",s) for s in wanted): raise ValueError("Unexpected image ID")
    done=wavdir/"EXTRACTION_COMPLETE"
    if not done.exists() or done.read_text()!=signature(ids.tolist()):
        with tarfile.open(archive,"r|gz") as tar:
            for item in tar:
                name=Path(item.name).name
                if not item.isfile() or not name.endswith("_0.wav"): continue
                key=name[:-6]
                if key not in wanted: continue
                if item.size>10_000_000: raise ValueError("Unexpected huge audio clip")
                dest=wavdir/(key+".wav")
                if dest.exists(): continue
                f=tar.extractfile(item)
                if f is None: raise ValueError("Unreadable audio")
                tmp=dest.with_suffix(".partial"); tmp.write_bytes(f.read()); tmp.replace(dest)
        done.write_text(signature(ids.tolist()))
    available=np.array([(wavdir/(s+".wav")).is_file() for s in ids])
    print("Speech coverage",int(available.sum()),"/",len(ids),flush=True)
    if available.mean()<.95: raise ValueError("Too many missing WAVs; inspect filename convention")
    rev=lock["revisions"]["speech"]
    proc=AutoFeatureExtractor.from_pretrained(AUDIO_MODEL,revision=rev)
    model=HubertModel.from_pretrained(AUDIO_MODEL,revision=rev).eval().to(a.device)
    out=np.zeros((len(ids),model.config.hidden_size),np.float32)
    indices=np.flatnonzero(available)
    with torch.inference_mode():
        for j in range(0,len(indices),a.audio_batch):
            ix=indices[j:j+a.audio_batch]; waves=[]
            for i in ix:
                rate,x=wavfile.read(wavdir/(ids[i]+".wav"))
                if np.issubdtype(x.dtype,np.integer):
                    lim=np.iinfo(x.dtype); x=x.astype(np.float32)
                    if lim.min==0: x=(x-(lim.max+1)/2)/((lim.max+1)/2)
                    else: x=x/max(abs(lim.min),lim.max)
                else: x=x.astype(np.float32)
                if x.ndim==2: x=x.mean(1)
                if rate!=16000:
                    g=math.gcd(rate,16000); x=resample_poly(x,16000//g,rate//g).astype(np.float32)
                if len(x)<400 or not np.isfinite(x).all(): raise ValueError("Invalid WAV "+ids[i])
                waves.append(x)
            b=proc(waves,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors="pt")
            x=b["input_values"].to(a.device); mask=b["attention_mask"].to(a.device)
            h=model(input_values=x,attention_mask=mask).last_hidden_state.float()
            lens=model._get_feat_extract_output_lengths(mask.sum(1)).clamp(min=1,max=h.shape[1])
            keep=(torch.arange(h.shape[1],device=h.device)[None,:]<lens[:,None]).unsqueeze(-1)
            out[ix]=((h*keep).sum(1)/keep.sum(1).clamp_min(1)).cpu().numpy()
            if j%(a.audio_batch*20)==0: print("Speech encoded",min(j+len(ix),len(indices)),"/",len(indices),flush=True)
    if not np.isfinite(out).all(): raise ValueError("Nonfinite speech features")
    save_npz(fp,signature=np.asarray(signature(sig)),embedding=out,available=available)
    del model,proc
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return out,available,lock

def audio_stage(a):
    out=a.out/"audio"; out.mkdir(parents=True,exist_ok=True)
    # load_flickr expects the existing extended experiment cache and a.dims.
    a.dims=[a.dim]
    original_cache=a.cache
    a.cache=a.flickr_cache
    try: raw,ib,ids,prov,_,ifit=load_flickr(a)
    finally: a.cache=original_cache
    audit(raw,ib,ids)
    with np.load(a.work/"features.npz",allow_pickle=False) as f:
        if not np.array_equal(ids["test"],f["i_test_ids"].astype(str)): raise ValueError("Image test order mismatch")
        it=f["i_test"].copy()
    allids=np.r_[ids["bank"],ids["test"]]; s,avail,lock=audio_features(a,allids)
    nb=len(ib); keep_b=avail[:nb]; keep_t=avail[nb:]
    if keep_b.sum()<2*max(n for n in a.audio_budgets if n<=nb//2) or keep_t.sum()<100:
        raise ValueError("Insufficient matched speech IDs for requested budgets")
    bid=ids["bank"][keep_b]; tid=ids["test"][keep_t]
    rng=np.random.default_rng(a.seed+7109)
    order=rng.permutation(len(ids["pool"])); half=len(order)//2
    if half<=a.dim: raise ValueError("Insufficient text PCA samples")
    banks={}; tests={}; pcas={}
    # One fixed PCA per modality, trained solely on designated train pools.
    for l in ("zh","de","fr"):
        pcas[l]=fitpca(raw[l]["pool"],a.dim)
        banks[l]=apply_pca(pcas[l],raw[l]["bank"][keep_b])
        tests[l]=apply_pca(pcas[l],raw[l]["test"][keep_t])
    pcas["image"]=fitpca(ifit,a.dim)
    pcas["speech"]=fitpca(s[:nb][keep_b],a.dim)
    banks["image"]=apply_pca(pcas["image"],ib[keep_b]); tests["image"]=apply_pca(pcas["image"],it[keep_t])
    banks["speech"]=apply_pca(pcas["speech"],s[:nb][keep_b]); tests["speech"]=apply_pca(pcas["speech"],s[nb:][keep_t])
    config={"dim":a.dim,"seed":a.seed,"budgets":a.audio_budgets,"shuffles":a.shuffles,
            "bootstrap":a.bootstrap,"provenance":prov,"speech_model":lock,
            "bank_ids":bid.tolist(),"test_ids":tid.tolist(),"audio_note":"English spoken captions, index 0; same-scene relevance, not environmental sound",
            "pca":"train-only, text pool / image fit / speech bank; no test PCA",
            "script_sha":digest(Path(__file__))}
    freeze_config(out,config)
    rows=[]; ci=[]
    perm=np.random.default_rng(a.seed+45711).permutation(len(bid)); half=len(perm)//2
    pairs=list(itertools.combinations(("zh","de","fr"),2))
    maps=out/"maps"; maps.mkdir(exist_ok=True)
    save_npz(out/"pca.npz",bank_ids=bid,test_ids=tid,order=perm,
             **{l+"_"+key:getattr(p,attr) for l,p in pcas.items() for key,attr in (("mean","mean"),("proj","proj"))})
    for la,lb in pairs:
        for n in a.audio_budgets:
            if n>half: continue
            j,k=perm[:n],perm[half:half+n]
            wa=fit_bridge(banks[la],banks[lb],banks["speech"],j,k)
            wi=fit_bridge(banks[la],banks[lb],banks["image"],j,k)
            for name,w in (("speech_disjoint",wa),("image_disjoint",wi),("joint_full",polar(wa+wi))):
                record(rows,ci,"audio",la,lb,name,n,0,w,tests[la],tests[lb],a.seed,a.bootstrap,
                       edge_pairs=4*n if name=="joint_full" else 2*n)
                save_npz(maps/f"{la}-{lb}_{name}_{n}.npz",W=w)
            # Same total paired-edge budget as a single-modality n-per-side bridge.
            m=n//2
            wf=polar(fit_bridge(banks[la],banks[lb],banks["speech"],j[:m],k[:m])+
                     fit_bridge(banks[la],banks[lb],banks["image"],j[m:],k[m:]))
            record(rows,ci,"audio",la,lb,"joint_equal_budget",n,0,wf,tests[la],tests[lb],a.seed,a.bootstrap)
            save_npz(maps/f"{la}-{lb}_joint_equal_budget_{n}.npz",W=wf)
            correct={la+"-"+lb:hits(tests[la]@wa,tests[lb]),lb+"-"+la:hits(tests[lb],tests[la]@wa)}
            for r in range(a.shuffles):
                bad=fit_bridge(banks[la],banks[lb],banks["speech"],j,k,11000+2*r+a.seed)
                record(rows,ci,"audio",la,lb,"wrong_speech",n,0,bad,tests[la],tests[lb],a.seed,a.bootstrap,shuffle=r,ref=correct)
            # Direct text-only and hybrid comparisons use separate bilingual train IDs.
            tx=np.random.default_rng(a.seed+60703).permutation(len(ids["pair"]))
            for p in (10,50):
                x=apply_pca(pcas[la],raw[la]["pair"][tx[:p]])
                y=apply_pca(pcas[lb],raw[lb]["pair"][tx[:p]])
                w=hybrid(banks[la],banks[lb],banks["speech"],j,k,x,y)
                record(rows,ci,"audio",la,lb,"speech_hybrid",n,p,w,tests[la],tests[lb],a.seed,a.bootstrap)
        tx=np.random.default_rng(a.seed+60703).permutation(len(ids["pair"]))
        for p in (10,50):
            w=map_pair(apply_pca(pcas[la],raw[la]["pair"][tx[:p]]),
                       apply_pca(pcas[lb],raw[lb]["pair"][tx[:p]]))
            record(rows,ci,"audio",la,lb,"text_only",0,p,w,tests[la],tests[lb],a.seed,a.bootstrap,edge_pairs=p)
        save_results(out,rows,ci)
    # Missing speech-image edge via text; missing speech-language edge via image.
    for la in ("zh","de","fr"):
        for n in a.audio_budgets:
            if n>half: continue
            j,k=perm[:n],perm[half:half+n]
            for left,right,via in (("speech","image",la),(la,"speech","image")):
                w=fit_bridge(banks[left],banks[right],banks[via],j,k)
                name="via_"+via
                record(rows,ci,"audio",left,right,name,n,0,w,tests[left],tests[right],a.seed,a.bootstrap)
                for r in range(a.shuffles):
                    bad=fit_bridge(banks[left],banks[right],banks[via],j,k,31000+2*r+a.seed)
                    record(rows,ci,"audio",left,right,"wrong_"+name,n,0,bad,tests[left],tests[right],a.seed,a.bootstrap,shuffle=r)
                # Direct paired upper reference, trained on j only.
                direct=map_pair(banks[left][j],banks[right][j])
                record(rows,ci,"audio",left,right,"direct_"+via+"_reference",n,0,direct,tests[left],tests[right],a.seed,a.bootstrap,edge_pairs=n)
        save_results(out,rows,ci)
    (out/"COMPLETE").touch()

def xm_data(a):
    import xm3600_shared.run as xm
    import clip_encoders
    import torch
    c=a.cache/"xm3600"; c.mkdir(exist_ok=True)
    cap=c/"captions.zip"; im=c/"images.tgz"
    xm.download(xm.CAPTIONS_URL,cap)
    with zipfile.ZipFile(cap) as z:
        names=[n for n in z.namelist() if n.endswith("captions.jsonl")]
        if len(names)!=1: raise ValueError("Unexpected XM3600 archive")
        with z.open(names[0]) as f: records=[json.loads(line) for line in f if line.strip()]
    ids=np.array([str(r["image/key"]) for r in records])
    if len(ids)!=3600 or len(set(ids))!=3600: raise ValueError("XM3600 IDs invalid")
    texts={}
    for l in LANGS:
        texts[l]=[]
        for r in records:
            v=r.get(l,{}).get("caption",[])
            if not v or not isinstance(v[0],str) or not v[0].strip(): raise ValueError("Missing XM3600 caption "+l)
            texts[l].append(v[0].strip())
    split=xm.fixed_split(ids,20261130)
    tr=split["train"]
    pool,pair,bank,test=tr[:800],tr[800:1000],tr[1000:],split["test"]
    indices={"pool":pool,"pair":pair,"bank":bank,"test":test}
    if len(np.unique(np.r_[pool,pair,bank,test,split["val"]]))!=3600: raise ValueError("XM split overlap")
    lock=revision_lock(c/"models.json",dict(TEXT_MODELS,image=xm.MODELS["en"]))
    capsha=digest(cap)
    raw={}
    for l in LANGS:
        z=cached(c/f"{l}_text.npz",{"caption_sha":capsha,"ids":ids.tolist(),"lock":lock,"lang":l,"pooling":"v1"},
                 lambda l=l:text_encode(l,texts[l],lock,a))
        if len(z)!=len(ids): raise ValueError("XM text length mismatch")
        raw[l]={k:z[v] for k,v in indices.items()}
    xm.download(xm.IMAGES_URL,im)
    image_sha=digest(im)
    def encode_bank():
        model,_,proc=clip_encoders.load_clip(lock["models"]["image"],lock["revisions"]["image"],a.device)
        images=xm.get_images(im,ids[bank]); chunks=[]
        for j in range(0,len(images),a.batch):
            chunks.append(clip_encoders.encode_images(model,proc,images[j:j+a.batch],a.device))
        del images,model,proc
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return np.concatenate(chunks)
    ib=cached(c/"image_bank.npz",{"archive":image_sha,"ids":ids[bank].tolist(),"lock":lock},encode_bank)
    groups={k:ids[v] for k,v in indices.items()}; audit(raw,ib,groups)
    return raw,ib,groups,lock,{"caption_sha":capsha,"image_sha":image_sha}

def xm_stage(a):
    out=a.out/"xm3600"; out.mkdir(parents=True,exist_ok=True)
    raw,ib,ids,lock,prov=xm_data(a)
    cfg={"dim":a.dim,"seed":a.seed,"budgets":a.xm_budgets,"shuffles":a.shuffles,"bootstrap":a.bootstrap,
         "models":lock,"provenance":prov,"ids":{k:v.tolist() for k,v in ids.items()},
         "note":"Human same-scene captions, not guaranteed translations. Swahili E5 has multilingual pretraining.",
         "script_sha":digest(Path(__file__))}
    freeze_config(out,cfg)
    maps=out/"maps"; maps.mkdir(exist_ok=True)
    ip=fitpca(ib,a.dim); v=apply_pca(ip,ib)
    order=np.random.default_rng(a.seed+7109).permutation(len(ids["pool"]))
    half=len(order)//2; pa_ids=order[:half]; pb_ids=order[half:2*half]
    ix=np.random.default_rng(a.seed+45711).permutation(len(ib))
    tx=np.random.default_rng(a.seed+60703).permutation(len(ids["pair"]))
    rows=[]; ci=[]; manifest=[]
    from reverse_visual_bridge import unpaired
    for la,lb in itertools.combinations(LANGS,2):
        pa=fitpca(raw[la]["pool"][pa_ids],a.dim); pb=fitpca(raw[lb]["pool"][pb_ids],a.dim)
        x={k:apply_pca(pa,z) for k,z in raw[la].items()}
        y={k:apply_pca(pb,z) for k,z in raw[lb].items()}
        tag=la+"-"+lb
        save_npz(maps/f"{tag}_pca.npz",a_mean=pa.mean,a_proj=pa.proj,b_mean=pb.mean,b_proj=pb.proj,
                 a_pool_ids=ids["pool"][pa_ids],b_pool_ids=ids["pool"][pb_ids],image_order=ids["bank"][ix],pair_order=ids["pair"][tx])
        def ev(name,w,n=0,p=0,shuffle=-1,shared=0,edge_pairs=None,ref=None,mx=None,my=None):
            fname=f"{tag}_{name}_i{n}_t{p}_r{shuffle}.npz"
            arr={"W":w}
            if mx is not None: arr.update(mean_x=mx,mean_y=my)
            save_npz(maps/fname,**arr)
            manifest.append({"file":fname,"a":la,"b":lb,"condition":name,"n":n,"p":p,"shuffle":shuffle,
                             "shared":shared,"edge_pairs":edge_pairs})
            xx=x["test"] if mx is None else unit(x["test"]-mx)
            yy=y["test"] if my is None else unit(y["test"]-my)
            return record(rows,ci,"xm3600",la,lb,name,n,p,w,xx,yy,a.seed,a.bootstrap,
                          shuffle=shuffle,shared=shared,edge_pairs=edge_pairs,ref=ref)
        w,mx,my=unpaired(x["pool"][pa_ids],y["pool"][pb_ids],a.seed,a)
        ev("unpaired_rosetta",w,edge_pairs=0,mx=mx,my=my)
        for p in (10,50):
            ev("text_only",map_pair(x["pair"][tx[:p]],y["pair"][tx[:p]]),p=p,edge_pairs=p)
        for n in a.xm_budgets:
            if n>len(ix): continue
            j=ix[:n]
            ev("same_id_text_only",map_pair(x["bank"][j],y["bank"][j]),n,shared=n,edge_pairs=n)
            wz=map_pair(x["bank"][j],v[j]); wd=map_pair(y["bank"][j],v[j])
            ev("visual_shared",wz@wd.T,n,shared=n)
            if 2*n>len(ix): continue
            k=ix[len(ix)//2:len(ix)//2+n]
            w=fit_bridge(x["bank"],y["bank"],v,j,k)
            good=ev("visual_disjoint",w,n)
            for r in range(a.shuffles):
                w=fit_bridge(x["bank"],y["bank"],v,j,k,11000+2*r+a.seed)
                ev("wrong_disjoint",w,n,shuffle=r,ref=good)
            for p in (10,50):
                w=hybrid(x["bank"],y["bank"],v,j,k,x["pair"][tx[:p]],y["pair"][tx[:p]])
                ev("hybrid_disjoint",w,n,p,ref=good)
        save_results(out,rows,ci)
        (out/"map_manifest.json").write_text(json.dumps(manifest,indent=2))
    (out/"COMPLETE").touch()

def flores_stage(a):
    # No calibration or PCA refit on the independent translation benchmark.
    from huggingface_hub import hf_hub_download
    import pandas as pd
    xm=a.out/"xm3600"
    if not (xm/"COMPLETE").exists(): raise RuntimeError("Run XM3600 first")
    cfg=json.loads((xm/"protocol.json").read_text()); lock=cfg["models"]
    if cfg["dim"]!=a.dim: raise ValueError("FLORES dimension must equal XM3600")
    out=a.out/"flores"; out.mkdir(parents=True,exist_ok=True)
    f=Path(hf_hub_download(repo_id=FLORES_REPO,repo_type="dataset",filename="devtest.parquet"))
    df=pd.read_parquet(f,columns=list(FLORES_COLS.values()))
    if len(df)!=1012 or df.isna().any().any(): raise ValueError("Unexpected FLORES devtest data")
    data={}
    cache=a.cache/"flores"; cache.mkdir(exist_ok=True)
    fs=digest(f)
    for l in LANGS:
        texts=df[FLORES_COLS[l]].tolist()
        if not all(isinstance(t,str) and t.strip() for t in texts): raise ValueError("Invalid FLORES text")
        data[l]=cached(cache/f"{l}.npz",{"parquet_sha":fs,"lock":lock,"lang":l,"pooling":"v1"},
                        lambda l=l,texts=texts:text_encode(l,texts,lock,a))
    freeze_config(out,{"source":"FLORES-200 devtest public parquet mirror "+FLORES_REPO,
                        "source_sha":fs,"source_commit":f.parent.name,
                        "xm_protocol_sha":digest(xm/"protocol.json"),"dim":a.dim,
                        "fit_on_flores":False,"n":len(df),"script_sha":digest(Path(__file__))})
    rows=[]; ci=[]; prepared={}
    manifest=json.loads((xm/"map_manifest.json").read_text())
    for item in manifest:
        la,lb=item["a"],item["b"]
        key=(la,lb)
        if key not in prepared:
            with np.load(xm/"maps"/f"{la}-{lb}_pca.npz",allow_pickle=False) as p:
                prepared[key]=(unit((data[la]-p["a_mean"])@p["a_proj"]),
                               unit((data[lb]-p["b_mean"])@p["b_proj"]))
        x,y=prepared[key]
        with np.load(xm/"maps"/item["file"],allow_pickle=False) as m:
            w=m["W"]
            if "mean_x" in m: x=unit(x-m["mean_x"]); y=unit(y-m["mean_y"])
        record(rows,ci,"flores",la,lb,item["condition"],item["n"],item["p"],w,x,y,a.seed,a.bootstrap,
               shuffle=item["shuffle"],shared=item["shared"],edge_pairs=item["edge_pairs"])
    save_results(out,rows,ci); (out/"COMPLETE").touch()

def self_test():
    rng=np.random.default_rng(3); x=unit(rng.normal(size=(120,8)))
    q=polar(rng.normal(size=(8,8))); r=polar(rng.normal(size=(8,8)))
    j=np.arange(50); k=np.arange(60,110)
    w=fit_bridge(x@q,x@r,x,j,k)
    np.testing.assert_allclose(x@q@w,x@r,atol=1e-8)
    assert hits(x@q@w,x@r)["R@1"].all()
    h=hybrid(x@q,x@r,x,j,k,x[:10]@q,x[:10]@r)
    np.testing.assert_allclose(x@q@h,x@r,atol=1e-8)
    assert np.all(derange(50,0)!=np.arange(50))
    print("Synthetic bridge tests passed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("audio","xm3600","flores","all"),default="all")
    p.add_argument("--out",type=Path,default=Path("/workspace/rosetta_modal_validation_d256"))
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_modal_validation_cache"))
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--audio-archive",type=Path)
    p.add_argument("--dim",type=int,default=256); p.add_argument("--seed",type=int,default=0)
    p.add_argument("--audio-budgets",type=int,nargs="+",default=[50,100,200,400,500,1000])
    p.add_argument("--xm-budgets",type=int,nargs="+",default=[50,100,200,400,500,600])
    p.add_argument("--shuffles",type=int,default=3); p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--batch",type=int,default=24); p.add_argument("--audio-batch",type=int,default=8)
    p.add_argument("--restarts",type=int,default=5); p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--device",default="cuda"); p.add_argument("--self-test",action="store_true")
    a=p.parse_args(); self_test()
    if a.self_test: return
    if min(a.dim,a.batch,a.audio_batch,a.shuffles,a.bootstrap,a.restarts,a.iterations)<1 or a.seed<0: p.error("Invalid settings")
    for name in ("audio_budgets","xm_budgets"):
        v=getattr(a,name)
        if min(v)<2 or len(v)!=len(set(v)): p.error("Invalid budgets "+name)
        setattr(a,name,sorted(v))
    import torch
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True); a.cache.mkdir(parents=True,exist_ok=True)
    stages=("audio","xm3600","flores") if a.stage=="all" else (a.stage,)
    for stage in stages:
        if (a.out/stage/"COMPLETE").exists():
            print("Already complete",stage,"; use a fresh --out to change settings",flush=True); continue
        print("START",stage,flush=True)
        {"audio":audio_stage,"xm3600":xm_stage,"flores":flores_stage}[stage](a)
        print("COMPLETE",stage,flush=True)
    print("Requested stages finished",flush=True)

if __name__=="__main__": main()
