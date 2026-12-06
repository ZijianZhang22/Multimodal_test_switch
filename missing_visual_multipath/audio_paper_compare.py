#!/usr/bin/env python3
"""Matched-feature ablation on existing Flickr8k IDs; export inputs for upstream GCPA."""
from __future__ import annotations
import argparse, json, math, re, tarfile
from pathlib import Path
import numpy as np
from audio_target_retrieval import read_npz, read_json
from modal_validation import ROOT,AUDIO_MODEL,AUDIO_MD5,signature,digest,save_npz,save_csv,unit,polar,cov,revision_lock,file_md5
from audio_stronger import cca,ridge,gpa,gcca,csls,ranks,measures

def cached(path,key,fn):
    sig=signature(key)
    if path.exists():
        f=read_npz(path)
        if str(f["signature"])!=sig: raise ValueError("Cache mismatch "+str(path))
        return f["embedding"]
    x=fn()
    if not np.isfinite(x).all(): raise ValueError("Nonfinite features")
    save_npz(path,signature=np.asarray(sig),embedding=x)
    return x

def extract(a,ids):
    archive=a.cache/"flickr_audio.tar.gz"
    if not archive.is_file(): raise FileNotFoundError(archive)
    dest=a.out/"wav_extra"; dest.mkdir(exist_ok=True)
    mark=dest/"EXTRACTED"; token=signature(ids.tolist())
    if not mark.exists() or mark.read_text()!=token:
        if file_md5(archive)!=AUDIO_MD5: raise ValueError("Archive MD5 mismatch")
        wanted=set(ids)
        with tarfile.open(archive,"r|gz") as tar:
            for item in tar:
                name=Path(item.name).name
                m=re.fullmatch(r"([A-Za-z0-9_-]+)_([1-4])\.wav",name)
                if not item.isfile() or not m or m[1] not in wanted: continue
                if item.size>10_000_000: raise ValueError("Unexpected WAV size")
                p=dest/name
                if p.exists(): continue
                f=tar.extractfile(item)
                if f is None: raise ValueError("Unreadable WAV")
                tmp=p.with_suffix(".part"); tmp.write_bytes(f.read()); tmp.replace(p)
        mark.write_text(token)
    mask=np.asarray([[ (dest/(im+"_"+str(k)+".wav")).is_file() for k in range(1,5)] for im in ids])
    print("Four extra WAV coverage",mask.sum(),"/",mask.size,flush=True)
    return dest,mask

def speech_extra(a,ids,dest,mask,lock):
    import torch
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor,HubertModel
    rev=lock["revisions"]["speech"]
    proc=AutoFeatureExtractor.from_pretrained(AUDIO_MODEL,revision=rev)
    net=HubertModel.from_pretrained(AUDIO_MODEL,revision=rev).eval().to(a.device)
    out=np.zeros((len(ids),4,net.config.hidden_size),np.float32)
    indices=np.argwhere(mask)
    with torch.inference_mode():
        for j in range(0,len(indices),a.audio_batch):
            ix=indices[j:j+a.audio_batch]; waves=[]
            for i,k in ix:
                rate,x=wavfile.read(dest/(ids[i]+"_"+str(k+1)+".wav"))
                if np.issubdtype(x.dtype,np.integer):
                    lim=np.iinfo(x.dtype); x=x.astype(np.float32)
                    x=(x-(lim.max+1)/2)/((lim.max+1)/2) if lim.min==0 else x/max(abs(lim.min),lim.max)
                else: x=x.astype(np.float32)
                if x.ndim==2:x=x.mean(1)
                if rate!=16000:
                    g=math.gcd(rate,16000); x=resample_poly(x,16000//g,rate//g).astype(np.float32)
                if len(x)<400 or not np.isfinite(x).all():raise ValueError("Invalid audio")
                waves.append(x)
            b=proc(waves,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors="pt")
            m=b.attention_mask.to(a.device)
            h=net(input_values=b.input_values.to(a.device),attention_mask=m).last_hidden_state.float()
            length=net._get_feat_extract_output_lengths(m.sum(1)).clamp(1,h.shape[1])
            keep=(torch.arange(h.shape[1],device=h.device)[None,:]<length[:,None]).unsqueeze(-1)
            z=((h*keep).sum(1)/keep.sum(1).clamp_min(1)).cpu().numpy()
            out[ix[:,0],ix[:,1]]=z
            if j%(a.audio_batch*40)==0:print("Extra audio",j,"/",len(indices),flush=True)
    del net,proc
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return out

def bert(a,ids,captions,lock):
    import torch
    from transformers import AutoTokenizer,AutoModel
    name=lock["models"]["bert"]; rev=lock["revisions"]["bert"]
    tok=AutoTokenizer.from_pretrained(name,revision=rev)
    net=AutoModel.from_pretrained(name,revision=rev).to(a.device).eval()
    texts=[captions[(im,k)] for im in ids for k in range(5)]
    out=[]
    with torch.inference_mode():
        for j in range(0,len(texts),a.batch):
            b=tok(texts[j:j+a.batch],padding=True,truncation=True,max_length=128,return_tensors="pt").to(a.device)
            h=net(**b).last_hidden_state.float(); m=b.attention_mask.unsqueeze(-1)
            out.append(((h*m).sum(1)/m.sum(1).clamp_min(1)).cpu().numpy())
    del net,tok
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return np.concatenate(out).reshape(len(ids),5,-1)

def dino(a,ids,lock):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor,AutoModel
    name=lock["models"]["dino"]; rev=lock["revisions"]["dino"]
    proc=AutoImageProcessor.from_pretrained(name,revision=rev)
    net=AutoModel.from_pretrained(name,revision=rev).to(a.device).eval()
    out=[]
    with torch.inference_mode():
        for j in range(0,len(ids),a.batch):
            pics=[]
            for im in ids[j:j+a.batch]:
                with Image.open(a.work/"raw/images"/(im+".jpg")) as p:pics.append(p.convert("RGB"))
            b=proc(images=pics,return_tensors="pt").to(a.device)
            out.append(net(**b).last_hidden_state[:,0].float().cpu().numpy())
            if j%(a.batch*20)==0:print("DINO",j,"/",len(ids),flush=True)
    del net,proc
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return np.concatenate(out)

def features(a):
    src=a.root/"audio"
    if not (src/"COMPLETE").exists():raise RuntimeError("Complete original audio first")
    cfg=read_json(src/"protocol.json"); p=read_npz(src/"pca.npz")
    d=read_npz(a.work/"features.npz"); s=read_npz(a.cache/"speech_features.npz")
    bank=np.r_[d["i_bank_ids"],d["i_bridge_ids"]].astype(str); test=d["i_test_ids"].astype(str)
    ids=np.r_[bank,test]
    if len(set(ids))!=len(ids):raise ValueError("Duplicate IDs")
    if str(s["signature"])!=signature({"archive_md5":AUDIO_MD5,"model":cfg["speech_model"],"ids":ids.tolist(),"caption_index":0,"pooling":"masked_mean_last_hidden","rate":16000}):raise ValueError("Speech cache mismatch")
    if not np.array_equal(bank[s["available"][:len(bank)].astype(bool)],p["bank_ids"].astype(str)):raise ValueError("Bank order mismatch")
    if not np.array_equal(test[s["available"][len(bank):].astype(bool)],p["test_ids"].astype(str)):raise ValueError("Test order mismatch")
    from prepare_real import parse_captions
    caption_file=a.work/"raw/flickr8kenc.caption.txt"
    caps=parse_captions(caption_file.read_text(encoding="utf-8"))
    dest,mask=extract(a,ids)
    keep=s["available"].astype(bool)&mask.all(1)&np.asarray([all((im,k) in caps for k in range(5)) for im in ids])
    print("Complete five-caption IDs",keep[:len(bank)].sum(),keep[len(bank):].sum(),flush=True)
    if keep[:len(bank)].sum()<1400 or keep[len(bank):].sum()<900:raise ValueError("Insufficient complete five-caption coverage")
    extras=cached(a.out/"audio_extra.npz",{"ids":ids.tolist(),"mask":mask.tolist(),"model":cfg["speech_model"],"archive":AUDIO_MD5,"pooling":"masked_mean_last_hidden"},lambda:speech_extra(a,ids,dest,mask,cfg["speech_model"]))
    lock=revision_lock(a.out/"new_models.json",{"bert":"google-bert/bert-base-uncased","dino":"facebook/dinov2-base"})
    ix=ids[keep]
    be=cached(a.out/"bert5.npz",{"ids":ix.tolist(),"captions":digest(caption_file),"model":lock,"pooling":"masked_mean_last_hidden"},lambda:bert(a,ix,caps,lock))
    di=cached(a.out/"dino.npz",{"ids":ix.tolist(),"model":lock,"source":digest(a.work/"features.npz"),"pooling":"cls"},lambda:dino(a,ix,lock))
    clip=np.vstack([d["i_bank"],d["i_bridge"],d["i_test"]])[keep]
    one=s["embedding"][keep]; five=(one+extras[keep].sum(1))/5.
    is_train=np.arange(len(ids))[keep]<len(bank)
    data={"ids":ix,"is_train":is_train,"audio1":one,"audio5":five,"bert1":be[:,0],"bert5":be.mean(1),"clip":clip,"dino":di}
    save_npz(a.out/"features.npz",**data)
    (a.out/"feature_protocol.json").write_text(json.dumps({"speech_model":cfg["speech_model"],"new_models":lock,"source_protocol_sha":digest(src/"protocol.json"),"feature_sha":digest(a.out/"features.npz"),"caption_aggregation":"mean of 5 raw pooled embeddings; fixed complete-case IDs in all conditions","train_count":int(is_train.sum()),"test_count":int((~is_train).sum()),"clip":"original frozen CLIP image features"},indent=2))
    print("COMPLETE features",flush=True)

def preprocess(raw,train,dim,standardize):
    mean=raw[train].mean(0); z=raw-mean
    _,_,vt=np.linalg.svd(z[train],full_matrices=False)
    if dim>len(vt):raise ValueError("PCA rank insufficient")
    z=z@vt[:dim].T
    if standardize:z=z/np.maximum(z[train].std(0),1e-8)
    return unit(z)

def evaluate(a):
    data=read_npz(a.out/"features.npz")
    train=np.flatnonzero(data["is_train"]); test=np.flatnonzero(~data["is_train"])
    order=np.random.default_rng(a.seed+55271).permutation(train)
    val=order[-a.val_pairs:]; fit=order[:-a.val_pairs]
    budgets=sorted(set([n for n in a.budgets if n<=len(fit)]+[len(fit)]))
    rows=[]; choices=[]
    def add(setting,dim,standard,n,label,x,y,ids,extra=None):
        r=unit(x[ids])@unit(y[ids]).T
        for metric,s in (("cosine",r),("csls",csls(r))):
            rr=ranks(s)
            for i,direction in enumerate((label[0]+"->"+label[1],label[1]+"->"+label[0])):
                rows.append(dict(setting=setting,dim=dim,standardize=standard,train_pairs=n,method=label[2],split=extra or "test",direction=direction,scoring=metric,n_gallery=len(ids),**measures(rr[i])))
    for ac,bc in [(1,1),(5,1),(1,5),(5,5)]:
        setting=f"audio{ac}_bert{bc}"
        raw={"audio":data[f"audio{ac}"],"bert":data[f"bert{bc}"],"clip":data["clip"],"dino":data["dino"]}
        dims=a.dims if (ac,bc)==(5,5) else [256]
        for dim in dims:
            for standard in (False,True):
                z={l:preprocess(v,fit,dim,standard) for l,v in raw.items()}
                names=list(z)
                for n in budgets:
                    ix=fit[:n]
                    for l in ("clip","dino","bert"):
                        x,y=z["audio"],z[l]; eye=np.eye(dim)
                        pool=[("PW",polar(cov(x[ix],y[ix])),eye,0.)]
                        for reg in (.01,.1,1.):
                            pool.extend([("ridge_forward",ridge(x[ix],y[ix],reg),eye,reg),("ridge_reverse",eye,ridge(y[ix],x[ix],reg),reg)])
                            A,B=cca(x[ix],y[ix],reg);pool.append(("CCA",A,B,reg))
                        # Select the regularized pairwise baseline on validation ONLY.
                        best=max(pool,key=lambda v: .5*(ranks(csls(unit(x[val]@v[1])@unit(y[val]@v[2]).T))==1).mean()+.5*(ranks(csls(unit(x[val]@v[1])@unit(y[val]@v[2]).T))<=10).mean())
                        for label,(_,A,B,reg) in (("PW",pool[0]),("selected_pairwise",best)):
                            add(setting,dim,standard,n,("audio",l,label),x@A,y@B,test)
                        choices.append(dict(setting=setting,dim=dim,standardize=standard,n=n,target=l,method=best[0],reg=best[3]))
                    for method,fun in (("GPA_local",gpa),("GCCA_local",gcca)):
                        ws=fun([z[l][ix] for l in names])
                        u={l:z[l]@w for l,w in zip(names,ws)}
                        for l in ("clip","dino","bert"):add(setting,dim,standard,n,("audio",l,method),u["audio"],u[l],test)
                    print(setting,dim,standard,n,"complete",flush=True)
                save_csv(a.out/"retrieval.csv",rows);save_csv(a.out/"selected_methods.csv",choices)
                # Export unnormalized PCA (paper implementation standardizes internally).
                if standard is False and (ac,bc)==(5,5):
                    exp={}
                    for l,v in raw.items():
                        mu=v[fit].mean(0);zz=v-mu;_,_,vt=np.linalg.svd(zz[fit],full_matrices=False); zz=(zz@vt[:dim].T).astype(np.float32)
                        exp[l+"_train"]=zz[fit];exp[l+"_test"]=zz[test]
                    save_npz(a.out/f"official_input_{dim}.npz",**exp,train_ids=data["ids"][fit],test_ids=data["ids"][test])
    (a.out/"COMPLETE").touch()
    print("COMPLETE paper comparison ablation",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/rosetta_modal_validation_d256"))
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_modal_validation_cache"))
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--out",type=Path,default=Path("/workspace/audio_paper_compare"))
    p.add_argument("--stage",choices=["all","features","evaluate"],default="all")
    p.add_argument("--dims",nargs="+",type=int,default=[128,256,512])
    p.add_argument("--budgets",nargs="+",type=int,default=[1000])
    p.add_argument("--val-pairs",type=int,default=200);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--audio-batch",type=int,default=8);p.add_argument("--batch",type=int,default=24)
    p.add_argument("--device",default="cuda")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.stage in ("all","features"):
        if not (a.out/"features.npz").exists():features(a)
        else:print("Reusing feature bundle",flush=True)
    if a.stage in ("all","evaluate"):evaluate(a)

if __name__=="__main__":main()
