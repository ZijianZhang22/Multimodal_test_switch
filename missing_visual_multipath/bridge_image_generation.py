#!/usr/bin/env python3
"""Frozen Kandinsky image synthesis from disjoint Flickr alignment edges.
Direct text-image and missing text-image via English are separate conditions.
No target-language/image paired loss in missing-edge route. Decoder readout
uses training images only, paired across two frozen image encoders.
"""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw
from modal_validation import ROOT,unit,polar,cov,fitpca,apply_pca,save_csv,save_npz,freeze_config,digest,signature,revision_lock
from reverse_visual_extended import load_flickr,audit,ridge,derange
from prepare_real import parse_captions
import clip_encoders

PRIOR="kandinsky-community/kandinsky-2-2-prior"
DECODER="kandinsky-community/kandinsky-2-2-decoder"

def mapping(x,y,method):
    return polar(cov(x,y)) if method=="orthogonal" else ridge(x,y,1.)

def readout(x,y):
    # Fit in native (unnormalized) decoder coordinates. No test statistics.
    x=unit(x); mx=x.mean(0); my=y.mean(0)
    w=ridge(x-mx,y-my,.1)
    return lambda z: (unit(z)-mx)@w+my

def npz(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}

def image_path(a,i):return a.work/"raw"/"images"/(str(i)+".jpg")

def pictures(a,ids):
    out=[]
    for i in ids:
        with Image.open(image_path(a,i)) as p:out.append(p.convert("RGB"))
    return out

@torch.inference_mode()
def native_features(a,train_ids,test_ids,lock):
    from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
    sig=signature({"prior":lock["revisions"]["prior"],"train":train_ids.tolist(),"test":test_ids.tolist(),
                   "image_sha":[digest(image_path(a,i)) for i in np.r_[train_ids,test_ids]]})
    path=a.out/"native_features.npz"
    if path.exists():
        q=npz(path)
        if str(q["signature"])!=sig:raise ValueError("Native feature cache mismatch")
        return q["train"],q["test"],q["negative"]
    rev=lock["revisions"]["prior"]
    m=CLIPVisionModelWithProjection.from_pretrained(PRIOR,subfolder="image_encoder",revision=rev,torch_dtype=torch.float16).to(a.device).eval()
    p=CLIPImageProcessor.from_pretrained(PRIOR,subfolder="image_processor",revision=rev)
    def encode(ids):
        chunks=[]
        for j in range(0,len(ids),a.encode_batch):
            inputs=p(images=pictures(a,ids[j:j+a.encode_batch]),return_tensors="pt")
            chunks.append(m(pixel_values=inputs.pixel_values.to(a.device,dtype=m.dtype)).image_embeds.float().cpu().numpy())
            if j%128==0: print("Native image encoding",j,len(ids),flush=True)
        return np.concatenate(chunks)
    tr,te=encode(train_ids),encode(test_ids)
    size=m.config.image_size
    neg=m(pixel_values=torch.zeros(1,3,size,size,device=a.device,dtype=m.dtype)).image_embeds.float().cpu().numpy()
    del m,p
    torch.cuda.empty_cache()
    save_npz(path,signature=np.asarray(sig),train=tr,test=te,negative=neg)
    return tr,te,neg

def load(a):
    a.dims=[a.dim];a.cache.mkdir(parents=True,exist_ok=True)
    raw,ib,ids,prov,_,ifit=load_flickr(a);audit(raw,ib,ids)
    d=npz(a.work/"features.npz")
    eid=np.r_[d["e_bank_ids"],d["e_bridge_ids"]].astype(str)
    if not np.array_equal(eid,ids["bank"]):raise ValueError("English bank order mismatch")
    for key,split in [("e_pair_ids","pair"),("e_test_ids","test"),("i_test_ids","test")]:
        if not np.array_equal(d[key].astype(str),ids[split]):raise ValueError("ID mismatch "+key)
    order=np.random.default_rng(a.seed+45711).permutation(len(ib))
    if 2*a.pairs>len(order) or a.pairs>len(ids["pair"]):raise ValueError("Insufficient pairs")
    j,k=order[:a.pairs],order[len(order)//2:len(order)//2+a.pairs]
    if np.intersect1d(j,k).size:raise AssertionError("Overlap")
    t=np.random.default_rng(a.seed+60703).permutation(len(ids["pair"]))[:a.pairs]
    caps=parse_captions((a.work/"raw/flickr8kenc.caption.txt").read_text(encoding="utf-8"))
    eligible=[i for i,s in enumerate(ids["test"]) if all((s,c) in caps for c in range(5))]
    if len(eligible)<a.n:raise ValueError("Not enough test references")
    ix=np.sort(np.random.default_rng(a.seed+123).choice(eligible,a.n,replace=False))
    ip=fitpca(ifit,a.dim);v=apply_pca(ip,ib);vt=apply_pca(ip,d["i_test"][ix])
    ep=fitpca(np.vstack([d["e_bank"],d["e_bridge"]]),a.dim)
    eb=apply_pca(ep,np.vstack([d["e_bank"],d["e_bridge"]]))
    et=apply_pca(ep,d["e_test"][ix]);pt=apply_pca(ep,d["e_pair"])
    z={}
    for l,r in raw.items():
        p=fitpca(r["pool"],a.dim)
        z[l]={s:apply_pca(p,x) for s,x in r.items()}
    testids=ids["test"][ix]
    lock=revision_lock(a.out/"models.json",{"prior":PRIOR,"decoder":DECODER})
    freeze_config(a.out,{"script_sha":digest(Path(__file__)),"provenance":prov,"models":lock,
      "dim":a.dim,"seed":a.seed,"pairs_per_edge":a.pairs,"n":a.n,"steps":a.steps,"guidance":a.guidance,
      "size":a.size,"languages":a.languages,"batch":a.gen_batch,
      "source_ids":eid[j].tolist(),"image_english_ids":eid[k].tolist(),"text_english_ids":ids["pair"][t].tolist(),
      "test_ids":testids.tolist(),"ridge_reg":1.,"readout_reg":.1,
      "note":"Native readout uses same training image IDs k for both methods; missing route uses language-English pair split and image-English k, never target-language/image pairs. English CLIP has pretrained image alignment. German/French and Chinese pair split are MT; held-out Chinese human translation."})
    native,oracle,negative=native_features(a,eid[k],testids,lock)
    conds={"reference/image_oracle":oracle,"reference/mean_image":np.repeat(native.mean(0,keepdims=True),a.n,axis=0)}
    base=readout(v[k],native)
    conds["reference/image_readout"]=base(vt)
    for method in ("orthogonal","ridge_common"):
        # Image space direct reference, and English pivot for genuine missing edge.
        B=mapping(v[k],eb[k],method)
        reader=readout(v[k]@B,native)
        E=mapping(eb[k],v[k],method)
        conds[method+"/en_image_reference"]=base(et@E)
        for l in a.languages:
            r=z[l]
            A=mapping(r["bank"][j],v[j],method)
            conds[method+"/"+l+"_direct_image"]=base(r["test"][ix]@A)
            A=mapping(r["pair"][t],pt[t],method)
            conds[method+"/"+l+"_missing_image"]=reader(r["test"][ix]@A)
            A=mapping(r["pair"][t],pt[t[derange(len(t),a.seed+991)]],method)
            conds[method+"/"+l+"_wrong_anchor"]=reader(r["test"][ix]@A)
    for name,x in conds.items():
        if x.shape!=oracle.shape or not np.isfinite(x).all():raise ValueError("Bad decoder input "+name)
    refs=[[caps[(i,c)] for c in range(5)] for i in testids]
    return conds,negative,testids,refs,lock

@torch.inference_mode()
def generate(a,conds,negative,ids,lock):
    from diffusers import KandinskyV22Pipeline
    pipe=KandinskyV22Pipeline.from_pretrained(DECODER,revision=lock["revisions"]["decoder"],torch_dtype=torch.float16).to(a.device)
    pipe.set_progress_bar_config(disable=True)
    for name,vec in conds.items():
        folder=a.out/"images"/name;folder.mkdir(parents=True,exist_ok=True)
        remaining=[i for i,s in enumerate(ids) if not (folder/(s+".png")).exists()]
        for j in range(0,len(remaining),a.gen_batch):
            ix=remaining[j:j+a.gen_batch]
            x=torch.as_tensor(vec[ix],device=a.device,dtype=torch.float16)
            neg=torch.as_tensor(negative,device=a.device,dtype=x.dtype).repeat(len(ix),1)
            # Same per-test-example random seed across all conditions.
            generators=[torch.Generator(device=a.device).manual_seed(a.seed*100000+int(i)+42) for i in ix]
            imgs=pipe(image_embeds=x,negative_image_embeds=neg,height=a.size,width=a.size,
                      num_inference_steps=a.steps,guidance_scale=a.guidance,generator=generators).images
            if len(imgs)!=len(ix):raise RuntimeError("Decoder output count mismatch")
            for i,img in zip(ix,imgs):
                path=folder/(ids[i]+".png");tmp=path.with_suffix(".tmp.png");img.save(tmp);tmp.replace(path)
            print("Generate",name,min(j+len(ix),len(remaining)),"/",len(remaining),flush=True)
    del pipe
    torch.cuda.empty_cache()

@torch.inference_mode()
def evaluate(a,conds,ids,refs):
    lock=json.loads((a.work/"model_revisions.json").read_text())
    m,t,p=clip_encoders.load_clip(lock["models"]["i"],lock["revisions"]["i"],a.device)
    def imencode(paths):
        chunks=[]
        for j in range(0,len(paths),a.encode_batch):
            pics=[]
            for q in paths[j:j+a.encode_batch]:
                with Image.open(q) as im:pics.append(im.convert("RGB"))
            chunks.append(clip_encoders.encode_images(m,p,pics,a.device))
        return unit(np.concatenate(chunks))
    texts=[r for row in refs for r in row]
    txt=unit(np.concatenate([clip_encoders.encode_texts(m,t,texts[j:j+a.encode_batch],a.device) for j in range(0,len(texts),a.encode_batch)]))
    txt=txt.reshape(len(ids),5,-1)
    real=imencode([image_path(a,i) for i in ids])
    rows=[];details=[];scores={}
    for name in conds:
        f=imencode([a.out/"images"/name/(i+".png") for i in ids])
        s=np.einsum("nd,nkd->nk",f,txt)
        ci=s.mean(1);cr=(f*real).sum(1)
        scores[name]=ci
        rows.append({"condition":name,"n":len(ids),"clip_cosine_caption0":float(s[:,0].mean()),
          "clip_cosine_5ref_mean":float(ci.mean()),"clip_cosine_reference_image":float(cr.mean()),
          "condition_norm":float(np.linalg.norm(conds[name],axis=1).mean())})
        for i,sid in enumerate(ids):
            details.append({"condition":name,"id":sid,"reference":refs[i][0],"clip_cosine_caption0":float(s[i,0]),
             "clip_cosine_5ref_mean":float(ci[i]),"clip_cosine_reference_image":float(cr[i])})
        print(rows[-1],flush=True)
    cirows=[]
    for l in a.languages:
        for c in ("direct_image","missing_image","wrong_anchor"):
            suffix="/"+l+"_"+c
            d=scores["ridge_common"+suffix]-scores["orthogonal"+suffix]
            boots=np.random.default_rng(a.seed+666).choice(d,(1000,len(d))).mean(1)
            cirows.append({"language":l,"condition":c,"ridge_minus_orthogonal":float(d.mean()),
              "ci_low":float(np.quantile(boots,.025)),"ci_high":float(np.quantile(boots,.975))})
    save_csv(a.out/"image_generation_metrics.csv",rows);save_csv(a.out/"per_image_scores.csv",details)
    save_csv(a.out/"paired_bootstrap.csv",cirows)

def contact_sheet(a,ids):
    names=["reference/image_oracle"]+[m+"/"+l+"_missing_image" for l in a.languages for m in ("orthogonal","ridge_common")]
    n=min(8,len(ids));w=192;h=220
    board=Image.new("RGB",(w*(len(names)+1),h*n+40),"white");draw=ImageDraw.Draw(board)
    labels=["Original"]+[x.replace("reference/","").replace("orthogonal/","orth ").replace("ridge_common/","ridge ").replace("_missing_image","") for x in names]
    for c,l in enumerate(labels):draw.text((c*w+5,10),l,fill="black")
    for r,s in enumerate(ids[:n]):
        paths=[image_path(a,s)]+[a.out/"images"/name/(s+".png") for name in names]
        for c,p in enumerate(paths):
            with Image.open(p) as im:board.paste(ImageOps.contain(im.convert("RGB"),(w-6,h-8)),(c*w+3,40+r*h))
    board.save(a.out/"comparison.jpg",quality=90)

def self_test():
    rng=np.random.default_rng(1);x=unit(rng.normal(size=(100,8)));y=rng.normal(size=(100,12))
    assert readout(x,y)(x[:3]).shape==(3,12)
    assert mapping(x,x,"ridge_common").shape==(8,8)
    print("Synthetic shape checks passed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--out",type=Path,default=Path("/workspace/bridge_image_generation"))
    p.add_argument("--dim",type=int,default=256);p.add_argument("--pairs",type=int,default=1000)
    p.add_argument("--n",type=int,default=50);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--steps",type=int,default=25);p.add_argument("--guidance",type=float,default=4.)
    p.add_argument("--size",type=int,default=512);p.add_argument("--gen-batch",type=int,default=2)
    p.add_argument("--batch",type=int,default=16);p.add_argument("--encode-batch",type=int,default=8)
    p.add_argument("--languages",nargs="+",choices=["zh","de","fr"],default=["zh","de","fr"])
    p.add_argument("--device",default="cuda");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if a.device!="cuda" or not torch.cuda.is_available():p.error("CUDA required")
    if min(a.dim,a.pairs,a.n,a.steps,a.gen_batch,a.batch,a.encode_batch)<2 or a.size%64:p.error("Invalid settings")
    a.out.mkdir(parents=True,exist_ok=True)
    conds,negative,ids,refs,lock=load(a)
    generate(a,conds,negative,ids,lock);evaluate(a,conds,ids,refs);contact_sheet(a,ids)
    (a.out/"COMPLETE").touch();print("COMPLETE image generation",flush=True)

if __name__=="__main__":main()
