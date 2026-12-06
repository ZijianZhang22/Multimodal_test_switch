#!/usr/bin/env python3
"""Downstream tests of frozen-feature bridge geometry.
Generation: English-only prefix adapter, indirect multilingual inputs.
Classification: CIFAR-10, no classifier training / target class examples.
All maps fitted on disjoint Flickr bank or pair IDs, never on downstream tests.
"""
from __future__ import annotations
import argparse,json,math,re
from pathlib import Path
import numpy as np
from modal_validation import ROOT,unit,polar,cov,fitpca,apply_pca,save_csv,save_npz,freeze_config,signature,digest,revision_lock
from reverse_visual_extended import load_flickr,audit,ridge,derange

def read_npz(p):
    with np.load(p,allow_pickle=False) as f: return {k:f[k].copy() for k in f.files}

def read_json(p): return json.loads(p.read_text())
import torch

def mapper(x,y,method):
    if method=="orthogonal": return polar(cov(x,y))
    if method=="ridge_common":return ridge(x,y,1.)
    raise ValueError(method)

def data(a):
    a.cache=a.flickr_cache
    a.cache.mkdir(parents=True,exist_ok=True)
    raw,im,ids,prov,_,ifit=load_flickr(a)
    audit(raw,im,ids)
    d=read_npz(a.work/"features.npz")
    e=np.vstack([d["e_bank"],d["e_bridge"]])
    eid=np.r_[d["e_bank_ids"],d["e_bridge_ids"]].astype(str)
    if not np.array_equal(eid,ids["bank"]):raise ValueError("English bank order mismatch")
    if not np.array_equal(d["e_test_ids"].astype(str),ids["test"]):raise ValueError("English test order mismatch")
    fitids=np.r_[d["e_pair_ids"],d["e_extra_ids"]].astype(str)
    if len(set(fitids))!=len(fitids) or set(fitids)&(set(eid)|set(ids["test"])):raise ValueError("Decoder train ID overlap")
    enfit=np.vstack([d["e_pair"],d["e_extra"]])
    order=np.random.default_rng(a.seed+45711).permutation(len(im))
    if a.pairs<2 or 2*a.pairs>len(order):raise ValueError("Insufficient disjoint bank pairs")
    j,k=order[:a.pairs],order[len(order)//2:len(order)//2+a.pairs]
    if np.intersect1d(j,k).size:raise ValueError("Overlapping edges")
    ip=fitpca(ifit,a.dim);v=apply_pca(ip,im)
    ep=fitpca(enfit,a.dim)
    eb,ef,et=[apply_pca(ep,x) for x in (e,enfit,d["e_test"])]
    pc={l:fitpca(raw[l]["pool"],a.dim) for l in raw}
    z={l:{s:apply_pca(pc[l],x) for s,x in q.items()} for l,q in raw.items()}
    freeze_config(a.out,{"seed":a.seed,"dim":a.dim,"pairs_per_edge":a.pairs,
        "epochs":a.epochs,"prefix":a.prefix,"batch":a.batch,"decoder":a.decoder,
        "cifar_n":a.cifar_n,"generation_n":a.generation_n,"source_provenance":prov,
        "script_sha":digest(Path(__file__)),"bank_source_ids":eid[j].tolist(),
        "bank_target_ids":eid[k].tolist(),"decoder_train_ids":fitids.tolist(),
        "test_ids":ids["test"].tolist(),"note":"No direct multilingual-English paired training for indirect methods. Decoder sees English-only feature/caption pairs; English encoder is native CLIP paired with image tower from pretraining. CIFAR labels evaluation only. Ridge reg fixed at 1 from previous experiments."})
    return raw,z,pc,ip,v,eb,ef,et,fitids,ids,j,k,d

def prefix_net(d,h,p):
    return torch.nn.Sequential(torch.nn.Linear(d,512),torch.nn.Tanh(),torch.nn.Linear(512,h*p))

def make_prefix(net,x,p,h):
    return net(x).reshape(len(x),p,h)

def fit_adapter(a,lm,tok,x,texts,path):
    if len(x)!=len(texts):raise ValueError("Decoder input mismatch")
    torch.manual_seed(a.seed+111)
    net=prefix_net(x.shape[1],lm.config.hidden_size,a.prefix).to(a.device)
    if path.exists():
        net.load_state_dict(torch.load(path,map_location=a.device,weights_only=True))
        return net.eval()
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
    x=torch.as_tensor(x,dtype=torch.float32)
    # Append actual EOS before padding; padding and prefix positions have no loss.
    ids=[tok.encode(t,add_special_tokens=False,truncation=True,max_length=39)+[tok.eos_token_id] for t in texts]
    logs=[]
    for epoch in range(a.epochs):
        order=np.random.default_rng(a.seed+epoch+555).permutation(len(x))
        net.train();losses=[]
        for j in range(0,len(x),a.batch):
            ix=order[j:j+a.batch]; seq=[ids[i] for i in ix]
            width=max(map(len,seq)); t=torch.full((len(ix),width),tok.eos_token_id,dtype=torch.long,device=a.device)
            mask=torch.zeros_like(t)
            for b,s in enumerate(seq):
                t[b,:len(s)]=torch.tensor(s,device=a.device);mask[b,:len(s)]=1
            pref=make_prefix(net,x[ix].to(a.device),a.prefix,lm.config.hidden_size)
            inputs=torch.cat([pref,lm.get_input_embeddings()(t)],1)
            attention=torch.cat([torch.ones((len(ix),a.prefix),dtype=mask.dtype,device=a.device),mask],1)
            labels=torch.cat([torch.full((len(ix),a.prefix),-100,dtype=torch.long,device=a.device),t.masked_fill(mask==0,-100)],1)
            loss=lm(inputs_embeds=inputs,attention_mask=attention,labels=labels,use_cache=False).loss
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            losses.append(float(loss.detach()))
        logs.append({"epoch":epoch+1,"loss":float(np.mean(losses))})
        print(path.stem,"epoch",epoch+1,"loss",logs[-1]["loss"],flush=True)
    tmp=path.with_suffix(".partial.pt");torch.save(net.state_dict(),tmp);tmp.replace(path)
    save_csv(path.with_suffix(".csv"),logs)
    return net.eval()

@torch.no_grad()
def generate(a,lm,tok,net,x):
    result=[]
    for j in range(0,len(x),a.batch):
        pref=make_prefix(net,torch.as_tensor(x[j:j+a.batch],dtype=torch.float32,device=a.device),a.prefix,lm.config.hidden_size)
        # Use explicit greedy decoding to avoid transformers inputs_embeds generation API variation.
        seq=pref;finished=torch.zeros(len(pref),dtype=torch.bool,device=a.device);pieces=[]
        for _ in range(32):
            logits=lm(inputs_embeds=seq,use_cache=False).logits[:,-1]
            nxt=logits.argmax(-1)
            nxt=torch.where(finished,torch.full_like(nxt,tok.eos_token_id),nxt)
            pieces.append(nxt);finished|=nxt.eq(tok.eos_token_id)
            if finished.all():break
            seq=torch.cat([seq,lm.get_input_embeddings()(nxt[:,None])],1)
        result.extend(tok.batch_decode(torch.stack(pieces,1),skip_special_tokens=True))
    return [s.strip() for s in result]

def quality(pred,refs):
    import sacrebleu
    from collections import Counter
    def toks(s):return re.findall(r"\w+",s.lower())
    def f1(p,r):
        x,y=Counter(toks(p)),Counter(toks(r)); common=sum((x&y).values())
        return 2*common/max(1,sum(x.values())+sum(y.values()))
    return {"BLEU_1ref":float(sacrebleu.corpus_bleu(pred,[r[0] for r in refs]).score),
            "BLEU_5ref":float(sacrebleu.corpus_bleu(pred,list(map(list,zip(*refs)))).score),
            "chrF_1ref":float(sacrebleu.corpus_chrf(pred,[r[0] for r in refs]).score),
            "token_F1_1ref":float(np.mean([f1(p,r[0]) for p,r in zip(pred,refs)])),
            "empty_rate":float(np.mean([not p for p in pred]))}

def generation(a,bundle):
    raw,z,pc,ip,v,eb,ef,et,fitids,ids,j,k,d=bundle
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from prepare_real import parse_captions
    caps=parse_captions((a.work/"raw/flickr8kenc.caption.txt").read_text(encoding="utf-8"))
    train=[caps[(i,0)] for i in fitids]
    # Fixed random test subset, identical for all conditions.
    eligible=np.asarray([i for i,s in enumerate(ids["test"]) if all((s,c) in caps for c in range(5))])
    if len(eligible)<a.generation_n:raise ValueError("Too few five-reference test examples")
    ix=np.sort(np.random.default_rng(a.seed+123).choice(eligible,a.generation_n,replace=False))
    refs=[[caps[(ids["test"][i],c)] for c in range(5)] for i in ix]
    lock=revision_lock(a.out/"decoder_model.json",{"decoder":a.decoder})
    rev=lock["revisions"]["decoder"]
    tok=AutoTokenizer.from_pretrained(a.decoder,revision=rev)
    lm=AutoModelForCausalLM.from_pretrained(a.decoder,revision=rev).to(a.device).eval()
    lm.requires_grad_(False)
    rows=[];predrows=[]
    for method in ("orthogonal","ridge_common"):
        # English->image is learned on target-side k only; source language->image on j only.
        B=mapper(eb[k],v[k],method)
        trainz=unit(ef@B); testz=unit(et[ix]@B)
        net=fit_adapter(a,lm,tok,trainz,train,a.out/(method+"_prefix.pt"))
        inputs={"en_oracle":testz,"shuffled_en":testz[np.roll(np.arange(len(ix)),1)],"zero_prefix_input":np.zeros_like(testz)}
        for lang in z:
            A=mapper(z[lang]["bank"][j],v[j],method)
            inputs[lang+"_indirect"]=unit(z[lang]["test"][ix]@A)
            # Direct bilingual map is an explicitly supervised reference, never used by indirect method.
            D=mapper(z[lang]["bank"][j],eb[j],method)
            inputs[lang+"_direct_reference"]=unit(unit(z[lang]["test"][ix]@D)@B)
        for condition,x in inputs.items():
            pred=generate(a,lm,tok,net,x)
            rows.append(dict(method=method,condition=condition,n=len(ix),**quality(pred,refs)))
            for i,s in enumerate(pred):
                predrows.append(dict(method=method,condition=condition,id=ids["test"][ix[i]],prediction=s,references=json.dumps(refs[i],ensure_ascii=False)))
            print("generation",rows[-1],flush=True)
            save_csv(a.out/"generation_metrics.csv",rows);save_csv(a.out/"generation_predictions.csv",predrows)
        # nearest training caption, no held-out reference in retrieval gallery.
        for lang,x in inputs.items():
            if not lang.endswith("_indirect"):continue
            nn=(x@trainz.T).argmax(1)
            pred=[train[i] for i in nn]
            rows.append(dict(method=method,condition=lang+"_retrieval_only",n=len(ix),**quality(pred,refs)))
            for i,s in enumerate(pred):
                predrows.append(dict(method=method,condition=lang+"_retrieval_only",id=ids["test"][ix[i]],prediction=s,references=json.dumps(refs[i],ensure_ascii=False)))
        save_csv(a.out/"generation_metrics.csv",rows);save_csv(a.out/"generation_predictions.csv",predrows)
    del lm,tok
    if torch.cuda.is_available():torch.cuda.empty_cache()
    (a.out/"GENERATION_COMPLETE").touch()

CLASSES={"en":["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"],
"zh":["飞机","汽车","鸟","猫","鹿","狗","青蛙","马","船","卡车"],
"de":["Flugzeug","Auto","Vogel","Katze","Hirsch","Hund","Frosch","Pferd","Schiff","Lastwagen"],
"fr":["avion","automobile","oiseau","chat","cerf","chien","grenouille","cheval","navire","camion"]}
TEMPLATES={"en":["a photo of a {}","an image of a {}","a {} in a photo"],
"zh":["一张{}的照片","图片中的{}","这是一张{}的图片"],
"de":["ein Foto: {}","ein Bild von: {}","{} auf einem Foto"],
"fr":["une photo : {}","une image de : {}","{} sur une photo"]}

def class_scores(x,p):
    # Average normalized prompt embeddings within each class, then cosine.
    p=unit(unit(p).reshape(10,3,-1).mean(1))
    return unit(x)@p.T

def classification(a,bundle):
    raw,z,pc,ip,v,eb,ef,et,fitids,ids,j,k,d=bundle
    from datasets import load_dataset
    from modal_validation import text_encode
    from prepare_languages import encode
    import clip_encoders
    lock=read_json(a.work/"model_revisions.json")
    if lock["models"]["e"]!=lock["models"]["i"]:raise ValueError("Need native CLIP towers")
    models={"image":lock["models"]["i"],"zh":lock["models"]["l"]}
    revisions={"image":lock["revisions"]["i"],"zh":lock["revisions"]["l"]}
    proto_sig=signature({"models":models,"revisions":revisions,"classes":CLASSES,"templates":TEMPLATES,
                         "n":a.cifar_n,"seed":a.seed,"dataset":"uoft-cs/cifar10 test","script":digest(Path(__file__))})
    cache=a.out/"classification_features.npz"
    if cache.exists():
        q=read_npz(cache)
        if str(q["signature"])!=proto_sig:raise ValueError("Classification cache mismatch")
        images,y,idx=q["image"],q["labels"],q["indices"]
        prompts={l:q[l] for l in CLASSES}
    else:
        ds=load_dataset("uoft-cs/cifar10",split="test")
        labels=np.asarray(ds["label"],dtype=int)
        names=list(ds.features["label"].names)
        if names!=CLASSES["en"]:raise ValueError("Unexpected class order "+str(names))
        # No label-dependent selection: test subset is uniform random.
        idx=np.sort(np.random.default_rng(a.seed+784).choice(len(ds),a.cifar_n,replace=False))
        y=labels[idx]
        clip,tok,proc=clip_encoders.load_clip(models["image"],revisions["image"],a.device)
        chunks=[]
        for t in range(0,len(idx),a.batch):
            pics=[ds[int(i)]["img"].convert("RGB") for i in idx[t:t+a.batch]]
            chunks.append(clip_encoders.encode_images(clip,proc,pics,a.device))
        images=np.concatenate(chunks)
        texts={l:[t.format(c) for c in CLASSES[l] for t in TEMPLATES[l]] for l in CLASSES}
        prompts={"en":clip_encoders.encode_texts(clip,tok,texts["en"],a.device)}
        del clip,tok,proc
        if torch.cuda.is_available():torch.cuda.empty_cache()
        prompts["zh"]=text_encode("zh",texts["zh"],{"models":{"zh":models["zh"]},"revisions":{"zh":revisions["zh"]}},a)
        for l in ("de","fr"):
            prompts[l]=encode({"prompts":texts[l]},l,a.device,a.batch)["prompts"]
        save_npz(cache,signature=np.asarray(proto_sig),image=images,labels=y,indices=idx,**prompts)
    xt=apply_pca(ip,images);p={l:apply_pca(pc[l],prompts[l]) for l in z}
    tx=np.random.default_rng(a.seed+60703).permutation(len(ids["pair"]))
    n=min(a.pairs,len(tx));t=tx[:n]
    if not n:raise ValueError("No text pairs")
    rows=[];predrows=[]
    def ev(lang,method,condition,pivot,s,edge_pairs):
        order=np.argsort(-s,axis=1); hit=(order[:,0]==y)
        rows.append(dict(language=lang,method=method,condition=condition,pivot=pivot,edge_pairs=edge_pairs,
                         n=len(y),accuracy=float(hit.mean()),top3=float((order[:,:3]==y[:,None]).any(1).mean()),
                         macro_accuracy=float(np.mean([hit[y==c].mean() for c in np.unique(y)]))))
        for q in range(len(y)):
            predrows.append(dict(language=lang,method=method,condition=condition,pivot=pivot,index=int(idx[q]),label=int(y[q]),prediction=int(order[q,0])))
    ev("en","native_clip","pretrained_reference","none",class_scores(images,prompts["en"]),0)
    for lang in z:
        for method in ("orthogonal","ridge_common"):
            # Explicit supervised image-language reference, uses n real Flickr edge pairs.
            A=mapper(z[lang]["bank"][j[:n]],v[j[:n]],method)
            ev(lang,method,"direct_image_reference","none",class_scores(xt,p[lang]@A),n)
            for pivot in z:
                if pivot==lang:continue
                # Target language->pivot on separate pair split, image->pivot on bank.
                # Absolutely no target language-image edge in this missing-edge fit.
                A=mapper(z[lang]["pair"][t],z[pivot]["pair"][t],method)
                B=mapper(v[k[:n]],z[pivot]["bank"][k[:n]],method)
                ev(lang,method,"missing_image",pivot,class_scores(xt@B,p[lang]@A),2*n)
                # Permute target-side pairs but keep marginal features identical.
                perm=derange(n,a.seed+911)
                wrong=mapper(z[lang]["pair"][t],z[pivot]["pair"][t[perm]],method)
                ev(lang,method,"wrong_anchor",pivot,class_scores(xt@B,p[lang]@wrong),2*n)
        save_csv(a.out/"classification_metrics.csv",rows);save_csv(a.out/"classification_predictions.csv",predrows)
    (a.out/"CLASSIFICATION_COMPLETE").touch()
    print("COMPLETE classification",flush=True)

def self_test():
    rng=np.random.default_rng(2);x=unit(rng.normal(size=(80,8)));w=polar(rng.normal(size=(8,8)))
    np.testing.assert_allclose(mapper(x,x@w,"orthogonal"),w,atol=1e-8)
    assert np.isfinite(mapper(x,x@w,"ridge_common")).all()
    assert class_scores(x,np.repeat(x[:10],3,axis=0)).shape==(80,10)
    net=prefix_net(8,16,4);assert make_prefix(net,torch.zeros(2,8),4,16).shape==(2,4,16)
    print("Synthetic mapping/prefix checks passed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--out",type=Path,default=Path("/workspace/bridge_downstream"))
    p.add_argument("--stage",choices=["all","classification","generation"],default="all")
    p.add_argument("--dim",type=int,default=256)
    p.add_argument("--pairs",type=int,default=1000)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--prefix",type=int,default=10)
    p.add_argument("--decoder",default="openai-community/gpt2")
    p.add_argument("--generation-n",type=int,default=300)
    p.add_argument("--cifar-n",type=int,default=1000)
    p.add_argument("--device",default="cuda")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if min(a.dim,a.pairs,a.batch,a.epochs,a.prefix,a.generation_n,a.cifar_n)<2 or a.cifar_n>10000:p.error("Invalid settings")
    a.dims=[a.dim];a.out.mkdir(parents=True,exist_ok=True)
    bundle=data(a)
    if a.stage in ("all","classification"):
        if not (a.out/"CLASSIFICATION_COMPLETE").exists():classification(a,bundle)
    if a.stage in ("all","generation"):
        if not (a.out/"GENERATION_COMPLETE").exists():generation(a,bundle)
    if (a.out/"GENERATION_COMPLETE").exists() and (a.out/"CLASSIFICATION_COMPLETE").exists():(a.out/"COMPLETE").touch()
    print("Requested downstream stages finished",flush=True)
if __name__=="__main__":main()
