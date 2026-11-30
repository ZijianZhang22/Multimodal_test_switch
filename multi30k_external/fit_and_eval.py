#!/usr/bin/env python3
"""Human-paired German->English Rosetta3, fixed Chinese map, XM3600 + optional CIFAR.

No training on XM3600/CIFAR. German training uses official Multi30K Task 1
English/German human-translated caption pairs. Pair budgets are nested.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "visual_anchor"), str(ROOT / "multilingual_rosetta"),
                str(ROOT / "low_resource_clip_transfer"), str(ROOT / "rosetta_cd_eval")]
from core import PCA, fit_space_pcas
from geometry import pair_hits, compare_hits, unit, audit_ids
from transfer_core import project_map, project_images, class_prototypes, classify, paired_bootstrap

MULTI30K_REV = "a3d2e0d26b56f3846f66a952536ffed4e401d05a"
MULTI30K_BASE = f"https://raw.githubusercontent.com/multi30k/dataset/{MULTI30K_REV}/data/task1/raw/"
XM_URL = "https://google.github.io/crossmodal-3600/web-data/captions.zip"
DE_MODEL = "deepset/gbert-base"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_texts(texts):
    h = hashlib.sha256()
    for s in texts:
        h.update(s.encode("utf-8")); h.update(b"\0")
    return h.hexdigest()


def download(url, dest):
    """Reuse downloaded artifacts; no unverified execution or archive extraction."""
    if dest.exists() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    print("Download", url, flush=True)
    with urllib.request.urlopen(urllib.request.Request(
            url, headers={"User-Agent": "Rosetta3-Research/1.0"}), timeout=120) as src:
        with tmp.open("wb") as f:
            while chunk := src.read(1 << 20):
                f.write(chunk)
    if not tmp.stat().st_size:
        raise ValueError("Empty download: " + url)
    tmp.replace(dest)


def load_multi30k(folder):
    """Official Multi30K Task 1, row-aligned one English/German pair per image."""
    files = {}
    for lang in ("en", "de"):
        p = folder / f"train.{lang}.gz"
        download(MULTI30K_BASE + p.name, p)
        with gzip.open(p, "rt", encoding="utf-8") as f:
            lines = [line.strip() for line in f]
        if len(lines) != 29000 or not all(lines):
            raise ValueError(f"Invalid official Multi30K train.{lang}: {len(lines)} lines")
        files[lang] = lines
    if len(files["en"]) != len(files["de"]):
        raise ValueError("Multi30K pair count mismatch")
    return files, {lang: digest(folder / f"train.{lang}.gz") for lang in ("en","de")}


def load_xm3600(folder, count, seed=2026):
    """Official captions-only XM3600, avoiding the multi-GB image archive."""
    p = folder / "captions.zip"
    download(XM_URL, p)
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if n.endswith("captions.jsonl")]
        if len(names) != 1:
            raise ValueError("Unexpected official XM3600 archive layout")
        with z.open(names[0]) as f:
            records = [json.loads(line) for line in f if line.strip()]
    ids, captions = [], {"zh":[], "de":[], "en":[]}
    seen = set()
    for row in records:
        key = str(row.get("image/key",""))
        if not key or key in seen:
            raise ValueError("Missing or repeated XM3600 image key")
        seen.add(key)
        cap = {}
        for lang in captions:
            block = row.get(lang, {})
            choices = block.get("caption", []) if isinstance(block, dict) else []
            if not choices or not isinstance(choices[0], str) or not choices[0].strip():
                raise ValueError(f"Missing XM3600 {lang} caption for image {key}")
            cap[lang] = choices[0].strip()
        ids.append(key)
        for lang in captions:
            captions[lang].append(cap[lang])
    if len(ids) != 3600:
        raise ValueError(f"XM3600 expected 3600 images, received {len(ids)}")
    if count < 0 or count > len(ids):
        raise ValueError("Invalid XM3600 sample size; 0 means full")
    if count:
        picked = np.sort(np.random.default_rng(seed).choice(len(ids),count,replace=False))
        ids = [ids[i] for i in picked]
        captions = {lang:[items[i] for i in picked] for lang,items in captions.items()}
    return np.asarray(ids), captions, digest(p)


def csv_write(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def batched_encode_clip(texts, model_id, revision, batch_size, device):
    import clip_encoders
    model,tok,proc = clip_encoders.load_clip(model_id, revision, device)
    pieces = []
    for first in range(0,len(texts),batch_size):
        pieces.append(clip_encoders.encode_texts(model,tok,
                        texts[first:first+batch_size],device))
        if first % (batch_size*50) == 0:
            print("CLIP English:",min(first+batch_size,len(texts)), "/",len(texts),flush=True)
    del model,tok,proc
    gc.collect()
    return np.concatenate(pieces).astype("float32")


def batched_encode_de(texts, revision, batch_size, device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DE_MODEL, revision=revision, trust_remote_code=False)
    model = AutoModel.from_pretrained(DE_MODEL, revision=revision,
                                     trust_remote_code=False).eval().to(device)
    vectors = []
    for first in range(0,len(texts),batch_size):
        items = texts[first:first+batch_size]
        tokens = tok(items, padding=True,truncation=True,max_length=128,
                     return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model(**tokens).last_hidden_state.float()
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (out*mask).sum(1)/mask.sum(1).clamp_min(1)
            vectors.append(pooled.cpu().numpy())
        if first % (batch_size*50) == 0:
            print("German GBERT:",min(first+batch_size,len(texts)),"/",len(texts),flush=True)
    del model,tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(vectors).astype("float32")


def batched_encode_zh(texts, lock, batch_size, device):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(lock["models"]["l"], revision=lock["revisions"]["l"],
                              device=device, trust_remote_code=False)
    enc.max_seq_length = 128
    result = enc.encode(texts,batch_size=batch_size,normalize_embeddings=False,
                        convert_to_numpy=True,show_progress_bar=True)
    del enc
    return np.asarray(result,dtype="float32")


def cached_features(cache, label, texts, encoder_id, revision, encode):
    signature = {"id":encoder_id,"revision":revision,"text_sha256":hash_texts(texts)}
    key = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
    path = cache / f"{label}_{key}.npz"
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if str(z["signature"]) != json.dumps(signature,sort_keys=True):
                raise ValueError("Incompatible feature cache: "+str(path))
            data = z["embeddings"].copy()
        print("Cached",label,data.shape,flush=True)
    else:
        data = encode(texts)
        if data.ndim != 2 or len(data) != len(texts) or not np.isfinite(data).all():
            raise ValueError("Invalid encoder features for "+label)
        cache.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,embeddings=data,
                            signature=np.asarray(json.dumps(signature,sort_keys=True)))
        tmp.replace(path)
    return data


def arrays_to_torch(x):
    import torch
    return torch.as_tensor(np.ascontiguousarray(x,dtype=np.float32))


def fit_german_map(args, budget, seed, method, de_train, en_train, de_pca,
                   en_pca, image_bank, caption_bank, split, out_dir, signature):
    from rosetta3 import WassersteinProcrustes3
    from geometry import method_setup
    anchor_pool, de_pool, en_pool = split
    anchors = np.random.default_rng(seed+100003).permutation(anchor_pool)[:budget]
    filename = out_dir / f"de_{method}_b{budget}_seed{seed}.npz"
    setting = {"signature":signature,"method":method,"budget":budget,"seed":seed,
               "anchors":hashlib.sha256(anchors.tobytes()).hexdigest(),
               "iterations":args.iterations,"dim":args.dim,"batch":args.batch,
               "lambda_y":0.0 if method=="pairs_only" else 1.0,
               "lambda_z":1.0 if method in ("joint","joint_caption") else 0.0}
    if filename.exists():
        with np.load(filename,allow_pickle=False) as z:
            old = json.loads(str(z["settings"]))
            if old != setting or not np.array_equal(z["anchor_indices"],anchors):
                raise ValueError("Stale map in "+str(filename)+". Use new output dir")
            return {k:z[k] for k in ("W","mean_x","mean_y")}

    from geometry import method_setup
    init,ly,lz,third = method_setup(method,image_bank,caption_bank,seed)
    x_pair = de_pca.transform(de_train[anchors])
    y_pair = en_pca.transform(en_train[anchors])
    x_pool = de_pca.transform(de_train[de_pool])
    y_pool = en_pca.transform(en_train[en_pool])
    third = image_bank if method=="joint" else caption_bank if method=="joint_caption" else None
    model = WassersteinProcrustes3(
        lambda_y=ly,lambda_z=lz,init_mode=init,anchor_centering="source_pool",
        num_clusters=min(args.clusters,len(de_pool)//2,len(en_pool)//2),
        num_restarts=args.restarts,batch_size=min(args.batch,len(de_pool),len(en_pool)),
        num_iterations=args.iterations,num_workers=1,num_threads=1)
    if method == "pairs_only":
        model.fit_supervised(arrays_to_torch(x_pool),arrays_to_torch(y_pool),
                             arrays_to_torch(x_pair),arrays_to_torch(y_pair))
    else:
        model.fit(arrays_to_torch(x_pool),arrays_to_torch(y_pool),
                  arrays_to_torch(x_pair),arrays_to_torch(y_pair),randomness=seed,
                  samples_z=arrays_to_torch(third) if third is not None else None)
    vals = {"W":model.weight.numpy(),"mean_x":model.mean_x.numpy(),
            "mean_y":model.mean_y.numpy()}
    out_dir.mkdir(parents=True,exist_ok=True)
    tmp = filename.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**vals,anchor_indices=anchors,
                        settings=np.asarray(json.dumps(setting,sort_keys=True)))
    tmp.replace(filename)
    return vals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clip-work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--zh-map-dir",type=Path,default=None)
    p.add_argument("--data-dir",type=Path,default=HERE/"data")
    p.add_argument("--out",type=Path,default=HERE/"outputs/multi30k_human_v1")
    p.add_argument("--budgets",type=int,nargs="+",default=[50,200,1000,5000])
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--methods",nargs="+",choices=["pairs_only","text_only","joint","joint_caption"],
                   default=["pairs_only","text_only","joint"])
    p.add_argument("--dim",type=int,default=128)
    p.add_argument("--xm-count",type=int,default=1000,help="0=all 3600 XM3600 images")
    p.add_argument("--cifar-n",type=int,default=-1,help="-1=skip, 0=all 10000 test images")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--batch",type=int,default=256,help="OT batch size")
    p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--clusters",type=int,default=20)
    p.add_argument("--restarts",type=int,default=5)
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    if (not args.methods or not args.budgets or not args.seeds
        or len(set(args.budgets)) != len(args.budgets)
        or len(set(args.methods)) != len(args.methods)
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 1<=b<=18000 for b in args.budgets)
        or min(args.batch_size,args.batch,args.iterations,args.clusters,args.restarts,args.bootstrap,args.dim)<1
        or args.cifar_n < -1):
        p.error("Invalid sweep settings")
    args.clip_work=args.clip_work.resolve()
    args.data_dir=args.data_dir.resolve()
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.zh_map_dir is None:
        args.zh_map_dir = args.clip_work/"results_clip_shared_d128_source_pool_bank_budget_50"
    else:
        args.zh_map_dir = args.zh_map_dir.resolve()

    multi, multi_hash = load_multi30k(args.data_dir/"multi30k")
    ids, xm, xm_hash = load_xm3600(args.data_dir/"xm3600",args.xm_count)
    with np.load(args.clip_work/"features.npz",allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    audit_ids(d)
    lock=json.loads((args.clip_work/"model_revisions.json").read_text())
    if lock["models"]["e"] != lock["models"]["i"] or "clip" not in lock["models"]["e"].lower():
        raise ValueError("Not a shared CLIP checkpoint")
    report=json.loads((args.zh_map_dir/"report.json").read_text())
    config=report.get("config",{})
    if (int(config.get("dim",-1))!=args.dim or
        config.get("bridge")!="identity" or not config.get("shared_ei_pca") or
        config.get("anchor_centering")!="source_pool" or
        config.get("image_centering")!="bank"):
        raise ValueError("Chinese source maps need shared-CLIP d128/source_pool/bank protocol")
    from huggingface_hub import model_info
    de_rev=model_info(DE_MODEL).sha
    model_en=lock["models"]["e"]
    rev_en=lock["revisions"]["e"]
    cache=args.data_dir/"features"
    en_texts=multi["en"]+xm["en"]
    de_texts=multi["de"]+xm["de"]
    en_all=cached_features(cache,"en",en_texts,model_en,rev_en,
               lambda t:batched_encode_clip(t,model_en,rev_en,args.batch_size,args.device))
    de_all=cached_features(cache,"de",de_texts,DE_MODEL,de_rev,
               lambda t:batched_encode_de(t,de_rev,args.batch_size,args.device))
    zh_eval=cached_features(cache,"zh",xm["zh"],lock["models"]["l"],lock["revisions"]["l"],
               lambda t:batched_encode_zh(t,lock,args.batch_size,args.device))
    n_train=len(multi["en"])
    en_train,en_eval=en_all[:n_train],en_all[n_train:]
    de_train,de_eval=de_all[:n_train],de_all[n_train:]
    if len(ids)!=len(de_eval) or len(ids)!=len(zh_eval):
        raise ValueError("XM3600 encoder features misaligned")
    pcas=fit_space_pcas(d,args.dim,0,shared_ei=True,joint_ei=False)
    de_pca=PCA(args.dim,0).fit(de_train)
    zh_pca=pcas["l"]
    target_image=pcas["i"].transform(d["i_bank"])
    target_caption=pcas["e"].transform(d["e_bank"])
    german_eval=de_pca.transform(de_eval)
    chinese_eval=zh_pca.transform(zh_eval)
    en_eval_pca=pcas["e"].transform(en_eval)

    # Sequester supervised anchor candidates from both disjoint unpaired OT pools.
    perm=np.random.default_rng(20261130).permutation(n_train)
    split=(perm[:18000],perm[18000:23500],perm[23500:29000])
    if len(set(split[0])&set(split[1])) or len(set(split[1])&set(split[2])):
        raise AssertionError("Unpaired pools overlap")
    signature={"dataset":"official Multi30K task1/raw train.en+train.de (human translation)",
               "source_revision":MULTI30K_REV,"multi30k_sha256":multi_hash,
               "xm3600_caption_sha256":xm_hash,"xm_eval_ids_sha256":hash_texts(ids.tolist()),
               "de_model":DE_MODEL,"de_revision":de_rev,
               "clip_revision":rev_en,"clip_features_sha256":digest(args.clip_work/"features.npz"),
               "zh_map_dir":str(args.zh_map_dir),
               "budgets":args.budgets,"seeds":args.seeds,"methods":args.methods,
               "dim":args.dim,"iterations":args.iterations,"batch":args.batch,
               "clusters":args.clusters,"restarts":args.restarts,
               "zh_map_hashes":{m:digest(args.zh_map_dir/f"{m}_0.npz") for m in args.methods},
               "splits":"18000 potential anchors; 5500 de-unpaired; 5500 en-unpaired; fixed nested anchors",
               "cifar_n":args.cifar_n, "bootstrap":args.bootstrap,
               "xm_count":args.xm_count}
    protocol=args.out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=signature:
        raise ValueError("Output directory has a different experiment protocol; choose NEW --out")
    protocol.write_text(json.dumps(signature,indent=2,ensure_ascii=False))

    zh_maps={}
    for method in args.methods:
        f=args.zh_map_dir/f"{method}_0.npz"
        if not f.is_file():
            raise FileNotFoundError(f"Chinese map {f} missing; fit that Chinese baseline first")
        with np.load(f,allow_pickle=False) as z:
            zh_maps[method]={k:z[k] for k in ("W","mean_x","mean_y")}

    # D reuses frozen CLIP image extraction and official CIFAR test only.
    cifar=None
    if args.cifar_n>=0:
        from evaluate_cd import DE_PROMPTS, ZH_PROMPTS, get_clip_cache, get_source_prompts, download_cifar
        from transfer_core import read_cifar_test, select_balanced_indices, CIFAR10_EN
        archive=ROOT/"low_resource_clip_transfer/data/cifar-10-binary.tar.gz"
        download_cifar(archive)
        images,labels=read_cifar_test(archive)
        idx=select_balanced_indices(labels,args.cifar_n,42)
        args.report_dir=args.out
        args.languages=["zh","de"]
        raw_images,clip_texts=get_clip_cache(args,idx,images[idx],lock)
        preds_ref={}
        for lang in ("zh","de"):
            preds_ref[lang]=classify(raw_images,class_prototypes(clip_texts[lang],2))[0]
        zh_class_raw=get_source_prompts(args,"zh",lock)
        # Use the EXACT revision and pooling of fitted Multi30K German features.
        de_class_raw=batched_encode_de(DE_PROMPTS,de_rev,args.batch_size,args.device)
        cls_zh=zh_pca.transform(zh_class_raw)
        cls_de=de_pca.transform(de_class_raw)
        cls_img=project_images(raw_images,pcas["i"],target_image.mean(axis=0,keepdims=True))
        cifar=(labels[idx],cls_zh,cls_de,cls_img,preds_ref)
        print("CIFAR-10 frozen test",len(idx),flush=True)

    results=[];deltas=[];mined=[];d_results=[];d_deltas=[]
    for seed in args.seeds:
        for budget in args.budgets:
            hits={}
            predictions={}
            for method in args.methods:
                de_map=fit_german_map(args,budget,seed,method,de_train,en_train,
                            de_pca,pcas["e"],target_image,target_caption,
                            split,args.out/"maps",json.dumps(signature,sort_keys=True))
                zh_map=zh_maps[method]
                zh=project_map(chinese_eval,zh_map)
                de=project_map(german_eval,de_map)
                # Both maps project into the identical frozen CLIP text coordinate basis.
                # Their fitted target means may differ; use each map's own centering.
                e_de=unit(en_eval_pca-de_map["mean_y"])
                e_zh=unit(en_eval_pca-zh_map["mean_y"])
                directions={"ZH-DE":(zh,de),"DE-ZH":(de,zh),
                            "DE-EN":(de,e_de),"EN-DE":(e_de,de),
                            "ZH-EN":(zh,e_zh),"EN-ZH":(e_zh,zh)}
                for direction,(left,right) in directions.items():
                    h=pair_hits(left,right,ids,ids)
                    hits[(method,direction)]=h["R@1"]
                    results.append({"source":"human_Multi30K","budget":budget,"seed":seed,
                                    "method":method,"direction":direction,"n":len(ids),
                                    **{k:float(v.mean()) for k,v in h.items()}})
                    if direction=="ZH-DE":
                        scores=unit(left)@unit(right).T
                        match=scores.argmax(axis=1)
                        for i in range(min(20,len(ids))):
                            j=int(match[i])
                            mined.append({"budget":budget,"seed":seed,"method":method,
                                          "query_id":ids[i],"matched_id":ids[j],
                                          "same_image_id":int(ids[i]==ids[j]),
                                          "zh_caption":xm["zh"][i],
                                          "de_candidate":xm["de"][j]})
                print("budget",budget,"seed",seed,method,
                      "ZH-DE",results[-6]["R@1"],"DE-ZH",results[-5]["R@1"],flush=True)
                if cifar is not None:
                    labels,cls_zh,cls_de,cls_img,preds_ref=cifar
                    for lang,source_map,source_cls in (
                            ("zh",zh_map,cls_zh),("de",de_map,cls_de)):
                        proto=class_prototypes(project_map(source_cls,source_map),2)
                        pred=classify(cls_img,proto)[0]
                        predictions[(lang,method)]=pred
                        d_results.append({"language":lang,"budget":budget,"seed":seed,
                                          "method":method,"n":len(labels),
                                          "accuracy":float((pred==labels).mean()),
                                          "direct_clip_accuracy":float(
                                              (preds_ref[lang]==labels).mean())})
            for direction in ("ZH-DE","DE-ZH","DE-EN"):
                for method,base in (("joint","text_only"),("joint","pairs_only"),
                                    ("joint","joint_caption"),("text_only","pairs_only")):
                    a=hits.get((method,direction));b=hits.get((base,direction))
                    if a is not None and b is not None:
                        deltas.append({"budget":budget,"seed":seed,"direction":direction,
                                       "compared":method,"baseline":base,
                                       **compare_hits(a,b,seed=seed,repeats=args.bootstrap)})
            if cifar is not None:
                labels,*_=cifar
                for lang in ("zh","de"):
                    for method,base in (("joint","text_only"),("joint","pairs_only"),
                                        ("joint","joint_caption"),("text_only","pairs_only")):
                        if (lang,method) in predictions and (lang,base) in predictions:
                            d_deltas.append({"language":lang,"budget":budget,"seed":seed,
                                             "compared":method,"baseline":base,
                                             **paired_bootstrap(labels,predictions[(lang,base)],
                                                 predictions[(lang,method)],seed=seed,
                                                 n_boot=args.bootstrap)})
            csv_write(args.out/"xm3600_retrieval.csv",results)
            csv_write(args.out/"xm3600_paired_differences.csv",deltas)
            csv_write(args.out/"xm3600_mined_examples.csv",mined)
            csv_write(args.out/"cifar_classification.csv",d_results)
            csv_write(args.out/"cifar_paired_differences.csv",d_deltas)
    print("Completed. Results:",args.out,flush=True)
    print("No XM3600 caption or CIFAR class label was used in mapping fit.",flush=True)


if __name__ == "__main__":
    main()
