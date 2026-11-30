#!/usr/bin/env python3
"""Same-dataset ZH/EN + DE/EN composable Rosetta3 on original XM3600.

Split by image ID; ZH-EN and DE-EN anchors use different training images.
Each language is independently mapped to the SAME train-fitted CLIP space.
No Chinese-German pair, validation, or test sample is used to fit a map.
All captions are human-authored ABOUT the same image, not literal translations.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "visual_anchor"))
sys.path.insert(0, str(ROOT / "multilingual_rosetta"))
from core import PCA, fit_space_pcas
from geometry import pair_hits, compare_hits, method_setup, unit

CAPTIONS_URL = "https://google.github.io/crossmodal-3600/web-data/captions.zip"
IMAGES_URL = "https://open-images-dataset.s3.amazonaws.com/crossmodal-3600/images.tgz"
MODELS = {
    "zh": "shibing624/text2vec-base-chinese",
    "de": "deepset/gbert-base",
    "en": "openai/clip-vit-base-patch32"
}
METHODS = ("pairs_only", "text_only", "joint", "joint_caption")
LANGUAGES = ("zh", "de")


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, records):
    if not records:
        return
    columns = list(dict.fromkeys(key for record in records for key in record))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(records)


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        return
    part = path.with_suffix(path.suffix + ".partial")
    print("Downloading:", url, flush=True)
    # Fresh attempt after interruption; never trust or combine partial bytes.
    req = urllib.request.Request(url, headers={"User-Agent": "Rosetta3-XM3600/1.0"})
    with urllib.request.urlopen(req, timeout=120) as src, part.open("wb") as out:
        while block := src.read(1 << 20):
            out.write(block)
    if not part.stat().st_size:
        raise ValueError("Downloaded empty file: " + str(path))
    part.replace(path)


def read_captions(archive):
    with zipfile.ZipFile(archive) as z:
        entries = [n for n in z.namelist() if n.endswith("captions.jsonl")]
        if len(entries) != 1:
            raise ValueError("Official XM3600 captions.jsonl not found uniquely")
        with z.open(entries[0]) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    ids, captions, seen = [], {language: [] for language in (*LANGUAGES, "en")}, set()
    for row in rows:
        key = str(row.get("image/key", ""))
        if not key or key in seen:
            raise ValueError(f"Duplicate/missing image ID: {key}")
        seen.add(key)
        caption_by_lang = {}
        for language in captions:
            entry = row.get(language, {})
            values = entry.get("caption", []) if isinstance(entry, dict) else []
            if not isinstance(values, list) or not values or not isinstance(values[0], str):
                raise ValueError(f"{key}: missing human caption in {language}")
            caption_by_lang[language] = values[0].strip()
            if not caption_by_lang[language]:
                raise ValueError(f"Empty caption in {language}")
        ids.append(key)
        for language, text in caption_by_lang.items():
            captions[language].append(text)
    if len(ids) != 3600:
        raise ValueError(f"Expected 3600 XM3600 images, found {len(ids)}")
    return np.asarray(ids), captions


def fixed_split(ids, split_seed):
    """2200 train / 400 val / 1000 test by image identity."""
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(ids))
    result = {
        "train": perm[:2200],
        "val": perm[2200:2600],
        "test": perm[2600:],
    }
    # Six disjoint sub-pools of XM3600 TRAIN images, total 2200.
    tr = result["train"]
    result.update({
        "zh_anchors": tr[:300],
        "de_anchors": tr[300:600],
        "zh_pool": tr[600:1000],
        "de_pool": tr[1000:1400],
        "en_pool": tr[1400:1800],
        "visual_bank": tr[1800:2200],
    })
    collections = [result[k] for k in ("zh_anchors", "de_anchors", "zh_pool",
                    "de_pool", "en_pool", "visual_bank", "val", "test")]
    all_rows = np.concatenate(collections)
    if len(np.unique(all_rows)) != len(ids):
        raise ValueError("Image ID leakage or overlapping split")
    return result


def get_images(path, keys):
    """Read only requested JPEGs from official 302MB archive; never extract paths."""
    requested = {str(k).lower() + ".jpg" for k in keys}
    found = {}
    from PIL import Image
    with tarfile.open(path, mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name).name.lower()
            if name not in requested:
                continue
            if name in found:
                raise ValueError("Duplicate image basename in XM3600 archive: " + name)
            if member.size > 25_000_000:
                raise ValueError("Unexpected huge image: " + name)
            f = tar.extractfile(member)
            if f is None:
                raise ValueError("Missing image bytes: " + name)
            with Image.open(io.BytesIO(f.read())) as img:
                found[name] = img.convert("RGB").copy()
    missing = requested - set(found)
    if missing:
        raise FileNotFoundError("Image archive missing: " + str(sorted(missing)[:5]))
    return [found[str(k).lower() + ".jpg"] for k in keys]


def cache_array(path, signature, fn):
    signature = json.dumps(signature, sort_keys=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["signature"]) != signature:
                raise ValueError("Stale feature cache at " + str(path))
            x = z["embedding"].copy()
        print("Reusing", path, x.shape, flush=True)
        return x
    arr = np.asarray(fn(), dtype="float32")
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("Nonfinite or invalid encoded features for " + str(path))
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, signature=np.asarray(signature), embedding=arr)
    tmp.replace(path)
    return arr


def encode_zh(captions, revision, batch, device):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODELS["zh"], revision=revision,
                                device=device, trust_remote_code=False)
    model.max_seq_length = 128
    x = model.encode(captions, batch_size=batch, convert_to_numpy=True,
                     normalize_embeddings=False, show_progress_bar=True)
    del model
    return x


def encode_de(captions, revision, batch, device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODELS["de"], revision=revision,
                                               trust_remote_code=False)
    model = AutoModel.from_pretrained(MODELS["de"], revision=revision,
                                      trust_remote_code=False).eval().to(device)
    result = []
    for pos in range(0, len(captions), batch):
        tensors = tokenizer(captions[pos:pos+batch], padding=True, truncation=True,
                            max_length=128, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**tensors).last_hidden_state.float()
            weights = tensors["attention_mask"].unsqueeze(-1)
            vec = (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)
            result.append(vec.cpu().numpy())
        if pos % (batch * 25) == 0:
            print("German encoded", min(pos+batch, len(captions)), "/", len(captions), flush=True)
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(result)


def encode_clip_text_image(captions, image_pils, revision, batch, device):
    import clip_encoders
    model, tokenizer, processor = clip_encoders.load_clip(MODELS["en"], revision, device)
    vectors = []
    for pos in range(0, len(captions), batch):
        vectors.append(clip_encoders.encode_texts(model, tokenizer,
                        captions[pos:pos+batch], device))
        if pos % (batch * 25) == 0:
            print("English CLIP encoded", min(pos+batch,len(captions)), "/",len(captions),flush=True)
    txt = np.concatenate(vectors)
    img_vectors = []
    for pos in range(0, len(image_pils), batch):
        img_vectors.append(clip_encoders.encode_images(model, processor,
                           image_pils[pos:pos+batch], device))
        if pos % (batch * 10) == 0:
            print("CLIP image encoded",min(pos+batch,len(image_pils)),"/",len(image_pils),flush=True)
    del model, tokenizer, processor
    return txt, np.concatenate(img_vectors)


def torch_array(x):
    import torch
    return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32))


def fit_map(args, language, method, budget, seed, split, proj, visual_bank, caption_bank, settings):
    from rosetta3 import WassersteinProcrustes3
    # Seed-specific anchored prefixes (nested for different pair budgets).
    candidate = split[language + "_anchors"]
    rng = np.random.default_rng(100000 + seed * 7 + (1 if language == "zh" else 2))
    anchor_indices = rng.permutation(candidate)[:budget]
    file = args.out / "maps" / f"{language}_{method}_b{budget}_s{seed}.npz"
    if file.is_file():
        with np.load(file,allow_pickle=False) as z:
            if str(z["settings"]) != settings or not np.array_equal(
                    anchor_indices, z["anchor_indices"]):
                raise ValueError("Existing mapping incompatible with protocol: " + str(file))
            return {k: z[k] for k in ("W","mean_x","mean_y")}
    init, lambda_y, lambda_z, third = method_setup(method,visual_bank,caption_bank,seed)
    sp = proj[language]
    target = proj["en"]
    src_x = sp.transform(proj["raw_"+language][split[language+"_pool"]])
    trg_y = target.transform(proj["raw_en"][split["en_pool"]])
    paired_x = sp.transform(proj["raw_"+language][anchor_indices])
    paired_y = target.transform(proj["raw_en"][anchor_indices])
    model = WassersteinProcrustes3(
        init_mode=init,lambda_y=lambda_y,lambda_z=lambda_z,
        anchor_centering="source_pool",
        num_clusters=min(args.clusters,len(src_x)//2,len(trg_y)//2),
        num_restarts=args.restarts,batch_size=min(args.ot_batch,len(src_x),len(trg_y)),
        num_iterations=args.iterations,num_workers=1,num_threads=1)
    if method == "pairs_only":
        model.fit_supervised(torch_array(src_x),torch_array(trg_y),
                             torch_array(paired_x),torch_array(paired_y))
    else:
        model.fit(torch_array(src_x),torch_array(trg_y),
                  torch_array(paired_x),torch_array(paired_y),
                  randomness=seed,
                  samples_z=torch_array(third) if third is not None else None)
    ckpt = {"W":model.weight.numpy(), "mean_x":model.mean_x.numpy(),
            "mean_y":model.mean_y.numpy()}
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **ckpt, anchor_indices=anchor_indices,
                        settings=np.asarray(settings), lambda_y=lambda_y,lambda_z=lambda_z)
    tmp.replace(file)
    return ckpt


def project(x, ckpt):
    return unit(unit(x-ckpt["mean_x"]) @ ckpt["W"])


def evaluate(args, split, ids, proj, ckpts, image_mean):
    positions = split[args.eval_split]
    image_ids = ids[positions].astype(str)
    mapped = {l: project(proj[l].transform(proj["raw_"+l][positions]),ckpts[l])
              for l in LANGUAGES}
    en = proj["en"].transform(proj["raw_en"][positions])
    img = unit(proj["i"].transform(proj["raw_i_eval"]) - image_mean)
    h = {}
    result = []
    comparisons = [
        ("ZH-DE",mapped["zh"],mapped["de"]),
        ("DE-ZH",mapped["de"],mapped["zh"]),
        ("ZH-EN",mapped["zh"],unit(en-ckpts["zh"]["mean_y"])),
        ("DE-EN",mapped["de"],unit(en-ckpts["de"]["mean_y"])),
        ("ZH-I",mapped["zh"],img),("DE-I",mapped["de"],img),
        ("EN-I",unit(en-ckpts["zh"]["mean_y"]),img),
    ]
    # Algebraic consistency: two orthogonal maps imply a composable ZH->DE map.
    # This is a numerical sanity check only; it cannot establish retrieval quality.
    base_zh = unit(proj["zh"].transform(proj["raw_zh"][positions]) - ckpts["zh"]["mean_x"])
    base_de = unit(proj["de"].transform(proj["raw_de"][positions]) - ckpts["de"]["mean_x"])
    w_comp = ckpts["zh"]["W"] @ ckpts["de"]["W"].T
    q_direct = mapped["zh"] @ mapped["de"].T
    q_composed = unit(base_zh @ w_comp) @ base_de.T
    max_error = float(np.max(np.abs(q_direct-q_composed)))
    if max_error > 1e-4:
        raise AssertionError(f"Shared-space / composed-map cosine mismatch: {max_error}")
    for direction, left, right in comparisons:
        hits = pair_hits(left,right,image_ids,image_ids)
        h[direction] = hits["R@1"]
        result.append({"direction":direction,
                       **{k:float(value.mean()) for k,value in hits.items()}})
    return result, h, mapped


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=HERE/"outputs/shared_xm3600")
    ap.add_argument("--data-dir",type=Path,default=HERE/"data")
    ap.add_argument("--budgets",type=int,nargs="+",default=[50,100],
                    help="German EN pair counts; Chinese budget always fixed at 50")
    ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    ap.add_argument("--methods",nargs="+",choices=METHODS,
                    default=list(METHODS))
    ap.add_argument("--eval-split",choices=["val","test"],default="val",
                    help="Use val for pilot; evaluate test only when method choice is frozen")
    ap.add_argument("--split-seed",type=int,default=20261130)
    ap.add_argument("--dim",type=int,default=128)
    ap.add_argument("--batch",type=int,default=24)
    ap.add_argument("--ot-batch",type=int,default=256)
    ap.add_argument("--iterations",type=int,default=20)
    ap.add_argument("--clusters",type=int,default=20)
    ap.add_argument("--restarts",type=int,default=5)
    ap.add_argument("--bootstrap",type=int,default=1000)
    ap.add_argument("--device",default="cuda")
    args=ap.parse_args()
    if (not args.budgets or not args.seeds or not args.methods
        or max(args.budgets)>300 or min(args.budgets)<1
        or len(set(args.budgets))!=len(args.budgets)
        or len(set(args.methods))!=len(args.methods)
        or len(set(args.seeds))!=len(args.seeds)
        or min(args.dim,args.batch,args.ot_batch,args.iterations,
               args.clusters,args.restarts,args.bootstrap)<1):
        ap.error("Invalid hyperparameters; 1<=German pair budgets<=300")
    args.out=args.out.resolve();args.data_dir=args.data_dir.resolve()
    args.out.mkdir(parents=True,exist_ok=True);args.data_dir.mkdir(parents=True,exist_ok=True)
    captions_path = args.data_dir/"captions.zip"
    images_path = args.data_dir/"images.tgz"
    download(CAPTIONS_URL,captions_path)
    ids,captions=read_captions(captions_path)
    split=fixed_split(ids,args.split_seed)
    download(IMAGES_URL,images_path)

    # Exactly train-only third-bank images and eval-only images in a fixed order.
    image_positions = np.concatenate([split["visual_bank"],split[args.eval_split]])
    image_ids = ids[image_positions]
    from huggingface_hub import model_info
    revisions = {l:model_info(name).sha for l,name in MODELS.items()}
    signature = {
        "dataset":"Google Crossmodal-3600 captions about same images; NOT translations",
        "caption_archive_sha256":sha(captions_path),
        "images_archive_sha256":sha(images_path),
        "split_seed":args.split_seed,"dim":args.dim,
        "models":MODELS,"revisions":revisions,
        "train_val_test":[2200,400,1000],
        "train_subgroups":[300,300,400,400,400,400],
        "use_of_test_in_fit":False,
        "chinese_pairs":50,
        "german_budgets":args.budgets,
        "methods":args.methods,
        "seeds":args.seeds,
        "fit_hparams":{"ot_batch":args.ot_batch,"iterations":args.iterations,
                       "clusters":args.clusters,"restarts":args.restarts}
    }
    protocol=args.out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != signature:
        raise ValueError("Protocol differs from output directory; use a NEW --out")
    protocol.write_text(json.dumps(signature,ensure_ascii=False,indent=2))
    manifest={name:ids[idx].tolist() for name,idx in split.items()}
    manifest["human_caption_not_literal_translation"]=True
    manifest["cross_language_anchor_ids_overlap"]=bool(
        set(manifest["zh_anchors"]) & set(manifest["de_anchors"]))
    (args.out/"split_manifest.json").write_text(json.dumps(manifest,indent=2))
    if manifest["cross_language_anchor_ids_overlap"]:
        raise AssertionError("Cross-lingual supervision leaked through shared anchors")

    # Reuse text feature caches across val/test runs (same 3600 human captions).
    raw={}
    for language in LANGUAGES:
        cache=args.data_dir/f"text_{language}.npz"
        fn=encode_zh if language=="zh" else encode_de
        raw[language]=cache_array(cache,
            {"archive":signature["caption_archive_sha256"],
             "encoder":MODELS[language],"rev":revisions[language],
             "pooling":"SentenceTransformer" if language=="zh" else "masked_mean"},
            lambda l=language, f=fn: f(captions[l],revisions[l],args.batch,args.device))
    cache_en=args.data_dir/"text_en.npz"
    cache_im=args.data_dir/f"images_{args.eval_split}.npz"
    en_exists=cache_en.exists()
    im_exists=cache_im.exists()
    if en_exists:
        raw["en"]=cache_array(cache_en,
               {"archive":signature["caption_archive_sha256"],
                "encoder":MODELS["en"],"rev":revisions["en"],
                "pooling":"CLIP projected text"},lambda:None)
    if im_exists:
        raw["i_all"]=cache_array(cache_im,
                {"images_sha":signature["images_archive_sha256"],
                 "ids":image_ids.tolist(),"encoder":MODELS["en"],"rev":revisions["en"],
                 "pooling":"CLIP projected vision"},lambda:None)
    if not en_exists or not im_exists:
        images=get_images(images_path,image_ids) if not im_exists else []
        if en_exists:
            # CLIP's model is also needed to encode images. To avoid
            # unnecessarily re-encoding English text, pass an empty text batch.
            import clip_encoders
            model,tok,processor=clip_encoders.load_clip(MODELS["en"],revisions["en"],args.device)
            image_chunks=[]
            for start in range(0,len(images),args.batch):
                image_chunks.append(clip_encoders.encode_images(
                    model,processor,images[start:start+args.batch],args.device))
            img_new=np.concatenate(image_chunks)
            del model,tok,processor
        elif im_exists:
            import clip_encoders
            model,tok,processor=clip_encoders.load_clip(MODELS["en"],revisions["en"],args.device)
            chunks=[]
            for start in range(0,len(captions["en"]),args.batch):
                chunks.append(clip_encoders.encode_texts(
                    model,tok,captions["en"][start:start+args.batch],args.device))
            en_new=np.concatenate(chunks)
            del model,tok,processor
        else:
            en_new,img_new=encode_clip_text_image(
                captions["en"],images,revisions["en"],args.batch,args.device)
        if not en_exists:
            raw["en"]=cache_array(cache_en,
                {"archive":signature["caption_archive_sha256"],
                 "encoder":MODELS["en"],"rev":revisions["en"],
                 "pooling":"CLIP projected text"},lambda:en_new)
        if not im_exists:
            raw["i_all"]=cache_array(cache_im,
                {"images_sha":signature["images_archive_sha256"],
                 "ids":image_ids.tolist(),"encoder":MODELS["en"],"rev":revisions["en"],
                 "pooling":"CLIP projected vision"},lambda:img_new)

    # PCA uses TRAIN only; English and Image share principal axes but have
    # separate training modality means, consistent with existing Rosetta3 code.
    image_bank_count=len(split["visual_bank"])
    image_train_raw=raw["i_all"][:image_bank_count]
    image_eval_raw=raw["i_all"][image_bank_count:]
    english_train=raw["en"][split["train"]]
    e_pca,i_pca=PCA.fit_shared(args.dim,[english_train,image_train_raw],0)
    proj={"en":e_pca,"i":i_pca}
    for language in LANGUAGES:
        proj[language]=PCA(args.dim,0).fit(raw[language][split["train"]])
        proj["raw_"+language]=raw[language]
    proj["raw_en"]=raw["en"]
    proj["raw_i_eval"]=image_eval_raw
    img_bank=i_pca.transform(image_train_raw)
    en_bank=e_pca.transform(raw["en"][split["visual_bank"]])
    img_mean=img_bank.mean(axis=0,keepdims=True)
    outputs=[];paired=[];examples=[]
    settings=json.dumps(signature,sort_keys=True)
    for seed in args.seeds:
        for method in args.methods:
            # Fixed 50 ZH-EN paired anchors, regardless of DE pair budget.
            ckpt_zh=fit_map(args,"zh",method,50,seed,split,proj,
                            img_bank,en_bank,settings)
            for budget in args.budgets:
                ckpt_de=fit_map(args,"de",method,budget,seed,split,proj,
                                img_bank,en_bank,settings)
                directions,hits,mapped=evaluate(args,split,ids,proj,
                    {"zh":ckpt_zh,"de":ckpt_de},img_mean)
                for row in directions:
                    outputs.append({"split":args.eval_split,"seed":seed,
                                    "zh_budget":50,"de_budget":budget,
                                    "method":method,"n":len(split[args.eval_split]),**row})
                print("Split",args.eval_split,"seed",seed,"de_budget",budget,
                      "method",method,"ZH-DE R@1",directions[0]["R@1"],
                      "DE-ZH R@1",directions[1]["R@1"],flush=True)
                # Retain query-level hits for paired-method bootstrapping.
                for direction,v in hits.items():
                    key=(seed,budget,method,direction)
                    # Records can be compared exactly by index on same split.
                    np.save(args.out/f".hit_{args.eval_split}_{seed}_{budget}_{method}_{direction}.npy",v)
                if method in ("text_only","joint"):
                    q=mapped["zh"]; cand=mapped["de"]
                    score=q@cand.T
                    picks=score.argmax(axis=1)
                    pos=split[args.eval_split]
                    for index in range(min(len(pos),20)):
                        j=int(picks[index])
                        examples.append({"split":args.eval_split,"seed":seed,
                                         "de_budget":budget,"method":method,
                                         "query_id":str(ids[pos[index]]),
                                         "retrieved_id":str(ids[pos[j]]),
                                         "same_image_id":int(index==j),
                                         "zh_caption":captions["zh"][pos[index]],
                                         "de_retrieved":captions["de"][pos[j]]})
                write_csv(args.out/f"{args.eval_split}_retrieval.csv",outputs)
    for seed in args.seeds:
        for budget in args.budgets:
            for direction in ("ZH-DE","DE-ZH","ZH-EN","DE-EN","ZH-I","DE-I","EN-I"):
                for method,base in (("joint","text_only"),("joint","joint_caption"),
                                    ("text_only","pairs_only")):
                    fa=args.out/f".hit_{args.eval_split}_{seed}_{budget}_{method}_{direction}.npy"
                    fb=args.out/f".hit_{args.eval_split}_{seed}_{budget}_{base}_{direction}.npy"
                    if not fa.exists() or not fb.exists():
                        continue
                    stats=compare_hits(np.load(fa),np.load(fb),seed=seed,
                                       repeats=args.bootstrap)
                    paired.append({"split":args.eval_split,"seed":seed,
                                   "de_budget":budget,"direction":direction,
                                   "compared":method,"baseline":base,**stats})
    write_csv(args.out/f"{args.eval_split}_paired_differences.csv",paired)
    write_csv(args.out/f"{args.eval_split}_mined_examples.csv",examples)
    print("DONE:",args.out/f"{args.eval_split}_retrieval.csv",flush=True)


if __name__=="__main__":
    main()
