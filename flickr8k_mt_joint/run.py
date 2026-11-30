#!/usr/bin/env python3
"""Flickr8K-CN + NLLB English->German: disjoint text anchors, shared-image joint maps.

Frozen Chinese text2vec, German GBERT, and native English/image CLIP.
Chinese captions for the visual bank come from original flickr8kzhc corpus.
German captions for the SAME bank images are NLLB translations of English.
ZH-EN and DE-EN supervised anchor IDs are disjoint by construction.
No test caption/image participates in fitting. No direct ZH-DE supervised loss
except the explicitly named 'matched_joint' indirect same-image condition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "visual_anchor"),
                str(ROOT / "multilingual_rosetta"),
                str(ROOT / "xm3600_shared")]
from core import PCA, fit_space_pcas
from geometry import audit_ids, unit, pair_hits, compare_hits, method_setup
from image_anchor import (
    align_image_pairs, jointly_refine_two_maps, composition_error,
    chosen_image_indices, derangement, project,
)
from prepare_real import parse_captions
from prepare_languages import translate, encode


METHODS = ("pairs_only", "text_only", "joint", "joint_caption")
CONDITIONS = ("base", "matched", "shuffled", "matched_joint", "shuffled_joint")
DIRECTIONS = ("ZH-DE", "DE-ZH", "ZH-EN", "DE-EN",
              "ZH-I", "DE-I", "EN-I")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def validate_sources(work, language_work, dimension):
    with np.load(work / "features.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    audit_ids(d)
    lock = json.loads((work / "model_revisions.json").read_text())
    if lock["models"]["e"] != lock["models"]["i"] or "clip" not in lock["models"]["e"].lower():
        raise ValueError("Original features must use native shared CLIP text + image")
    with np.load(language_work / "de_features.npz", allow_pickle=False) as f:
        de = {k: f[k] for k in f.files}
    provenance = json.loads(str(de["metadata"]))
    if "NLLB synthetic" not in provenance.get("provenance", ""):
        raise ValueError("This experiment requires NLLB machine-translated German")
    for name, original in (("l_pair", "l_pair"), ("l_pool", "l_pool"),
                           ("e_test", "e_test")):
        if not np.array_equal(de[name + "_ids"].astype(str), d[original + "_ids"].astype(str)):
            raise ValueError("German feature IDs do not match original Flickr8K-CN split: "+name)
    if dimension > min(len(d["l_pair"]), d["l_pair"].shape[1],
                       d["e_pair"].shape[1], de["l_pair"].shape[1]):
        raise ValueError("Requested PCA dimension exceeds fitted/source dimensions")
    return d, de, lock, provenance


def bank_captions(work: Path, image_ids):
    raw = work / "raw"
    en = parse_captions((raw / "flickr8kenc.caption.txt").read_text(encoding="utf-8"))
    zh = parse_captions((raw / "flickr8kzhc.caption.txt").read_text(encoding="utf-8"))
    ids = [str(i) for i in image_ids]
    missing_en = [k for k in ids if (k, 0) not in en]
    missing_zh = [k for k in ids if (k, 0) not in zh]
    if missing_en or missing_zh:
        raise ValueError(f"Missing visual-bank descriptions: en={missing_en[:3]}, zh={missing_zh[:3]}")
    return ids, [en[k, 0] for k in ids], [zh[k, 0] for k in ids]


def encode_image_bank_text(args, d, lock, ids, en_text, zh_text, protocol_token):
    """Encode only the train visual bank; do not fetch/re-encode CLIP images."""
    cache_path = args.data_dir / "flickr_mt_visual_bank.npz"
    zh_revision = lock["revisions"]["l"]
    signature = json.dumps({"protocol":protocol_token, "ids":ids,
                            "zh_text_sha256":hashlib.sha256("\0".join(zh_text).encode()).hexdigest(),
                            "en_text_sha256":hashlib.sha256("\0".join(en_text).encode()).hexdigest(),
                            "zh_model":lock["models"]["l"],"zh_revision":zh_revision,
                            "de_model":"deepset/gbert-base",
                            "de_translation":"facebook/nllb-200-distilled-600M"},
                           sort_keys=True)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as f:
            if str(f["signature"]) == signature:
                zh_vectors, de_vectors = f["zh"].copy(), f["de"].copy()
                if len(zh_vectors) == len(de_vectors) == len(ids):
                    print("Reusing Flickr8K same-image bank source features", cache_path, flush=True)
                    return zh_vectors, de_vectors
        raise ValueError("Stale bank feature cache; select new DATA_DIR or remove only this cache")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(lock["models"]["l"], revision=zh_revision,
                                device=args.device, trust_remote_code=False)
    model.max_seq_length = 128
    zh_vectors = model.encode(zh_text, batch_size=args.encode_batch,
                              show_progress_bar=True, convert_to_numpy=True,
                              normalize_embeddings=False).astype("float32")
    del model
    # Translate only the training visual-bank captions, and share existing
    # NLLB training translation cache. The original held-out test is untouched.
    de_text = translate({"bank":en_text}, "de",
                        args.language_work / "de" / "translations.json",
                        device=args.device, batch_size=args.encode_batch)["bank"]
    de_vectors = encode({"bank":de_text}, "de",
                        device=args.device, batch_size=args.encode_batch)["bank"]
    if (not np.isfinite(zh_vectors).all() or not np.isfinite(de_vectors).all()
            or len(zh_vectors) != len(ids) or len(de_vectors) != len(ids)):
        raise ValueError("Encoded visual bank has invalid shape or values")
    tmp = cache_path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, zh=zh_vectors, de=de_vectors,
                        signature=np.asarray(signature))
    tmp.replace(cache_path)
    return zh_vectors, de_vectors


def split_anchor_indices(n, zh_budget, de_budget, seed):
    """NESTED German budgets, with NO overlapped bilingual English anchors."""
    if min(zh_budget, de_budget) < 1 or zh_budget + de_budget > n:
        raise ValueError("Not enough independent English caption anchor images")
    zh = np.random.default_rng(seed).choice(n, zh_budget, replace=False)
    remaining = np.setdiff1d(np.arange(n), zh, assume_unique=True)
    de = np.random.default_rng(seed + 100_007).permutation(remaining)[:de_budget]
    if np.intersect1d(zh, de).size:
        raise AssertionError("Chinese and German supervised anchor images overlap")
    return zh, de


def tensor(x):
    import torch
    return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32))


def fitted_or_cached(args, language, method, budget, seed,
                     indices, src, target, image_bank, english_bank, protocol):
    from rosetta3 import WassersteinProcrustes3
    ckpt_path = args.out / "maps" / f"{language}_{method}_b{budget}_s{seed}.npz"
    settings = json.dumps(protocol, sort_keys=True)
    if ckpt_path.exists():
        with np.load(ckpt_path, allow_pickle=False) as f:
            if str(f["settings"]) != settings or not np.array_equal(f["indices"], indices):
                raise ValueError("Incompatible cached map: " + str(ckpt_path))
            ckpt = {k: f[k].copy() for k in ("W", "mean_x", "mean_y")}
        return ckpt
    init, ly, lz, third = method_setup(method, image_bank, english_bank, seed)
    model = WassersteinProcrustes3(
        init_mode=init, lambda_y=ly, lambda_z=lz,
        anchor_centering="source_pool",
        num_clusters=min(args.clusters, len(src["pool"])//2, len(target["e_pool"])//2),
        num_restarts=args.restarts, batch_size=args.ot_batch,
        num_iterations=args.iterations, num_workers=1, num_threads=1)
    x = tensor(src["pool"])
    y = tensor(target["e_pool"])
    px, py = tensor(src["pair"][indices]), tensor(target["e_pair"][indices])
    if method == "pairs_only":
        model.fit_supervised(x, y, px, py)
    else:
        model.fit(x, y, px, py, randomness=seed,
                  samples_z=tensor(third) if third is not None else None)
    ckpt = {k: getattr(model, k).numpy().copy() for k in ("mean_x", "mean_y")}
    ckpt["W"] = model.weight.numpy().copy()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **ckpt, indices=indices, settings=np.asarray(settings),
                        lambda_y=ly, lambda_z=lz)
    tmp.replace(ckpt_path)
    print(f"Fitted {language} method={method} pair_budget={budget} seed={seed}", flush=True)
    return ckpt


def build_projected(d, de, dim):
    pcas = fit_space_pcas(d, dim, 0, shared_ei=True, joint_ei=False)
    target = {key: pcas[key[0]].transform(d[key])
              for key in ("e_pair","e_pool","e_bank","e_test","i_bank","i_test")}
    target["image_mean"] = target["i_bank"].mean(axis=0, keepdims=True)
    sources = {
        "zh": {"pair":d["l_pair"],"pool":d["l_pool"],"test":d["l_test"]},
        "de": {"pair":de["l_pair"],"pool":de["l_pool"],"test":de["e_test"]},
    }
    src_pcas = {}
    for lang, src in sources.items():
        fit = np.concatenate((src["pair"], src["pool"]), axis=0)
        pca = PCA(dim, 0).fit(fit)
        src_pcas[lang] = pca
        sources[lang] = {key:pca.transform(value) for key,value in src.items()}
    return target, sources, src_pcas


def evaluate(args, ids, raw_test, target, maps, condition):
    mapped = {lang:project(raw_test[lang],maps[lang]) for lang in ("zh", "de")}
    english = {
        lang:unit(target["e_test"]-maps[lang]["mean_y"])
        for lang in ("zh","de")
    }
    image = unit(target["i_test"]-target["image_mean"])
    pairs = {
        "ZH-DE":(mapped["zh"],mapped["de"]),
        "DE-ZH":(mapped["de"],mapped["zh"]),
        "ZH-EN":(mapped["zh"],english["zh"]),
        "DE-EN":(mapped["de"],english["de"]),
        "ZH-I":(mapped["zh"],image),
        "DE-I":(mapped["de"],image),
        "EN-I":(unit(target["e_test"]-maps["zh"]["mean_y"]),image),
    }
    err = composition_error(raw_test["zh"],raw_test["de"],maps["zh"],maps["de"])
    if err > 1e-7:
        raise AssertionError("Two-map composition W_zh @ W_de.T failed: " + str(err))
    output, hits = [], {}
    for direction, (query, candidate) in pairs.items():
        hit = pair_hits(query, candidate, ids, ids)
        hits[direction] = hit["R@1"]
        output.append({"condition":condition,"direction":direction,
                       "n":len(ids),"R@1":float(hit["R@1"].mean()),
                       "R@5":float(hit["R@5"].mean()),
                       "R@10":float(hit["R@10"].mean()),
                       "composition_max_abs_error":err})
    return output, hits


def run(args):
    d, de, lock, provenance = validate_sources(args.work,args.language_work,args.dim)
    ids, en_text, zh_text = bank_captions(args.work,d["i_bank_ids"])
    if not np.array_equal(d["i_bank_ids"],d["e_bank_ids"]):
        raise ValueError("Visual bank captions and images are not row-aligned")
    if set(ids) & set(map(str,d["e_test_ids"])):
        raise AssertionError("Bank and heldout test image IDs overlap")
    if set(ids) & set(map(str,d["l_pair_ids"])):
        raise AssertionError("Image bank and bilingual text anchors overlap")
    if set(ids) & set(map(str,d["l_pool_ids"])):
        raise AssertionError("Image bank and source pool overlap")
    protocol = {
        "dataset":"Flickr8K-CN", "test":"original human Chinese + NLLB synthetic German",
        "original_features_sha256":digest(args.work/"features.npz"),
        "german_features_sha256":digest(args.language_work/"de_features.npz"),
        "model_lock_sha256":digest(args.work/"model_revisions.json"),
        "split_protocol":"Original Flickr8K-CN IDs; disjoint Chinese/German anchors",
        "image_ids":ids, "dimension":args.dim, "methods":args.methods,
        "german_text_budgets":args.budgets, "chinese_text_budget":args.zh_budget,
        "image_budgets":args.image_pairs,"seeds":args.seeds,
        "clusters":args.clusters,"restarts":args.restarts,
        "iterations":args.iterations,"ot_batch":args.ot_batch,
        "prior":args.prior,"cross_weight":args.cross_weight,
        "joint_iterations":args.joint_iterations,
        "note":"Machine-translated German and same-image ID supervision; neither is naturally independent"
    }
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("Existing OUT has a different protocol; select new OUT")
    manifest.write_text(json.dumps(protocol,indent=2,ensure_ascii=False))
    target, sources, source_pca = build_projected(d,de,args.dim)
    zh_bank, de_bank = encode_image_bank_text(
        args,d,lock,ids,en_text,zh_text,hashlib.sha256(
            json.dumps({"original":protocol["original_features_sha256"],
                        "german":protocol["german_features_sha256"]},sort_keys=True).encode()
        ).hexdigest())
    bank = {
        "zh":source_pca["zh"].transform(zh_bank),
        "de":source_pca["de"].transform(de_bank),
    }
    image_bank = unit(target["i_bank"]-target["image_mean"])
    raw_test = {"zh":sources["zh"]["test"], "de":sources["de"]["test"]}
    test_ids = d["e_test_ids"].astype(str)
    if not np.array_equal(d["l_test_ids"].astype(str),test_ids):
        raise ValueError("Chinese test IDs and German/English test IDs differ")
    retrieval, changes, diagnostic = [],[],[]
    for seed in args.seeds:
        zh_indices,_ = split_anchor_indices(len(d["e_pair"]),args.zh_budget,max(args.budgets),seed)
        for method in args.methods:
            zh_ckpt=fitted_or_cached(args,"zh",method,args.zh_budget,seed,
                        zh_indices,sources["zh"],target,target["i_bank"],target["e_bank"],protocol)
            for de_budget in args.budgets:
                zz, de_indices = split_anchor_indices(len(d["e_pair"]),args.zh_budget,de_budget,seed)
                if not np.array_equal(zz,zh_indices):
                    raise AssertionError("Chinese anchors changed across German pair budgets")
                de_ckpt=fitted_or_cached(args,"de",method,de_budget,seed,
                            de_indices,sources["de"],target,target["i_bank"],target["e_bank"],protocol)
                for image_budget in args.image_pairs:
                    ixs=chosen_image_indices(len(ids),seed,image_budget)
                    chosen={l:bank[l][ixs] for l in ("zh","de")}
                    true_img=image_bank[ixs]
                    hits={}
                    for condition in CONDITIONS:
                        if condition == "base":
                            ckpts={"zh":zh_ckpt,"de":de_ckpt}
                        elif condition in ("matched","shuffled"):
                            ckpts={}
                            for l,base in (("zh",zh_ckpt),("de",de_ckpt)):
                                if condition=="matched":
                                    actual=true_img
                                else:
                                    wrong=derangement(len(ids),seed+7777+(0 if l=="zh" else 12321))
                                    actual=image_bank[wrong[ixs]]
                                ckpts[l],before,after=align_image_pairs(
                                    base,chosen[l],actual,args.prior)
                                diagnostic.append({"seed":seed,"method":method,
                                    "de_text_pairs":de_budget,"image_pairs":image_budget,
                                    "condition":condition,"language":l,
                                    "train_pair_cos_before":before,"train_pair_cos_after":after})
                        else:
                            if condition=="matched_joint":
                                iz=ide=true_img
                                cross_perm=None
                            else:
                                bad_zh=derangement(len(ids),seed+7777)
                                bad_de=derangement(len(ids),seed+20098)
                                iz,ide=image_bank[bad_zh[ixs]],image_bank[bad_de[ixs]]
                                cross_perm=derangement(image_budget,seed+900003)
                            zw,dw=jointly_refine_two_maps(
                                zh_ckpt,de_ckpt,chosen["zh"],chosen["de"],iz,ide,
                                prior=args.prior,cross_weight=args.cross_weight,
                                iterations=args.joint_iterations,
                                cross_permutation=cross_perm)
                            ckpts={"zh":zw,"de":dw}
                        rows, hit = evaluate(args,test_ids,raw_test,target,ckpts,condition)
                        hits[condition]=hit
                        for row in rows:
                            row.update({"seed":seed,"method":method,
                                        "zh_text_pairs":args.zh_budget,
                                        "de_text_pairs":de_budget,"image_pairs":image_budget})
                            retrieval.append(row)
                    for direction in DIRECTIONS:
                        for left,right in (("matched","base"),("matched","shuffled"),
                                           ("matched_joint","matched"),
                                           ("matched_joint","shuffled_joint"),
                                           ("matched_joint","base")):
                            diff = compare_hits(hits[left][direction],hits[right][direction],
                                                seed=seed,repeats=args.bootstrap)
                            changes.append({"seed":seed,"method":method,
                                "de_text_pairs":de_budget,"zh_text_pairs":args.zh_budget,
                                "image_pairs":image_budget,"direction":direction,
                                "compared":left,"baseline":right,**diff})
                    progress = {name:float(hits[name]["ZH-DE"].mean()) for name in CONDITIONS}
                    print(f"Flickr8K seed={seed} method={method} DEpairs={de_budget} "
                          f"imagePairs={image_budget} ZH->DE: "+
                          " ".join(f"{key}={val*100:.2f}%" for key,val in progress.items()),flush=True)
                    write_csv(args.out/"retrieval.csv",retrieval)
                    write_csv(args.out/"paired_differences.csv",changes)
                    write_csv(args.out/"train_diagnostics.csv",diagnostic)
    print("DONE",args.out/"retrieval.csv",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--language-work",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--budgets",type=int,nargs="+",default=[50,100])
    p.add_argument("--zh-budget",type=int,default=50)
    p.add_argument("--image-pairs",type=int,nargs="+",default=[50,100,200,500])
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--dim",type=int,default=128)
    p.add_argument("--encode-batch",type=int,default=24)
    p.add_argument("--ot-batch",type=int,default=256)
    p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--restarts",type=int,default=5)
    p.add_argument("--clusters",type=int,default=20)
    p.add_argument("--prior",type=float,default=.02)
    p.add_argument("--cross-weight",type=float,default=.1)
    p.add_argument("--joint-iterations",type=int,default=5)
    p.add_argument("--bootstrap",type=int,default=400)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if (not a.budgets or not a.image_pairs or not a.methods or not a.seeds
        or len(set(a.budgets))!=len(a.budgets)
        or len(set(a.image_pairs))!=len(a.image_pairs)
        or len(set(a.seeds))!=len(a.seeds)
        or len(set(a.methods))!=len(a.methods)
        or min(a.zh_budget,a.dim,a.encode_batch,a.ot_batch,a.iterations,
               a.restarts,a.clusters,a.joint_iterations,a.bootstrap)<1
        or a.prior<=0 or a.cross_weight<0 or any(v<1 for v in a.budgets)
        or any(v<2 or v>500 for v in a.image_pairs) or any(s<0 for s in a.seeds)):
        p.error("Invalid budgets, seeds or model parameters")
    a.work=a.work.resolve();a.language_work=a.language_work.resolve()
    a.data_dir=a.data_dir.resolve();a.out=a.out.resolve()
    run(a)


if __name__=="__main__":
    main()
