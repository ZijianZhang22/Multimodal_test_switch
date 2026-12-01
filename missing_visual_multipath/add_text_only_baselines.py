#!/usr/bin/env python3
"""Add two precisely labeled text-only baselines to prior FR image-retrieval controls.

strict_text_pairs:
   ZH/DE text-only PCA + EN-text-only PCA + supervised Procrustes.
   No image features are used in *any downstream alignment fitting*,
   including PCA. Held-out image embeddings are projected using the
   EN-text-only PCA after training.
text_only_ot_shared_pca:
   Existing Rosetta text_only checkpoints (no image-based OT term) but
   the original PCA was jointly fit on CLIP text AND image features.
   Hence this is NOT a strict zero-image preprocessing baseline.

Pre-existing joint/true/wrong image supervision numbers come directly
from the previous completed wrong-image experiment's retrieval.csv.
This script does not retrain or overwrite those models.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import (
    PCA, build_projected, compare_hits, digest, fit_independent,
    fuse, load_french, load_pivot_ckpt, orthogonal_map, pair_hits,
    project, split_anchor_indices, unit, validate_base,
    validate_sources, write_csv,
)
from sweep_pair_budgets import nested_links

METRICS=("R@1","R@5","R@10")
STRICT="strict_text_pairs"
SHARED="text_only_ot_shared_pca"
OLD=("base",)


def text_only_training(d,de,dim,zh_indices,de_indices):
    """Fit ALL downstream PCA and pivot maps on TEXT features only.

    No image features, image IDs, CLIP image bank statistics or test labels
    enter this function. Test image projection happens outside this function.
    The English CLIP text encoder was originally image-text-pretrained.
    """
    fit_zh=np.vstack((d["l_pair"],d["l_pool"]))
    fit_de=np.vstack((de["l_pair"],de["l_pool"]))
    en_fit=d["e_fit"]
    source_zh_pca=PCA(dim,0).fit(fit_zh)
    source_de_pca=PCA(dim,0).fit(fit_de)
    english_pca=PCA(dim,0).fit(en_fit)
    zh=source_zh_pca.transform(fit_zh)
    german=source_de_pca.transform(fit_de)
    english_pairs=english_pca.transform(d["e_pair"])
    if not (len(d["l_pair"])==len(de["l_pair"])==len(english_pairs)):
        raise ValueError("Incorrect bilingual training anchor lengths")
    if set(zh_indices)&set(de_indices):
        raise ValueError("ZH and DE original anchors overlap")
    wz=orthogonal_map(zh[zh_indices],english_pairs[zh_indices])
    wd=orthogonal_map(german[de_indices],english_pairs[de_indices])
    zeros=np.zeros((1,dim),dtype=np.float64)
    pivot_maps={
        "zh":{"W":wz,"mean_x":zeros.copy(),"mean_y":zeros.copy()},
        "de":{"W":wd,"mean_x":zeros.copy(),"mean_y":zeros.copy()},
    }
    for name in ("zh","de"):
        w=pivot_maps[name]["W"]
        np.testing.assert_allclose(w.T@w,np.eye(dim),atol=1e-8)
    return pivot_maps,{"zh":zh,"de":german},english_pca


def fit_french_and_retrieve(fr_features,fr_pca,pivot_maps,train_pivot,
                            image_vectors,ids,links):
    """FR is mapped from paired French/pivot TEXT only."""
    fr_train=fr_pca.transform(np.vstack((fr_features["l_pair"],
                                          fr_features["l_pool"])))
    fr_test=fr_pca.transform(fr_features["e_test"])
    text_targets={
        "zh":project(train_pivot["zh"],pivot_maps["zh"]),
        "de":project(train_pivot["de"],pivot_maps["de"]),
    }
    paths=fit_independent(fr_train,text_targets,links)
    mapped_fr=fuse(fr_test,paths,np.array([0.5,0.5]))
    return pair_hits(mapped_fr,image_vectors,ids,ids)


def old_control_rows(path,seeds,budgets,images):
    """Re-use OLD results, never change their numbers or recompute GPU maps."""
    if not path.is_file():
        raise FileNotFoundError("Previous wrong-image retrieval CSV missing: "+str(path))
    want=set(seeds)
    relevant=set(budgets)
    original={}
    with path.open(encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f)
        needed={"seed","fr_pairs_per_path","condition","direction",*METRICS}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError("Wrong-image retrieval CSV missing required fields")
        for row in reader:
            if row["direction"]!="FR-I":
                continue
            seed=int(row["seed"])
            budget=int(row["fr_pairs_per_path"])
            if seed not in want or budget not in relevant:
                continue
            key=(seed,budget,row["condition"])
            if key in original:
                raise ValueError("Duplicate previous result row "+str(key))
            original[key]={metric:float(row[metric]) for metric in METRICS}
    # Include only precisely the same 4 relevant conditions:
    # base, correct joint200/400 and average wrong joint200/400.
    result=[]
    for seed in seeds:
        for budget in budgets:
            key=(seed,budget,"base")
            if key not in original:
                raise ValueError("Missing previous Base row "+str(key))
            result.append({
                "seed":seed,"fr_pairs_per_path":budget,
                "condition":"base","image_pairs":0,"source":"previous_negative_control",
                "fr_image_training_pairs":0,
                "image_preprocessing_during_training":True,
                **original[key],
            })
            for count in images:
                good=f"matched_joint_img{count}"
                key=(seed,budget,good)
                if key not in original:
                    raise ValueError("Missing previous correct visual row "+str(key))
                result.append({
                    "seed":seed,"fr_pairs_per_path":budget,"condition":good,
                    "image_pairs":count,"source":"previous_negative_control",
                    "fr_image_training_pairs":0,
                    "image_preprocessing_during_training":True,
                    **original[key],
                })
                wrong=[]
                for key_id in sorted(original):
                    if (key_id[0]==seed and key_id[1]==budget
                        and key_id[2].startswith(f"wrong_joint_img{count}_r")):
                        wrong.append(original[key_id])
                if not wrong:
                    raise ValueError(f"Missing shuffled results seed={seed}, FR={budget}, images={count}")
                result.append({
                    "seed":seed,"fr_pairs_per_path":budget,
                    "condition":f"wrong_joint_img{count}_mean",
                    "image_pairs":count,"source":f"mean_of_{len(wrong)}_prior_permutations",
                    "fr_image_training_pairs":0,
                    "image_preprocessing_during_training":True,
                    **{m:float(np.mean([w[m] for w in wrong])) for m in METRICS},
                })
    return result


def one_row(seed,budget,name,hits,source,visual_pca):
    return {
        "seed":seed,"fr_pairs_per_path":budget,"condition":name,
        "image_pairs":0,"source":source,
        "fr_image_training_pairs":0,
        "image_preprocessing_during_training":visual_pca,
        **{m:float(hits[m].mean()) for m in METRICS},
    }


def run(args):
    d,de,_,_=validate_sources(args.work,args.language_work,args.dim)
    fr,fr_path=load_french(args.language_work,d)
    protocol,protocol_file=validate_base(args,d,de,fr_path)
    seeds=args.seeds
    ids=d["e_test_ids"].astype(str)
    if not np.array_equal(ids,fr["e_test_ids"].astype(str)):
        raise ValueError("French image evaluation IDs do not match")
    if not np.array_equal(ids,d["i_test_ids"].astype(str)):
        raise ValueError("Image evaluation IDs do not match")
    if (set(ids)&set(d["l_pair_ids"].astype(str))
        or set(ids)&set(d["l_pool_ids"].astype(str))
        or set(ids)&set(d["i_bank_ids"].astype(str))):
        raise ValueError("Held-out image overlaps train text/pivot bank")

    record={
        "protocol":"add_strict_and_cached_text_only_controls_v1",
        "original_protocol_sha256":digest(protocol_file),
        "french_feature_sha256":digest(fr_path),
        "negative_control_results_sha256":digest(args.reference),
        "dimension":args.dim,"seeds":seeds,
        "zh_budget":args.zh_budget,"de_budget":args.de_budget,
        "fr_budgets":args.fr_budgets,"cal_pairs":args.cal_pairs,
        "image_budgets_for_previous_results":args.image_budgets,
        "strict_method":"text-only PCA from EN e_fit and ZH/DE text features, supervised Procrustes 50/100 links",
        "strict_no_downstream_image_features_used_in_training":True,
        "aux_cached_text_only":"original Rosetta text_only: text OT but shared text+image PCA in original protocol",
        "model_pretraining":"CLIP text+image pretraining not controlled; only downstream alignment has zero images",
        "evaluation":"same 1000 heldout Flickr8K image IDs; image projected into each baseline's PCA",
    }
    args.out.mkdir(parents=True,exist_ok=True)
    protocol_path=args.out/"protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8"))!=record:
        raise ValueError("Existing OUT/protocol.json has different settings")
    protocol_path.write_text(json.dumps(record,indent=2,ensure_ascii=False))

    rows=old_control_rows(args.reference,seeds,args.fr_budgets,args.image_budgets)
    ci=[]
    fr_pca=PCA(args.dim,0).fit(np.vstack((fr["l_pair"],fr["l_pool"])))

    # Optional comparative Rosetta text_only checkpoint. This is a
    # SAME-SHARED-PCA ablation, *not* the fully image-free method.
    has_cached_text_only="text_only" in protocol.get("methods",[])
    if has_cached_text_only:
        target,source,_=build_projected(d,de,args.dim)
        shared_images=unit(target["i_test"]-target["image_mean"])
        shared_source={
            "zh":np.vstack((source["zh"]["pair"],source["zh"]["pool"])),
            "de":np.vstack((source["de"]["pair"],source["de"]["pool"])),
        }
    else:
        print("No pretrained Rosetta text_only method in protocol; strict baseline still runs",
              flush=True)

    for seed in seeds:
        zi,di=split_anchor_indices(len(d["l_pair"]),
                                   args.zh_budget,args.de_budget,seed)
        links_by_budget=nested_links(
            len(d["l_pair"]),np.r_[zi,di],args.fr_budgets,args.cal_pairs,
            seed,n_pool=len(d["l_pool"]))
        strict_maps,strict_src,en_pca=text_only_training(
            d,de,args.dim,zi,di)
        # No train image passed to text_only_training. Image features used
        # BELOW solely to project held-out evaluation images.
        strict_images=en_pca.transform(d["i_test"])
        shared_maps=None
        if has_cached_text_only:
            z_map,z_path=load_pivot_ckpt(
                args.base_out,"zh","text_only",args.zh_budget,
                seed,zi,args.dim)
            g_map,g_path=load_pivot_ckpt(
                args.base_out,"de","text_only",args.de_budget,
                seed,di,args.dim)
            shared_maps={"zh":z_map,"de":g_map}
        for budget in args.fr_budgets:
            links=links_by_budget[budget]
            strict_hits=fit_french_and_retrieve(
                fr,fr_pca,strict_maps,strict_src,strict_images,ids,links)
            rows.append(one_row(seed,budget,STRICT,strict_hits,
                                "new_strict_no_image_training",False))
            print(f"seed={seed} FRpairs/path={budget:3d} {STRICT}: "
                  f"R@1={100*strict_hits['R@1'].mean():.2f}% "
                  f"R@5={100*strict_hits['R@5'].mean():.2f}% "
                  f"R@10={100*strict_hits['R@10'].mean():.2f}%",flush=True)
            if shared_maps is not None:
                shared_hits=fit_french_and_retrieve(
                    fr,fr_pca,shared_maps,shared_source,shared_images,ids,links)
                rows.append(one_row(seed,budget,SHARED,shared_hits,
                                    "existing_rosetta_text_OT_checkpoint",True))
                print(f"seed={seed} FRpairs/path={budget:3d} {SHARED}: "
                      f"R@1={100*shared_hits['R@1'].mean():.2f}% "
                      f"R@5={100*shared_hits['R@5'].mean():.2f}% "
                      f"R@10={100*shared_hits['R@10'].mean():.2f}%",flush=True)
                for metric in METRICS:
                    ci.append({
                        "seed":seed,"fr_pairs_per_path":budget,
                        "direction":"FR-I","metric":metric,
                        "compared":SHARED,"baseline":STRICT,
                        **compare_hits(shared_hits[metric],strict_hits[metric],
                                       seed=seed+977+budget,repeats=args.bootstrap)
                    })
        write_csv(args.out/"comparison.csv",rows)
        write_csv(args.out/"text_only_paired_differences.csv",ci)
    print("DONE:",args.out/"comparison.csv",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("work","language-work","base-out","reference","out"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--dim",type=int,default=128)
    p.add_argument("--pivot-method",choices=("joint","joint_caption","pairs_only","text_only"),
                   default="joint")
    p.add_argument("--zh-budget",type=int,default=50)
    p.add_argument("--de-budget",type=int,default=100)
    p.add_argument("--fr-budgets",type=int,nargs="+",default=[50,350,850])
    p.add_argument("--image-budgets",type=int,nargs="+",default=[200,400])
    p.add_argument("--cal-pairs",type=int,default=40)
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--bootstrap",type=int,default=1000)
    args=p.parse_args()
    args.fr_budgets=sorted(args.fr_budgets)
    args.image_budgets=sorted(args.image_budgets)
    if (len(set(args.fr_budgets))!=len(args.fr_budgets)
        or len(set(args.image_budgets))!=len(args.image_budgets)
        or len(set(args.seeds))!=len(args.seeds)
        or min(args.dim,args.zh_budget,args.de_budget,args.cal_pairs,args.bootstrap,
               *args.fr_budgets,*args.image_budgets)<1
        or args.fr_budgets[0]<50
        or any(n<0 for n in args.seeds)):
        p.error("Invalid seed, pair budgets or dimension")
    for field in ("work","language_work","base_out","reference","out"):
        setattr(args,field,getattr(args,field).resolve())
    run(args)


if __name__=="__main__":
    main()
