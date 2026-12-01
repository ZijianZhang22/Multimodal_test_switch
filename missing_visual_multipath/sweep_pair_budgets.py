#!/usr/bin/env python3
"""Extended French text-pair and image-pivot budget ablation.

Original 50/100/200/350 text-pair training links stay exactly nested.
Budgets above 385 extend training to l_pool (1000 more disjoint train IDs).
CAUTION: l_pair Chinese is machine translated from English whereas l_pool
Chinese is native, so after 385 pairs the text-link source distribution
also changes. No French image vectors or image-text loss are ever used;
image IDs ARE used to construct cross-language text links.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from run import (
    PCA, anchored_pivots, build_projected, compare_hits, digest,
    fit_independent, fuse, load_french, load_pivot_ckpt, normalized_drift,
    pair_hits, project, split_anchor_indices, text_link_split, unit,
    validate_base, validate_sources, write_csv,
)

DIRECTIONS=("FR-I","I-FR","FR-ZH","FR-DE","FR-EN")
METRICS=("R@1","R@5","R@10")
REFERENCE_BUDGET=50


def nested_links(n_pair, forbidden, budgets, cal_pairs, seed, n_pool=0):
    """Return disjoint, nested FR text-link supervision.

    The first 350 links on each path exactly match the prior experiment.
    For budgets >385, additional links come from disjoint l_pool captions.
    Indices >= n_pair denote rows from l_pool, not new images.
    """
    budgets=sorted(set(int(v) for v in budgets))
    if not budgets or budgets[0]<REFERENCE_BUDGET:
        raise ValueError("Each text-link budget must be >=50")
    forbidden=np.asarray(forbidden,dtype=np.int64)
    if len(np.unique(forbidden))!=len(forbidden) or np.any(forbidden<0) or np.any(forbidden>=n_pair):
        raise ValueError("Invalid original frozen pivot anchor indices")
    fixed=text_link_split(n_pair,forbidden,REFERENCE_BUDGET,cal_pairs,seed)
    remain=np.setdiff1d(np.arange(n_pair,dtype=np.int64),forbidden,assume_unique=True)
    perm=np.random.default_rng(seed+310009).permutation(remain)
    # Original 350 split: zh adds perm[180:480], de adds perm[480:780]
    cursor=2*(REFERENCE_BUDGET+cal_pairs)
    retained=350-REFERENCE_BUDGET
    if len(perm)<cursor+2*retained:
        raise ValueError("Not enough original training captions for 350-pair reference")
    zh_extra=perm[cursor:cursor+retained]
    de_extra=perm[cursor+retained:cursor+2*retained]
    leftover=perm[cursor+2*retained:]
    # If odd, do not add an unbalanced training link to one path only.
    balanced=len(leftover)//2
    zh_rem=leftover[:balanced]
    de_rem=leftover[balanced:2*balanced]
    new_pool=np.random.default_rng(seed+410127).permutation(n_pool)+n_pair
    new_half=len(new_pool)//2
    zh_candidates=np.r_[fixed["zh_fit"],zh_extra,zh_rem,new_pool[:new_half]]
    de_candidates=np.r_[fixed["de_fit"],de_extra,de_rem,new_pool[new_half:2*new_half]]
    max_budget=min(len(zh_candidates),len(de_candidates))
    if budgets[-1]>max_budget:
        raise ValueError(f"Max disjoint pairs per FR language path = {max_budget}; requested {budgets[-1]}")
    results={}
    for budget in budgets:
        allocation={
            "zh_fit":zh_candidates[:budget].copy(),
            "de_fit":de_candidates[:budget].copy(),
            "zh_cal":fixed["zh_cal"].copy(),
            "de_cal":fixed["de_cal"].copy(),
        }
        ids=np.concatenate([*allocation.values(),forbidden])
        if len(np.unique(ids))!=len(ids):
            raise AssertionError("Text links, calibration and pivot anchors overlap")
        results[budget]=allocation
    for first,second in zip(budgets,budgets[1:]):
        for lang in ("zh_fit","de_fit"):
            np.testing.assert_array_equal(results[first][lang],
                                          results[second][lang][:first])
    if 50 in results:
        for key in fixed:
            np.testing.assert_array_equal(results[50][key],fixed[key])
    return results

def pivot_options(args,d,lock,protocol,seed,zh0,de0,pca,target):
    result={"base":{"maps":{"zh":zh0,"de":de0},"image_pairs":0,
                    "supervision":"base"}}
    for budget in args.image_budgets:
        for mode in ("matched","matched_joint"):
            args.pivot_condition=mode
            args.pivot_image_pairs=budget
            zh,de=anchored_pivots(args,d,lock,protocol,seed,zh0,de0,pca,target)
            result[f"{mode}_img{budget}"]={
                "maps":{"zh":zh,"de":de},
                "image_pairs":budget,
                "supervision":mode,
            }
    return result


def retrieve(fr,targets,ids):
    pairs={
        "FR-I":(fr,targets["image"]),
        "I-FR":(targets["image"],fr),
        "FR-ZH":(fr,targets["zh"]),
        "FR-DE":(fr,targets["de"]),
        "FR-EN":(fr,targets["en"]),
    }
    return {name:pair_hits(q,t,ids,ids) for name,(q,t) in pairs.items()}


def comparisons(fr_budgets,image_budgets):
    result=[]
    for budget in fr_budgets:
        for img in image_budgets:
            for mode in ("matched","matched_joint"):
                result.append(((budget,f"{mode}_img{img}"),(budget,"base")))
            result.append(((budget,f"matched_joint_img{img}"),
                           (budget,f"matched_img{img}")))
        for earlier,later in zip(image_budgets,image_budgets[1:]):
            result.append(((budget,f"matched_joint_img{later}"),
                           (budget,f"matched_joint_img{earlier}")))
    for earlier,later in zip(fr_budgets,fr_budgets[1:]):
        result.append(((later,"base"),(earlier,"base")))
        for img in image_budgets:
            result.append(((later,f"matched_joint_img{img}"),
                           (earlier,f"matched_joint_img{img}")))
    return result


def run(args):
    d,de,lock,_=validate_sources(args.work,args.language_work,args.dim)
    fr,fr_path=load_french(args.language_work,d)
    baseline,baseline_path=validate_base(args,d,de,fr_path)
    target,pivots,pcas=build_projected(d,de,args.dim)
    french_pca=PCA(args.dim,0).fit(np.vstack((fr["l_pair"],fr["l_pool"])))
    if not (np.array_equal(fr["l_pair_ids"].astype(str),d["l_pair_ids"].astype(str))
            and np.array_equal(fr["l_pool_ids"].astype(str),d["l_pool_ids"].astype(str))
            and np.array_equal(de["l_pool_ids"].astype(str),d["l_pool_ids"].astype(str))):
        raise ValueError("Source/French/German ID mismatch in extended train pool")
    train_ids=np.r_[d["l_pair_ids"],d["l_pool_ids"]].astype(str)
    if len(np.unique(train_ids)) != len(train_ids):
        raise ValueError("Duplicate source training images across l_pair and l_pool")
    fr_pair=french_pca.transform(np.vstack((fr["l_pair"],fr["l_pool"])))
    fr_test=french_pca.transform(fr["e_test"])
    test_ids=d["e_test_ids"].astype(str)
    if not np.array_equal(fr["e_test_ids"].astype(str),test_ids):
        raise ValueError("French and image test IDs are misaligned")
    if not np.array_equal(d["i_test_ids"].astype(str),test_ids):
        raise ValueError("Image test IDs are misaligned")
    if set(test_ids)&(set(d["l_pair_ids"].astype(str))|
                      set(d["i_bank_ids"].astype(str))):
        raise AssertionError("Train/test image-ID overlap")

    record={
        "protocol":"nested_FR_text_visual_pivot_budget_extended_v2",
        "extended_source":"l_pair then l_pool",
        "l_pool_shift_caveat":"Chinese l_pool is native rather than machine translated English; domain changes above 385 pairs",
        "original_checkpoint_protocol_sha256":digest(baseline_path),
        "French_features_sha256":digest(fr_path),
        "dim":args.dim,"seeds":args.seeds,
        "pivot_method":args.pivot_method,
        "zh_anchor_pairs":args.zh_budget,
        "de_anchor_pairs":args.de_budget,
        "fr_pairs_per_path":args.fr_budgets,
        "train_text_link_origin":"l_pair bilingual MT captions + l_pool (native ZH captions and MT FR/DE from English) linked by image ID; no image embeddings for FR",
        "language_pair_budget_domain_transition":385,
        "fr_cal_pairs_per_path":args.cal_pairs,
        "image_pair_budgets":args.image_budgets,
        "pivot_prior":args.pivot_prior,
        "cross_weight":args.pivot_cross_weight,
        "joint_iterations":args.pivot_joint_iterations,
        "FR_image_pairs":0,
        "FR_OT":False,"FR_graph":False,
        "fusion":"equal 0.5/0.5",
        "purpose":"exploratory budget study; do not tune final model on fixed test",
    }
    args.out.mkdir(parents=True,exist_ok=True)
    out_protocol=args.out/"protocol.json"
    if out_protocol.exists() and json.loads(out_protocol.read_text())!=record:
        raise ValueError("Different existing OUT protocol; use new OUT")
    out_protocol.write_text(json.dumps(record,indent=2,ensure_ascii=False))
    rows,ci,audit=[],[],[]

    for seed in args.seeds:
        zi,di=split_anchor_indices(len(d["l_pair"]),
                                    args.zh_budget,args.de_budget,seed)
        forbidden=np.r_[zi,di]
        splits=nested_links(len(d["l_pair"]),forbidden,args.fr_budgets,
                            args.cal_pairs,seed,n_pool=len(d["l_pool"]))
        z0,z_path=load_pivot_ckpt(args.base_out,"zh",args.pivot_method,
                                  args.zh_budget,seed,zi,args.dim)
        de0,de_path=load_pivot_ckpt(args.base_out,"de",args.pivot_method,
                                    args.de_budget,seed,di,args.dim)
        opts=pivot_options(args,d,lock,baseline,seed,z0,de0,pcas,target)
        projected={}
        eval_img=unit(target["i_test"]-target["image_mean"])
        for name,cfg in opts.items():
            z,g=cfg["maps"]["zh"],cfg["maps"]["de"]
            projected[name]={
                "fit":{"zh":project(np.vstack((pivots["zh"]["pair"],pivots["zh"]["pool"])),z),
                       "de":project(np.vstack((pivots["de"]["pair"],pivots["de"]["pool"])),g)},
                "test":{"image":eval_img,
                        "zh":project(pivots["zh"]["test"],z),
                        "de":project(pivots["de"]["test"],g),
                        "en":unit(target["e_test"]-.5*(z["mean_y"]+g["mean_y"]))},
            }
            audit.append({
                "seed":seed,"condition":name,
                "image_pairs":cfg["image_pairs"],
                "zh_pivot_drift":normalized_drift(z0["W"],z["W"]),
                "de_pivot_drift":normalized_drift(de0["W"],g["W"]),
                "fr_image_training_pairs":0,
                "zh_checkpoint_sha256":digest(z_path),
                "de_checkpoint_sha256":digest(de_path),
            })

        by_condition={}
        for budget in args.fr_budgets:
            links=splits[budget]
            for name,cfg in opts.items():
                tr=projected[name]
                maps=fit_independent(fr_pair,tr["fit"],links)
                fr_eval=fuse(fr_test,maps,np.array([.5,.5]))
                h=retrieve(fr_eval,tr["test"],test_ids)
                by_condition[(budget,name)]=h
                for direction,hits in h.items():
                    rows.append({
                        "seed":seed,"fr_pairs_per_path":budget,
                        "fr_total_fit_pairs":2*budget,
                        "condition":name,
                        "pivot_condition":cfg["supervision"],
                        "pivot_image_pairs":cfg["image_pairs"],
                        "direction":direction,"n":len(test_ids),
                        **{k:float(v.mean()) for k,v in hits.items()},
                    })
                if name=="base" or name.startswith("matched_joint"):
                    x=h["FR-I"]
                    print(f"seed={seed} FRpairs/path={budget:3d} {name:23s} "
                          f"FR-I R@1={100*x['R@1'].mean():5.2f}% "
                          f"R@5={100*x['R@5'].mean():5.2f}% "
                          f"R@10={100*x['R@10'].mean():5.2f}%",flush=True)
            write_csv(args.out/"retrieval.csv",rows)

        for (nb,nc),(ob,oc) in comparisons(args.fr_budgets,args.image_budgets):
            for direction in DIRECTIONS:
                for metric in METRICS:
                    stats=compare_hits(
                        by_condition[(nb,nc)][direction][metric],
                        by_condition[(ob,oc)][direction][metric],
                        seed=seed+991,repeats=args.bootstrap)
                    ci.append({
                        "seed":seed,"direction":direction,"metric":metric,
                        "compared_budget":nb,"compared":nc,
                        "baseline_budget":ob,"baseline":oc,
                        **stats,
                    })
        for budget,links in splits.items():
            used=np.r_[np.concatenate(list(links.values())),forbidden]
            all_train_ids=np.r_[d["l_pair_ids"],d["l_pool_ids"]].astype(str)
            fr_train_ids=set(all_train_ids[
                np.r_[links["zh_fit"],links["de_fit"]]].astype(str))
            visual_ids=set(d["i_bank_ids"].astype(str))
            if fr_train_ids & visual_ids:
                raise AssertionError("French links overlap visual training bank")
            audit.append({
                "seed":seed,"condition":"FRENCH_LINK_SPLIT",
                "fr_pairs_per_path":budget,
                "fr_zh_fit_count":len(links["zh_fit"]),
                "fr_de_fit_count":len(links["de_fit"]),
                "zh_cal_count":len(links["zh_cal"]),
                "de_cal_count":len(links["de_cal"]),
                "uniqueness_OK":len(np.unique(used))==len(used),
                "FR_to_visual_ID_overlap":0,
                "fr_image_training_pairs":0,
            })
        write_csv(args.out/"paired_differences.csv",ci)
        write_csv(args.out/"split_and_drift_audit.csv",audit)
    print("DONE:",args.out/"retrieval.csv",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","language-work","base-out","out","data-dir"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--pivot-method",choices=("joint","joint_caption","text_only","pairs_only"),default="joint")
    p.add_argument("--dim",type=int,default=128)
    p.add_argument("--zh-budget",type=int,default=50)
    p.add_argument("--de-budget",type=int,default=100)
    p.add_argument("--fr-budgets",nargs="+",type=int,default=[50,100,200,350,500,700,850])
    p.add_argument("--cal-pairs",type=int,default=40)
    p.add_argument("--image-budgets",nargs="+",type=int,default=[200,400])
    p.add_argument("--seeds",nargs="+",type=int,default=[0])
    p.add_argument("--pivot-prior",type=float,default=.02)
    p.add_argument("--pivot-cross-weight",type=float,default=.1)
    p.add_argument("--pivot-joint-iterations",type=int,default=5)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--encode-batch",type=int,default=24)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    args.fr_budgets=sorted(args.fr_budgets)
    args.image_budgets=sorted(args.image_budgets)
    if (not args.seeds or len(set(args.seeds))!=len(args.seeds)
        or any(s<0 for s in args.seeds)
        or not args.fr_budgets or len(set(args.fr_budgets))!=len(args.fr_budgets)
        or args.fr_budgets[0]<REFERENCE_BUDGET
        or not args.image_budgets or len(set(args.image_budgets))!=len(args.image_budgets)
        or any(v<2 or v>500 for v in args.image_budgets)
        or min(args.dim,args.zh_budget,args.de_budget,args.cal_pairs,
               args.pivot_joint_iterations,args.bootstrap,args.encode_batch)<1
        or args.cal_pairs<2
        or not np.isfinite(args.pivot_prior) or args.pivot_prior<0
        or not np.isfinite(args.pivot_cross_weight) or args.pivot_cross_weight<0):
        p.error("Invalid budgets, seeds, or pivot parameters")
    for k in ("work","language_work","base_out","out","data_dir"):
        setattr(args,k,getattr(args,k).resolve())
    run(args)


if __name__=="__main__":
    main()
