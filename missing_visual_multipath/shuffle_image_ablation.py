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
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from run import (
    PCA, anchored_pivots, build_projected, compare_hits, digest,
    fit_independent, fuse, load_french, load_pivot_ckpt, normalized_drift,
    pair_hits, project, split_anchor_indices, text_link_split, unit,
    validate_base, validate_sources, write_csv,
)

from flickr8k_mt_joint.run import bank_captions, encode_image_bank_text
from image_anchor import (
    chosen_image_indices, jointly_refine_two_maps
)
from wrong_image_math import image_derangement, corruption_audit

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
    """Correct controls are exactly the original pair sweep; wrong pairs keep
    image BANK / text LINK / cross-language source covariance unchanged."""
    result={"base":{"maps":{"zh":zh0,"de":de0},"image_pairs":0,
                    "supervision":"base","repetition":-1}}
    for budget in args.image_budgets:
        for mode in ("matched","matched_joint"):
            args.pivot_condition=mode
            args.pivot_image_pairs=budget
            zh,de=anchored_pivots(args,d,lock,protocol,seed,zh0,de0,pca,target)
            result[f"{mode}_img{budget}"]={
                "maps":{"zh":zh,"de":de},
                "image_pairs":budget,
                "supervision":mode,
                "repetition":-1,
            }

    ids,en_text,zh_text=bank_captions(args.work,d["i_bank_ids"])
    if not np.array_equal(d["e_bank_ids"].astype(str),
                          d["i_bank_ids"].astype(str)):
        raise ValueError("Visual bank image-text IDs differ")
    token=hashlib.sha256(json.dumps({
        "original":protocol["original_features_sha256"],
        "german":protocol["german_features_sha256"]
    },sort_keys=True).encode()).hexdigest()
    raw_zh,raw_de=encode_image_bank_text(
        args,d,lock,ids,en_text,zh_text,token)
    source={"zh":pca["zh"].transform(raw_zh),
            "de":pca["de"].transform(raw_de)}
    image_bank=unit(target["i_bank"]-target["image_mean"])
    if not len(image_bank)==len(source["zh"])==len(source["de"])==len(ids):
        raise ValueError("Incorrect visual bank row counts")
    for image_budget in args.image_budgets:
        ix=chosen_image_indices(len(image_bank),seed,image_budget)
        xz=source["zh"][ix]
        xd=source["de"][ix]
        y=image_bank[ix]
        for repetition in range(args.shuffles):
            perm=image_derangement(ix,seed,repetition)
            audit=corruption_audit(ix,perm,seed,repetition)
            if audit["unchanged_correct_pairs"]!=0 or not audit["same_training_image_set"]:
                raise AssertionError("Incorrect picture corruption")
            # SHARED derangement: ZH and DE text pairs remain matched.
            # Cross-language covariance Xz.T@Xd remains unchanged.
            wrong_image=y[perm]
            zw,dw=jointly_refine_two_maps(
                zh0,de0,xz,xd,wrong_image,wrong_image,
                prior=args.pivot_prior,
                cross_weight=args.pivot_cross_weight,
                iterations=args.pivot_joint_iterations,
                cross_permutation=None)
            result[f"wrong_joint_img{image_budget}_r{repetition}"]={
                "maps":{"zh":zw,"de":dw},
                "image_pairs":image_budget,
                "supervision":"wrong_image",
                "repetition":repetition,
                "permutation_sha256":audit["permutation_sha256"],
                "no_correct_image_pairs":audit["unchanged_correct_pairs"]==0,
                "same_training_image_set":audit["same_training_image_set"],
                "same_cross_language_text_links":True,
            }
    return result

def retrieve(fr,targets,ids):
    pairs={
        "FR-I":(fr,targets["image"]),
        "I-FR":(targets["image"],fr),
        "FR-ZH":(fr,targets["zh"]),
        "FR-DE":(fr,targets["de"]),
        "FR-EN":(fr,targets["en"]),
        "EN-I":(targets["en"],targets["image"]),
        "DE-I":(targets["de"],targets["image"]),
        "ZH-I":(targets["zh"],targets["image"]),
    }
    return {name:pair_hits(q,t,ids,ids) for name,(q,t) in pairs.items()}


def comparisons(fr_budgets,image_budgets,shuffles):
    result=[]
    for budget in fr_budgets:
        for img in image_budgets:
            result.extend([
                ((budget,f"matched_img{img}"),(budget,"base")),
                ((budget,f"matched_joint_img{img}"),(budget,"base")),
                ((budget,f"matched_joint_img{img}"),(budget,f"matched_img{img}")),
            ])
            for j in range(shuffles):
                result.extend([
                    ((budget,f"matched_joint_img{img}"),
                     (budget,f"wrong_joint_img{img}_r{j}")),
                    ((budget,f"wrong_joint_img{img}_r{j}"),(budget,"base")),
                ])
    return result


def load_reference(path):
    if not path.is_file():
        raise FileNotFoundError("Missing previous sweep for correctness check: "+str(path))
    rows={}
    with path.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("direction")!="FR-I":
                continue
            key=(int(row["seed"]),int(row["fr_pairs_per_path"]),row["condition"])
            if key in rows:
                raise ValueError("Duplicate reference row: "+str(key))
            rows[key]={m:float(row[m]) for m in METRICS}
    if not rows:
        raise ValueError("No FR-I rows found in previous sweep")
    return rows


def require_old_result(reference,seed,budget,condition,results_by_direction):
    """Verify prior-sweep positive control using the full retrieval result.

    retrieve() returns {direction: {metric: per_query_hits}}. Keep the
    extraction here so the production call and regression test have the
    same contract, rather than accidentally passing nested hits as flat.
    """
    if condition=="base" or condition.startswith("matched_"):
        key=(seed,budget,condition)
        if key not in reference:
            raise ValueError("Missing reference row: "+str(key))
        if "FR-I" not in results_by_direction:
            raise ValueError("Expected full retrieval results with FR-I direction")
        hits=results_by_direction["FR-I"]
        for metric in METRICS:
            if metric not in hits:
                raise ValueError("Missing FR-I metric: "+metric)
            observed=float(np.asarray(hits[metric]).mean())
            if not np.isclose(observed,reference[key][metric],rtol=0,atol=1e-8):
                raise AssertionError(
                    f"Correct positive control does not reproduce original "
                    f"{key} {metric}: {observed} vs {reference[key][metric]}")


def run(args):
    d,de,lock,_=validate_sources(args.work,args.language_work,args.dim)
    fr,fr_path=load_french(args.language_work,d)
    baseline,baseline_path=validate_base(args,d,de,fr_path)
    target,pivots,pcas=build_projected(d,de,args.dim)
    reference=load_reference(args.reference)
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
        "protocol":"wrong_image_pair_negative_control_v1",
        "reference_sha256":digest(args.reference),
        "wrong_image_shuffles_per_image_budget":args.shuffles,
        "wrong_image_policy":"shared deterministic derangement of selected train image IDs",
        "cross_language_pivot_text_correspondences":"preserved",
        "prior_sweep_reproduction_required":True,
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
    rows,ci,audit,summary,pivot_summary=[],[],[],[],[]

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
                "negative_control_rep":cfg.get("repetition",-1),
                "no_correct_image_pairs":cfg.get("no_correct_image_pairs",""),
                "same_training_image_set":cfg.get("same_training_image_set",""),
                "same_cross_language_text_links":cfg.get("same_cross_language_text_links",""),
                "permutation_sha256":cfg.get("permutation_sha256",""),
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
                if name=="base" or name.startswith("matched_"):
                    require_old_result(reference,seed,budget,name,h)
                for direction,hits in h.items():
                    rows.append({
                        "seed":seed,"fr_pairs_per_path":budget,
                        "fr_total_fit_pairs":2*budget,
                        "condition":name,
                        "pivot_condition":cfg["supervision"],
                        "pivot_image_pairs":cfg["image_pairs"],
                        "negative_control_rep":cfg.get("repetition",-1),
                        "direction":direction,"n":len(test_ids),
                        **{k:float(v.mean()) for k,v in hits.items()},
                    })
                if name=="base" or name.startswith("matched_joint"):
                    x=h["FR-I"]
                    print(f"seed={seed} FRpairs/path={budget:3d} {name:23s} "
                          f"FR-I R@1={100*x['R@1'].mean():5.2f}% "
                          f"R@5={100*x['R@5'].mean():5.2f}% "
                          f"R@10={100*x['R@10'].mean():5.2f}%",flush=True)
            # Compare correct vs multiple random wrong pairings without
            # selecting the best permutation based on evaluation performance.
            for image_budget in args.image_budgets:
                for metric in METRICS:
                    good=float(by_condition[(budget,f"matched_joint_img{image_budget}")]["FR-I"][metric].mean())
                    base=float(by_condition[(budget,"base")]["FR-I"][metric].mean())
                    bad=np.asarray([
                        by_condition[(budget,f"wrong_joint_img{image_budget}_r{j}")]["FR-I"][metric].mean()
                        for j in range(args.shuffles)
                    ],dtype=float)
                    summary.append({
                        "seed":seed,"fr_pairs_per_path":budget,
                        "image_pairs":image_budget,"metric":metric,
                        "base_pct":100*base,"correct_joint_pct":100*good,
                        "wrong_joint_mean_pct":100*float(bad.mean()),
                        "wrong_joint_min_pct":100*float(bad.min()),
                        "wrong_joint_max_pct":100*float(bad.max()),
                        "wrong_joint_std_pct":100*float(bad.std(ddof=1)) if len(bad)>1 else 0.,
                        "correct_minus_wrong_mean_pp":100*float(good-bad.mean()),
                        "correct_minus_base_pp":100*float(good-base),
                    })
            # Pivot->Image metrics are independent of the FR text budget:
            # compute them once per seed from the first budget's projected maps.
            if budget==args.fr_budgets[0]:
                for image_budget in args.image_budgets:
                    for direction in ("EN-I","DE-I","ZH-I"):
                        for metric in METRICS:
                            correct=float(by_condition[
                                (budget,f"matched_joint_img{image_budget}")
                            ][direction][metric].mean())
                            base_hits=by_condition[(budget,"base")][direction][metric]
                            baseline=float(base_hits.mean())
                            shuffled=np.array([
                                by_condition[
                                    (budget,f"wrong_joint_img{image_budget}_r{j}")
                                ][direction][metric].mean()
                                for j in range(args.shuffles)
                            ],dtype=float)
                            pivot_summary.append({
                                "seed":seed,"image_pairs":image_budget,
                                "direction":direction,"metric":metric,
                                "base_pct":100*baseline,
                                "correct_joint_pct":100*correct,
                                "wrong_joint_mean_pct":100*float(shuffled.mean()),
                                "wrong_joint_std_pct":100*float(shuffled.std(ddof=1)) if args.shuffles>1 else 0.,
                                "correct_minus_wrong_mean_pp":100*float(correct-shuffled.mean()),
                            })
                        if direction=="EN-I":
                            # All conditions must share the same EN+image
                            # representations: the visual update changes W
                            # but never the English/image features or means.
                            for name in opts:
                                for m in METRICS:
                                    if not np.array_equal(
                                        by_condition[(budget,name)]["EN-I"][m],
                                        by_condition[(budget,"base")]["EN-I"][m]
                                    ):
                                        raise AssertionError("EN-I changed with image-pair permutation")
                write_csv(args.out/"pivot_image_summary.csv",pivot_summary)
                for row in pivot_summary:
                    if row["metric"]=="R@1" and row["image_pairs"]==max(args.image_budgets):
                        print(
                            f"{row['direction']} images={row['image_pairs']} R@1"
                            f" Base={row['base_pct']:.2f}%"
                            f" Correct={row['correct_joint_pct']:.2f}%"
                            f" Wrong={row['wrong_joint_mean_pct']:.2f}%",
                            flush=True
                        )
            write_csv(args.out/"retrieval.csv",rows)
            write_csv(args.out/"shuffle_summary.csv",summary)

        for (nb,nc),(ob,oc) in comparisons(args.fr_budgets,args.image_budgets,args.shuffles):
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
    p.add_argument("--fr-budgets",nargs="+",type=int,default=[50,350,850])
    p.add_argument("--cal-pairs",type=int,default=40)
    p.add_argument("--image-budgets",nargs="+",type=int,default=[200,400])
    p.add_argument("--reference",type=Path,required=True,
                   help="Prior same-seed sweep retrieval.csv; MUST reproduce all positive controls")
    p.add_argument("--shuffles",type=int,default=5)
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
        or min(args.dim,args.zh_budget,args.de_budget,args.cal_pairs,args.shuffles,
               args.pivot_joint_iterations,args.bootstrap,args.encode_batch)<1
        or args.cal_pairs<2
        or not np.isfinite(args.pivot_prior) or args.pivot_prior<0
        or not np.isfinite(args.pivot_cross_weight) or args.pivot_cross_weight<0):
        p.error("Invalid budgets, seeds, or pivot parameters")
    for k in ("work","language_work","base_out","out","data_dir","reference"):
        setattr(args,k,getattr(args,k).resolve())
    run(args)


if __name__=="__main__":
    main()
