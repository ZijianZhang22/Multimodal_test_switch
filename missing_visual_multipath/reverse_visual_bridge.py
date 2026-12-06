#!/usr/bin/env python3
"""Reverse transfer: visual bridges for ZH-DE alignment without English pivots.

No target test examples enter fitting. Shared image IDs are indirect bilingual
supervision; disjoint-image bridges remove even that same-image link.
German is synthetic NLLB; test relevance is same image ID, not literal translation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"visual_anchor"),
              str(ROOT/"multilingual_rosetta"), str(ROOT/"xm3600_shared")]
from core import PCA, polar
from geometry import unit, pair_hits, compare_hits
from flickr8k_mt_joint.run import (
    validate_sources, digest, write_csv, bank_captions, encode_image_bank_text,
)
from image_anchor import derangement

METRICS = ("R@1", "R@5", "R@10")

def covariance(a, b):
    if a.shape != b.shape or not len(a):
        raise ValueError("Paired covariance requires nonempty equal shapes")
    return a.T @ b / len(a)

def bridge(x, y, iz, ide, direct=None, weight=.1, steps=5):
    az, ad = covariance(x, iz), covariance(y, ide)
    wz, wd = polar(az), polar(ad)
    if direct is not None:
        c = covariance(*direct)
        for _ in range(steps):
            wz = polar(az + weight * c @ wd)
            wd = polar(ad + weight * c.T @ wz)
    return wz, wd

def self_test():
    rng = np.random.default_rng(1)
    x = unit(rng.normal(size=(128, 12)))
    q = polar(rng.normal(size=(12, 12)))
    r = polar(rng.normal(size=(12, 12)))
    wz, wd = bridge(x @ q, x @ r, x, x)
    np.testing.assert_allclose(x @ q @ wz, x, atol=1e-8)
    np.testing.assert_allclose(x @ r @ wd, x, atol=1e-8)
    wz, wd = bridge(x @ q, x @ r, x, x, (x @ q, x @ r))
    np.testing.assert_allclose(x @ q @ wz, x @ r @ wd, atol=1e-8)
    assert np.all(derangement(128, 4) != np.arange(128))
    print("Synthetic bridge math tests passed", flush=True)

def unpaired(x, y, seed, args):
    import torch
    from rosetta3 import WassersteinProcrustes3
    tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32))
    model = WassersteinProcrustes3(init_mode="rosetta", lambda_y=1., lambda_z=0.,
        num_clusters=min(20, len(x)//2, len(y)//2), num_restarts=args.restarts,
        batch_size=min(256,len(x),len(y)), num_iterations=args.iterations,
        num_workers=1, num_threads=1)
    model.fit(tensor(x), tensor(y), randomness=seed)
    return (model.weight.numpy().copy(), model.mean_x.numpy().copy(),
            model.mean_y.numpy().copy())

def run(args):
    self_test()
    import torch
    torch.set_num_threads(1)
    d, de, lock, _ = validate_sources(args.work, args.language_work, max(args.dims))
    ids = d["e_test_ids"].astype(str)
    if not np.array_equal(ids, d["l_test_ids"].astype(str)):
        raise ValueError("Test Chinese and German IDs differ")
    train_sets = [set(d[key+"_ids"].astype(str)) for key in ("l_pair","l_pool","i_bank")]
    if any(set(ids)&s for s in train_sets) or any(train_sets[i]&train_sets[j]
        for i in range(3) for j in range(i)):
        raise ValueError("Overlap in test, text or visual-bank IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Expected unique test image IDs")
    bank_ids, en_text, zh_text = bank_captions(args.work, d["i_bank_ids"])
    original = digest(args.work/"features.npz")
    german = digest(args.language_work/"de_features.npz")
    token = hashlib.sha256(json.dumps({"original":original,"german":german},
        sort_keys=True).encode()).hexdigest()
    zh_bank, de_bank = encode_image_bank_text(args,d,lock,bank_ids,en_text,zh_text,token)
    nbank = len(bank_ids)
    ntext = len(d["l_pool"])
    if max(args.image_budgets)>nbank or max(args.text_budgets)>len(d["l_pair"]):
        raise ValueError("Requested budget exceeds available pool")
    if max(args.dims)>min(ntext//2-1, d["l_pool"].shape[1],
           de["l_pool"].shape[1], d["i_fit"].shape[1],len(d["i_fit"])-1):
        raise ValueError("Dimension exceeds raw width or disjoint PCA training rank")
    if "i_bridge_ids" in d and set(ids)&set(d["i_bridge_ids"].astype(str)):
        raise ValueError("Image PCA bridge contains test IDs")
    config = {
        "protocol":"reverse-visual-bridge-v1",
        "original_features_sha256":original,"german_features_sha256":german,
        "bank_sha256":digest(args.data_dir/"flickr_mt_visual_bank.npz"),
        "dims":args.dims,"seeds":args.seeds,"image_budgets":args.image_budgets,
        "text_budgets":args.text_budgets,"shuffles":args.shuffles,
        "bootstrap":args.bootstrap,"restarts":args.restarts,"iterations":args.iterations,
        "joint_weight":args.joint_weight,"joint_steps":args.joint_steps,
        "test_n":len(ids),"bank_n":nbank,"text_pool_n_per_language":ntext//2,
        "english_embedding_used":False,
        "relevance":"same held-out image ID; human Chinese and synthetic German",
        "pca":"separate disjoint train text pools; image PCA on train i_fit only",
        "shared_bridge":"same-image ID is indirect bilingual supervision",
        "disjoint_bridge":"language-specific image anchor sets have zero overlap",
        "test_caveat":"fixed exploratory test; not independent after method selection"
    }
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out/"protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing output protocol differs; select fresh --out")
    manifest.write_text(json.dumps(config,indent=2)+"\n")
    rows, ci, audits = [], [], []
    for dim in args.dims:
        ip = PCA(dim).fit(d["i_fit"])
        ib = unit(ip.transform(d["i_bank"]))
        for seed in args.seeds:
            rng = np.random.default_rng(seed+7109)
            order = rng.permutation(ntext)
            half = ntext//2
            za, da = order[:half],order[half:2*half]
            assert not np.intersect1d(za,da).size
            zp = PCA(dim).fit(d["l_pool"][za])
            dp = PCA(dim).fit(de["l_pool"][da])
            zu, du = zp.transform(d["l_pool"][za]),dp.transform(de["l_pool"][da])
            zt, dt = zp.transform(d["l_test"]),dp.transform(de["e_test"])
            zb, db = zp.transform(zh_bank),dp.transform(de_bank)
            zpair, dpair = zp.transform(d["l_pair"]),dp.transform(de["l_pair"])
            ix = np.random.default_rng(seed+45711).permutation(nbank)
            tx = np.random.default_rng(seed+60703).permutation(len(zpair))
            h = {}
            maps_dir = args.out/"maps"/f"d{dim}_s{seed}"
            maps_dir.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(maps_dir/"pca.npz",
                zh_mean=zp.mean,zh_proj=zp.proj,de_mean=dp.mean,de_proj=dp.proj,
                image_mean=ip.mean,image_proj=ip.proj,
                zh_unpaired_indices=za,de_unpaired_indices=da,
                image_order=ix,text_order=tx)
            def record(name, a, b, image_count=0, text_count=0,
                       common=0, shuffle=-1, maps=None, text_proxy=0):
                key = (name,image_count,text_count,shuffle if not text_proxy else text_proxy)
                if key in h:
                    raise AssertionError("Duplicate condition")
                h[key] = {}
                for direction, q, t in (("ZH-DE",a,b),("DE-ZH",b,a)):
                    hits = pair_hits(q,t,ids,ids)
                    h[key][direction] = hits
                    rows.append({"dim":dim,"seed":seed,"condition":name,
                        "image_pairs_per_language":image_count,
                        "direct_bilingual_pairs":text_count,
                        "same_image_text_proxy_pairs":text_proxy,
                        "shared_anchor_image_ids":common,"shuffle":shuffle,
                        "direction":direction,"n":len(ids),
                        **{m:float(hits[m].mean()) for m in METRICS}})
                if maps is not None:
                    np.savez_compressed(maps_dir/f"{name}_i{image_count}_t{text_count}_p{text_proxy}_r{shuffle}.npz", **maps)
                print(dim,seed,name,image_count,text_count,shuffle,
                    "ZH-DE",*(round(100*h[key]["ZH-DE"][m].mean(),2) for m in METRICS),
                    flush=True)
                return key
            def compare(a,b):
                for direction in ("ZH-DE","DE-ZH"):
                    for m in METRICS:
                        stats=compare_hits(h[a][direction][m],h[b][direction][m],
                                           seed=seed+991,repeats=args.bootstrap)
                        ci.append({"dim":dim,"seed":seed,"direction":direction,"metric":m,
                           "condition":a[0],"image_pairs":a[1],"text_pairs":a[2],
                           "shuffle":a[3],"baseline":b[0],"baseline_image_pairs":b[1],
                           "baseline_text_pairs":b[2],"baseline_shuffle":b[3] if b[0]!="same_id_text_only" else -1,\n                           "baseline_same_id_text_proxy_pairs":b[3] if b[0]=="same_id_text_only" else 0,
                           **stats})
            w,mx,my=unpaired(zu,du,seed,args)
            base=record("unpaired_rosetta",unit(zt-mx)@w,unit(dt-my),
                        maps={"W":w,"mean_x":mx,"mean_y":my})
            direct_keys={}
            for t in args.text_budgets:
                a,b=zpair[tx[:t]],dpair[tx[:t]]
                w=polar(covariance(a,b))
                direct_keys[t]=record("direct_text_only",zt@w,dt,text_count=t,maps={"W":w})
                compare(direct_keys[t],base)
            for budget in args.image_budgets:
                j=ix[:budget]
                # Same-image caption pairs, no image vectors: strongest control for
                # whether visual features add value beyond the shared ID signal.
                w=polar(covariance(zb[j],db[j]))
                proxy=record("same_id_text_only",zt@w,dt,common=budget,
                    text_proxy=budget, maps={"W":w},image_count=0,text_count=0)
                wz,wd=bridge(zb[j],db[j],ib[j],ib[j])
                good=record("visual_shared",zt@wz,dt@wd,budget,common=budget,
                            maps={"W_zh":wz,"W_de":wd})
                compare(good,base)
                compare(good,proxy)
                if 2*budget <= nbank:
                    k=ix[nbank//2:nbank//2+budget]
                    assert not np.intersect1d(j,k).size
                    wz,wd=bridge(zb[j],db[k],ib[j],ib[k])
                    disjoint=record("visual_disjoint",zt@wz,dt@wd,budget,
                                   maps={"W_zh":wz,"W_de":wd})
                    compare(disjoint,base)
                    compare(good,disjoint)
                    for s in range(args.shuffles):
                        p=derangement(budget,seed+210000+2*s)
                        q=derangement(budget,seed+210001+2*s)
                        wz,wd=bridge(zb[j],db[k],ib[j[p]],ib[k[q]])
                        bad=record("wrong_disjoint",zt@wz,dt@wd,budget,shuffle=s)
                        compare(disjoint,bad)
                for s in range(args.shuffles):
                    p=derangement(budget,seed+110000+2*s)
                    q=derangement(budget,seed+110001+2*s)
                    wz,wd=bridge(zb[j],db[j],ib[j[p]],ib[j[q]])
                    bad=record("wrong_shared",zt@wz,dt@wd,budget,common=budget,shuffle=s)
                    compare(good,bad)
                # Few-shot direct bilingual constraints are additional training data.
                for t in args.text_budgets:
                    wz,wd=bridge(zb[j],db[j],ib[j],ib[j],
                        (zpair[tx[:t]],dpair[tx[:t]]),args.joint_weight,args.joint_steps)
                    hybrid=record("visual_plus_text",zt@wz,dt@wd,budget,t,budget,
                                  maps={"W_zh":wz,"W_de":wd})
                    compare(hybrid,good)
                    compare(hybrid,direct_keys[t])
                audits.append({"dim":dim,"seed":seed,"image_budget":budget,
                    "direct_text_visual_overlap":0,"monolingual_pool_overlap":0,
                    "train_test_overlap":0,"shared_visual_anchor_overlap":budget,
                    "disjoint_visual_anchor_overlap":0 if 2*budget<=nbank else "not_run"})
            write_csv(args.out/"retrieval.csv",rows)
            write_csv(args.out/"paired_differences.csv",ci)
            write_csv(args.out/"split_audit.csv",audits)
    (args.out/"COMPLETE").touch()
    print("DONE",args.out/"retrieval.csv",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--data-dir",type=Path,default=ROOT/"flickr8k_mt_joint/data")
    p.add_argument("--out",type=Path,default=Path("/workspace/reverse_visual_bridge_v1"))
    p.add_argument("--dims",type=int,nargs="+",default=[128,256])
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--image-budgets",type=int,nargs="+",default=[50,100,200,400])
    p.add_argument("--text-budgets",type=int,nargs="+",default=[10,50])
    p.add_argument("--shuffles",type=int,default=5)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--restarts",type=int,default=5)
    p.add_argument("--joint-weight",type=float,default=.1)
    p.add_argument("--joint-steps",type=int,default=5)
    p.add_argument("--device",default="cuda")
    p.add_argument("--encode-batch",type=int,default=24)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    for k in ("dims","seeds","image_budgets","text_budgets"):
        v=getattr(args,k)
        if len(v)!=len(set(v)) or min(v)<(0 if k=="seeds" else 1):
            p.error("Invalid "+k)
        setattr(args,k,sorted(v))
    if min(args.image_budgets)<2 or min(args.shuffles,args.bootstrap,args.iterations,
        args.restarts,args.joint_steps,args.encode_batch)<1 or not np.isfinite(args.joint_weight) or args.joint_weight<0:
        p.error("Invalid training settings")
    run(args)
if __name__=="__main__":
    main()
