#!/usr/bin/env python3
"""Audio as TARGET: frozen Flickr8K features; direct vs disjoint bridges vs hybrid.
No new encoding, no target-test tuning. All budgets count supervised EDGE pairs.
"""
import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from modal_validation import (
    ROOT, AUDIO_MD5, unit, polar, cov, hits, derange, digest, signature,
    load_flickr, audit, save_npz, save_csv, freeze_config
)

LANGS = ("zh", "de", "fr")
TARGET = "speech"

def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}

def read_json(path):
    return json.loads(path.read_text())

def orth(x, y):
    return polar(cov(x, y))

def path_map(bank, source, pivot, idx1, idx2, wrong=None):
    assert len(idx1) >= 2 and len(idx2) >= 2
    assert not np.intersect1d(idx1, idx2).size
    j, k = idx1, idx2
    if wrong is not None:
        j = idx1[derange(len(idx1), wrong)]
        k = idx2[derange(len(idx2), wrong + 1)]
    # source -> pivot and speech -> pivot, then compose.
    return orth(bank[source][idx1], bank[pivot][j]) @ orth(bank[TARGET][idx2], bank[pivot][k]).T

def multi_bridge(bank, source, pivots, anchors, wrong=None):
    if len(set(pivots)) != len(pivots) or source in pivots or TARGET in pivots:
        raise ValueError("Invalid pivot list")
    if len(anchors) < 4 * len(pivots) or len(np.unique(anchors)) != len(anchors):
        raise ValueError("Insufficient or duplicated auxiliary anchors")
    chunks = np.array_split(anchors, 2 * len(pivots))
    maps = []
    for i, pivot in enumerate(pivots):
        maps.append(path_map(bank, source, pivot, chunks[2*i], chunks[2*i+1],
                             None if wrong is None else wrong + 2*i))
    return polar(sum(maps) / len(maps))

def hybrid_map(bank, source, direct_ids, prior, weight=.5):
    # Relative spectral-scale prior; fixed weight, no target/test calibration.
    c = cov(bank[source][direct_ids], bank[TARGET][direct_ids])
    scale = max(np.linalg.norm(c, "fro") / np.sqrt(c.shape[0]), 1e-12)
    return polar(c + weight * scale * prior)

def self_test():
    rng = np.random.default_rng(7)
    x = unit(rng.normal(size=(128, 8)))
    q = polar(rng.normal(size=(8,8)))
    r = polar(rng.normal(size=(8,8)))
    bank = {"zh": x, "speech": x @ q, "image": x @ r, "de": x @ r.T}
    direct = np.arange(16)
    anchors = np.arange(16,112)
    w = multi_bridge(bank, "zh", ("image","de"), anchors)
    np.testing.assert_allclose(w, q, atol=1e-8)
    h = hybrid_map(bank, "zh", direct, w)
    np.testing.assert_allclose(h, q, atol=1e-8)
    assert hits(x @ h, x @ q)["R@1"].all()
    wrong = multi_bridge(bank, "zh", ("image","de"), anchors, wrong=81)
    assert np.linalg.norm(wrong-q) > .1
    print("Synthetic mapping and wrong-anchor checks passed", flush=True)

def get_data(a):
    src = a.root / "audio"
    if not (src / "COMPLETE").is_file():
        raise RuntimeError("Original audio experiment is not complete")
    cfg = read_json(src / "protocol.json")
    p = read_npz(src / "pca.npz")
    dim = int(cfg["dim"])
    # Fail before calling the previous loader if a required cache is absent.
    required = [
        a.work/"features.npz", a.work/"model_revisions.json",
        a.language_work/"de_features.npz", a.language_work/"fr_features.npz",
        ROOT/"flickr8k_mt_joint/data/flickr_mt_visual_bank.npz",
        a.flickr_cache/"extra1500/flickr_mt_visual_bank.npz",
        a.flickr_cache/"fr_bank.npz", a.cache/"speech_features.npz"
    ]
    for file in required:
        if not file.is_file():
            raise FileNotFoundError("Required existing feature cache: "+str(file))
    raw, ib, ids, prov, _, _ = load_flickr(SimpleNamespace(
        work=a.work, language_work=a.language_work, dims=[dim],
        cache=a.flickr_cache, device="cpu", batch=24))
    audit(raw, ib, ids)
    if prov != cfg["provenance"]:
        raise ValueError("Source feature provenance changed since audio run")
    d = read_npz(a.work/"features.npz")
    if not np.array_equal(d["i_test_ids"].astype(str), ids["test"]):
        raise ValueError("Image test IDs out of order")
    s = read_npz(a.cache/"speech_features.npz")
    sig = signature({"archive_md5":AUDIO_MD5, "model":cfg["speech_model"],
        "ids":np.r_[ids["bank"],ids["test"]].tolist(), "caption_index":0,
        "pooling":"masked_mean_last_hidden", "rate":16000})
    if str(s["signature"]) != sig:
        raise ValueError("Speech cache signature mismatch")
    nb = len(ib)
    kb = s["available"][:nb].astype(bool)
    kt = s["available"][nb:].astype(bool)
    bid, tid = ids["bank"][kb], ids["test"][kt]
    if not np.array_equal(bid,p["bank_ids"].astype(str)) or not np.array_equal(tid,p["test_ids"].astype(str)):
        raise ValueError("PCA ID mismatch")
    if list(bid) != cfg["bank_ids"] or list(tid) != cfg["test_ids"]:
        raise ValueError("Protocol ID mismatch")
    if set(bid) & set(tid):
        raise ValueError("Train/test leakage")
    def proj(l,z):
        x = unit((np.asarray(z,dtype=np.float64)-p[l+"_mean"]) @ p[l+"_proj"])
        if x.shape[1] != dim or not np.isfinite(x).all():
            raise ValueError("Bad projected features "+l)
        return x
    bank = {l:proj(l,raw[l]["bank"][kb]) for l in LANGS}
    test = {l:proj(l,raw[l]["test"][kt]) for l in LANGS}
    bank["image"],test["image"] = proj("image",ib[kb]),proj("image",d["i_test"][kt])
    bank[TARGET],test[TARGET] = proj(TARGET,s["embedding"][:nb][kb]),proj(TARGET,s["embedding"][nb:][kt])
    print("Reused all frozen features:", len(bid), "train,", len(tid), "test,", dim, "dimensions", flush=True)
    return bank,test,bid,tid,p,cfg

def evaluate(test, source, w):
    z = test[source] @ w
    return {source+"-speech":hits(z,test[TARGET]), "speech-"+source:hits(test[TARGET],z)}

def compare(rows, meta, result, reference, ref_name, seed, bootstrap):
    for direction, metrics in result.items():
        for metric, values in metrics.items():
            delta = values.astype(float)-reference[direction][metric].astype(float)
            rng = np.random.default_rng(seed+991)
            samples = delta[rng.integers(len(delta),size=(bootstrap,len(delta)))].mean(1)*100
            rows.append(dict(meta,direction=direction,metric=metric,reference=ref_name,
                delta_pp=float(100*delta.mean()),ci_low=float(np.quantile(samples,.025)),
                ci_high=float(np.quantile(samples,.975))))

def run(a):
    bank,test,bid,tid,p,source_cfg = get_data(a)
    out = a.out or a.root/"audio_target_retrieval"
    out.mkdir(parents=True,exist_ok=True)
    total = len(bid)
    if max(a.budgets) > total or max(a.direct_budgets)+a.aux_pairs > total:
        raise ValueError("Requested budget exceeds speech bank")
    # Seeds change the supervised edge IDs. Existing PCA stays frozen.
    cfg = {"dim":source_cfg["dim"], "seeds":a.seeds,"budgets":a.budgets,
        "direct_budgets":a.direct_budgets,"aux_pairs":a.aux_pairs,"prior_weight":a.prior_weight,
        "bootstrap":a.bootstrap,"shuffles":a.shuffles,
        "source_protocol_sha":digest(a.root/"audio/protocol.json"),
        "source_pca_sha":digest(a.root/"audio/pca.npz"),
        "bank_ids":bid.tolist(),"test_ids":tid.tolist(),
        "protocol":"fixed frozen encoders/PCA, nested training prefixes; within each configuration all supervised edge IDs disjoint; same-scene retrieval; no test-based weight selection",
        "notes":"Auxiliary edge budgets count both legs of each bridge; source and target PCA previously fit on training data; captions may be synthetic translations",
        "script_sha":digest(Path(__file__))}
    freeze_config(out,cfg)
    rows=[]; ci=[]; allocation=[]
    maps = out/"maps"; maps.mkdir(exist_ok=True)
    for seed in a.seeds:
        order = p["order"].astype(int) if seed == source_cfg["seed"] else np.random.default_rng(seed+45711).permutation(total)
        if not np.array_equal(np.sort(order),np.arange(total)):
            raise ValueError("Invalid train permutation")
        for source in (*LANGS,"image"):
            other_text = tuple(l for l in LANGS if l != source)
            all_pivots = other_text + (("image",) if source != "image" else ())
            groups = [(f"via_{l}",(l,)) for l in all_pivots]
            groups += [("language_multi",other_text)]
            if source != "image":
                groups += [("all_multi",all_pivots)]
            direct_cache={}
            def direct(n):
                if n not in direct_cache:
                    w=orth(bank[source][order[:n]],bank[TARGET][order[:n]])
                    direct_cache[n]=(w,evaluate(test,source,w))
                return direct_cache[n]
            def emit(design,name,w,d,aux,pivots,budget,shuffle=-1,refs=(),result=None):
                if d+len(aux)!=budget or not np.intersect1d(order[:d],aux).size==0:
                    raise AssertionError("Budget or direct/bridge overlap")
                if len(np.unique(aux))!=len(aux):
                    raise AssertionError("Auxiliary ID overlap")
                meta={"seed":seed,"source":source,"target":TARGET,"design":design,"condition":name,
                      "direct_audio_pairs":d,"aux_edge_pairs":len(aux),"total_edge_pairs":budget,
                      "pivot_nodes":"+".join(pivots),"shuffle":shuffle,"prior_weight":a.prior_weight}
                result=evaluate(test,source,w) if result is None else result
                for direction,metrics in result.items():
                    rows.append(dict(meta,direction=direction,n_test=len(tid),
                                    **{k:float(v.mean()) for k,v in metrics.items()}))
                for ref_name,ref in refs:
                    compare(ci,meta,result,ref,ref_name,seed,a.bootstrap)
                chunks=np.array_split(aux,2*len(pivots)) if pivots else []
                allocation.append(dict(meta,direct_ids=json.dumps(bid[order[:d]].tolist()),
                    aux_ids=json.dumps({pivot:[bid[chunks[2*i]].tolist(),bid[chunks[2*i+1]].tolist()]
                                       for i,pivot in enumerate(pivots)})))
                fname=f"{seed}_{source}_{design}_{name}_d{d}_b{budget}_r{shuffle}.npz"
                save_npz(maps/fname,W=w)
                m=result[source+"-speech"]
                print(seed,source,design,name,"direct",d,"aux",len(aux),"total",budget,
                    "R@1/5/10",*(round(100*m[k].mean(),2) for k in ("R@1","R@5","R@10")),flush=True)
                return result
            empty=np.array([],dtype=int)
            # Protocol A: exactly matched total edge budgets.
            for b in a.budgets:
                w,base=direct(b)
                emit("equal_budget","direct_all",w,b,empty,(),b,result=base)
                d=b//2
                wd,small=direct(d)
                emit("equal_budget","direct_half",wd,d,empty,(),d,result=small)
                for name,pivots in groups:
                    aux=order[:b]
                    wb=multi_bridge(bank,source,pivots,aux)
                    emit("equal_budget",name+"_zero_direct",wb,0,aux,pivots,b,
                        refs=(("direct_all",base),))
                    aux=order[d:b]
                    if len(aux)<4*len(pivots):
                        continue
                    prior=multi_bridge(bank,source,pivots,aux)
                    w=hybrid_map(bank,source,order[:d],prior,a.prior_weight)
                    good=emit("equal_budget",name+"_hybrid",w,d,aux,pivots,b,
                              refs=(("direct_all",base),("direct_half",small)))
                    # Shuffled auxiliary anchors, keeping direct pairs unchanged.
                    if name in ("all_multi","language_multi"):
                        for sh in range(a.shuffles):
                            bad=multi_bridge(bank,source,pivots,aux,seed+39000+sh*101)
                            w=hybrid_map(bank,source,order[:d],bad,a.prior_weight)
                            emit("equal_budget",name+"_wrong_hybrid",w,d,aux,pivots,b,sh,
                                 refs=(("correct_hybrid",good),("direct_half",small)))
            # Protocol B: fix scarce direct supervision, add auxiliary edge pairs.
            for d in a.direct_budgets:
                b=d+a.aux_pairs
                wd,small=direct(d); wa,base=direct(b)
                emit("fixed_direct","direct_only",wd,d,empty,(),d,result=small)
                emit("fixed_direct","direct_all",wa,b,empty,(),b,result=base)
                aux=order[d:b]
                for name,pivots in groups:
                    prior=multi_bridge(bank,source,pivots,aux)
                    w=hybrid_map(bank,source,order[:d],prior,a.prior_weight)
                    good=emit("fixed_direct",name+"_hybrid",w,d,aux,pivots,b,
                         refs=(("direct_only",small),("direct_all",base)))
                    if name in ("all_multi","language_multi"):
                        for sh in range(a.shuffles):
                            bad=multi_bridge(bank,source,pivots,aux,seed+49000+sh*101)
                            w=hybrid_map(bank,source,order[:d],bad,a.prior_weight)
                            emit("fixed_direct",name+"_wrong_hybrid",w,d,aux,pivots,b,sh,
                                refs=(("correct_hybrid",good),("direct_only",small)))
            save_csv(out/"retrieval.csv",rows)
            save_csv(out/"paired_differences.csv",ci)
            save_csv(out/"allocation.csv",allocation)
    import pandas as pd
    df=pd.DataFrame(rows)
    group=["design","source","condition","direct_audio_pairs","aux_edge_pairs","total_edge_pairs","direction"]
    df.groupby(group,as_index=False)[["R@1","R@5","R@10"]].mean().to_csv(out/"summary.csv",index=False)
    (out/"COMPLETE").touch()
    print("COMPLETE audio_target_retrieval",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/rosetta_modal_validation_d256"))
    p.add_argument("--out",type=Path)
    p.add_argument("--cache",type=Path,default=Path("/workspace/rosetta_modal_validation_cache"))
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--work",type=Path,default=ROOT/"visual_anchor/real_work_clip_native")
    p.add_argument("--language-work",type=Path,default=ROOT/"multilingual_rosetta/work")
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--budgets",type=int,nargs="+",default=[50,100,200,400,500,1000])
    p.add_argument("--direct-budgets",type=int,nargs="+",default=[10,50,100,200,500,1000])
    p.add_argument("--aux-pairs",type=int,default=400)
    p.add_argument("--prior-weight",type=float,default=.5)
    p.add_argument("--bootstrap",type=int,default=250)
    p.add_argument("--shuffles",type=int,default=3)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    self_test()
    if a.self_test:return
    if min(a.budgets)<24 or min(a.direct_budgets)<2 or a.aux_pairs<12 or a.bootstrap<1 or a.shuffles<1 or a.prior_weight<0:
        p.error("Invalid budgets/settings")
    if any(len(v)!=len(set(v)) for v in (a.seeds,a.budgets,a.direct_budgets)):
        p.error("Duplicate settings")
    run(a)

if __name__=="__main__":
    main()
