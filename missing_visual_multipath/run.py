#!/usr/bin/env python3
"""Missing-visual-modality transfer via a Chinese and German text-pivot graph.

Frozen ZH/DE maps were previously anchored to a shared CLIP space with images.
FR has NO image supervision: it learns two independent maps from disjoint
FR-ZH and FR-DE text links; optional graph agreement uses unpaired FR texts.
Reliability is learned using training-only held-out *text* links, and per-query
confidence is computed against training-only ZH/DE text reference banks.
No image, English target, or held-out example is used to fit FR maps or gates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'visual_anchor'),
              str(ROOT/'multilingual_rosetta'),str(ROOT/'xm3600_shared')]
from core import PCA
from geometry import audit_ids, pair_hits, compare_hits, unit
from image_anchor import (
    project, polar, align_image_pairs,
    jointly_refine_two_maps, chosen_image_indices,
)
from missing_modal_ot import (
    refine_ot_path, constrained_orthogonal_update, normalized_drift
)
from flickr8k_mt_joint.run import (
    validate_sources, build_projected, split_anchor_indices, digest,
    bank_captions, encode_image_bank_text,
)

CONDITIONS=('zh_only','de_only','equal_pivot','global_reliability',
            'query_reliability','graph_equal','graph_global','graph_query')
DIRECTIONS=('FR-I','I-FR','FR-ZH','ZH-FR','FR-DE','DE-FR','FR-EN')
OT_CONDITIONS=('ot_zh_only','ot_de_only','ot_equal',
               'ot_global','ot_query','ot_graph_equal',
               'ot_graph_global','ot_graph_query')


def write_csv(path: Path, rows: list[dict]):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def text_link_split(n: int, forbidden, fr_pairs: int, cal_pairs: int,
                    seed: int) -> dict:
    """FR-ZH fit, FR-DE fit, ZH calibration, DE calibration are all disjoint.

    Existing ZH/DE->EN supervised anchors are also forbidden.
    All eligible rows are Flickr8K training-caption indices, never test.
    """
    bad=np.asarray(forbidden,dtype=np.int64)
    if len(np.unique(bad))!=len(bad) or np.any((bad<0)|(bad>=n)):
        raise ValueError('Invalid forbidden bilingual anchor indices')
    if fr_pairs<2 or cal_pairs<2:
        raise ValueError('Use >=2 links for each fit and calibration path')
    remain=np.setdiff1d(np.arange(n,dtype=np.int64),bad,assume_unique=True)
    if len(remain)<2*(fr_pairs+cal_pairs):
        raise ValueError('Insufficient disjoint train text captions for FR links')
    perm=np.random.default_rng(seed+310009).permutation(remain)
    a,b,c,d=fr_pairs,2*fr_pairs,2*fr_pairs+cal_pairs,2*(fr_pairs+cal_pairs)
    result={'zh_fit':perm[:a], 'de_fit':perm[a:b],
            'zh_cal':perm[b:c], 'de_cal':perm[c:d]}
    groups=list(result.values())+[bad]
    used=np.concatenate(groups)
    if len(np.unique(used))!=len(used):
        raise AssertionError('Text-link overlap across supervision/calibration')
    return result


def orthogonal_map(x, target, prior=None, ridge=0.0):
    x,t=unit(x),unit(target)
    if x.shape!=t.shape or x.ndim!=2:
        raise ValueError('Paired source and target text dimensions must match')
    cross=x.T@t/len(x)
    if prior is not None:
        if prior.shape!=(x.shape[1],x.shape[1]) or ridge<=0:
            raise ValueError('Invalid prior/ridge')
        cross=cross+ridge*prior
    return polar(cross)


def fit_independent(x, targets, indices):
    wz=orthogonal_map(x[indices['zh_fit']],targets['zh'][indices['zh_fit']])
    wd=orthogonal_map(x[indices['de_fit']],targets['de'][indices['de_fit']])
    return wz,wd


def train_graph(x, targets, indices, unpaired_x, initial_maps,
                weights, consistency, prior, iterations):
    """Coupled orthogonal Procrustes; no image features or labels used.

    maximize:
      2*wz <Wz,X_z.T Y_z/n_z> + 2*wd <Wd,X_d.T Y_d/n_d>
      + consistency <Wz, U.T U Wd / n_u>
      + prior*(<Wz,Wz0> + <Wd,Wd0>)
    Orthogonal maps have row-vector convention FR @ W -> shared CLIP pivot.
    """
    if consistency<0 or prior<0 or iterations<1:
        raise ValueError('consistency/prior must be >=0; iterations >=1')
    wz0,wd0=initial_maps
    wz,wd=wz0.copy(),wd0.copy()
    xxz=unit(x[indices['zh_fit']])
    xxd=unit(x[indices['de_fit']])
    tz=unit(targets['zh'][indices['zh_fit']])
    td=unit(targets['de'][indices['de_fit']])
    u=unit(unpaired_x)
    if u.ndim!=2 or len(u)<2:
        raise ValueError('Unpaired language corpus must contain >=2 vectors')
    az=xxz.T@tz/len(xxz)
    ad=xxd.T@td/len(xxd)
    covariance=u.T@u/len(u)
    # Normalize weights to mean one to preserve the loss scale.
    qz,qd=2*weights[0],2*weights[1]
    for _ in range(iterations):
        wz=polar(qz*az + consistency*covariance@wd + prior*wz0)
        wd=polar(qd*ad + consistency*covariance@wz + prior*wd0)
    return wz,wd


def calibrated_path_quality(x_cal, pivot_cal, labels):
    """Train-only heldout text retrieval; no test labels and no images."""
    hits=pair_hits(x_cal,pivot_cal,labels,labels)
    n=len(labels)
    correct=int(np.asarray(hits['R@1']).sum())
    # Beta(1,1) smoothed accuracy avoids zero weights on small cal sets.
    q=(correct+1)/(n+2)
    return q,float(np.mean(hits['R@1'])),float(np.mean(hits['R@10']))


def reliability_weights(path_maps, x_cal, target_cal, id_cal):
    qualities,cal_stats=[],{}
    for name,w in zip(('zh','de'),path_maps):
        fitted=unit(x_cal[name]@w)
        p,acc,r10=calibrated_path_quality(fitted,target_cal[name],id_cal[name])
        qualities.append(p)
        cal_stats[name]={'calibration_R@1':acc,'calibration_R@10':r10,
                         'smoothed_quality':p,'calibration_n':len(id_cal[name])}
    q=np.array(qualities,dtype=np.float64)
    q=q/q.sum()
    # Constrain extremes for 20-50 example calibration sets.
    q=np.clip(q,.1,.9);q=q/q.sum()
    return q,cal_stats


def neighbor_margin(query, references, k=5):
    """Unlabeled path support from a TRAIN-ONLY text reference bank."""
    query,references=unit(query),unit(references)
    if len(references)<k:
        raise ValueError('Insufficient training reference texts')
    scores=query@references.T
    top=np.partition(scores,-k,axis=1)[:,-k:]
    return np.max(top,axis=1)-np.min(top,axis=1)


def make_query_weights(x_query, path_maps, refs, x_cal, global_weights,
                       gate_strength: float):
    """Confidence depends ONLY on train-text neighbors, never test labels.

    Calibrate margin distribution using training-only held-out FR captions;
    then adjust global reliability per query by its normalized neighbor gap.
    """
    if gate_strength<0:
        raise ValueError('gate_strength must be nonnegative')
    normalized=[]
    for name,w in zip(('zh','de'),path_maps):
        m_cal=neighbor_margin(x_cal[name]@w,refs[name])
        m_eval=neighbor_margin(x_query@w,refs[name])
        center=float(np.mean(m_cal))
        spread=max(float(np.std(m_cal)),.01)
        normalized.append(np.clip((m_eval-center)/spread,-3,3))
    logits=np.log(np.asarray(global_weights)[None,:])+gate_strength*np.stack(normalized,axis=1)
    logits-=np.max(logits,axis=1,keepdims=True)
    exp=np.exp(logits)
    gates=exp/exp.sum(axis=1,keepdims=True)
    # A confidence-based gate can be wrong; do not permit total path collapse.
    return np.clip(gates,.05,.95)


def fuse(x, maps, weights):
    """Normalize AFTER combining mapped vectors, never average predictions."""
    vz=unit(x@maps[0])
    vd=unit(x@maps[1])
    weights=np.asarray(weights,dtype=np.float64)
    if weights.ndim==1:
        if weights.shape!=(2,):
            raise ValueError('Global path weights need shape [2]')
        weights=np.broadcast_to(weights,(len(x),2))
    if weights.shape!=(len(x),2):
        raise ValueError('Per-example path weights need [N,2]')
    if not np.allclose(weights.sum(axis=1),1,atol=1e-8):
        raise ValueError('Fusion weights must sum to 1')
    return unit(weights[:,0,None]*vz+weights[:,1,None]*vd)


def load_french(lang_work, d):
    path=lang_work/'fr_features.npz'
    if not path.is_file():
        raise FileNotFoundError(str(path)+'; prepare with multilingual_rosetta/prepare_languages.py --languages fr')
    with np.load(path,allow_pickle=False) as f:
        fr={key:f[key].copy() for key in f.files}
    if 'metadata' not in fr:
        raise ValueError('French feature provenance missing')
    meta=json.loads(str(fr['metadata']))
    if meta.get('language')!='fr' or 'NLLB synthetic' not in meta.get('provenance',''):
        raise ValueError('Expected synthetic French NLLB features')
    for src,orig in [('l_pair','l_pair'),('l_pool','l_pool'),('e_test','e_test')]:
        if not np.array_equal(fr[src+'_ids'].astype(str),d[orig+'_ids'].astype(str)):
            raise ValueError('French '+src+' training/eval IDs differ')
    if not all(np.isfinite(fr[s]).all() for s in ('l_pair','l_pool','e_test')):
        raise ValueError('French embeddings have nonfinite values')
    return fr,path


def load_pivot_ckpt(base_out,lang,method,budget,seed,expected_indices,dim):
    path=base_out/'maps'/f'{lang}_{method}_b{budget}_s{seed}.npz'
    if not path.exists():
        raise FileNotFoundError('Missing frozen visual-grounded pivot map: '+str(path))
    with np.load(path,allow_pickle=False) as f:
        if not np.array_equal(f['indices'],expected_indices):
            raise ValueError('Pretrained map anchor IDs differ from experiment protocol: '+str(path))
        m={k:f[k].copy() for k in ('W','mean_x','mean_y')}
    if m['W'].shape!=(dim,dim):
        raise ValueError('Pivot map dimension mismatch')
    if np.max(np.abs(m['W'].T@m['W']-np.eye(dim)))>1e-2:
        raise ValueError('Pivot map is not orthogonal')
    return m,path


def validate_base(args,d,de,fr_path):
    p=args.base_out/'protocol.json'
    if not p.exists():raise FileNotFoundError('Missing baseline protocol: '+str(p))
    protocol=json.loads(p.read_text(encoding='utf-8'))
    expected={'dimension':args.dim,'original_features_sha256':digest(args.work/'features.npz'),
              'german_features_sha256':digest(args.language_work/'de_features.npz')}
    for key,value in expected.items():
        if protocol.get(key)!=value:
            raise ValueError('Baseline protocol incompatible with '+key)
    if args.pivot_method not in protocol.get('methods',[]):
        raise ValueError('Pivot method not in baseline training')
    if args.de_budget not in protocol.get('german_text_budgets',[]):
        raise ValueError('German pivot pair budget not in baseline training')
    if args.zh_budget!=protocol.get('chinese_text_budget'):
        raise ValueError('Chinese pivot pair budget differs from baseline')
    if any(seed not in protocol.get('seeds',[]) for seed in args.seeds):
        raise ValueError('Seed not trained in baseline; fit new frozen pivot maps first')
    return protocol,p


def anchored_pivots(args, d, lock, base_protocol, seed, zh_ckpt, de_ckpt,
                    pivot_pcas, target):
    """Reconstruct exact matched-image/matched-joint maps from prior pilot.

    This uses images ONLY to refine ZH and DE. FR features and FR links never
    participate here. Image-bank indices/regularization match prior code.
    """
    if args.pivot_condition=='base':
        return zh_ckpt,de_ckpt
    ids,en_text,zh_text=bank_captions(args.work,d['i_bank_ids'])
    if not np.array_equal(d['i_bank_ids'].astype(str),
                          d['e_bank_ids'].astype(str)):
        raise ValueError('Image and English bank IDs differ')
    token=hashlib.sha256(json.dumps({
        'original':base_protocol['original_features_sha256'],
        'german':base_protocol['german_features_sha256']
    },sort_keys=True).encode()).hexdigest()
    zh_raw,de_raw=encode_image_bank_text(args,d,lock,ids,en_text,zh_text,token)
    src={'zh':pivot_pcas['zh'].transform(zh_raw),
         'de':pivot_pcas['de'].transform(de_raw)}
    img=unit(target['i_bank']-target['image_mean'])
    idx=chosen_image_indices(len(ids),seed,args.pivot_image_pairs)
    iz=img[idx]
    if args.pivot_condition=='matched':
        out_zh,_,_=align_image_pairs(zh_ckpt,src['zh'][idx],iz,args.pivot_prior)
        out_de,_,_=align_image_pairs(de_ckpt,src['de'][idx],iz,args.pivot_prior)
        return out_zh,out_de
    if args.pivot_condition=='matched_joint':
        return jointly_refine_two_maps(
            zh_ckpt,de_ckpt,src['zh'][idx],src['de'][idx],iz,iz,
            prior=args.pivot_prior,cross_weight=args.pivot_cross_weight,
            iterations=args.pivot_joint_iterations)
    raise ValueError('Unknown pivot_condition')


def evaluate_embeddings(fr_emb,targets,ids):
    metrics={}
    pairs={
        'FR-I':(fr_emb,targets['image']),
        'I-FR':(targets['image'],fr_emb),
        'FR-ZH':(fr_emb,targets['zh']),
        'ZH-FR':(targets['zh'],fr_emb),
        'FR-DE':(fr_emb,targets['de']),
        'DE-FR':(targets['de'],fr_emb),
        'FR-EN':(fr_emb,targets['en']),
    }
    for direction,(q,t) in pairs.items():
        hits=pair_hits(q,t,ids,ids)
        metrics[direction]=hits
    return metrics


def run(args):
    # All FR inputs are texts; only held-out image vectors are used below for evaluation.
    d,de,lock,_=validate_sources(args.work,args.language_work,args.dim)
    fr,fr_path=load_french(args.language_work,d)
    base_protocol,base_protocol_path=validate_base(args,d,de,fr_path)
    target,pivots,pivot_pcas=build_projected(d,de,args.dim)
    fr_pca=PCA(args.dim,0).fit(np.concatenate([fr['l_pair'],fr['l_pool']],axis=0))
    fr_pair=fr_pca.transform(fr['l_pair'])
    fr_pool=fr_pca.transform(fr['l_pool'])
    fr_test=fr_pca.transform(fr['e_test'])
    ids_test=d['e_test_ids'].astype(str)
    if set(ids_test)&set(d['l_pair_ids'].astype(str)):
        raise AssertionError('Held-out test image overlaps FR training caption IDs')
    if not np.array_equal(fr['e_test_ids'].astype(str),ids_test):
        raise AssertionError('French test IDs not aligned with image benchmark')
    if not np.array_equal(d['l_test_ids'].astype(str),ids_test):
        raise AssertionError('Chinese test IDs not aligned with image benchmark')
    record={'protocol':'FR-no-visual-supervision-multipath-v1',
            'base_sha256':digest(base_protocol_path),'fr_features_sha256':digest(fr_path),
            'baseline':'flickr8k_mt_joint', 'pivot_method':args.pivot_method,
            'pivot_condition':args.pivot_condition,
            'pivot_image_pairs':args.pivot_image_pairs,
            'pivot_prior':args.pivot_prior,
            'pivot_cross_weight':args.pivot_cross_weight,
            'pivot_joint_iterations':args.pivot_joint_iterations,
            'dim':args.dim,'de_budget':args.de_budget,'zh_budget':args.zh_budget,
            'fr_pairs_per_path':args.fr_pairs,'cal_pairs_per_path':args.cal_pairs,
            'seeds':args.seeds,'consistency':args.consistency,
            'prior':args.prior,'iterations':args.iterations,
            'gate_strength':args.gate_strength,
            'graph_max_drift':args.graph_max_drift,
            'ot_steps':args.ot_steps,'ot_batch':args.ot_batch,
            'ot_epsilon':args.ot_epsilon,'ot_sinkhorn_steps':args.ot_sinkhorn_steps,
            'ot_min_confidence':args.ot_min_confidence,
            'ot_proximal_weight':args.ot_proximal_weight,
            'ot_max_drift':args.ot_max_drift,
            'training_information':'French-text-to-pivot-text paired links; French unpaired text. No FR image pairs.',
            'evaluation_only':'held-out CLIP image embeddings and matching IDs',
            'french_text_source':'NLLB English-to-French translations, not natural French corpus'}
    args.out.mkdir(parents=True,exist_ok=True)
    protocol_path=args.out/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=record:
        raise ValueError('Settings changed; choose a fresh OUT directory')
    protocol_path.write_text(json.dumps(record,indent=2,ensure_ascii=False))
    rows,comparisons,calibration,audits,ot_history=[],[],[],[],[]
    for seed in args.seeds:
        zh_anchor,de_anchor=split_anchor_indices(
            len(d['l_pair']),args.zh_budget,args.de_budget,seed)
        links=text_link_split(len(d['l_pair']),np.concatenate([zh_anchor,de_anchor]),
                              args.fr_pairs,args.cal_pairs,seed)
        z_ck,z_path=load_pivot_ckpt(args.base_out,'zh',args.pivot_method,
                                    args.zh_budget,seed,zh_anchor,args.dim)
        d_ck,d_path=load_pivot_ckpt(args.base_out,'de',args.pivot_method,
                                    args.de_budget,seed,de_anchor,args.dim)
        z_ck,d_ck=anchored_pivots(args,d,lock,base_protocol,seed,z_ck,d_ck,
                                 pivot_pcas,target)
        # The third language sees ONLY frozen mapped pivot *text*, not images.
        src_targets={
            'zh':project(pivots['zh']['pair'],z_ck),
            'de':project(pivots['de']['pair'],d_ck)}
        x_cal={p:fr_pair[links[p+'_cal']] for p in ('zh','de')}
        y_cal={p:src_targets[p][links[p+'_cal']] for p in ('zh','de')}
        id_cal={p:d['l_pair_ids'][links[p+'_cal']].astype(str) for p in ('zh','de')}
        independent=fit_independent(fr_pair,src_targets,links)
        weights,qualities=reliability_weights(independent,x_cal,y_cal,id_cal)
        graph=train_graph(fr_pair,src_targets,links,fr_pool,independent,
                          weights,args.consistency,args.prior,args.iterations)
        graph=tuple(constrained_orthogonal_update(original,updated,
                          args.graph_max_drift)
                    for original,updated in zip(independent,graph))
        # Reference bank for inference confidence is TRAIN-ONLY Chinese/German
        # text pool and contains no images or French held-out captions.
        refs={
            'zh':project(pivots['zh']['pool'],z_ck),
            'de':project(pivots['de']['pool'],d_ck)}
        independent_gates=make_query_weights(fr_test,independent,refs,x_cal,
                                             weights,args.gate_strength)
        graph_gates=make_query_weights(fr_test,graph,refs,x_cal,
                                      weights,args.gate_strength)
        methods={
            'zh_only':fuse(fr_test,independent,np.array([1.,0.])),
            'de_only':fuse(fr_test,independent,np.array([0.,1.])),
            'equal_pivot':fuse(fr_test,independent,np.array([.5,.5])),
            'global_reliability':fuse(fr_test,independent,weights),
            'query_reliability':fuse(fr_test,independent,independent_gates),
            'graph_equal':fuse(fr_test,graph,np.array([.5,.5])),
            'graph_global':fuse(fr_test,graph,weights),
            'graph_query':fuse(fr_test,graph,graph_gates),
        }
        if args.ot_steps>0:
            # OT fits only on separate TRAIN source and pivot text pools.
            # No image features or heldout text/pair labels are used.
            ot_parts=[]
            for lang,original in zip(('zh','de'),independent):
                trained,hist=refine_ot_path(
                    fr_pool,refs[lang],original,
                    seed=seed+301+(0 if lang=='zh' else 10000),
                    ot_steps=args.ot_steps,batch=args.ot_batch,
                    epsilon=args.ot_epsilon,
                    sinkhorn_steps=args.ot_sinkhorn_steps,
                    min_confidence=args.ot_min_confidence,
                    proximal_weight=args.ot_proximal_weight,
                    max_drift=args.ot_max_drift)
                ot_parts.append(trained)
                for ot_record in hist:
                    ot_history.append({'seed':seed,'path':lang,**ot_record})
            ot_maps=tuple(ot_parts)
            ot_weights,ot_quality=reliability_weights(ot_maps,x_cal,y_cal,id_cal)
            ot_gates=make_query_weights(fr_test,ot_maps,refs,x_cal,
                                       ot_weights,args.gate_strength)
            ot_graph=train_graph(fr_pair,src_targets,links,fr_pool,
                                 ot_maps,ot_weights,args.consistency,
                                 args.prior,args.iterations)
            ot_graph=tuple(constrained_orthogonal_update(original,updated,
                               args.graph_max_drift)
                           for original,updated in zip(independent,ot_graph))
            ot_graph_gates=make_query_weights(fr_test,ot_graph,refs,x_cal,
                                             ot_weights,args.gate_strength)
            methods.update({
                'ot_zh_only':fuse(fr_test,ot_maps,np.array([1.,0.])),
                'ot_de_only':fuse(fr_test,ot_maps,np.array([0.,1.])),
                'ot_equal':fuse(fr_test,ot_maps,np.array([.5,.5])),
                'ot_global':fuse(fr_test,ot_maps,ot_weights),
                'ot_query':fuse(fr_test,ot_maps,ot_gates),
                'ot_graph_equal':fuse(fr_test,ot_graph,np.array([.5,.5])),
                'ot_graph_global':fuse(fr_test,ot_graph,ot_weights),
                'ot_graph_query':fuse(fr_test,ot_graph,ot_graph_gates),
            })
            for lang in ('zh','de'):
                calibration.append({'seed':seed,'stage':'post_safe_ot','path':lang,
                    'global_weight':float(ot_weights[0 if lang=='zh' else 1]),
                    'fit_links':len(links[lang+'_fit']),
                    'heldout_calibration_links':len(links[lang+'_cal']),
                    **ot_quality[lang]})
        # Evaluation targets are constructed AFTER training, calibration,
        # joint map fitting and inference gating are finalized.
        heldout={
            'zh':project(pivots['zh']['test'],z_ck),
            'de':project(pivots['de']['test'],d_ck),
            'en':unit(target['e_test']-.5*(z_ck['mean_y']+d_ck['mean_y'])),
            'image':unit(target['i_test']-target['image_mean'])}
        per={}
        for condition,emb in methods.items():
            per[condition]=evaluate_embeddings(emb,heldout,ids_test)
            for direction,hits in per[condition].items():
                rows.append({'seed':seed,'pivot_method':args.pivot_method,
                             'de_text_pairs':args.de_budget,
                             'fr_text_pairs_per_path':args.fr_pairs,
                             'calibration_text_pairs_per_path':args.cal_pairs,
                             'condition':condition,'direction':direction,'n':len(ids_test),
                             **{m:float(v.mean()) for m,v in hits.items()}})
        comparisons_to_run=[
            ('equal_pivot','zh_only'),('equal_pivot','de_only'),
            ('global_reliability','equal_pivot'),
            ('query_reliability','global_reliability'),
            ('graph_equal','equal_pivot'),
            ('graph_global','global_reliability'),
            ('graph_query','query_reliability'),
            ('graph_query','graph_global')]
        if args.ot_steps>0:
            comparisons_to_run += [
                ('ot_zh_only','zh_only'),('ot_de_only','de_only'),
                ('ot_equal','equal_pivot'),
                ('ot_global','global_reliability'),
                ('ot_query','query_reliability'),
                ('ot_graph_equal','graph_equal'),
                ('ot_graph_global','graph_global'),
                ('ot_graph_query','graph_query'),
                ('ot_graph_query','ot_global')]
        for direction in DIRECTIONS:
            for method,baseline in comparisons_to_run:
                comparisons.append({'seed':seed,'direction':direction,
                                    'compared':method,'baseline':baseline,
                                    **compare_hits(per[method][direction]['R@1'],
                                                   per[baseline][direction]['R@1'],
                                                   seed=seed,repeats=args.bootstrap)})
        for name in ('zh','de'):
            calibration.append({'seed':seed,'stage':'pre_safe_ot',
                    'path':name,
                    'global_weight':float(weights[0 if name=='zh' else 1]),
                    'fit_links':len(links[name+'_fit']),
                    'heldout_calibration_links':len(links[name+'_cal']),
                    **qualities[name]})
        audits.append({'seed':seed,
                       'pivot_condition':args.pivot_condition,
                       'pivot_image_pairs':args.pivot_image_pairs if args.pivot_condition!='base' else 0,
                       'FR_image_pairs_in_training':0,
                       'ZH_FR_link_overlap_DE_FR':int(bool(
                            set(links['zh_fit'])&set(links['de_fit']))),
                       'text_link_overlap_visual_bank':int(bool(
                            set(d['l_pair_ids'][np.concatenate(list(links.values()))])&
                            set(d['i_bank_ids']))),
                       'pivot_zh_map_sha256':digest(z_path),
                       'pivot_de_map_sha256':digest(d_path),
                       'independent_map_gap':float(np.linalg.norm(independent[0]-independent[1])),
                       'graph_map_gap':float(np.linalg.norm(graph[0]-graph[1])),
                       'graph_ZH_drift_from_text_only':normalized_drift(independent[0],graph[0]),
                       'graph_DE_drift_from_text_only':normalized_drift(independent[1],graph[1]),
                       'graph_train_unpaired_consistency_before':float(
                            np.mean(np.sum((fr_pool@independent[0]-fr_pool@independent[1])**2,axis=1))),
                       'graph_train_unpaired_consistency_after':float(
                            np.mean(np.sum((fr_pool@graph[0]-fr_pool@graph[1])**2,axis=1))),
                       'query_weight_ZH_mean':float(independent_gates[:,0].mean()),
                       'query_weight_ZH_std':float(independent_gates[:,0].std())})
        print(f'seed {seed}: calibrated ZH={weights[0]:.3f} DE={weights[1]:.3f}',flush=True)
        for condition in methods:
            h=per[condition]
            print(f'  {condition:20s} FR-I {100*h["FR-I"]["R@1"].mean():.2f}% '
                  f'FR-ZH {100*h["FR-ZH"]["R@1"].mean():.2f}% '
                  f'FR-DE {100*h["FR-DE"]["R@1"].mean():.2f}%',flush=True)
        write_csv(args.out/'retrieval.csv',rows)
        write_csv(args.out/'paired_differences.csv',comparisons)
        write_csv(args.out/'train_text_calibration.csv',calibration)
        write_csv(args.out/'split_and_geometry_audit.csv',audits)
        write_csv(args.out/'safe_ot_history.csv',ot_history)
    print('DONE',args.out/'retrieval.csv',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--language-work',type=Path,required=True)
    p.add_argument('--base-out',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pivot-method',choices=('pairs_only','text_only','joint','joint_caption'),
                   default='joint')
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--pivot-condition',choices=('base','matched','matched_joint'),
                   default='matched_joint')
    p.add_argument('--pivot-image-pairs',type=int,default=200)
    p.add_argument('--pivot-prior',type=float,default=.02)
    p.add_argument('--pivot-cross-weight',type=float,default=.1)
    p.add_argument('--pivot-joint-iterations',type=int,default=5)
    p.add_argument('--encode-batch',type=int,default=24)
    p.add_argument('--device',default='cuda')
    p.add_argument('--data-dir',type=Path,required=True,
                   help='Reuse exact Flickr bank feature cache from original pilot')
    p.add_argument('--zh-budget',type=int,default=50)
    p.add_argument('--de-budget',type=int,default=100)
    p.add_argument('--fr-pairs',type=int,default=50,
                   help='Paired FR-ZH and FR-DE training texts PER PATH, disjoint')
    p.add_argument('--cal-pairs',type=int,default=40,
                   help='Held-out train-only text links for reliability PER PATH')
    p.add_argument('--seeds',nargs='+',type=int,default=[0])
    p.add_argument('--consistency',type=float,default=.1,
                   help='Unpaired FR text dual-map agreement strength')
    p.add_argument('--prior',type=float,default=.02)
    p.add_argument('--iterations',type=int,default=8)
    p.add_argument('--graph-max-drift',type=float,default=.20)
    p.add_argument('--gate-strength',type=float,default=.6,
                   help='Local-text-neighbor margin confidence temperature')
    p.add_argument('--ot-steps',type=int,default=0)
    p.add_argument('--ot-batch',type=int,default=192)
    p.add_argument('--ot-epsilon',type=float,default=.08)
    p.add_argument('--ot-sinkhorn-steps',type=int,default=60)
    p.add_argument('--ot-min-confidence',type=float,default=.02)
    p.add_argument('--ot-proximal-weight',type=float,default=.05)
    p.add_argument('--ot-max-drift',type=float,default=.08)
    p.add_argument('--bootstrap',type=int,default=500)
    args=p.parse_args()
    if (len(set(args.seeds))!=len(args.seeds) or not args.seeds
        or any(s<0 for s in args.seeds)
        or min(args.dim,args.zh_budget,args.de_budget,args.fr_pairs,
               args.cal_pairs,args.iterations,args.bootstrap)<1
        or args.fr_pairs<2 or args.cal_pairs<2
        or args.consistency<0 or args.prior<0 or args.gate_strength<0
        or args.graph_max_drift<0
        or args.pivot_image_pairs<2 or args.pivot_image_pairs>500
        or not np.isfinite(args.pivot_prior) or args.pivot_prior<0
        or not np.isfinite(args.pivot_cross_weight) or args.pivot_cross_weight<0
        or args.pivot_joint_iterations<1 or args.encode_batch<1
        or args.ot_steps<0 or args.ot_batch<8 or args.ot_sinkhorn_steps<1
        or args.ot_epsilon<=0 or not 0<=args.ot_min_confidence<1
        or args.ot_proximal_weight<0 or args.ot_max_drift<0):
        p.error('Invalid seed, dimension, budgets, or graph hyperparameters')
    args.work=args.work.resolve()
    args.language_work=args.language_work.resolve()
    args.data_dir=args.data_dir.resolve()
    args.base_out=args.base_out.resolve()
    args.out=args.out.resolve()
    run(args)


if __name__=='__main__':
    main()
