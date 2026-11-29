#!/usr/bin/env python3
"""Leakage-controlled visual-weight sweep for multilingual Rosetta3.

Validation bilingual IDs come ONLY from Flickr's 1000 training anchor candidates.
These IDs and their paired labels never enter fit/PCA; official test is NOT read
for tuning or ranking. Frozen encoder features from earlier experiments reused.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'visual_anchor'))
from core import PCA
from multilingual_rosetta.geometry import unit, pair_hits, audit_ids
from multilingual_rosetta.run import load_sources


def stable_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def split_anchor_candidates(n, n_val, seed):
    if n_val<20 or n_val>=n-10:
        raise ValueError(f'Validation size must be >=20 and leave >=10 training candidates, got {n_val}/{n}')
    order=np.random.default_rng(seed).permutation(n)
    return np.sort(order[n_val:]),np.sort(order[:n_val])


def training_anchor_indices(train_ids,budget,seed):
    if not 1<=budget<=len(train_ids):raise ValueError('Invalid supervised budget')
    picked=np.random.default_rng(seed).choice(train_ids,budget,replace=False)
    return np.sort(picked)


def nested_training_anchor_indices(train_ids,budget,seed):
    """Nested anchor prefixes for a valid few-pair learning curve.

    For fixed train_ids and seed, A_10 is contained in A_25, etc.
    This is deliberately different from the historical independent-budget
    sampling; old checkpoints must not be reused for this protocol.
    """
    candidates=np.asarray(train_ids)
    if candidates.ndim!=1 or len(np.unique(candidates))!=len(candidates):
        raise ValueError('Train IDs must be a unique 1D array')
    if not 1<=budget<=len(candidates):
        raise ValueError('Invalid supervised budget')
    return np.sort(np.random.default_rng(seed).permutation(candidates)[:budget])


def prepare_target(d,train_idx,dim):
    # Same CLIP projection for English/image, separate modality means.
    e_fit=np.concatenate([d['e_pair'][train_idx],d['e_bridge'],d['e_bank']],axis=0)
    en_pca,img_pca=PCA.fit_shared(dim,[e_fit,d['i_fit']],0)
    return en_pca,img_pca


def score_validation(model, x_val, e_val, ids_val):
    x=unit(unit(x_val-model.mean_x.numpy())@model.weight.numpy())
    e=unit(e_val-model.mean_y.numpy())
    hits=pair_hits(x,e,ids_val,ids_val)
    return {key:float(h.mean()) for key,h in hits.items()}


def make_language_views(src, tgt, train_idx, val_idx, dim, tgt_pca):
    # Cache all expensive PCA fits outside the candidate grid.
    en_pca,img_pca=tgt_pca
    src_pca=PCA(dim,0).fit(np.concatenate([src['pair'][train_idx],src['pool']],axis=0))
    return {
        'x_pair':src_pca.transform(src['pair']),
        'x_pool':src_pca.transform(src['pool']),
        'x_val':src_pca.transform(src['pair'][val_idx]),
        'e_pair':en_pca.transform(tgt['e_pair']),
        'e_pool':en_pca.transform(tgt['e_pool']),
        'e_val':en_pca.transform(tgt['e_pair'][val_idx]),
        'i_bank':img_pca.transform(tgt['i_bank']),
        'e_bank':en_pca.transform(tgt['e_bank']),
        'val_ids':tgt['e_pair_ids'][val_idx].astype(str),
    }


def fit_candidate(views, anchors, seed, lam, iterations, batch, clusters, restarts, third_pool):
    import torch
    from rosetta3 import WassersteinProcrustes3
    def t(x):return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
    model=WassersteinProcrustes3(lambda_y=1.,lambda_z=lam,init_mode='supervised',
              anchor_centering='source_pool',num_clusters=min(clusters,len(views['x_pool'])//2,len(views['e_pool'])//2),
              num_restarts=restarts,batch_size=batch,num_iterations=iterations,
              num_workers=1,num_threads=1)
    pool={'visual':views['i_bank'],'caption':views['e_bank'],'none':None}[third_pool]
    if (lam==0)!=(third_pool=='none'):raise ValueError('Only lambda=0 can have no third pool')
    model.fit(t(views['x_pool']),t(views['e_pool']),t(views['x_pair'][anchors]),t(views['e_pair'][anchors]),
              randomness=seed,samples_z=t(pool) if pool is not None else None)
    return score_validation(model,views['x_val'],views['e_val'],views['val_ids'])


def run(args):
    a=args
    if len(set(a.languages))!=len(a.languages):raise ValueError('Duplicate languages')
    if min(a.val_size,a.budget,a.dim,a.batch,a.clusters,a.restarts)<1:raise ValueError('Invalid positive parameter')
    if not a.seeds or min(a.seeds)<0 or not a.lambdas or min(a.lambdas)<0 or not a.iterations or min(a.iterations)<1 or 'visual' not in a.third_pools:
        raise ValueError('Invalid grid')
    with np.load(a.work/'features.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    audit_ids(d)
    if len(d['l_pair'])!=len(d['e_pair']):raise ValueError('Paired candidates are not aligned')
    train_idx,val_idx=split_anchor_candidates(len(d['e_pair']),a.val_size,a.val_seed)
    if a.budget>len(train_idx):raise ValueError('Budget exceeds nonvalidation anchor candidates')
    sources=load_sources(a,d)
    # The validation image IDs are disjoint from unpaired data and bank images.
    train_names=set(map(str,d['e_pair_ids'][train_idx]));val_names=set(map(str,d['e_pair_ids'][val_idx]))
    if (train_names&val_names) or val_names.intersection(map(str,d['e_pool_ids'])) or val_names.intersection(map(str,d['i_bank_ids'])):
        raise ValueError('Flickr validation IDs overlap fitting data')
    a.out.mkdir(parents=True,exist_ok=True)
    spec=dict(protocol='visual_OT_anchor_candidate_validation_v1',languages=a.languages,
         budget=a.budget,dim=a.dim,val_size=a.val_size,val_seed=a.val_seed,
         seeds=a.seeds,lambdas=a.lambdas,iterations=a.iterations,third_pools=a.third_pools,batch=a.batch,
         features_sha256=stable_hash(a.work/'features.npz'),
         source_sha256={lang:stable_hash(a.language_dir/f'{lang}_features.npz') for lang in a.languages if lang!='zh'},
         note='Validation pairs excluded from source/target PCA and OT fitting; original test vectors never used for training or tuning' )
    cfg=a.out/'tuning_protocol.json'
    if cfg.exists() and json.loads(cfg.read_text())!=spec:raise ValueError('Existing tuning protocol differs; use new OUT')
    cfg.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    # Target PCA is fit only once; each source PCA once per language.
    tgt_pca=prepare_target(d,train_idx,a.dim)
    views={lang:make_language_views(src,d,train_idx,val_idx,a.dim,tgt_pca) for lang,src in sources.items()}
    rows=[]
    for seed in a.seeds:
        anchors=training_anchor_indices(train_idx,a.budget,seed)
        if np.intersect1d(anchors,val_idx).size:raise AssertionError('Validation anchors used in fitting')
        for language in a.languages:
            v=views[language]
            for steps in a.iterations:
                for lam in a.lambdas:
                    third_pools=['none'] if lam==0 else a.third_pools
                    for third_pool in third_pools:
                        score=fit_candidate(v,anchors,seed,lam,steps,a.batch,a.clusters,a.restarts,third_pool)
                        row={'language':language,'budget':a.budget,'seed':seed,'dim':a.dim,'batch':a.batch,
                             'iterations':steps,'lambda_visual':lam,'third_pool':third_pool,
                             'val_n':len(val_idx),**score}
                        rows.append(row)
                        print(language,'seed',seed,'iter',steps,'lambda',lam,third_pool,
                              'VAL L-E R@1',round(score['R@1'],4),flush=True)
                        with (a.out/'validation_results.csv').open('w',newline='',encoding='utf-8') as f:
                            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Select a shared hyperparameter on macro-average across seeds and languages,
    # not by picking the highest lucky seed or by examining previous test scores.
    aggregate=[]
    for it in a.iterations:
        for lam in a.lambdas:
            pools=['none'] if lam==0 else a.third_pools
            for third_pool in pools:
                sub=[r for r in rows if r['iterations']==it and r['lambda_visual']==lam and r['third_pool']==third_pool]
                aggregate.append({'iterations':it,'lambda_visual':lam,'third_pool':third_pool,'n_runs':len(sub),
                                  'macro_R@1':float(np.mean([r['R@1'] for r in sub])),
                                  'macro_R@5':float(np.mean([r['R@5'] for r in sub]))})
    with (a.out/'grid_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    candidates=[r for r in aggregate if r['third_pool'] in ('visual','none')]
    choice=sorted(candidates,key=lambda r:(-r['macro_R@1'],r['iterations'],r['lambda_visual']))[0]
    controls=[]
    for visual in aggregate:
        if visual['third_pool']!='visual':continue
        caption=next((r for r in aggregate if r['third_pool']=='caption'
                      and r['iterations']==visual['iterations'] and r['lambda_visual']==visual['lambda_visual']),None)
        if caption:
            controls.append({'iterations':visual['iterations'],'lambda_visual':visual['lambda_visual'],
                             'visual_R@1':visual['macro_R@1'],'caption_R@1':caption['macro_R@1'],
                             'visual_minus_caption_pp':100*(visual['macro_R@1']-caption['macro_R@1'])})
    if controls:
        with (a.out/'visual_vs_caption.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(controls[0]));w.writeheader();w.writerows(controls)
    (a.out/'selected_config.json').write_text(json.dumps({'selected_on':'Flickr training anchor-candidate validation only',
          'selection':choice,'original_test_not_used_for_tuning':True},indent=2))
    print('Selected on ANCHOR VALIDATION only:',choice,flush=True)
    print('Files:',a.out/'grid_summary.csv',a.out/'validation_results.csv',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--language-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--languages',nargs='+',choices=['zh','de','fr'],default=['zh','de'])
    p.add_argument('--budget',type=int,default=50)
    p.add_argument('--val-size',type=int,default=200)
    p.add_argument('--val-seed',type=int,default=20261128)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1])
    p.add_argument('--lambdas',nargs='+',type=float,default=[0,0.25,0.5,1.,2.])
    p.add_argument('--iterations',nargs='+',type=int,default=[20])
    p.add_argument('--third-pools',nargs='+',choices=['visual','caption'],default=['visual','caption'])
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--clusters',type=int,default=20)
    p.add_argument('--restarts',type=int,default=5)
    a=p.parse_args()
    if a.out.exists() and not a.out.is_dir():p.error('OUT must be a directory')
    run(a)
if __name__=='__main__':main()