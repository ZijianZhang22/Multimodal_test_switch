#!/usr/bin/env python3
"""Flickr8K-CN MT/Native source-distribution ablation (frozen encoders).

Primary intervention is ONLY source unpaired pool: native ZH vs MT ZH.
Anchors are ALWAYS the original MT->English pairs, and pools share image IDs.
Each map is trained ONCE and evaluated with BOTH MT and Native Chinese queries.
L->E (same-caption translation vs same-image independent descriptions) and L->I
are separate retrieval tasks. No validation queries or validation images enter fit.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'visual_anchor'),str(HERE)]
from core import PCA
from multilingual_rosetta.geometry import audit_ids, pair_hits, unit
from multilingual_rosetta.tune_visual_ot import (split_anchor_candidates,
    nested_training_anchor_indices,prepare_target,stable_hash)
from multilingual_rosetta.run_confident_ot import fit_original
from multilingual_rosetta.prepare_zh_shift import validate_variant_arrays,validate_extra_provenance

METHODS=('text_only','joint_visual','joint_caption')
POOLS=('native','mt')
STYLES=('mt','native')
DIRECTIONS=('L-E','L-I')


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def put_json(path,dict_):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(dict_,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)


def source_pca_for_protocol(d,a,train_idx,aux):
    # Original A-group PCA: exactly previous make_language_views fit on pair+native.
    base=[d['l_pair'][train_idx],d['l_pool']]
    if a.pca_protocol=='balanced':
        # Sensitivity analysis only: source PCA sees BOTH unpaired text pools.
        # This breaks bitwise A reproducibility but leaves a shared projection.
        base.append(aux['pool_mt'])
    return PCA(a.dim,0).fit(np.concatenate(base,axis=0))


def build_views(d,aux,train_idx,val_idx,source_pca,target_pca):
    en,img=target_pca
    d_pool_native=d['l_pool'];d_pool_mt=aux['pool_mt']
    # Same train-source PCA fit (and axes) for both training-pool conditions.
    # The anchor representation is MT in both, regardless of validation style.
    x_pairs=source_pca.transform(d['l_pair'])
    x_pools={name:source_pca.transform(v) for name,v in
             [('native',d_pool_native),('mt',d_pool_mt)]}
    source_val={'mt':x_pairs[val_idx],
                'native':source_pca.transform(aux['pair_native'][val_idx])}
    y_pair=en.transform(d['e_pair'])
    targets={'L-E':en.transform(d['e_pair'][val_idx]),
             'L-I':img.transform(aux['i_pair'][val_idx])}
    # Fixed image centering for ALL maps and pool conditions. No val images.
    image_mean=img.transform(d['i_bank']).mean(axis=0,keepdims=True)
    if np.intersect1d(aux['i_pair_ids'][val_idx].astype(str),d['i_bank_ids'].astype(str)).size:
        raise ValueError('Validation images leaked into visual target bank')
    return dict(x_pairs=x_pairs,x_pools=x_pools,source_val=source_val,
                y_pair=y_pair,y_pool=en.transform(d['e_pool']),
                e_bank=en.transform(d['e_bank']),
                i_bank=img.transform(d['i_bank']),
                targets=targets,image_mean=image_mean,
                val_ids=d['e_pair_ids'][val_idx].astype(str))


def maps_equal_previous_A(d,v,src_pca,target_pca,train_idx,val_idx):
    """Check primary PCA/arrays reconstruct old native-source code bitwise.

    This does not certify old checkpoint identity if its lambda/config differs.
    """
    from multilingual_rosetta.tune_visual_ot import make_language_views
    source={'pair':d['l_pair'],'pool':d['l_pool']}
    old=make_language_views(source,d,train_idx,val_idx,v['x_pairs'].shape[1],target_pca)
    pairs=[('x_pair',v['x_pairs']),('x_pool',v['x_pools']['native']),
           ('e_pair',v['y_pair']),('e_pool',v['y_pool']),
           ('i_bank',v['i_bank']),('e_bank',v['e_bank'])]
    for name,actual in pairs:
        if not np.array_equal(old[name],actual):
            raise AssertionError('Failed A input equivalence for '+name)
    return True


def hits_for_map(views,ckpt,style,direction):
    x=unit(unit(views['source_val'][style]-ckpt['mean_x'])@ckpt['W'])
    if direction=='L-E':
        tgt=unit(views['targets']['L-E']-ckpt['mean_y'])
    elif direction=='L-I':
        tgt=unit(views['targets']['L-I']-views['image_mean'])
    else:raise ValueError('Bad direction')
    return pair_hits(x,tgt,views['val_ids'],views['val_ids'])


def bootstrap_seed_query(differences,seed=0,repeats=1000):
    """Paired hierarchical exploratory bootstrap, rows=seed, columns=query.

    Resample seeds and shared query IDs, *preserving* paired differences.
    For a repeated fixed 200-item validation set this is not an independent
    confirmatory test; interpret percentile intervals as descriptive.
    """
    x=np.asarray(differences,dtype=np.float64)
    if x.ndim!=2 or x.size==0 or not np.isfinite(x).all():
        raise ValueError('Expected finite [n_seed,n_query] differences')
    rng=np.random.default_rng(seed)
    vals=np.empty(repeats,dtype=np.float64)
    for i in range(repeats):
        s=rng.integers(0,x.shape[0],size=x.shape[0])
        q=rng.integers(0,x.shape[1],size=x.shape[1])
        vals[i]=x[np.ix_(s,q)].mean()
    return (100*float(x.mean()),
            (100*np.quantile(vals,[.025,.975])).tolist())


def save_checkpoint(path,ckpt,anchors,val_idx,a):
    tmp=path.with_name(path.stem+'.partial.npz')
    np.savez_compressed(tmp,**ckpt,anchor_indices=anchors,validation_indices=val_idx,
                        lambda_z=np.asarray(a.lambda_z),steps=np.asarray(a.initial_steps),
                        clusters=np.asarray(a.clusters),restarts=np.asarray(a.restarts),
                        batch=np.asarray(a.batch),dim=np.asarray(a.dim))
    tmp.replace(path)


def fit_or_load(path,v,anchors,val_idx,seed,method,a):
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            if not np.array_equal(f['anchor_indices'],anchors) or not np.array_equal(f['validation_indices'],val_idx):
                raise ValueError('Checkpoint split mismatch '+str(path))
            if (float(f['lambda_z'])!=a.lambda_z or int(f['steps'])!=a.initial_steps
                    or 'clusters' not in f or int(f['clusters'])!=a.clusters
                    or 'restarts' not in f or int(f['restarts'])!=a.restarts
                    or 'batch' not in f or int(f['batch'])!=a.batch
                    or 'dim' not in f or int(f['dim'])!=a.dim):
                raise ValueError('Checkpoint parameter mismatch '+str(path))
            return {k:f[k] for k in ('W','mean_x','mean_y')}
    third={'text_only':'none','joint_visual':'visual','joint_caption':'caption'}[method]
    ckpt=fit_original(v,anchors,seed,third,a)
    save_checkpoint(path,ckpt,anchors,val_idx,a)
    return ckpt


def comparison_summary(hits,budgets,seeds,repeats):
    """Compute seed/query paired V-C, V-T, C-T and source-pool interactions."""
    out=[]
    for b in sorted(budgets):
        for style in STYLES:
            for direction in DIRECTIONS:
                for pool in POOLS:
                    for left,right in [('joint_visual','joint_caption'),
                                       ('joint_visual','text_only'),
                                       ('joint_caption','text_only')]:
                        dif=np.stack([hits[(b,s,pool,style,direction,left)]['R@1'].astype(int)-
                                      hits[(b,s,pool,style,direction,right)]['R@1'].astype(int)
                                      for s in seeds])
                        delta,ci=bootstrap_seed_query(dif,seed=13+b,repeats=repeats)
                        out.append({'budget':b,'pool':pool,'style':style,'direction':direction,
                                    'comparison':left+' - '+right,'seeds':len(seeds),
                                    'delta_pp':delta,'ci95_low_pp':ci[0],'ci95_high_pp':ci[1]})
                # Difference in V-C benefit across native vs MT training source pools.
                inter=np.stack([(hits[(b,s,'native',style,direction,'joint_visual')]['R@1'].astype(int)
                                  -hits[(b,s,'native',style,direction,'joint_caption')]['R@1'].astype(int))
                                 -(hits[(b,s,'mt',style,direction,'joint_visual')]['R@1'].astype(int)
                                  -hits[(b,s,'mt',style,direction,'joint_caption')]['R@1'].astype(int))
                                 for s in seeds])
                delta,ci=bootstrap_seed_query(inter,seed=371+b,repeats=repeats)
                out.append({'budget':b,'pool':'native-minus-mt','style':style,'direction':direction,
                            'comparison':'Interaction: (V-C)_native - (V-C)_mt',
                            'seeds':len(seeds),'delta_pp':delta,
                            'ci95_low_pp':ci[0],'ci95_high_pp':ci[1]})
    return out


def run(a):
    if not a.budgets or not a.seeds or min(a.budgets)<=0 or min(a.seeds)<0:
        raise ValueError('Invalid budget/seed grid')
    if len(set(a.seeds))!=len(a.seeds) or len(set(a.budgets))!=len(a.budgets):
        raise ValueError('Repeated seed/budget')
    if min(a.dim,a.batch,a.initial_steps,a.bootstrap,a.clusters,a.restarts)<1 or a.lambda_z<=0:
        raise ValueError('Invalid fit parameters')
    a.work=a.work.resolve();a.extra=a.extra.resolve();a.out=a.out.resolve()
    with np.load(a.work/'features.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    with np.load(a.extra,allow_pickle=False) as f:aux={k:f[k] for k in f.files}
    audit_ids(d);validate_variant_arrays(d,aux)
    validate_extra_provenance(a.work,aux)
    if str(aux['features_sha256'])!=stable_hash(a.work/'features.npz'):
        raise ValueError('Original feature file changed since variant extraction')
    train_idx,val_idx=split_anchor_candidates(len(d['e_pair']),a.val_size,a.val_seed)
    if max(a.budgets)>len(train_idx):raise ValueError('Budget exceeds non-validation candidate count')
    val_ids=set(d['e_pair_ids'][val_idx].astype(str))
    if val_ids & set(d['e_pool_ids'].astype(str)) or val_ids & set(d['i_bank_ids'].astype(str)):
        raise ValueError('Validation IDs are present in fitting target pools')
    target_pca=prepare_target(d,train_idx,a.dim)
    source_pca=source_pca_for_protocol(d,a,train_idx,aux)
    v=build_views(d,aux,train_idx,val_idx,source_pca,target_pca)
    if a.pca_protocol=='legacy': maps_equal_previous_A(d,v,source_pca,target_pca,train_idx,val_idx)
    a.out.mkdir(parents=True,exist_ok=True)
    protocol=dict(name='zh_native_mt_source_shift_v2',work_sha256=stable_hash(a.work/'features.npz'),
        extra_sha256=stable_hash(a.extra),val_seed=a.val_seed,val_size=a.val_size,
        budget=list(a.budgets),seeds=list(a.seeds),dim=a.dim,lambda_z=a.lambda_z,
        initial_steps=a.initial_steps,batch=a.batch,clusters=a.clusters,
        restarts=a.restarts,bootstrap=a.bootstrap,pca_protocol=a.pca_protocol,
        anchor_policy='nested_MT_paired_zh_to_EN',
        image_eval='anchor_candidate_CLIP_images; never used in PCA or map fitting',
        note='Training pool MT vs Native, evaluation MT vs Native on SAME image IDs; '
             'same-caption L-E and same-image L-E cannot be compared by absolute score')
    cfg=a.out/'protocol.json'
    if cfg.exists() and json.loads(cfg.read_text())!=protocol:
        raise ValueError('Existing OUT has mismatched protocol; choose a new OUT')
    if not cfg.exists():put_json(cfg,protocol)
    chosen={seed:{budget:nested_training_anchor_indices(train_idx,budget,seed)
                  for budget in sorted(a.budgets)} for seed in a.seeds}
    for seed in a.seeds:
        sizes=sorted(a.budgets)
        for i in range(1,len(sizes)):
            if not set(chosen[seed][sizes[i-1]]) <= set(chosen[seed][sizes[i]]):
                raise AssertionError('Budget is not nested')
        for b in sizes:
            if np.intersect1d(chosen[seed][b],val_idx).size:
                raise AssertionError('Validation anchor leaked')
    audit={str(s):{str(b):d['e_pair_ids'][ids].astype(str).tolist()
                   for b,ids in groups.items()} for s,groups in chosen.items()}
    file=a.out/'anchor_sets.json'
    if file.exists() and json.loads(file.read_text())!=audit:raise ValueError('Anchor set mismatch')
    put_json(file,audit)
    records=[];query_rows=[];hits={}
    for budget in sorted(a.budgets):
        for seed in a.seeds:
            anchors=chosen[seed][budget]
            for pool in POOLS:
                # Pool swap is the ONLY fitting-time intervention. Fixed PCA, MT
                # anchors, English CLIP Y, visual Z, lambda, and image IDs.
                training={'x_pair':v['x_pairs'],'x_pool':v['x_pools'][pool],
                          'e_pair':v['y_pair'],'e_pool':v['y_pool'],
                          'i_bank':v['i_bank'],'e_bank':v['e_bank']}
                for method in METHODS:
                    ckpt_path=a.out/f'{pool}_b{budget}_s{seed}_{method}.npz'
                    ckpt=fit_or_load(ckpt_path,training,anchors,val_idx,seed,method,a)
                    for style in STYLES:
                        for direction in DIRECTIONS:
                            scored=hits_for_map(v,ckpt,style,direction)
                            hits[budget,seed,pool,style,direction,method]=scored
                            row={'budget':budget,'seed':seed,'pool':pool,
                                 'style':style,'direction':direction,'method':method,
                                 'val_n':len(val_idx),**{k:float(val.mean()) for k,val in scored.items()}}
                            records.append(row)
                            for k,id_ in enumerate(v['val_ids']):
                                query_rows.append({'budget':budget,'seed':seed,'pool':pool,
                                   'style':style,'direction':direction,'method':method,
                                   'query_id':id_,'hit1':int(scored['R@1'][k]),
                                   'hit5':int(scored['R@5'][k]),'hit10':int(scored['R@10'][k])})
                    print(pool,'b',budget,'seed',seed,method,
                          'MT L-E',round(records[-4]['R@1'],4),
                          'Native L-E',round(records[-2]['R@1'],4),flush=True)
            # Persist partial data before the next budget/seed. Summary only
            # produced at the end after ALL groups are available.
            write_csv(a.out/'validation_results.csv',records)
            write_csv(a.out/'query_hits.csv',query_rows)
    comparison=comparison_summary(hits,a.budgets,a.seeds,a.bootstrap)
    write_csv(a.out/'paired_comparisons.csv',comparison)
    summary=[]
    for budget in sorted(a.budgets):
        for pool in POOLS:
            for style in STYLES:
                for direction in DIRECTIONS:
                    for method in METHODS:
                        subset=[r['R@1'] for r in records if r['budget']==budget and
                                r['pool']==pool and r['style']==style and
                                r['direction']==direction and r['method']==method]
                        summary.append({'budget':budget,'pool':pool,'style':style,
                            'direction':direction,'method':method,'n_seeds':len(subset),
                            'mean_R@1':float(np.mean(subset)),
                            'std_R@1':float(np.std(subset,ddof=1)) if len(subset)>1 else None})
    write_csv(a.out/'summary.csv',summary)
    print('SAVED',a.out/'summary.csv',a.out/'paired_comparisons.csv',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--extra',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--budgets',type=int,nargs='+',default=[25,50,100])
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(10)))
    p.add_argument('--val-size',type=int,default=200)
    p.add_argument('--val-seed',type=int,default=20261128)
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--lambda-z',type=float,default=1.0)
    p.add_argument('--initial-steps',type=int,default=20)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--clusters',type=int,default=20)
    p.add_argument('--restarts',type=int,default=5)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--pca-protocol',choices=['legacy','balanced'],default='legacy')
    a=p.parse_args();run(a)

if __name__=='__main__':main()