#!/usr/bin/env python3
"""Train-only validation: robust visual OT and two-stage MNN self-learning.

Use ONLY original Flickr training anchor candidate IDs for validation, never the
previously inspected 1000 test images. Keeps all frozen encoders unchanged.
Every method uses identical PCA, anchor IDs, training pools and candidate bank.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'visual_anchor'),str(HERE)]
from multilingual_rosetta.geometry import audit_ids,pair_hits,compare_hits,unit
from multilingual_rosetta.run import load_sources
from multilingual_rosetta.tune_visual_ot import (split_anchor_candidates,training_anchor_indices,nested_training_anchor_indices,
                                                prepare_target,make_language_views,stable_hash)
from confident_ot import refine_confidence,refine_self_learning


def atomic_json(path,obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r.keys()))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def normalizer_views(v, model):
    """Match original WassersteinProcrustes3 centering, not raw PCA coords."""
    mx=np.asarray(model.mean_x,dtype=np.float64)
    my=np.asarray(model.mean_y,dtype=np.float64)
    p=lambda x,m:unit(x-m)
    # Image bank has its OWN mean as in Rosetta3.fit.
    return {'x_pool':p(v['x_pool'],mx),'y_pool':p(v['e_pool'],my),
            'visual':p(v['i_bank'],np.asarray(v['i_bank']).mean(axis=0,keepdims=True)),
            'caption':p(v['e_bank'],np.asarray(v['e_bank']).mean(axis=0,keepdims=True)),
            'x_pair':p(v['x_pair'],mx),'e_pair':p(v['e_pair'],my),
            'x_val':p(v['x_val'],mx),'e_val':p(v['e_val'],my)}


def fit_original(v,anchor_indices,seed,third_type,args):
    import torch
    from rosetta3 import WassersteinProcrustes3
    t=lambda x:torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
    z=None if third_type=='none' else v['i_bank'] if third_type=='visual' else v['e_bank']
    model=WassersteinProcrustes3(lambda_y=1.,lambda_z=0. if z is None else args.lambda_z,
        init_mode='supervised',anchor_centering='source_pool',
        num_clusters=min(args.clusters,len(v['x_pool'])//2,len(v['e_pool'])//2),
        num_restarts=args.restarts,batch_size=args.batch,num_iterations=args.initial_steps,
        num_workers=1,num_threads=1)
    model.fit(t(v['x_pool']),t(v['e_pool']),t(v['x_pair'][anchor_indices]),
              t(v['e_pair'][anchor_indices]),randomness=seed,
              samples_z=t(z) if z is not None else None)
    return {'W':np.asarray(model.weight,dtype=np.float64),
            'mean_x':np.asarray(model.mean_x,dtype=np.float64),
            'mean_y':np.asarray(model.mean_y,dtype=np.float64)}


def views_for_map(v,ckpt,anchors):
    class M:pass
    m=M();m.mean_x=ckpt['mean_x'];m.mean_y=ckpt['mean_y']
    normal=normalizer_views(v,m)
    return normal,normal['x_pair'][anchors],normal['e_pair'][anchors]


def compute_hits(v,ckpt):
    x=unit(unit(v['x_val']-ckpt['mean_x'])@ckpt['W'])
    y=unit(v['e_val']-ckpt['mean_y'])
    return pair_hits(x,y,v['val_ids'],v['val_ids']),x


def config_key(tag,lang,seed,budget,frac):
    return f'{lang}_b{budget}_seed{seed}_{tag}'+(f'_frac{frac:g}' if frac is not None else '')


def run(a):
    if not a.languages or not a.seeds or not a.fractions or not a.budgets:raise ValueError('Empty grid')
    if a.mode not in ('baseline','all'):raise ValueError('Invalid experiment mode')
    if len(set(a.languages))!=len(a.languages) or len(set(a.seeds))!=len(a.seeds):raise ValueError('Duplicate languages/seeds')
    if len(set(a.budgets))!=len(a.budgets) or len(set(a.fractions))!=len(a.fractions):raise ValueError('Duplicate grid')
    if not all(0<f<=1 for f in a.fractions) or min(a.budgets)<1 or min(a.seeds)<0:
        raise ValueError('Invalid budgets/seeds/fractions')
    if min(a.initial_steps,a.extra_steps,a.self_rounds,a.batch,a.clusters,a.restarts,a.dim,a.bootstrap)<1:
        raise ValueError('Invalid integer hyperparameter')
    if a.temperature<=0 or a.lambda_z<=0 or a.pseudo_strength<=0 or a.max_pseudo<=0 or (a.max_w_change is not None and a.max_w_change<=0):
        raise ValueError('Bad weight or confidence settings')
    with np.load(a.work/'features.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    audit_ids(d)
    train_idx,val_idx=split_anchor_candidates(len(d['e_pair']),a.val_size,a.val_seed)
    if max(a.budgets)>len(train_idx):raise ValueError('Budget exceeds train candidate pool')
    ids_train=set(map(str,d['e_pair_ids'][train_idx])); ids_val=set(map(str,d['e_pair_ids'][val_idx]))
    if ids_train & ids_val or ids_val & set(map(str,d['e_pool_ids'])) or ids_val & set(map(str,d['i_bank_ids'])):
        raise ValueError('Validation identity leaked into fitted pools')
    src=load_sources(a,d)
    tgt=prepare_target(d,train_idx,a.dim)
    views={lang:make_language_views(s,d,train_idx,val_idx,a.dim,tgt) for lang,s in src.items()}
    a.out.mkdir(parents=True,exist_ok=True)
    spec={'protocol':'training_anchor_confident_visual_OT_v1','languages':a.languages,
        'budgets':a.budgets,'seeds':a.seeds,'val_seed':a.val_seed,'val_size':a.val_size,
        'fractions':a.fractions,'dim':a.dim,'batch':a.batch,'initial_steps':a.initial_steps,
        'extra_steps':a.extra_steps,'self_rounds':a.self_rounds,'lambda_z':a.lambda_z,
        'temperature':a.temperature,'pseudo_strength':a.pseudo_strength,'max_pseudo':a.max_pseudo,
        'max_w_change':a.max_w_change,
        'anchor_selection':'nested_prefix_permutation_v2','mode':a.mode,
        'features_sha256':stable_hash(a.work/'features.npz'),
        'language_features_sha256':{lang:stable_hash(a.language_dir/f'{lang}_features.npz')
                                    for lang in a.languages if lang!='zh'},
        'warning':'Validation on original TRAIN candidate image IDs; previously inspected Flickr TEST never used. '
                  'Source and target unpaired pools contain different image IDs; pseudo pairs are semantic, not gold.'}
    protocol=a.out/'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text())!=spec:
        raise ValueError('Output config changed; use fresh OUT')
    if not protocol.exists():atomic_json(protocol,spec)
    # Persist the exact disclosed pairs and prove nestedness for every seed.
    anchor_audit={}
    for seed in a.seeds:
        chosen={b:nested_training_anchor_indices(train_idx,b,seed) for b in a.budgets}
        sizes=sorted(chosen)
        for small,big in zip(sizes,sizes[1:]):
            if not set(chosen[small]).issubset(set(chosen[big])):
                raise AssertionError('Non-nested anchor budgets')
        for budget,indices in chosen.items():
            if np.intersect1d(indices,val_idx).size:
                raise AssertionError('Validation IDs leaked into supervised anchors')
        anchor_audit[str(seed)]={str(b):d['e_pair_ids'][chosen[b]].astype(str).tolist()
                                 for b in sizes}
    audit_path=a.out/'anchor_sets.json'
    if audit_path.exists():
        if json.loads(audit_path.read_text(encoding='utf-8'))!=anchor_audit:
            raise ValueError('Anchor identities changed; use a new OUT')
    else:atomic_json(audit_path,anchor_audit)
    rows=[];diagnostics=[];comparison=[];cross_emb={}
    for budget in a.budgets:
      for seed in a.seeds:
       anchors=nested_training_anchor_indices(train_idx,budget,seed)
       if len(np.intersect1d(anchors,val_idx)):
           raise AssertionError('Leaked validation pair')
       for lang,v in views.items():
        fitted={}
        for third_type in ('none','visual','caption'):
            tag={'none':'text_only','visual':'joint_visual','caption':'joint_caption'}[third_type]
            base=fit_original(v,anchors,seed,third_type,a)
            fitted[tag]=base
        for tag,base in list(fitted.items()):
            if a.mode=='baseline' or tag=='text_only':continue
            third_type='visual' if tag=='joint_visual' else 'caption'
            n,ax,ay=views_for_map(v,base,anchors)
            z=n[third_type]
            uniform=refine_confidence(n['x_pool'],n['y_pool'],z,ax,ay,base['W'],
               seed=seed,iterations=a.extra_steps,batch=a.batch,lambda_z=a.lambda_z,
               temperature=a.temperature,confidence=False,max_w_change=a.max_w_change)
            fitted['extra_steps_'+third_type]={**base,'W':uniform.W}
            diagnostics.append({'language':lang,'budget':budget,'seed':seed,
                 'method':'extra_steps_'+third_type,'history':uniform.history})
            for fraction in a.fractions:
                conf=refine_confidence(n['x_pool'],n['y_pool'],z,ax,ay,base['W'],
                   seed=seed,iterations=a.extra_steps,batch=a.batch,lambda_z=a.lambda_z,
                   keep_fraction=fraction,temperature=a.temperature,confidence=True,
                   max_w_change=a.max_w_change)
                conf_tag='confidence_'+third_type+f'_f{fraction:g}'
                fitted[conf_tag]={**base,'W':conf.W}
                diagnostics.append({'language':lang,'budget':budget,'seed':seed,
                    'method':conf_tag,'history':conf.history})
                sl=refine_self_learning(n['x_pool'],n['y_pool'],z,ax,ay,conf.W,
                    iterations=a.self_rounds,lambda_z=a.lambda_z,keep_fraction=fraction,
                    temperature=a.temperature,max_pseudo=a.max_pseudo,
                    pseudo_strength=a.pseudo_strength,max_w_change=a.max_w_change)
                sl_tag='selflearn_'+third_type+f'_f{fraction:g}'
                fitted[sl_tag]={**base,'W':sl.W}
                diagnostics.append({'language':lang,'budget':budget,'seed':seed,
                    'method':sl_tag,'history':sl.history})
        hitdict={}
        for tag,ckpt in fitted.items():
            hits,embedding=compute_hits(v,ckpt)
            hitdict[tag]=hits
            cross_emb[(budget,seed,lang,tag)]=embedding
            row={'language':lang,'budget':budget,'seed':seed,'method':tag,
                 'validation_size':len(val_idx),**{k:float(vv.mean()) for k,vv in hits.items()}}
            rows.append(row)
            print(lang,'b',budget,'seed',seed,tag,'val L-E R@1',round(row['R@1'],4),flush=True)
            ckptpath=a.out/(config_key(tag,lang,seed,budget,None)+'.npz')
            if ckptpath.exists():
                with np.load(ckptpath,allow_pickle=False) as checkpoint:
                    if not np.allclose(checkpoint['W'],ckpt['W'],atol=1e-6):
                        raise ValueError('Unexpected checkpoint mismatch; use fresh OUT '+str(ckptpath))
            else:
                tmp=ckptpath.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**ckpt,anchor_indices=anchors,validation_indices=val_idx)
                tmp.replace(ckptpath)
        for tag in fitted:
            if tag=='text_only':continue
            parent=('joint_visual' if 'visual' in tag else 'joint_caption')
            for base_name in dict.fromkeys([parent,'text_only',
                  'extra_steps_visual' if 'visual' in tag else 'extra_steps_caption']):
                if tag==base_name or base_name not in hitdict:continue
                comp=compare_hits(hitdict[tag]['R@1'],hitdict[base_name]['R@1'],seed,a.bootstrap)
                comparison.append({'language':lang,'budget':budget,'seed':seed,'method':tag,
                                   'baseline':base_name,**comp})
        write_csv(a.out/'validation_results.csv',rows)
        write_csv(a.out/'paired_differences.csv',comparison)
        atomic_json(a.out/'match_diagnostics.json',diagnostics)
    cross=[]
    for budget in a.budgets:
     for seed in a.seeds:
      for i,lang in enumerate(a.languages):
       for other in a.languages[i+1:]:
        tags={k[3] for k in cross_emb if k[:3]==(budget,seed,lang)} & {k[3] for k in cross_emb if k[:3]==(budget,seed,other)}
        for tag in sorted(tags):
            one=cross_emb[(budget,seed,lang,tag)];two=cross_emb[(budget,seed,other,tag)]
            ids=views[lang]['val_ids']
            for direction,q,t in ((lang+'-'+other,one,two),(other+'-'+lang,two,one)):
                hits=pair_hits(q,t,ids,ids)
                cross.append({'budget':budget,'seed':seed,'direction':direction,'method':tag,
                             'validation_size':len(ids),**{k:float(v.mean()) for k,v in hits.items()}})
    write_csv(a.out/'cross_language_validation.csv',cross)
    summary=[]
    for budget in a.budgets:
     for tag in sorted(set(r['method'] for r in rows)):
        selected=[r for r in rows if r['budget']==budget and r['method']==tag]
        summary.append({'budget':budget,'method':tag,'n_language_seed':len(selected),
                        'macro_R@1':float(np.mean([r['R@1'] for r in selected])),
                        'macro_R@5':float(np.mean([r['R@5'] for r in selected]))})
    write_csv(a.out/'validation_summary.csv',summary)
    learning_curve=[]
    for language in a.languages:
        for budget in sorted(a.budgets):
            for tag in sorted(set(row['method'] for row in rows)):
                sample=[row for row in rows if row['language']==language and row['budget']==budget and row['method']==tag]
                if not sample:continue
                learning_curve.append({'language':language,'budget':budget,'method':tag,'n_seeds':len(sample),
                    'mean_R@1':float(np.mean([row['R@1'] for row in sample])),
                    'std_R@1':float(np.std([row['R@1'] for row in sample],ddof=1)) if len(sample)>1 else None,
                    'mean_R@5':float(np.mean([row['R@5'] for row in sample]))})
    write_csv(a.out/'learning_curve.csv',learning_curve)
    print('SAVED',a.out/'validation_results.csv',a.out/'validation_summary.csv',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--language-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--languages',nargs='+',choices=['zh','de','fr'],default=['zh','de'])
    p.add_argument('--budgets',nargs='+',type=int,default=[50])
    p.add_argument('--seeds',nargs='+',type=int,default=[0])
    p.add_argument('--val-size',type=int,default=200)
    p.add_argument('--val-seed',type=int,default=20261128)
    p.add_argument('--fractions',nargs='+',type=float,default=[.35,.65])
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--mode',choices=['baseline','all'],default='all',help='Baseline-only budget sweep or all confidence/self-learning arms')
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--initial-steps',type=int,default=20)
    p.add_argument('--extra-steps',type=int,default=10)
    p.add_argument('--self-rounds',type=int,default=3)
    p.add_argument('--lambda-z',type=float,default=1.0)
    p.add_argument('--temperature',type=float,default=.025)
    p.add_argument('--max-pseudo',type=int,default=200)
    p.add_argument('--pseudo-strength',type=float,default=1.)
    p.add_argument('--max-w-change',type=float,default=None,
                   help='Optional hard cap on Frobenius norm of each extra/refinement W update; omit for legacy behavior')
    p.add_argument('--bootstrap',type=int,default=400)
    p.add_argument('--clusters',type=int,default=20)
    p.add_argument('--restarts',type=int,default=5)
    a=p.parse_args()
    a.work=a.work.resolve();a.language_dir=a.language_dir.resolve();a.out=a.out.resolve()
    run(a)
if __name__=='__main__':main()