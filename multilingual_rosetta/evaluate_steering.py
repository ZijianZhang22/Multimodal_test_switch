#!/usr/bin/env python3
"""Evaluate lightweight residual embedding steering AFTER frozen Rosetta fitting.

Importantly, no test pairs / image labels enter steering fitting or alpha
selection. This script reports a precommitted alpha grid and does NOT select
its best value. All maps are loaded from multilingual_rosetta/run.py outputs.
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
# Resolve the local package explicitly: visual_anchor also contains run.py.
# A bare "from run import ..." imported the WRONG module on RunPod.
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'visual_anchor'))
from core import PCA, fit_space_pcas
from geometry import audit_ids, pair_hits, compare_hits, pair_indices, unit
from multilingual_rosetta.run import load_sources, sha, save_csv
from steering import STYLES, anchor_residuals, shuffled_target_residuals, apply_steering

DIRECTIONS = (('L-E','test','english'),('E-L','english','test'),
              ('L-I','image_text','image'),('I-L','image','image_text'))


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--language-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='SAME OUT used by multilingual_rosetta/run.py')
    p.add_argument('--languages',nargs='+',choices=['zh','de','fr'],required=True)
    p.add_argument('--budgets',nargs='+',type=int,required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--methods',nargs='+',required=True)
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--alphas',nargs='+',type=float,default=[0.15,0.30])
    p.add_argument('--styles',nargs='+',choices=STYLES,default=list(STYLES))
    p.add_argument('--cap',type=float,default=0.20)
    p.add_argument('--temperature',type=float,default=0.10)
    p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--bootstrap',type=int,default=1000)
    a=p.parse_args()
    if not a.alphas or len(a.alphas)!=len(set(a.alphas)) or any(x<=0 or x>2 for x in a.alphas):
        p.error('Alphas must be distinct and in (0,2]')
    if not a.styles or len(a.styles)!=len(set(a.styles)) or a.cap<=0 or a.cap>1:
        p.error('Bad style/cap')
    if a.temperature<=0 or a.top_k<1 or a.bootstrap<1 or a.dim<1:
        p.error('Invalid temperature/top_k/bootstrap/dim')
    a.work=a.work.resolve();a.out=a.out.resolve();a.language_dir=a.language_dir.resolve()
    return a


def verify_original(a, report, d):
    expected={'languages':a.languages,'methods':a.methods,'budgets':a.budgets,
              'seeds':a.seeds,'dimension':a.dim}
    for k,v in expected.items():
        if report.get(k)!=v:
            raise ValueError(f'Fitted Rosetta protocol {k}={report.get(k)} differs from requested {v}')
    if report.get('original_features_sha256')!=sha(a.work/'features.npz'):
        raise ValueError('Underlying frozen CLIP features changed')
    for lang in a.languages:
        if lang=='zh':continue
        path=a.language_dir/f'{lang}_features.npz'
        if report.get('language_features_sha256',{}).get(lang)!=sha(path):
            raise ValueError('Language features changed: '+lang)
    audit_ids(d)


def map_filename(a, lang, method, budget, seed):
    actual=0 if method.endswith('_zero') else budget
    return a.out/f'{lang}_{method}_b{actual}_seed{seed}.npz'


def mapped_embeddings(src, target, ckpt):
    w,mx,my=ckpt['W'],ckpt['mean_x'],ckpt['mean_y']
    dim=src['pair'].shape[1]
    if w.shape!=(dim,dim) or mx.shape!=(1,dim) or my.shape!=(1,dim):
        raise ValueError('Map dimension/preprocessing mismatch')
    if not np.allclose(w.T@w,np.eye(dim),atol=.025):
        raise ValueError('Rosetta map not approximately orthogonal')
    pivot=lambda x:unit(unit(x-mx)@w)
    en=unit(target['e_test']-my)
    return {'test':pivot(src['test']), 'image_text':pivot(src['image_text']),
            'english':en,'image':unit(target['i_test']-target['image_mean'])},pivot(src['pair']),unit(target['e_pair']-my)


def main():
    a=parse_args()
    report_file=a.out/'protocol.json'
    if not report_file.exists():raise FileNotFoundError('First run multilingual_rosetta/run.py: '+str(report_file))
    report=json.loads(report_file.read_text(encoding='utf-8'))
    with np.load(a.work/'features.npz',allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    verify_original(a,report,d)
    lock=json.loads((a.work/'model_revisions.json').read_text(encoding='utf-8'))
    if lock['models'].get('e')!=lock['models'].get('i') or 'clip' not in lock['models'].get('e','').lower():
        raise ValueError('Only CLIP-native English/image geometry is supported')
    sources=load_sources(a,d)
    pcas=fit_space_pcas(d,a.dim,0,shared_ei=True,joint_ei=False)
    target={k:pcas[k[0]].transform(d[k]) for k in ('e_pair','e_pool','e_bank','e_test','i_bank','i_test')}
    target['image_mean']=target['i_bank'].mean(axis=0,keepdims=True)
    projected={}
    for lang,src in sources.items():
        p=PCA(a.dim,0).fit(np.concatenate([src['pair'],src['pool']],axis=0))
        projected[lang]={k:p.transform(val) if k!='ids' else val for k,val in src.items()}
    keys=[]
    for budget in a.budgets:
        for seed in a.seeds:
            for language in a.languages:
                for method in a.methods:
                    if method=='pairs_only' and budget==0:continue
                    if budget==0 and not method.endswith('_zero'):continue
                    keys.append((language,budget,seed,method))
    map_sha={}
    for lang,budget,seed,method in keys:
        path=map_filename(a,lang,method,budget,seed)
        if not path.exists():raise FileNotFoundError(path)
        map_sha[path.name]=sha(path)
    settings={'base_protocol_sha256':sha(report_file),'map_sha256':map_sha,
              'styles':a.styles,'alphas':a.alphas,'cap':a.cap,
              'temperature':a.temperature,'top_k':a.top_k,'bootstrap':a.bootstrap,
              'steering_pairs':'exact original alignment anchor_indices; no evaluation pairs',
              'alpha_selection':'all specified alphas reported, no test tuning',
              'semantics':'frozen post-OT embedding-space residual correction, not decoder activation steering'}
    meta=a.out/'steering_protocol.json'
    if meta.exists():
        if json.loads(meta.read_text(encoding='utf-8'))!=settings:
            raise ValueError('Steering settings/maps changed for this OUT. Use new OUT or restore original')
    else:meta.write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
    reference={}
    csvpath=a.out/'retrieval.csv'
    if not csvpath.is_file():raise FileNotFoundError('Baseline retrieval.csv missing: '+str(csvpath))
    with csvpath.open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            reference[(row['language'],int(row['budget']),int(row['seed']),row['method'],row['direction'])]=row
    records=[];deltas=[];cross=[];cached={}
    test_ids=d['e_test_ids'].astype(str)
    for lang,budget,seed,method in keys:
        path=map_filename(a,lang,method,budget,seed)
        with np.load(path,allow_pickle=False) as f:ckpt={k:f[k] for k in f.files}
        if method.endswith('_zero'):
            print('SKIP steering: zero paired anchors',lang,method,flush=True)
            continue
        src=projected[lang]
        idx=pair_indices(len(src['pair']),budget,seed)
        if not np.array_equal(ckpt['anchor_indices'],idx):
            raise ValueError('Mismatched anchor indices: '+str(path))
        emb,src_anchor,english_anchor=mapped_embeddings(src,target,ckpt)
        x_a=src_anchor[idx];y_a=english_anchor[idx]
        residual=anchor_residuals(x_a,y_a)
        shuffled=shuffled_target_residuals(x_a,y_a,seed+100003) if budget>=2 else None
        baselines={}
        for direction,left,right in DIRECTIONS:
            hit=pair_hits(emb[left],emb[right],test_ids,test_ids)
            baselines[direction]=hit
            old=reference.get((lang,budget,seed,method,direction))
            if old is None:raise ValueError('Baseline record missing for '+str((lang,budget,seed,method,direction)))
            for k,val in hit.items():
                if abs(float(old[k])-float(val.mean()))>1e-8:
                    raise ValueError(f'Baseline mismatch {lang}/{method}/{direction}/{k}: {old[k]} vs {val.mean()}')
        for style in a.styles:
            if style=='local_shuffled' and shuffled is None:continue
            train_res=shuffled if style=='local_shuffled' else residual
            for alpha in a.alphas:
                y={**emb}
                y['test']=apply_steering(emb['test'],x_a,train_res,style,alpha,a.cap,a.temperature,
                                         min(a.top_k,budget))
                y['image_text']=apply_steering(emb['image_text'],x_a,train_res,style,alpha,a.cap,
                                               a.temperature,min(a.top_k,budget))
                cached[(lang,budget,seed,method,style,alpha)]=y['test']
                for direction,left,right in DIRECTIONS:
                    hits=pair_hits(y[left],y[right],test_ids,test_ids)
                    rec={'language':lang,'budget':budget,'seed':seed,'method':method,
                         'steering':style,'alpha':alpha,'direction':direction,'n':len(test_ids),
                         'anchor_residual_norm':float(np.linalg.norm(residual,axis=1).mean())}
                    rec.update({k:float(val.mean()) for k,val in hits.items()})
                    records.append(rec)
                    comparison=compare_hits(hits['R@1'],baselines[direction]['R@1'],seed,a.bootstrap)
                    deltas.append({'language':lang,'budget':budget,'seed':seed,'method':method,
                                   'steering':style,'alpha':alpha,'direction':direction,
                                   'compared_to':'same_map_no_steering',**comparison})
                print(lang,'b',budget,'s',seed,method,style,'alpha',alpha,
                      'L-E',round(records[-4]['R@1'],3),'L-I',round(records[-2]['R@1'],3),flush=True)
    for budget in a.budgets:
        for seed in a.seeds:
            for method in a.methods:
                for style in a.styles:
                    for alpha in a.alphas:
                        for i,l in enumerate(a.languages):
                            for other in a.languages[i+1:]:
                                ka=(l,budget,seed,method,style,alpha)
                                kb=(other,budget,seed,method,style,alpha)
                                if ka not in cached or kb not in cached:continue
                                for name,q,t in ((l+'-'+other,cached[ka],cached[kb]),
                                                 (other+'-'+l,cached[kb],cached[ka])):
                                    hits=pair_hits(q,t,test_ids,test_ids)
                                    cross.append({'direction':name,'budget':budget,'seed':seed,
                                                  'method':method,'steering':style,'alpha':alpha,
                                                  'n':len(test_ids),**{k:float(v.mean()) for k,v in hits.items()}})
    save_csv(a.out/'steering_retrieval.csv',records)
    save_csv(a.out/'steering_paired_differences.csv',deltas)
    save_csv(a.out/'steering_cross_language.csv',cross)
    print('SAVED',a.out/'steering_retrieval.csv','and steering comparisons',flush=True)

if __name__=='__main__':main()