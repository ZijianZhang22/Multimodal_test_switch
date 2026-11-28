#!/usr/bin/env python3
"""Frozen encoder multilingual Rosetta/3 experiments: recall only, NEVER VQA.

Languages: original Chinese, optional NLLB→German/French with independent
monolingual encoders. All languages map into the SAME train-fitted English CLIP
coordinates; then cross-language retrieval works without another fitted map.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'visual_anchor'))
from core import PCA,fit_space_pcas,linear_cka
from geometry import METHODS,DIRECTIONS,audit_ids,pair_hits,compare_hits,pair_indices,method_setup,unit


def arr(x):
    import torch
    return torch.as_tensor(np.ascontiguousarray(x,dtype=np.float32))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def save_csv(path,records):
    if not records:return
    keys=list(dict.fromkeys(k for row in records for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)


def load_sources(args,d):
    source={}
    for language in args.languages:
        if language=='zh':
            src={key:d['l_'+key] for key in ('pair','pool','test')}
            src['image_text']=d['l_img_test']
            if not np.array_equal(d['l_img_test_ids'].astype(str),d['e_test_ids'].astype(str)):
                raise ValueError('ZH image-caption test IDs are not aligned with English test')
            src['ids']=d['l_test_ids'].astype(str)
        else:
            file=args.language_dir/f'{language}_features.npz'
            if not file.exists():raise FileNotFoundError(f'{file} missing; run prepare_languages.py')
            with np.load(file,allow_pickle=False) as z:
                mapping={'pair':'l_pair','pool':'l_pool','test':'e_test'}
                for sk,fk in mapping.items():
                    expected=d[fk+'_ids'].astype(str)
                    if not np.array_equal(z[fk+'_ids'].astype(str),expected):
                        raise ValueError(f'{language}/{fk}: feature IDs differ from original frozen split')
                src={sk:z[fk].copy() for sk,fk in mapping.items()}
                src['image_text']=src['test']
                src['ids']=z['e_test_ids'].astype(str)
        if not np.array_equal(src['ids'],d['e_test_ids'].astype(str)):
            raise ValueError('Source evaluation IDs do not match English benchmark')
        if src['pair'].shape[0]!=d['e_pair'].shape[0]:raise ValueError('Anchor pool length mismatch')
        if len(src['test'])!=len(d['e_test']):raise ValueError('Test length mismatch')
        source[language]=src
    return source


def method_fit(args,language,method,budget,seed,z,src,out,original,orig_report):
    from rosetta3 import WassersteinProcrustes3
    true_budget=0 if method.endswith('_zero') else budget
    idx=pair_indices(len(src['pair']),true_budget,seed)
    init,ly,lz,third=method_setup(method,z['i_bank'],z['e_bank'],seed)
    dest=out/f'{language}_{method}_b{true_budget}_seed{seed}.npz'
    if dest.is_file():
        with np.load(dest,allow_pickle=False) as f:
            if not np.array_equal(f['anchor_indices'],idx):raise ValueError('Previously fitted map anchor IDs mismatch')
            if not np.isclose(float(f['lambda_y']),ly) or not np.isclose(float(f['lambda_z']),lz):
                raise ValueError('Previously fitted map weights mismatch')
            vals={k:f[k] for k in ('W','mean_x','mean_y')}
            note=str(f['note']) if 'note' in f.files else 'resumed_existing_map'
        print('Reusing validated mapping',dest,flush=True)
    else:
        # Recover old real Rosetta maps ONLY when the original protocol agrees.
        official_file=original/f'{method}_{seed}.npz'
        use_original=(language=='zh' and budget==50 and seed==0 and method in ('pairs_only','text_only','joint')
                      and args.dim==128 and original.is_dir() and official_file.is_file() and
                      orig_report.get('config',{}).get('bridge')=='identity' and
                      bool(orig_report.get('config',{}).get('shared_ei_pca')) and
                      int(orig_report['config']['dim'])==args.dim and
                      int(orig_report['config']['budget'])==budget and
                      orig_report['config'].get('anchor_centering')=='source_pool' and
                      orig_report['config'].get('image_centering')=='bank')
        if use_original:
            with np.load(official_file,allow_pickle=False) as f:
                if not np.array_equal(f['anchor_indices'],idx):raise ValueError('Existing map anchor mismatch')
                if not np.isclose(float(f['lambda_y']),ly) or not np.isclose(float(f['lambda_z']),lz):
                    raise ValueError('Existing map objective weight mismatch')
                if not np.allclose(f['V_IE'],np.eye(args.dim),atol=1e-5):
                    raise ValueError('Existing CLIP image bridge is not identity')
                if not np.allclose(f['image_mean'],z['image_mean'],atol=1e-5):
                    raise ValueError('Existing CLIP image-centering convention differs')
                vals={k:f[k] for k in ('W','mean_x','mean_y')}
            note='reused_original_CLIP_native_map'
        else:
            model=WassersteinProcrustes3(lambda_y=ly,lambda_z=lz,init_mode=init,
                          anchor_centering='source_pool',num_clusters=min(args.clusters,len(src['pool'])//2,len(z['e_pool'])//2),
                          num_restarts=args.restarts,batch_size=args.batch, num_iterations=args.iterations,
                          num_workers=args.workers,num_threads=1)
            px=arr(src['pair'][idx]) if true_budget else None
            py=arr(z['e_pair'][idx]) if true_budget else None
            if method=='pairs_only':model.fit_supervised(arr(src['pool']),arr(z['e_pool']),px,py)
            else:model.fit(arr(src['pool']),arr(z['e_pool']),px,py,randomness=seed,
                           samples_z=arr(third) if third is not None else None)
            vals=dict(W=model.weight.numpy(),mean_x=model.mean_x.numpy(),mean_y=model.mean_y.numpy())
            note='new_fit'
        temp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(temp,**vals,anchor_indices=idx,lambda_y=np.asarray(ly),lambda_z=np.asarray(lz),
                            note=np.asarray(note));temp.replace(dest)
    x=unit(src['test']-vals['mean_x'])@vals['W']
    x_img=unit(src['image_text']-vals['mean_x'])@vals['W']
    x=unit(x);x_img=unit(x_img)
    english=unit(z['e_test']-vals['mean_y'])
    # One fixed image centering across ALL languages and methods.
    image=unit(z['i_test']-z['image_mean'])
    return {'test':x,'image_text':x_img,'english':english,'image':image},note


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--language-dir',type=Path,required=True)
    p.add_argument('--languages',nargs='+',choices=['zh','de','fr'],default=['zh','de'])
    p.add_argument('--budgets',type=int,nargs='+',default=[50])
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--methods',nargs='+',choices=METHODS,
                   default=['pairs_only','text_only','joint','joint_caption','joint_noise'])
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--clusters',type=int,default=20)
    p.add_argument('--restarts',type=int,default=5)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--iterations',type=int,default=20)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--original-map-dir',type=Path,default=None)
    p.add_argument('--bootstrap',type=int,default=1000)
    a=p.parse_args()
    if len(set(a.languages))!=len(a.languages) or len(set(a.methods))!=len(a.methods) or len(set(a.seeds))!=len(a.seeds):p.error('Duplicate inputs')
    if len(set(a.budgets))!=len(a.budgets):p.error('Duplicate budgets')
    if any(x<0 for x in a.budgets) or any(x<0 for x in a.seeds) or a.dim<1 or a.bootstrap<1 or min(a.clusters,a.restarts,a.batch,a.iterations,a.workers)<1:p.error('Bad hyperparameters')
    if not a.languages or not a.methods or not a.budgets:p.error('Empty sweep')
    a.work=a.work.resolve();a.language_dir=a.language_dir.resolve();a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.original_map_dir is None:a.original_map_dir=a.work/'results_clip_shared_d128_source_pool_bank_budget_50'
    with np.load(a.work/'features.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    audit_ids(d)
    lock=json.loads((a.work/'model_revisions.json').read_text())
    if lock['models'].get('e')!=lock['models'].get('i') or 'clip' not in lock['models'].get('e','').lower():
        raise ValueError('Only native shared-CLIP English/image checkpoint supported')
    sources=load_sources(a,d)
    pcas=fit_space_pcas(d,a.dim,0,shared_ei=True,joint_ei=False)
    target={k:pcas[k[0]].transform(d[k]) for k in ('e_pair','e_pool','e_bank','e_test','i_bank','i_test')}
    target['image_mean']=target['i_bank'].mean(0,keepdims=True)
    projected={}
    for language,src in sources.items():
        space=PCA(a.dim,0).fit(np.concatenate([src['pair'],src['pool']],axis=0))
        projected[language]={k:space.transform(v) if k!='ids' else v for k,v in src.items()}
    orig_report_path=a.original_map_dir/'report.json'
    orig_report=json.loads(orig_report_path.read_text()) if orig_report_path.exists() else {}
    meta={'protocol':'multilingual_rosetta_shared_CLIP_pivot_v1','languages':a.languages,'methods':a.methods,
          'budgets':a.budgets,'seeds':a.seeds,'dimension':a.dim,'clusters':a.clusters,'restarts':a.restarts,
          'batch':a.batch,'iterations':a.iterations,'encoders':lock,
          'original_features_sha256':sha(a.work/'features.npz'),
          'language_features_sha256':{l:sha(a.language_dir/f'{l}_features.npz') for l in a.languages if l!='zh'},
          'note':'Only independent source encoder->same English CLIP maps. EN/DE/FR translations are NLLB synthetic for de/fr; TEST never enters fitting. No VLM or VQA.'}
    protocol=a.out/'protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text())!=meta:raise ValueError('Output protocol differs; use fresh --out')
    else:protocol.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    summary=[];comparisons=[];cross=[];results={}
    for budget in a.budgets:
        for seed in a.seeds:
            for language,src in projected.items():
                for method in a.methods:
                    if method=='pairs_only' and budget==0:continue
                    if budget==0 and method not in ('rosetta_zero','rosetta_visual_zero'):continue
                    emb,note=method_fit(a,language,method,budget,seed,target,src,a.out,a.original_map_dir,orig_report)
                    this={}
                    for name,left,right in DIRECTIONS:
                        qids=d['e_test_ids'] if left in ('test','english','image_text','image') else None
                        tids=d['e_test_ids']
                        hits=pair_hits(emb[left],emb[right],qids,tids)
                        this[name]=hits
                        row={'language':language,'budget':0 if method.endswith('_zero') else budget,
                             'seed':seed,'method':method,'direction':name,'n':len(qids),'note':note}
                        row.update({k:float(v.mean()) for k,v in hits.items()})
                        summary.append(row)
                    results[(language,budget,seed,method)]={'emb':emb,'hits':this}
                    print(language,'budget',budget,'seed',seed,method,
                          'L-E',round(this['L-E']['R@1'].mean(),3),'L-I',round(this['L-I']['R@1'].mean(),3),flush=True)
            for language in a.languages:
                pairs=[('joint','text_only'),('joint','pairs_only'),('joint','joint_caption'),('joint','joint_noise'),
                       ('rosetta_visual_zero','rosetta_zero')]
                for new,base in pairs:
                    ka=(language,budget,seed,new);kb=(language,budget,seed,base)
                    if ka not in results or kb not in results:continue
                    for direction in ('L-E','L-I'):
                        a_hits=results[ka]['hits'][direction]['R@1']
                        b_hits=results[kb]['hits'][direction]['R@1']
                        comparisons.append({'language':language,'budget':budget,'seed':seed,
                                            'compared':new,'baseline':base,'direction':direction,
                                            **compare_hits(a_hits,b_hits,seed,a.bootstrap)})
            for method in a.methods:
                for i,language in enumerate(a.languages):
                    for other in a.languages[i+1:]:
                        ka=(language,budget,seed,method);kb=(other,budget,seed,method)
                        if ka not in results or kb not in results:continue
                        xa=results[ka]['emb']['test'];xb=results[kb]['emb']['test']
                        ids=d['e_test_ids']
                        for name,left,right in ((language+'-'+other,xa,xb),(other+'-'+language,xb,xa)):
                            hits=pair_hits(left,right,ids,ids)
                            cross.append({'direction':name,'budget':budget,'seed':seed,'method':method,
                                          'n':len(ids),**{k:float(v.mean()) for k,v in hits.items()},
                                          'paired_linear_CKA':linear_cka(left,right)})
    save_csv(a.out/'retrieval.csv',summary)
    save_csv(a.out/'paired_differences.csv',comparisons)
    save_csv(a.out/'cross_language.csv',cross)
    print('Saved',a.out/'retrieval.csv','and cross-language/paired comparisons',flush=True)

if __name__=='__main__':main()