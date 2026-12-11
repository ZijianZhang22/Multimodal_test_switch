#!/usr/bin/env python3
"""Missing-edge follow-up: matched-count pivots, multi-pivot fusion, observed-edge geometry selection.
Run inside original Multimodal_test_switch checkout, using its existing venv.
Only new XM3600 English MiniLM features are encoded if absent (plus missing original caches).
No missing-edge labels in map or weight selection. Oracle grid is retrospective only.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]=os.environ.get('PIVOT_THREADS','4')
import argparse, itertools, json, zipfile, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

METHODS=('orth','ridge_0.01','ridge_0.1','ridge_1')

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def fit(x,y,method):
    c=x.T@y/len(x)
    if method=='orth':
        u,_,vt=np.linalg.svd(c,full_matrices=False);return u@vt
    g=x.T@x/len(x);r=float(method.split('_')[1]);lam=r*max(np.trace(g)/len(g),1e-12)
    return np.linalg.solve(g+lam*np.eye(len(g)),c)

def cosine(x,y):return unit(x)@unit(y).T

def ranks(s):
    k=min(10,*s.shape)
    s=2*s-np.partition(s,-k,axis=1)[:,-k:].mean(1)[:,None]-np.partition(s,-k,axis=0)[-k:,:].mean(0)[None,:]
    d=s.diagonal();i=np.arange(len(d));tie=i[None,:]<i[:,None]
    return np.stack([1+((s>d[:,None])|((s==d[:,None])&tie)).sum(1),1+((s.T>d[:,None])|((s.T==d[:,None])&tie)).sum(1)])

def reliability(r):
    # Remove random-ranking MRR expectation and floor at zero.
    m=r.shape[1];chance=np.sum(1/np.arange(1,m+1))/m
    return max(0.,float((1/r).mean()-chance))

def alpha_from(qi,qt):
    return qi/(qi+qt) if qi+qt>1e-12 else .5

def make_edge(x,p,order,seed):
    # Same deterministic observed-edge split for candidate geometries.
    n=len(order); nv=max(2,n//5)
    perm=np.random.default_rng(seed).permutation(n)
    tr,va=order[perm[nv:]],order[perm[:nv]]
    rel={}
    for m in METHODS:
        w=fit(x[tr],p[tr],m)
        rel[m]=reliability(ranks(cosine(x[va]@w,p[va])))
    # Stable tie break by predeclared METHODS order.
    selected=max(METHODS,key=lambda m:rel[m])
    maps={m:fit(x[order],p[order],m) for m in ('orth','ridge_1',selected)}
    return maps,rel,selected

def self_test():
    rng=np.random.default_rng(2);x=unit(rng.normal(size=(220,8)))
    p=x@np.linalg.qr(rng.normal(size=(8,8)))[0]
    y=x@np.linalg.qr(rng.normal(size=(8,8)))[0]
    a,b,aa=make_edge(x,p,np.arange(100),3);c,d,cc=make_edge(y,p,np.arange(100,200),4)
    s=cosine(x[200:]@a['orth'],y[200:]@c['orth'])
    assert (ranks(s)==1).all()
    assert 0<=alpha_from(.1,.4)<=1 and alpha_from(0,0)==.5
    assert aa in METHODS and cc in METHODS
    print('Synthetic mapping/validation tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('/workspace/Multimodal_test_switch'))
    ap.add_argument('--datasets',nargs='+',choices=['flickr8k','xm3600'],default=['xm3600','flickr8k'])
    ap.add_argument('--out',type=Path,default=Path('/workspace/pivot_fusion'))
    ap.add_argument('--xm-cache',type=Path,default=Path('/workspace/rosetta_modal_validation_cache'))
    ap.add_argument('--flickr-cache',type=Path,default=Path('/workspace/reverse_visual_cache'))
    ap.add_argument('--sw-cache',type=Path,default=Path('/workspace/flickr_sw_textcontrol_cache'))
    ap.add_argument('--previous',type=Path,default=Path('/workspace/flickr_sw_textcontrol'))
    ap.add_argument('--dim',type=int,default=256)
    ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    ap.add_argument('--budgets',type=int,nargs='+',default=[100,200,300,500,600])
    ap.add_argument('--device',default='cuda');ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--bootstrap',type=int,default=1000)
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args();self_test()
    if a.self_test:return
    if min(a.budgets)<20 or len(set(a.budgets))!=len(a.budgets) or len(set(a.seeds))!=len(a.seeds) or min(a.bootstrap,a.dim,a.batch)<1:ap.error('Invalid settings')
    sys.path[:0]=[str(a.repo/'missing_visual_multipath'),str(a.repo)]
    from modal_validation import (load_flickr,audit,fitpca,apply_pca,revision_lock,text_encode,cached,signature,digest,freeze_config,save_csv,save_npz,xm_data)
    from flickr_sw_textcontrol import captions,feature_cache
    import pandas as pd
    import torch
    import clip_encoders
    import xm3600_shared.run as xm
    torch.set_num_threads(int(os.environ.get('PIVOT_THREADS','4')))
    a.out.mkdir(parents=True,exist_ok=True)
    a.xm_cache.mkdir(parents=True,exist_ok=True)
    data={};provenance={}
    if 'flickr8k' in a.datasets:
        work=a.repo/'visual_anchor/real_work_clip_native';langwork=a.repo/'multilingual_rosetta/work'
        for f in [work/'features.npz',work/'model_revisions.json',langwork/'de_features.npz',langwork/'fr_features.npz',a.repo/'flickr8k_mt_joint/data/flickr_mt_visual_bank.npz',a.flickr_cache/'extra1500/flickr_mt_visual_bank.npz',a.flickr_cache/'fr_bank.npz',a.sw_cache/'sw_features.npz',a.sw_cache/'english_minilm.npz',a.sw_cache/'model_lock.json',a.previous/'protocol.json']:
            if not f.is_file():raise FileNotFoundError('Need completed Flickr8K caches: '+str(f))
        raw,ib,ids,prov,_,ifit=load_flickr(SimpleNamespace(work=work,language_work=langwork,dims=[a.dim],cache=a.flickr_cache,device='cpu',batch=a.batch))
        old=json.loads((a.previous/'protocol.json').read_text());lock=json.loads((a.sw_cache/'model_lock.json').read_text())
        if old['provenance']!=prov or old['ids']!={k:v.tolist() for k,v in ids.items()} or old['models']!=lock:raise ValueError('Flickr protocol mismatch')
        if old['sw_sha']!=digest(a.sw_cache/'sw_features.npz') or old['english_sha']!=digest(a.sw_cache/'english_minilm.npz'):raise ValueError('Flickr cached feature checksum mismatch')
        with np.load(a.sw_cache/'sw_features.npz',allow_pickle=False) as f:raw['sw']={k:f[k].copy() for k in ids}
        en=captions(work,ids)
        mini=feature_cache(a.sw_cache/'english_minilm.npz','en',{'bank':en['bank']},{'bank':ids['bank']},lock,a)['bank']
        with np.load(work/'features.npz',allow_pickle=False) as d:
            eids=np.r_[d['e_bank_ids'],d['e_bridge_ids']].astype(str); ev=np.vstack([d['e_bank'],d['e_bridge']]);fitids=d['i_fit_ids'].astype(str)
        if len(set(eids))!=len(eids) or set(eids)!=set(ids['bank']):raise ValueError('Flickr English bank IDs mismatch')
        idx={s:i for i,s in enumerate(eids)};clip=ev[[idx[s] for s in ids['bank']]]
        idx={s:i for i,s in enumerate(ids['bank'])};fitidx=[idx[s] for s in fitids]
        audit(raw,ib,ids)
        data['flickr8k']=(raw,ib,ids,ifit,{'minilm':mini,'clip_text':clip},fitidx)
        provenance['flickr8k']={'base':prov,'previous_protocol_sha':digest(a.previous/'protocol.json'),'models':lock,'sw_sha':old['sw_sha'],'english_sha':old['english_sha']}
    if 'xm3600' in a.datasets:
        raw,ib,ids,lock,prov=xm_data(SimpleNamespace(cache=a.xm_cache,device=a.device,batch=a.batch))
        c=a.xm_cache/'xm3600';cap=c/'captions.zip'
        with zipfile.ZipFile(cap) as z:
            names=[n for n in z.namelist() if n.endswith('captions.jsonl')]
            if len(names)!=1:raise ValueError('Unexpected captions archive')
            with z.open(names[0]) as f:rec=[json.loads(line) for line in f if line.strip()]
        allids=[str(r['image/key']) for r in rec];text=[r['en']['caption'][0].strip() for r in rec];lookup={s:i for i,s in enumerate(allids)}
        if len(lookup)!=3600 or not all(text):raise ValueError('Invalid English captions')
        ix=[lookup[s] for s in ids['bank']]
        ml=revision_lock(c/'fusion_minilm_model.json',{'en':'sentence-transformers/all-MiniLM-L6-v2'})
        mini=cached(c/'fusion_minilm_bank.npz',{'caption_sha':prov['caption_sha'],'ids':ids['bank'].tolist(),'lock':ml,'pooling':'mean_last_hidden_v1'},lambda:text_encode('en',[text[i] for i in ix],ml,a))
        def enc_clip():
            m,t,_=clip_encoders.load_clip(lock['models']['image'],lock['revisions']['image'],a.device)
            out=np.concatenate([clip_encoders.encode_texts(m,t,text[j:j+a.batch],a.device) for j in range(0,len(text),a.batch)])
            del m,t
            if torch.cuda.is_available():torch.cuda.empty_cache()
            return out
        clipall=cached(c/'en_clip_text_v1.npz',{'caption_sha':prov['caption_sha'],'ids':allids,'lock':lock,'tower':'clip_text','pooling':'projected_v1'},enc_clip)
        clip=clipall[ix];audit(raw,ib,ids)
        data['xm3600']=(raw,ib,ids,ib,{'minilm':mini,'clip_text':clip},list(range(len(ib))))
        provenance['xm3600']={'source':prov,'models':lock,'minilm_model':ml,'minilm_sha':digest(c/'fusion_minilm_bank.npz'),'english_clip_sha':digest(c/'en_clip_text_v1.npz')}
    protocol=dict(datasets=a.datasets,dim=a.dim,seeds=a.seeds,budgets=a.budgets,bootstrap=a.bootstrap,script_sha=digest(Path(__file__)),provenance=provenance,ids={ds:{k:v.tolist() for k,v in value[2].items()} for ds,value in data.items()},notes='Zero target pairs for bridges. Per endpoint, image/text fusion arms have disjoint scene IDs and n pairs per observed edge. Text-only/image-only full budget uses the union of both arms (2n per edge). Direct reference uses same union of 4n unique scenes (4n target pairs). Matched single-pivot comparison uses same n IDs per endpoint. Map-selection validation is 20% within observed pairs, refit all n after selection; validation labels counted in n; pivot PCA uses unlabeled bank features including validation. Confidence = chance-corrected mean reciprocal rank product across edges; weights heuristic, not target-optimized. Fixed alpha=0.5 and retrospective oracle alpha grid; oracle never used for main claim. Same test set across seeds. Flickr8K machine translations, XM3600 independent same-scene captions. No new target labels for bridge tuning.')
    freeze_config(a.out,protocol)
    rows=[];diffs=[];selection=[];pred={}
    def emit(meta,cond,method,pairs,ss,alpha=None,oracle=False):
        r=ranks(ss);key='|'.join(str(meta[k]) for k in ('dataset','seed','left','right','n'))+'|'+cond+'|'+method
        if key in pred:raise ValueError('duplicate '+key)
        pred[key]=r.astype(np.int16)
        for j,dr in enumerate((meta['left']+'->'+meta['right'],meta['right']+'->'+meta['left'])):
            rows.append(dict(meta,condition=cond,method=method,total_pairs=pairs,alpha=alpha,oracle=int(oracle),direction=dr,n_test=r.shape[1],**{f'R@{k}':float((r[j]<=k).mean()) for k in (1,5,10)}))
        return r
    def compare(meta,label,method,r,ref):
        for k in (1,5,10):
            delta=((r<=k).astype(float)-(ref<=k).astype(float)).mean(0)*100
            boot=np.random.default_rng(meta['seed']+991).choice(delta,(a.bootstrap,len(delta))).mean(1)
            diffs.append(dict(meta,comparison=label,method=method,metric=f'R@{k}',delta_pp=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    def flush():
        save_csv(a.out/'metrics.csv',rows);save_csv(a.out/'paired_differences.csv',diffs);save_csv(a.out/'edge_selection.csv',selection)
    for ds in a.datasets:
        raw,ib,ids,ifit,text,fitidx=data[ds]
        piv={'image':apply_pca(fitpca(ifit,a.dim),ib)}
        for name,v in text.items():
            if v.ndim!=2 or len(v)!=len(ib) or not np.isfinite(v).all():raise ValueError('Bad pivot '+name)
            piv[name]=apply_pca(fitpca(v[fitidx],a.dim),v)
        for seed in a.seeds:
            pool=np.random.default_rng(seed+7109).permutation(len(ids['pool']));h=len(pool)//2
            idx=np.random.default_rng(seed+45711).permutation(len(ib));half=len(idx)//2
            for la,lb in itertools.combinations(raw,2):
                px=fitpca(raw[la]['pool'][pool[:h]],a.dim);py=fitpca(raw[lb]['pool'][pool[h:2*h]],a.dim)
                x={k:apply_pca(px,v) for k,v in raw[la].items()};y={k:apply_pca(py,v) for k,v in raw[lb].items()}
                for n in a.budgets:
                    if n>half:continue
                    meta=dict(dataset=ds,seed=seed,left=la,right=lb,n=n)
                    j,k=idx[:n],idx[half:half+n];assert not np.intersect1d(j,k).size
                    arms={}
                    def path(name,jj,kk,tag):
                        aa,ar,asel=make_edge(x['bank'],piv[name],jj,seed+1701)
                        bb,br,bsel=make_edge(y['bank'],piv[name],kk,seed+1702)
                        selection.append(dict(meta,pivot=name,arm=tag,n_edge=len(jj),selected_a=asel,selected_b=bsel,**{'a_'+m:ar[m] for m in METHODS},**{'b_'+m:br[m] for m in METHODS}))
                        out={}
                        for mode in ('orth','ridge_1','adaptive'):
                            ma,mb=(asel,bsel) if mode=='adaptive' else (mode,mode)
                            out[mode]=(cosine(x['test']@aa[ma],y['test']@bb[mb]),ar[ma]*br[mb])
                        return out
                    # C: all pivots at identical n scene IDs per endpoint, unlike fused arms below.
                    for name in piv:
                        pp=path(name,j,k,'matched_single')
                        for m,(s,q) in pp.items():
                            arms[name,m]=(s,emit(meta,'matched_'+name,m,2*n,s))
                    for m in ('orth','ridge_1','adaptive'):
                        compare(meta,'matched_minilm_minus_image',m,arms['minilm',m][1],arms['image',m][1]);compare(meta,'matched_clip_text_minus_image',m,arms['clip_text',m][1],arms['image',m][1])
                    for name in piv:
                        compare(meta,'adaptive_minus_ridge_'+name,'adaptive',arms[name,'adaptive'][1],arms[name,'ridge_1'][1]);compare(meta,'adaptive_minus_orth_'+name,'adaptive',arms[name,'adaptive'][1],arms[name,'orth'][1])
                    for m in ('orth','ridge_1'):
                        b=np.r_[j,k];w=fit(x['bank'][b],y['bank'][b],m)
                        emit(meta,'direct_2n',m,2*n,cosine(x['test']@w,y['test']))
                    if 2*n>half:flush();print(ds,la,lb,seed,n,'matched-only complete',flush=True);continue
                    j2,k2=idx[n:2*n],idx[half+n:half+2*n]
                    assert len(set(np.r_[j,k,j2,k2]))==4*n
                    # A: image arm uses j,k. Text arm uses j2,k2. Compare full single-pivot alternatives on union.
                    pa=path('image',j,k,'fusion_image');pb=path('minilm',j2,k2,'fusion_text')
                    fullj,fullk=np.r_[j,j2],np.r_[k,k2]
                    fa=path('image',fullj,fullk,'full_budget');fb=path('minilm',fullj,fullk,'full_budget')
                    for m in ('orth','ridge_1','adaptive'):
                        si,qi=pa[m];st,qt=pb[m]
                        ri=emit(meta,'fusion_arm_image',m,2*n,si);rt=emit(meta,'fusion_arm_minilm',m,2*n,st)
                        fi=emit(meta,'full_image',m,4*n,fa[m][0]);ft=emit(meta,'full_minilm',m,4*n,fb[m][0])
                        alpha=alpha_from(qi,qt)
                        rr=emit(meta,'fusion_reliability',m,4*n,alpha*si+(1-alpha)*st,alpha)
                        r0=emit(meta,'fusion_fixed',m,4*n,.5*si+.5*st,.5)
                        grid=np.linspace(0,1,11);scores=[float((ranks(t*si+(1-t)*st)<=10).mean()) for t in grid];best=float(grid[int(np.argmax(scores))])
                        emit(meta,'fusion_oracle',m,4*n,best*si+(1-best)*st,best,True)
                        compare(meta,'fusion_minus_equal_budget_minilm',m,rr,ft);compare(meta,'fusion_minus_equal_budget_image',m,rr,fi);compare(meta,'fusion_minus_fixed',m,rr,r0)
                    for m in ('orth','ridge_1'):
                        b=np.r_[fullj,fullk];w=fit(x['bank'][b],y['bank'][b],m)
                        emit(meta,'direct_4n',m,4*n,cosine(x['test']@w,y['test']))
                    flush();print(ds,la,lb,seed,n,'fusion complete',flush=True)
    if not rows:raise ValueError('No experiment rows')
    metrics=['R@1','R@5','R@10'];group=['dataset','left','right','n','condition','method','total_pairs','direction','oracle']
    pd.DataFrame(rows).groupby(group)[metrics].agg(['mean','std','count']).to_csv(a.out/'summary.csv')
    save_npz(a.out/'ranks.npz',**pred)
    (a.out/'COMPLETE').touch();print('COMPLETE pivot fusion',flush=True)

if __name__=='__main__':main()
