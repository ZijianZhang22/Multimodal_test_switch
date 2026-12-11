#!/usr/bin/env python3
"""XM3600 SW-image missing-edge test, reusing original 20261130 split.
No SW-image pairs fit any bridge. Native CLIP learns only SW-English text pairs.
Human same-scene captions, not necessarily translations; mE5 is multilingual pretrained.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'4')
import argparse, itertools, json, sys, zipfile
from pathlib import Path
import numpy as np


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def fit(x,y,kind):
    c=x.T@y/len(x)
    if kind=='orth':
        u,_,vt=np.linalg.svd(c,full_matrices=False)
        return u@vt
    g=x.T@x/len(x)
    return np.linalg.solve(g+max(np.trace(g)/len(g),1e-12)*np.eye(len(g)),c)


def retrieve(x,y,A,B):
    s=unit(x@A)@unit(y@B).T
    k=min(10,*s.shape)
    s=2*s-np.partition(s,-k,axis=1)[:,-k:].mean(1)[:,None]-np.partition(s,-k,axis=0)[-k:,:].mean(0)[None,:]
    diag=s.diagonal(); idx=np.arange(len(diag)); tie=idx[None,:]<idx[:,None]
    return np.stack([1+((s>diag[:,None])|((s==diag[:,None])&tie)).sum(1),
                     1+((s.T>diag[:,None])|((s.T==diag[:,None])&tie)).sum(1)])


def test():
    rng=np.random.default_rng(17); x=unit(rng.normal(size=(300,12)))
    q=np.linalg.qr(rng.normal(size=(12,12)))[0]; p=np.linalg.qr(rng.normal(size=(12,12)))[0]
    y=x@q; z=x@p
    for a,b in itertools.product(('orth','ridge'),repeat=2):
        r=retrieve(x[200:],y[200:],fit(x[:100],z[:100],a),fit(y[100:200],z[100:200],b))
        assert r.shape==(2,100) and (r==1).mean()>.98,(a,b)
    print('Synthetic math test passed',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('/workspace/Multimodal_test_switch'))
    p.add_argument('--cache',type=Path,default=Path('/workspace/rosetta_modal_validation_cache'))
    p.add_argument('--out',type=Path,default=Path('/workspace/xm3600_sw_image'))
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=24)
    p.add_argument('--dim',type=int,default=256);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--budgets',type=int,nargs='+',default=[10,25,50,100,200]);p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--shuffles',type=int,default=3);p.add_argument('--self-test',action='store_true')
    a=p.parse_args();test()
    if a.self_test:return
    if min(a.budgets)<2 or max(a.budgets)>200 or len(set(a.budgets))!=len(a.budgets) or len(set(a.seeds))!=len(a.seeds) or min(a.batch,a.bootstrap,a.shuffles)<1:
        p.error('Use unique budgets in [2,200], unique seeds, positive batch/bootstrap/shuffles')
    sys.path[:0]=[str(a.repo/'missing_visual_multipath'),str(a.repo)]
    from modal_validation import (TEXT_MODELS,revision_lock,text_encode,cached,digest,fitpca,apply_pca,freeze_config,save_csv,save_npz,derange)
    import xm3600_shared.run as xm
    import clip_encoders
    import torch,pandas as pd
    torch.set_num_threads(4)
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    c=a.cache/'xm3600';c.mkdir(parents=True,exist_ok=True)
    cap=c/'captions.zip'; archive=c/'images.tgz'
    xm.download(xm.CAPTIONS_URL,cap)
    with zipfile.ZipFile(cap) as z:
        names=[n for n in z.namelist() if n.endswith('captions.jsonl')]
        if len(names)!=1:raise ValueError('Unexpected caption archive')
        with z.open(names[0]) as f: rec=[json.loads(line) for line in f if line.strip()]
    ids=np.array([str(r['image/key']) for r in rec])
    if len(ids)!=3600 or len(set(ids))!=3600:raise ValueError('Invalid XM3600 IDs')
    split=xm.fixed_split(ids,20261130); tr=split['train']
    ix={'pool':tr[:800],'pair':tr[800:1000],'bank':tr[1000:],'test':split['test'],'val':split['val']}
    if len(np.unique(np.concatenate(list(ix.values()))))!=3600:raise ValueError('Split overlap')
    texts={}
    for l in ('sw','en'):
        texts[l]=[r[l]['caption'][0].strip() for r in rec]
        if not all(texts[l]):raise ValueError('Empty caption '+l)
    lock=revision_lock(c/'models.json',dict(TEXT_MODELS,image=xm.MODELS['en']))
    capsha=digest(cap)
    sw=cached(c/'sw_text.npz',{'caption_sha':capsha,'ids':ids.tolist(),'lock':lock,'lang':'sw','pooling':'v1'},lambda:text_encode('sw',texts['sw'],lock,a))
    # Same CLIP model/revision as original image bank. English caption extraction is new.
    def encode_en():
        m,t,_=clip_encoders.load_clip(lock['models']['image'],lock['revisions']['image'],a.device)
        zz=np.concatenate([clip_encoders.encode_texts(m,t,texts['en'][j:j+a.batch],a.device) for j in range(0,len(ids),a.batch)])
        del m,t
        if torch.cuda.is_available():torch.cuda.empty_cache()
        return zz
    en=cached(c/'en_clip_text_v1.npz',{'caption_sha':capsha,'ids':ids.tolist(),'lock':lock,'tower':'clip_text','pooling':'projected_v1'},encode_en)
    xm.download(xm.IMAGES_URL,archive); imsha=digest(archive)
    def image_features(which):
        def encode_images():
            m,_,proc=clip_encoders.load_clip(lock['models']['image'],lock['revisions']['image'],a.device)
            pics=xm.get_images(archive,ids[ix[which]])
            chunks=[]
            for j in range(0,len(pics),a.batch):
                chunks.append(clip_encoders.encode_images(m,proc,pics[j:j+a.batch],a.device))
                if j%(a.batch*10)==0:print('Image',which,j,len(pics),flush=True)
            del pics,m,proc
            if torch.cuda.is_available():torch.cuda.empty_cache()
            return np.concatenate(chunks)
        return cached(c/f'image_{which}.npz',{'archive':imsha,'ids':ids[ix[which]].tolist(),'lock':lock},encode_images)
    ib=image_features('bank'); it=image_features('test')
    if len(sw)!=3600 or len(en)!=3600 or len(ib)!=len(ix['bank']) or len(it)!=len(ix['test']):raise ValueError('Feature row mismatch')
    # Same train-only source pool as earlier missing-image experiments. No labels in PCA.
    ps=fitpca(sw[ix['pool']],a.dim); pe=fitpca(en[ix['pool']],a.dim); pi=fitpca(ib,a.dim)
    x={k:apply_pca(ps,sw[v]) for k,v in ix.items()}; e={k:apply_pca(pe,en[v]) for k,v in ix.items()}
    vb=apply_pca(pi,ib); vt=apply_pca(pi,it)
    native=apply_pca(pe,it) # exactly the same text-fitted transform; no image fitting
    I=np.eye(a.dim)
    freeze_config(a.out,dict(dim=a.dim,seeds=a.seeds,budgets=a.budgets,shuffles=a.shuffles,bootstrap=a.bootstrap,
        split_seed=20261130,ids={k:ids[v].tolist() for k,v in ix.items()},models=lock,caption_sha=capsha,image_sha=imsha,script_sha=digest(Path(__file__)),
        notes='Native: only SW-English same-scene caption pairs, no new image fitting. Learned: separate SW-English and English-image training IDs. Direct: supervised reference, not a bridge. Human captions need not be translations. Multilingual E5 and CLIP pretrained supervision not counted in new budgets. All test metrics fixed; no test selection. Ridge reg=1 trace-scaled.'))
    rows=[];diffs=[];ranks={}
    def emit(seed,n,condition,tm,vm,tp,ip,dp,r,shuffle=-1):
        key=f'{seed}_{n}_{condition}_{tm}_{vm}_{shuffle}'
        if key in ranks:raise ValueError('Duplicate key')
        ranks[key]=r.astype(np.int32)
        for i,direction in enumerate(('sw->image','image->sw')):
            rows.append(dict(seed=seed,budget=n,condition=condition,text_map=tm,visual_map=vm,shuffle=shuffle,text_pairs=tp,pivot_image_pairs=ip,direct_sw_image_pairs=dp,total_new_pairs=tp+ip+dp,direction=direction,n_test=len(r[i]),**{f'R@{k}':float((r[i]<=k).mean()) for k in (1,5,10)}))
        return r
    def compare(seed,n,method,label,r,ref,shuffle=-1):
        for k in (1,5,10):
            delta=((r<=k).astype(float)-(ref<=k).astype(float)).mean(0)*100
            boot=np.random.default_rng(seed+991).choice(delta,(a.bootstrap,len(delta))).mean(1)
            diffs.append(dict(seed=seed,budget=n,method=method,comparison=label,shuffle=shuffle,metric=f'R@{k}',delta_pp=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    oracle=retrieve(e['test'],native,I,I)
    save_npz(a.out/'english_reference.npz',ranks=oracle,test_ids=ids[ix['test']])
    (a.out/'english_reference.json').write_text(json.dumps({d:{f'R@{k}':float((oracle[i]<=k).mean()) for k in (1,5,10)} for i,d in enumerate(('en->image','image->en'))},indent=2))
    for seed in a.seeds:
        tx=np.random.default_rng(seed+60703).permutation(len(ix['pair']))
        bx=np.random.default_rng(seed+45711).permutation(len(ix['bank']))
        for n in a.budgets:
            j,k=tx[:n],bx[:n]
            assert not set(ix['pair'][j])&set(ix['bank'][k])
            direct={}
            for m in (n,2*n):
                for kind in ('orth','ridge'):
                    b=bx[:m];r=retrieve(x['test'],vt,fit(x['bank'][b],vb[b],kind),I)
                    direct[m,kind]=emit(seed,n,'direct_n' if m==n else 'direct_2n',kind,'none',0,0,m,r)
            learned={}
            for tm,vm in itertools.product(('orth','ridge'),repeat=2):
                A=fit(x['pair'][j],e['pair'][j],tm);B=fit(vb[k],e['bank'][k],vm)
                r=emit(seed,n,'learned_bridge',tm,vm,n,n,0,retrieve(x['test'],vt,A,B))
                learned[tm,vm]=r
                compare(seed,n,tm+'-'+vm,'learned_minus_direct_equal_total_orth',r,direct[2*n,'orth'])
                compare(seed,n,tm+'-'+vm,'learned_minus_direct_equal_total_ridge',r,direct[2*n,'ridge'])
                for h in range(a.shuffles):
                    jj=j[derange(n,seed+11000+2*h)];kk=k[derange(n,seed+11001+2*h)]
                    w=emit(seed,n,'wrong_text',tm,vm,n,n,0,retrieve(x['test'],vt,fit(x['pair'][j],e['pair'][jj],tm),B),h)
                    compare(seed,n,tm+'-'+vm,'learned_minus_wrong_text',r,w,h)
                    w=emit(seed,n,'wrong_image',tm,vm,n,n,0,retrieve(x['test'],vt,A,fit(vb[k],e['bank'][kk],vm)),h)
                    compare(seed,n,tm+'-'+vm,'learned_minus_wrong_image',r,w,h)
            for tm,vm in learned:
                if (tm,vm)!=('orth','orth'):compare(seed,n,tm+'-'+vm,'learned_minus_orth_orth',learned[tm,vm],learned['orth','orth'])
            for tm in ('orth','ridge'):
                A=fit(x['pair'][j],e['pair'][j],tm)
                r=emit(seed,n,'native_clip_text_only',tm,'pretrained',n,0,0,retrieve(x['test'],native,A,I))
                for kind in ('orth','ridge'):compare(seed,n,tm,'native_minus_direct_equal_total_'+kind,r,direct[n,kind])
                for h in range(a.shuffles):
                    jj=j[derange(n,seed+21000+h)]
                    w=emit(seed,n,'native_wrong_text',tm,'pretrained',n,0,0,retrieve(x['test'],native,fit(x['pair'][j],e['pair'][jj],tm),I),h)
                    compare(seed,n,tm,'native_minus_wrong_text',r,w,h)
            save_csv(a.out/'metrics.csv',rows);save_csv(a.out/'paired_differences.csv',diffs)
            print('SW-image',seed,n,'complete',flush=True)
    group=['budget','condition','text_map','visual_map','text_pairs','pivot_image_pairs','direct_sw_image_pairs','total_new_pairs','direction']
    # Average shuffle replicates within each seed before calculating seed variability.
    df=pd.DataFrame(rows);metrics=['R@1','R@5','R@10']
    df.groupby(group+['seed'])[metrics].mean().groupby(level=list(range(len(group))))[metrics].agg(['mean','std','count']).to_csv(a.out/'summary.csv')
    save_npz(a.out/'ranks.npz',test_ids=ids[ix['test']],**ranks)
    (a.out/'COMPLETE').touch();print('COMPLETE XM3600 SW-image',flush=True)

if __name__=='__main__':main()
