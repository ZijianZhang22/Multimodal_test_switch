#!/usr/bin/env python3
"""Reverse visual transfer, with fixed PCA and disjoint supervision."""
import argparse, csv, hashlib, itertools, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def unit(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def polar(x):
    u,_,v=np.linalg.svd(x,full_matrices=False)
    return u@v

def cov(x,y):
    return x.T@y/len(x)

def ridge(x,y,reg=.1):
    g=cov(x,x); lam=reg*max(np.trace(g)/len(g),1e-12)
    return np.linalg.solve(g+lam*np.eye(len(g)),cov(x,y))

def bridge(x,y,i,j,pair=None):
    a,b=cov(x,i),cov(y,j); w,v=polar(a),polar(b)
    if pair is not None:
        c=cov(*pair)
        for _ in range(5):
            w=polar(a+.1*c@v); v=polar(b+.1*c.T@w)
    return w,v

def split_bank(order,n):
    if 2*n>len(order): raise ValueError('Insufficient disjoint images')
    a,b=order[:n],order[len(order)//2:len(order)//2+n]
    assert not np.intersect1d(a,b).size
    return a,b

def derange(n,seed):
    order=np.random.default_rng(seed).permutation(n); p=np.empty(n,dtype=int)
    p[order]=np.roll(order,1); assert np.all(p!=np.arange(n)); return p

def hits(x,y):
    s=unit(x)@unit(y).T; k=min(10,len(x),len(y))
    r=np.partition(s,-k,axis=1)[:,-k:].mean(1)
    c=np.partition(s,-k,axis=0)[-k:,:].mean(0)
    s=2*s-r[:,None]-c[None,:]
    rank=np.argsort(-s,axis=1,kind='stable')
    return {f'R@{k}':(rank[:,:k]==np.arange(len(x))[:,None]).any(1) for k in (1,5,10)}

def self_test():
    rng=np.random.default_rng(2); x=unit(rng.normal(size=(100,8))); q=polar(rng.normal(size=(8,8)))
    a,b=split_bank(rng.permutation(100),40)
    w,v=bridge(x[a],(x@q)[b],x[a],x[b]); np.testing.assert_allclose(x@w,x@q@v,atol=1e-8)
    w,v=bridge(x[a],(x@q)[b],x[a],x[b],(x[:10],(x@q)[:10])); np.testing.assert_allclose(x@w,x@q@v,atol=1e-8)
    assert hits(x,x)['R@1'].all() and np.isfinite(ridge(x[a],x[a])).all()
    assert np.all(derange(50,0)!=np.arange(50)); print('Math tests passed',flush=True)

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def save_npz(p,**data):
    t=p.with_suffix('.partial.npz'); np.savez_compressed(t,**data); t.replace(p)

def save_csv(p,rows):
    if not rows: return
    t=p.with_suffix('.partial.csv')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    t.replace(p)

def repo_imports():
    sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'visual_anchor'),str(ROOT/'multilingual_rosetta'),str(ROOT/'xm3600_shared')]

def load_flickr(a):
    from flickr8k_mt_joint.run import validate_sources, bank_captions, encode_image_bank_text
    from prepare_languages import translate, encode
    d,de,lock,_=validate_sources(a.work,a.language_work,max(a.dims))
    with np.load(a.language_work/'fr_features.npz',allow_pickle=False) as f: fr={k:f[k].copy() for k in f.files}
    for k in ('l_pool','l_pair','e_test'):
        if not np.array_equal(fr[k+'_ids'].astype(str),d[k+'_ids'].astype(str)): raise ValueError('French ID mismatch '+k)
    if not np.array_equal(d['l_test_ids'].astype(str),d['e_test_ids'].astype(str)): raise ValueError('Chinese test IDs mismatch')
    sig={k:digest(p) for k,p in [('original',a.work/'features.npz'),('german',a.language_work/'de_features.npz'),('french',a.language_work/'fr_features.npz')]}
    token=hashlib.sha256(json.dumps({k:sig[k] for k in ('original','german')},sort_keys=True).encode()).hexdigest()
    raw={l:{} for l in ('zh','de','fr')}; en=[]; ids=[]; zs=[]; ds=[]
    for key,cache in [('i_bank',ROOT/'flickr8k_mt_joint/data'),('i_bridge',a.cache/'extra1500')]:
        bi,be,bz=bank_captions(a.work,d[key+'_ids']); ids+=bi; en+=be
        z,g=encode_image_bank_text(SimpleNamespace(data_dir=cache,language_work=a.language_work,device=a.device,encode_batch=a.batch),d,lock,bi,be,bz,token)
        zs.append(z); ds.append(g); sig[key+'_caption_cache']=digest(cache/'flickr_mt_visual_bank.npz')
    fp=a.cache/'fr_bank.npz'; fs=hashlib.sha256(json.dumps({'ids':ids,'texts':en,'french':sig['french']},sort_keys=True).encode()).hexdigest()
    if fp.exists():
        with np.load(fp,allow_pickle=False) as f:
            if str(f['signature'])!=fs: raise ValueError('French bank cache mismatch; choose new --cache')
            fb=f['embedding'].copy()
    else:
        tp=a.language_work/'fr/translations.json'; tp.parent.mkdir(parents=True,exist_ok=True)
        fb=encode(translate({'bank':en},'fr',tp,a.device,a.batch),'fr',a.device,a.batch)['bank']; save_npz(fp,signature=np.asarray(fs),embedding=fb)
    sig['fr_bank']=digest(fp)
    for l,src,bk,test in [('zh',d,np.vstack(zs),'l_test'),('de',de,np.vstack(ds),'e_test'),('fr',fr,fb,'e_test')]:
        raw[l]={'pool':src['l_pool'],'pair':src['l_pair'],'test':src[test],'bank':bk}
    return raw,np.vstack((d['i_bank'],d['i_bridge'])),{k:np.asarray(v).astype(str) for k,v in [('bank',ids),('pool',d['l_pool_ids']),('pair',d['l_pair_ids']),('test',d['e_test_ids'])]},sig,len(d['i_bank']),d['i_fit']

def load_external(p):
    with np.load(p,allow_pickle=False) as f:
        ids={k:f[k+'_ids'].astype(str) for k in ('bank','pool','pair','test')}
        raw={l:{k:f[l+'_'+k].copy() for k in ids} for l in ('zh','de','fr','sw') if l+'_pool' in f}
        bank=f['image_bank'].copy()
    return raw,bank,ids,{'external_npz':digest(p)},len(bank),bank

def audit(raw,bank,ids):
    for k,v in ids.items():
        if len(v)!=len(set(v)): raise ValueError('Duplicate IDs '+k)
    for x,y in itertools.combinations(ids.values(),2):
        if set(x)&set(y): raise ValueError('Split overlap')
    for l,r in raw.items():
        for k,v in ids.items():
            if r[k].ndim!=2 or len(r[k])!=len(v) or not np.isfinite(r[k]).all(): raise ValueError('Invalid '+l+' '+k)
    if bank.ndim!=2 or len(bank)!=len(ids['bank']) or not np.isfinite(bank).all(): raise ValueError('Invalid image bank')

def run_job(a,raw,bank,ids,ip,dim,seed,la,lb,count,job):
    from core import PCA
    from reverse_visual_bridge import unpaired
    from missing_modal_ot import refine_ot_path
    half=len(ids['pool'])//2; order=np.random.default_rng(seed+7109).permutation(len(ids['pool'])); ix0,ix1=order[:half],order[half:2*half]
    pa=PCA(dim).fit(raw[la]['pool'][ix0]); pb=PCA(dim).fit(raw[lb]['pool'][ix1]); xu=pa.transform(raw[la]['pool'][ix0]); yu=pb.transform(raw[lb]['pool'][ix1])
    x={k:pa.transform(raw[la][k]) for k in ('test','pair','bank')}; y={k:pb.transform(raw[lb][k]) for k in ('test','pair','bank')}; ib=ip.transform(bank[:count]); ntest=len(ids['test'])
    ix=np.random.default_rng(seed+45711).permutation(count); tx=np.random.default_rng(seed+60703).permutation(len(ids['pair']))
    job.mkdir(parents=True,exist_ok=True); maps=job/'maps'; maps.mkdir(exist_ok=True)
    save_npz(job/'pca.npz',a_mean=pa.mean,a_proj=pa.proj,b_mean=pb.mean,b_proj=pb.proj,image_mean=ip.mean,image_proj=ip.proj,a_pool=ix0,b_pool=ix1,image_order=ix,text_order=tx,**{k+'_ids':v for k,v in ids.items()})
    rows=[]; ci=[]; history=[]
    def ev(name,z,t,n=0,p=0,shared=0,shuffle=-1,proxy=0,weights=None,refs=()):
        meta=dict(dim=dim,seed=seed,language_a=la,language_b=lb,bank_size=count,condition=name,image_pairs_per_language=n,direct_text_pairs=p,shared_image_ids=shared,same_id_proxy_pairs=proxy,shuffle=shuffle)
        h={la+'-'+lb:hits(z,t),lb+'-'+la:hits(t,z)}
        for direction,metrics in h.items():
            rows.append(dict(meta,direction=direction,n=ntest,**{m:float(v.mean()) for m,v in metrics.items()}))
            for label,ref in refs:
                for m,v in metrics.items():
                    diff=v.astype(float)-ref[direction][m].astype(float); rng=np.random.default_rng(seed+991); boot=diff[rng.integers(ntest,size=(a.bootstrap,ntest))].mean(1)*100
                    ci.append(dict(meta,direction=direction,metric=m,baseline=label,delta_pp=float(diff.mean()*100),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
        if weights is not None: save_npz(maps/f'{name}_i{n}_t{p}_p{proxy}_r{shuffle}.npz',**weights)
        return h
    w,mx,my=unpaired(xu,yu,seed,a); un=ev('unpaired_rosetta',unit(x['test']-mx)@w,unit(y['test']-my),weights=dict(W=w,mean_x=mx,mean_y=my))
    direct={}
    for p in a.text_budgets:
        u,v=x['pair'][tx[:p]],y['pair'][tx[:p]]; w=polar(cov(u,v)); direct[p]=ev('text_only',x['test']@w,y['test'],p=p,weights=dict(W=w)); r=ridge(u,v,a.ridge); ev('text_ridge',x['test']@r,y['test'],p=p,weights=dict(W=r),refs=[('text_only',direct[p])])
    for n in a.image_budgets:
        if n>count: continue
        j=ix[:n]; w=polar(cov(x['bank'][j],y['bank'][j])); proxy=ev('same_id_text_only',x['test']@w,y['test'],proxy=n,shared=n,weights=dict(W=w))
        for kind in ('shared','disjoint'):
            if kind=='disjoint' and 2*n>count: continue
            j,k=(ix[:n],ix[:n]) if kind=='shared' else split_bank(ix,n); shared=n if kind=='shared' else 0
            za,db=x['bank'][j],y['bank'][k]; iz,ide=ib[j],ib[k]; wz,wd=bridge(za,db,iz,ide)
            good=ev('visual_'+kind,x['test']@wz,y['test']@wd,n,shared=shared,weights=dict(W_a=wz,W_b=wd),refs=[('unpaired_rosetta',un)]+([('same_id_text_only',proxy)] if shared else []))
            ra,rb=ridge(za,iz,a.ridge),ridge(db,ide,a.ridge); ev('ridge_'+kind,x['test']@ra,y['test']@rb,n,shared=shared,weights=dict(W_a=ra,W_b=rb),refs=[('visual_'+kind,good)])
            def ot(name,wa,wb,p,ref):
                w,h=refine_ot_path(xu,yu,wa@wb.T,seed=seed+881,ot_steps=2,batch=min(192,len(xu),len(yu)),max_drift=.08)
                ev(name,x['test']@w,y['test'],n,p,shared,weights=dict(W=w),refs=[(ref[0],ref[1])]); history.extend(dict(condition=name,image_pairs=n,text_pairs=p,**r) for r in h)
            ot('ot_'+kind,wz,wd,0,('visual_'+kind,good))
            hybrids={}
            for p in a.text_budgets:
                u,v=x['pair'][tx[:p]],y['pair'][tx[:p]]; wa,wb=bridge(za,db,iz,ide,(u,v)); hy=ev('hybrid_'+kind,x['test']@wa,y['test']@wb,n,p,shared,weights=dict(W_a=wa,W_b=wb),refs=[('visual_'+kind,good),('text_only',direct[p])]); hybrids[p]=hy; ot('hybrid_ot_'+kind,wa,wb,p,('hybrid_'+kind,hy))
            for s in range(a.shuffles):
                off=110000 if shared else 210000; zi=iz[derange(n,seed+off+2*s)]; di=ide[derange(n,seed+off+2*s+1)]; wa,wb=bridge(za,db,zi,di)
                ev('wrong_'+kind,x['test']@wa,y['test']@wb,n,shared=shared,shuffle=s,refs=[('visual_'+kind,good)])
                for p in a.text_budgets:
                    wa,wb=bridge(za,db,zi,di,(x['pair'][tx[:p]],y['pair'][tx[:p]])); ev('wrong_hybrid_'+kind,x['test']@wa,y['test']@wb,n,p,shared,shuffle=s,refs=[('hybrid_'+kind,hybrids[p])])
            print(dim,seed,la,lb,count,kind,n,'done',flush=True)
    save_csv(job/'retrieval.csv',rows); save_csv(job/'paired_differences.csv',ci); save_csv(job/'ot_history.csv',history); (job/'COMPLETE').touch()

def collect(out):
    for name in ('retrieval.csv','paired_differences.csv','ot_history.csv'):
        rows=[]
        for p in sorted((out/'jobs').glob('*/'+name)):
            if (p.parent/'COMPLETE').exists():
                with p.open() as f:
                    for r in csv.DictReader(f): rows.append(dict(job=p.parent.name,**r))
        save_csv(out/name,rows)
        if name=='retrieval.csv' and rows:
            fields=('dim','language_a','language_b','bank_size','condition','image_pairs_per_language','direct_text_pairs','same_id_proxy_pairs','direction'); groups={}
            for r in rows: groups.setdefault(tuple(r[k] for k in fields),{}).setdefault(r['seed'],[]).append([float(r[m]) for m in ('R@1','R@5','R@10')])
            summary=[]
            for k,seeds in sorted(groups.items()):
                arr=np.array([np.mean(v,axis=0) for v in seeds.values()]); row=dict(zip(fields,k)); row['n_seeds']=len(arr)
                for i,m in enumerate(('R@1','R@5','R@10')): row[m+'_mean']=float(arr[:,i].mean()); row[m+'_std']=float(arr[:,i].std(ddof=1)) if len(arr)>1 else ''
                summary.append(row)
            save_csv(out/'summary.csv',summary)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--out',type=Path,default=Path('/workspace/reverse_visual_extended_v2')); p.add_argument('--cache',type=Path,default=Path('/workspace/reverse_visual_cache')); p.add_argument('--work',type=Path,default=ROOT/'visual_anchor/real_work_clip_native'); p.add_argument('--language-work',type=Path,default=ROOT/'multilingual_rosetta/work'); p.add_argument('--external',type=Path); p.add_argument('--pairs',nargs='+',default=['zh-de','zh-fr','de-fr']); p.add_argument('--dims',type=int,nargs='+',default=[128,256]); p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4]); p.add_argument('--image-budgets',type=int,nargs='+',default=[50,100,200,400,500,1000,2000]); p.add_argument('--text-budgets',type=int,nargs='+',default=[10,50]); p.add_argument('--shuffles',type=int,default=5); p.add_argument('--bootstrap',type=int,default=250); p.add_argument('--ridge',type=float,default=.1); p.add_argument('--restarts',type=int,default=5); p.add_argument('--iterations',type=int,default=20); p.add_argument('--batch',type=int,default=24); p.add_argument('--device',default='cuda'); a=p.parse_args(); self_test()
    if a.self_test: return
    for key,low in [('dims',1),('seeds',0),('image_budgets',2),('text_budgets',1)]:
        v=getattr(a,key)
        if min(v)<low or len(v)!=len(set(v)): p.error('Invalid '+key)
    if min(a.bootstrap,a.shuffles,a.batch,a.restarts,a.iterations)<1 or not np.isfinite(a.ridge) or a.ridge<=0: p.error('Invalid hyperparameters')
    repo_imports(); from core import PCA; import torch; torch.set_num_threads(1)
    a.cache.mkdir(parents=True,exist_ok=True); raw,bank,ids,prov,old,image_fit=load_external(a.external) if a.external else load_flickr(a); audit(raw,bank,ids)
    pairs=[s.split('-') for s in a.pairs]
    if any(len(v)!=2 or v[0]==v[1] or not set(v)<=set(raw) for v in pairs) or len(set(a.pairs))!=len(a.pairs): p.error('Invalid language pairs')
    if max(a.text_budgets)>len(ids['pair']): p.error('Too many text pairs')
    for dim in a.dims:
        if dim>min(len(ids['pool'])//2-1,len(image_fit)-1,image_fit.shape[1],*[raw[l]['pool'].shape[1] for v in pairs for l in v]): p.error('Dimension exceeds input width or PCA sample rank')
    a.out.mkdir(parents=True,exist_ok=True); cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='self_test'}; cfg.update(provenance=prov,script_sha256=digest(Path(__file__)),fixed_image_pca=True,n_test=len(ids['test']),note='Same-image relevance; shared anchors are indirect bilingual supervision; fixed test exploratory')
    manifest=a.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=cfg: raise ValueError('Output configuration differs; select new --out')
    manifest.write_text(json.dumps(cfg,indent=2)); (a.out/'COMPLETE').unlink(missing_ok=True)
    for dim in a.dims:
        ip=PCA(dim).fit(image_fit)
        for seed in a.seeds:
            for la,lb in pairs:
                for count in sorted(set([old,len(bank)])):
                    job=a.out/'jobs'/f'b{count}_d{dim}_s{seed}_{la}-{lb}'
                    if not (job/'COMPLETE').exists(): run_job(a,raw,bank,ids,ip,dim,seed,la,lb,count,job)
                    collect(a.out)
    (a.out/'COMPLETE').touch(); print('DONE',a.out/'summary.csv',flush=True)
if __name__=='__main__': main()
