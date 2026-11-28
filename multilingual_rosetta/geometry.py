"""Pure shared-pivot retrieval, split audits, paired comparisons; no GPU imports."""
from __future__ import annotations
import numpy as np

DIRECTIONS=(('L-E','test','english'),('E-L','english','test'),('L-I','image_text','image'),('I-L','image','image_text'))
METHODS=('pairs_only','text_only','joint','joint_caption','joint_noise','rosetta_zero','rosetta_visual_zero')


def unit(x):
    x=np.asarray(x,np.float64)
    if x.ndim!=2:raise ValueError('Require [N,D] matrix')
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def audit_ids(data):
    def ids(key):return set(map(str,data[key+'_ids']))
    if not np.array_equal(data['l_pair_ids'],data['e_pair_ids']):
        raise ValueError('Anchors do not share IDs in identical order')
    if not np.array_equal(data['e_test_ids'],data['i_test_ids']):
        raise ValueError('Test English/image IDs not aligned')
    if not np.array_equal(data['e_bank_ids'],data['i_bank_ids']):
        raise ValueError('Bank English/image IDs not aligned')
    train=ids('l_pair')|ids('l_pool')|ids('e_pool')|ids('i_bank')|ids('e_bank')
    held=ids('e_test')
    if train&held:raise ValueError('Training/test image IDs overlap')
    if (ids('l_pair')|ids('l_pool')) & (ids('e_pool')|ids('i_bank')):
        raise ValueError('Supervised/source images overlap unmatched target pools')
    if ids('e_pool') & ids('e_bank'):
        raise ValueError('English OT pool leaks matching bank captions')
    return True


def pair_hits(query,target,ids_q,ids_t,k=10):
    """CSLS retrieval with exact-ID relevance, comparable candidate banks."""
    query,target=unit(query),unit(target)
    ids_q=np.asarray(ids_q).astype(str);ids_t=np.asarray(ids_t).astype(str)
    if len(ids_q)!=len(query) or len(ids_t)!=len(target):raise ValueError('ID mismatch')
    if not set(ids_q).issubset(set(ids_t)):raise ValueError('Missing query relevance in candidate set')
    sim=query@target.T
    kk=min(k,len(target),len(query))
    r_q=np.partition(sim,-kk,axis=1)[:,-kk:].mean(axis=1)
    r_t=np.partition(sim,-kk,axis=0)[-kk:,:].mean(axis=0)
    csls=2*sim-r_q[:,None]-r_t[None,:]
    rank=np.argsort(-csls,axis=1,kind='stable')
    return {f'R@{cut}':(ids_t[rank[:,:min(cut,len(target))]]==ids_q[:,None]).any(axis=1)
            for cut in (1,5,10)}


def compare_hits(a,b,seed=42,repeats=2000):
    a=np.asarray(a,bool);b=np.asarray(b,bool)
    if a.shape!=b.shape or a.ndim!=1:raise ValueError('Paired hits require identical queries')
    diff=a.astype(int)-b.astype(int)
    rng=np.random.default_rng(seed)
    boots=np.array([diff[rng.integers(len(diff),size=len(diff))].mean() for _ in range(repeats)])
    return {'delta_pp':float(100*diff.mean()),'ci95_pp':(100*np.quantile(boots,[.025,.975])).tolist(),
            'repairs':int((a&~b).sum()),'harms':int((~a&b).sum())}


def pair_indices(n,budget,seed):
    if budget<0 or budget>n:raise ValueError('Invalid budget')
    return np.random.default_rng(seed).choice(n,budget,replace=False) if budget else np.empty(0,dtype=int)


def method_setup(method,visual,text_bank,seed):
    """Fixed controls; visual/text banks already in shared English CLIP PCA."""
    if method not in METHODS:raise ValueError(method)
    if method=='pairs_only':return 'supervised',0.,0.,None
    if method=='text_only':return 'supervised',1.,0.,None
    if method=='joint':return 'supervised',1.,1.,visual
    if method=='joint_caption':return 'supervised',1.,1.,text_bank
    if method=='joint_noise':
        rng=np.random.default_rng(seed+99183)
        noise=rng.standard_normal(visual.shape)*np.maximum(visual.std(0),1e-3)+visual.mean(0)
        return 'supervised',1.,1.,unit(noise)
    if method=='rosetta_zero':return 'rosetta',1.,0.,None
    if method=='rosetta_visual_zero':return 'rosetta',1.,.25,visual
    raise AssertionError(method)