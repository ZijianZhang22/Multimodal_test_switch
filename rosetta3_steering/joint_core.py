"""CPU-only deterministic gate and paired-analysis utilities for Rosetta3 + steering.

CLIP Rosetta and VLM activation spaces are intentionally never mixed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ARMS = (
    'baseline', 'steering_only', 'text_retrieval', 'visual_retrieval',
    'random_retrieval', 'text_retrieval_steering',
    'visual_retrieval_steering', 'random_retrieval_steering',
)
GATED_ARMS = ('text_dynamic_steering', 'visual_dynamic_steering')


def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def digest_object(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def unit(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def confidence_features(q,bank,image,k=2):
    """Source q and visual image vectors must be in saved Rosetta/CLIP target basis.

    Returns top1 caption similarity, top1-top2 margin and same-query image cosine.
    No gold text, answer or label is used.
    """
    q,bank,image=unit(q),unit(bank),unit(image)
    if q.ndim!=2 or bank.ndim!=2 or image.shape!=q.shape or len(bank)<2:
        raise ValueError('Expected q [N,D], image [N,D], bank [M>=2,D]')
    if q.shape[1]!=bank.shape[1] or not np.isfinite(q).all() or not np.isfinite(bank).all() or not np.isfinite(image).all():
        raise ValueError('Invalid feature dimensions or non-finite embeddings')
    sims=q@bank.T
    ids=np.argsort(-sims,axis=1,kind='stable')[:,:max(2,k)]
    top=np.take_along_axis(sims,ids,axis=1)
    feat=np.column_stack((top[:,0],top[:,0]-top[:,1],np.sum(q*image,axis=1)))
    return ids[:,:k],top[:,:k],feat


def steer_operator(vector,alpha,max_relative_norm=0.15):
    """Return PaliGemma decoder-hook callable, norm-capped and dtype safe.

    Direction is trained in *that PaliGemma decoder layer*, not CLIP's 128-D space.
    alpha expresses desired perturbation as a fraction of the current hidden norm.
    """
    import torch
    vec=torch.as_tensor(vector,dtype=torch.float32,device='cuda')
    vec=torch.nn.functional.normalize(vec,dim=-1)
    if vec.ndim!=1 or not 0<=alpha<=max_relative_norm or max_relative_norm<=0:
        raise ValueError('Invalid vector, strength or norm cap')
    if not torch.isfinite(vec).all() or vec.norm()<0.99:
        raise ValueError('Non-finite or empty steering vector')
    def op(hidden,image_mean):
        h=hidden.float()
        delta=vec.to(h.device)*h.norm().clamp_min(1e-9)*alpha
        delta=delta*min(1.,float(max_relative_norm*h.norm().item()/delta.norm().clamp_min(1e-9).item()))
        return (h+delta).to(hidden.dtype)
    return op


def _candidate_masks(train_features):
    """Deliberately small family: all-off, all-on, and single-feature thresholds."""
    f=np.asarray(train_features,dtype=np.float64)
    if f.ndim!=2 or f.shape[1]!=3 or not np.isfinite(f).all():
        raise ValueError('Expected finite N x 3 gate features')
    yield {'feature':'off'},np.zeros(len(f),dtype=bool)
    yield {'feature':'on'},np.ones(len(f),dtype=bool)
    for j,key in enumerate(('caption_top1','caption_margin','image_cosine')):
        for quantile in (0.2,0.4,0.6,0.8):
            threshold=float(np.quantile(f[:,j],quantile))
            for sign in ('ge','le'):
                mask=f[:,j]>=threshold if sign=='ge' else f[:,j]<=threshold
                yield {'feature':key,'threshold':threshold,'sign':sign,'quantile':quantile},mask


def train_gate(features,base_correct,steer_correct):
    """Fit 1D binary confidence gate on MMBench tune only, without VLM backprop.

    Penalize steering selection on ties so no-op wins if no evidence of benefit.
    Never inspect test labels or predictions while training this selector.
    """
    b=np.asarray(base_correct,dtype=np.int64)
    s=np.asarray(steer_correct,dtype=np.int64)
    f=np.asarray(features,dtype=np.float64)
    if b.shape!=s.shape or len(b)!=len(f) or len(b)<2 or not set(b).issubset({0,1}) or not set(s).issubset({0,1}):
        raise ValueError('Invalid training labels/feature count')
    opts=[]
    for spec,mask in _candidate_masks(f):
        score=float(np.mean(np.where(mask,s,b)))
        # Primary objective correct answers; tie-break fewer interventions.
        opts.append((score,-float(mask.mean()),spec))
    choice=max(opts,key=lambda x:(x[0],x[1]))
    selected=choice[2]
    return {**selected, 'tune_accuracy':choice[0], 'tune_fraction_steered':-choice[1],
            'tune_n':int(len(b)), 'baseline_accuracy':float(b.mean()),
            'steering_only_accuracy':float(s.mean())}


def gate_mask(features,gate):
    f=np.asarray(features,dtype=np.float64)
    if f.ndim!=2 or f.shape[1]!=3 or not np.isfinite(f).all():
        raise ValueError('Expected N x 3 finite features')
    key=gate['feature']
    if key=='off':return np.zeros(len(f),dtype=bool)
    if key=='on':return np.ones(len(f),dtype=bool)
    mapping={'caption_top1':0,'caption_margin':1,'image_cosine':2}
    if key not in mapping or gate.get('sign') not in ('ge','le'):
        raise ValueError('Invalid gate specification')
    col=f[:,mapping[key]]
    return col>=gate['threshold'] if gate['sign']=='ge' else col<=gate['threshold']


def paired_stats(rows,baseline,compared,repeats=1500,seed=42):
    b=np.asarray([int(baseline[r['id']]['correct']) for r in rows]);c=np.asarray([int(compared[r['id']]['correct']) for r in rows])
    groups={}
    for i,row in enumerate(rows):groups.setdefault(row['image_pixel_sha256'],[]).append(i)
    clusters=list(groups.values());rng=np.random.default_rng(seed)
    obs=100*float(np.mean(c-b))
    boots=[]
    for _ in range(repeats):
        ids=[i for j in rng.integers(len(clusters),size=len(clusters)) for i in clusters[int(j)]]
        boots.append(100*float(np.mean((c-b)[ids])))
    return {'n':len(rows),'unique_images':len(clusters),'delta_pp':obs,
            'ci95_low_pp':float(np.quantile(boots,.025)), 'ci95_high_pp':float(np.quantile(boots,.975)),
            'repairs':int(((c==1)&(b==0)).sum()),'harms':int(((c==0)&(b==1)).sum())}


def combine_gated(rows,base,steer,mask,arm):
    """Exact prediction-level equivalent of deterministic binary-gated generation.

    Both candidate completions must already be generated with identical prompt,
    frozen VLM, decoding and steering layer/alpha. A 0/1 gate merely selects one.
    """
    if len(rows)!=len(mask):raise ValueError('Mask length disagrees with rows')
    result={}
    for row,on in zip(rows,mask):
        rid=row['id'];chosen=steer[rid] if on else base[rid]
        if (base[rid]['prompt_sha256']!=steer[rid]['prompt_sha256'] or
            base[rid]['image_pixel_sha256']!=steer[rid]['image_pixel_sha256']):
            raise ValueError('Cannot combine predictions from different questions/prompts')
        result[rid]={**chosen,'arm':arm,'gated_steering':int(on),
                     'parent_arm':'steering_only' if on else 'baseline'}
    return result