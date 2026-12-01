"""Conservative, confidence-filtered entropic OT refinement of an orthogonal map.

No paired labels. Transport is computed from independently sampled train-only
source/target text pools. The reference map W0 is frozen; all updates satisfy
||W-W0||_F/sqrt(dim) <= max_drift (within numerical tolerance).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def unit(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def polar(matrix):
    a,_,bt=np.linalg.svd(matrix,full_matrices=False)
    return a@bt


def normalized_drift(reference, proposal):
    reference=np.asarray(reference,dtype=np.float64)
    proposal=np.asarray(proposal,dtype=np.float64)
    return float(np.linalg.norm(reference-proposal,ord='fro')/np.sqrt(reference.shape[0]))


def constrained_orthogonal_update(reference, proposal, max_drift):
    """Hard trust-region against a FROZEN baseline, preserving orthogonality."""
    a=np.asarray(reference,dtype=np.float64)
    b=np.asarray(proposal,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=a.shape[1]:
        raise ValueError('Both mapping matrices must be square of equal shape')
    if max_drift<0:
        raise ValueError('max_drift must be nonnegative')
    if max_drift==0:
        return a.copy()
    if normalized_drift(a,b)<=max_drift:
        return b.copy()
    # Interpolate the update in matrix space and project to O(d).
    # Repeated halving + binary search enforces an actual Frobenius cap.
    low,high=0.,1.
    best=a.copy()
    for _ in range(35):
        step=(low+high)/2
        candidate=polar((1-step)*a + step*b)
        if normalized_drift(a,candidate)<=max_drift:
            low=step
            best=candidate
        else:
            high=step
    if normalized_drift(a,best)>max_drift+1e-10:
        raise AssertionError('Trust region violation')
    return best


def balanced_sinkhorn_cosine(source_mapped, target, epsilon=.08, steps=60):
    """Log-domain Sinkhorn with uniform marginals on independently sampled texts."""
    if epsilon<=0 or steps<1:
        raise ValueError('epsilon and steps must be positive')
    q,t=unit(source_mapped),unit(target)
    if q.ndim!=2 or t.ndim!=2 or q.shape[1]!=t.shape[1]:
        raise ValueError('OT sources and targets must have equal feature widths')
    n,m=len(q),len(t)
    if n<2 or m<2:
        raise ValueError('OT requires >=2 samples in each distribution')
    logk=(q@t.T)/epsilon
    logu=np.full(n,-np.log(n))
    logv=np.full(m,-np.log(m))
    for _ in range(steps):
        logu=-np.log(n)-logsumexp(logk+logv[None,:],axis=1)
        logv=-np.log(m)-logsumexp(logk+logu[:,None],axis=0)
    plan=np.exp(logk+logu[:,None]+logv[None,:])
    if not np.isfinite(plan).all():
        raise FloatingPointError('Nonfinite Sinkhorn plan')
    return plan


def refine_ot_path(source_pool, target_pool, initial_map, *,
                   seed=0, ot_steps=2, batch=192, epsilon=.08,
                   sinkhorn_steps=60, min_confidence=.02,
                   proximal_weight=.05, max_drift=.08,
                   require_mutual=True):
    """Return frozen-map-anchored refinement and diagnostics.

    Confidence is top transport mass conditional on each query row. Mutual
    pairs are retained where target-to-source maximum returns the same query.
    Only fitting text pools can be supplied. No image or test input is used.
    """
    source,target=unit(source_pool),unit(target_pool)
    init=np.asarray(initial_map,dtype=np.float64)
    n,d=source.shape
    if target.ndim!=2 or target.shape[1]!=d or init.shape!=(d,d):
        raise ValueError('OT pool or map dimensions disagree')
    if min(n,len(target))<batch or batch<8:
        raise ValueError('OT batch must fit both pools and be >=8')
    if (ot_steps<0 or min_confidence<0 or min_confidence>=1
        or proximal_weight<0 or max_drift<0):
        raise ValueError('Invalid OT hyperparameters')
    w=init.copy()
    rng=np.random.default_rng(seed)
    history=[]
    for iteration in range(ot_steps):
        si=rng.choice(n,batch,replace=False)
        ti=rng.choice(len(target),batch,replace=False)
        x,y=source[si],target[ti]
        p=balanced_sinkhorn_cosine(x@w,y,epsilon,steps=sinkhorn_steps)
        j=np.argmax(p,axis=1)
        conf=p[np.arange(len(x)),j]/np.maximum(p.sum(axis=1),1e-12)
        mutual=np.argmax(p,axis=0)[j]==np.arange(len(x))
        mask=(conf>=min_confidence)&(mutual if require_mutual else True)
        n_keep=int(mask.sum())
        if n_keep>=max(8,batch//40):
            ww=np.clip(conf[mask],1e-5,1.)
            cross=x[mask].T@(y[j[mask]]*ww[:,None])/ww.sum()
            candidate=polar(cross+proximal_weight*init)
            # Global, not stepwise, cap: cannot accumulate unbounded drift.
            w=constrained_orthogonal_update(init,candidate,max_drift)
        history.append({'step':iteration,'accepted':n_keep,'sampled':batch,
                        'mean_top_probability':float(np.mean(conf)),
                        'mutual_count':int(mutual.sum()),
                        'drift_from_original':normalized_drift(init,w),
                        'ot_entropy':float(-np.sum(p*np.log(np.maximum(p,1e-300))))})
    if normalized_drift(init,w)>max_drift+1e-9:
        raise AssertionError('OT drift exceeded hard trust-region cap')
    if np.max(np.abs(w.T@w-np.eye(d)))>1e-6:
        raise AssertionError('OT map lost orthogonality')
    return w,history
