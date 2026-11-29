"""Confidence-aware visual Rosetta refinements, operating on TRAIN pools only.

The X/Y/Z pools are intentionally unpaired by *image identity*: recovered
correspondences are semantic pseudo-matches, never claimed ground-truth pairs.
All matrices are L2-normalized and represented as row vectors. No labels from
validation or test enter either update. CPU/Numpy/SciPy-only refinement.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


def unit(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError('Expected finite 2D features')
    return a / np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)


def polar(m):
    u,_,vt=np.linalg.svd(m,full_matrices=False)
    return u@vt


def _matched_confidence(sim,rows,cols,temperature):
    """Row/col runner-up margins; nonmutual Hungarian assignments get zero."""
    if sim.shape[0]<2 or sim.shape[1]<2:raise ValueError('Need >=2 candidates per pool')
    matched=sim[rows,cols]
    others_row=sim[rows].copy()
    others_row[np.arange(len(rows)),cols]=-np.inf
    others_col=sim[:,cols].copy()
    others_col[rows,np.arange(len(rows))]=-np.inf
    margin=np.minimum(matched-others_row.max(axis=1),matched-others_col.max(axis=0))
    keep=margin>0
    weights=np.zeros_like(margin)
    weights[keep]=margin[keep]/(temperature+margin[keep])
    return margin,weights


def weighted_pairs(x,y,w,*,keep_fraction=.5,temperature=.025,match='hungarian'):
    """Return x/y pseudo-pairs with confidence weights in (0,1].

    `hungarian`: one-to-one optimal matching in a sampled minibatch.
    `mutual`: mutual nearest neighbors over full train-only pools.
    In both cases a match must be a mutual nearest neighbor and have a
    positive row *and* column runner-up margin. Selection uses only embeddings.
    """
    if not 0<keep_fraction<=1 or temperature<=0:raise ValueError('Bad confidence parameters')
    x=unit(x);y=unit(y)
    if x.shape[1]!=y.shape[1] or w.shape!=(x.shape[1],y.shape[1]):
        raise ValueError('Embedding dimensions mismatch')
    sim=(x@w)@y.T
    if match=='hungarian':
        rows,cols=linear_sum_assignment(-sim)
    elif match=='mutual':
        best_y=sim.argmax(axis=1)
        best_x=sim.argmax(axis=0)
        rows=np.flatnonzero(best_x[best_y]==np.arange(len(x)))
        cols=best_y[rows]
    else:raise ValueError('Bad match type')
    if not len(rows):return x[:0],y[:0],np.empty(0),{'matches':0,'mutual':0,'mean_margin':0.}
    margin,weight=_matched_confidence(sim,rows,cols,temperature)
    positive=np.flatnonzero(weight>0)
    if not len(positive):return x[:0],y[:0],np.empty(0),{'matches':len(rows),'mutual':0,'mean_margin':0.}
    n=max(1,int(np.ceil(len(positive)*keep_fraction)))
    order=positive[np.argsort(-margin[positive],kind='stable')[:n]]
    order=np.sort(order)
    return x[rows[order]],y[cols[order]],weight[order],{
        'matches':int(len(rows)),'mutual':int(len(positive)),
        'selected':int(len(order)),'mean_margin':float(margin[order].mean()),
        'mean_weight':float(weight[order].mean())}


def cov_from_pairs(x,y,weights,normalizer):
    """Keep confidence/coverage meaningful: scale by pool sample count.

    Unlike dividing by sum(weights), sparse one-off pseudo-matches cannot
    dominate the supervised anchor term just by having high cosine.
    """
    if normalizer<=0:raise ValueError('Bad normalizer')
    if len(x)==0:return np.zeros((x.shape[1],y.shape[1]))
    if len(weights)!=len(x):raise ValueError('Weights/pairs mismatch')
    return x.T@(weights[:,None]*y)/float(normalizer)


def bounded_orthogonal_update(old, candidate, max_w_change=None):
    """Project a damped update back onto O(d) with a HARD Frobenius step cap.

    max_w_change=None: exact historical Procrustes step, useful as a control.
    For a smaller step, interpolate old/candidate and take polar; if its
    Frobenius distance still exceeds the cap, halve the interpolation weight.
    This preserves orthogonality and never changes any training or test labels.
    """
    a=np.asarray(old,dtype=np.float64)
    b=np.asarray(candidate,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=a.shape[1]:
        raise ValueError('Orthogonal update requires matching square maps')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite orthogonal update')
    if max_w_change is None:
        return b.copy()
    if not np.isfinite(max_w_change) or max_w_change<=0:
        raise ValueError('max_w_change must be finite and positive, or None')
    distance=float(np.linalg.norm(b-a))
    if distance<=max_w_change:
        return b.copy()
    interpolation=min(1.,float(max_w_change)/distance)
    for _ in range(24):
        new=polar((1.-interpolation)*a+interpolation*b)
        if np.linalg.norm(new-a)<=max_w_change*(1.+1e-10):
            return new
        interpolation*=.5
    # For an extremely small cap or an ill-conditioned antipodal midpoint.
    return a.copy()


@dataclass
class RefinementResult:
    W:np.ndarray
    history:list


def refine_confidence(x_pool,y_pool,z_pool,anchors_x,anchors_y,w0,*,
                      seed=0,iterations=10,batch=256,lambda_y=1.,lambda_z=1.,
                      keep_fraction=.5,temperature=.025,confidence=True,max_w_change=None):
    """Weighted minibatch Hungarian pseudo-matching + anchor Procrustes.

    Samples Y and Z from independent deterministic RNG streams, so the same
    source minibatch is matched to two target modalities. Anchors never change.
    Means are supplied by the original Rosetta checkpoint outside this code.
    """
    if min(iterations,batch)<2 or lambda_y<0 or lambda_z<0:
        raise ValueError('Bad iteration, batch or lambda')
    if (lambda_y==0 and lambda_z==0) or len(anchors_x)==0:
        raise ValueError('Need anchor term and nonzero matching objective')
    x_pool,y_pool=unit(x_pool),unit(y_pool)
    z_pool=None if z_pool is None else unit(z_pool)
    anchors_x,anchors_y=unit(anchors_x),unit(anchors_y)
    if z_pool is None and lambda_z>0:raise ValueError('Missing visual/caption target')
    if len(x_pool)<2 or len(y_pool)<2 or (z_pool is not None and len(z_pool)<2):
        raise ValueError('Too-small pool')
    w=np.asarray(w0,dtype=np.float64).copy()
    if w.shape!=(x_pool.shape[1],y_pool.shape[1]):raise ValueError('Map shape')
    anchor_cov=anchors_x.T@anchors_y/len(anchors_x)
    rng=np.random.default_rng(seed+283)
    z_rng=np.random.default_rng(seed+1000283)
    history=[]
    for step in range(iterations):
        nx=min(batch,len(x_pool));xs=x_pool[rng.choice(len(x_pool),nx,replace=False)]
        cov=anchor_cov.copy();info={'step':step+1}
        for name,pool,weight,random in (('text',y_pool,lambda_y,rng),('visual',z_pool,lambda_z,z_rng)):
            if weight<=0 or pool is None:continue
            ys=pool[random.choice(len(pool),min(batch,len(pool)),replace=False)]
            if confidence:
                ax,ay,ww,log=weighted_pairs(xs,ys,w,keep_fraction=keep_fraction,temperature=temperature)
            else:
                # Equal number of additional steps, SAME random draws, no confidence threshold.
                sim=(xs@w)@ys.T
                rows,cols=linear_sum_assignment(-sim)
                ax,ay,ww=xs[rows],ys[cols],np.ones(len(rows),dtype=np.float64)
                log={'matches':len(rows),'selected':len(rows),'mean_weight':1.}
            cov+=weight*cov_from_pairs(ax,ay,ww,min(len(xs),len(ys)))
            for k,v in log.items():info[name+'_'+k]=v
        candidate=polar(cov)
        info['candidate_w_change_fro']=float(np.linalg.norm(candidate-w))
        w_next=bounded_orthogonal_update(w,candidate,max_w_change)
        info['w_change_fro']=float(np.linalg.norm(w_next-w))
        info['step_capped']=bool(max_w_change is not None and
                                 info['candidate_w_change_fro']>max_w_change)
        w=w_next
        history.append(info)
    return RefinementResult(w,history)


def refine_self_learning(x_pool,y_pool,z_pool,anchors_x,anchors_y,w0,*,
                         iterations=3,lambda_y=1.,lambda_z=1.,keep_fraction=.35,
                         temperature=.025,max_pseudo=200,pseudo_strength=1.,max_w_change=None):
    """Refresh train-only mutual-nearest-neighbor pseudo-dictionaries each round.

    Each target pool has a separate MNN dictionary. No pseudo-matched rows
    are asserted to be true paired images. Their contribution is bounded
    relative to the supervised anchors by coverage and pseudo_strength.
    """
    if iterations<1 or max_pseudo<1 or pseudo_strength<=0:raise ValueError('Bad self-learning settings')
    x_pool,y_pool=unit(x_pool),unit(y_pool)
    z_pool=None if z_pool is None else unit(z_pool)
    ax,ay=unit(anchors_x),unit(anchors_y)
    w=np.asarray(w0,dtype=np.float64).copy()
    anchor_cov=ax.T@ay/len(ax)
    history=[]
    for step in range(iterations):
        cov=anchor_cov.copy();info={'round':step+1}
        for name,pool,lam in (('text',y_pool,lambda_y),('visual',z_pool,lambda_z)):
            if pool is None or lam==0:continue
            xx,yy,weight,log=weighted_pairs(x_pool,pool,w,keep_fraction=keep_fraction,
                                              temperature=temperature,match='mutual')
            if len(weight)>max_pseudo:
                keep=np.argsort(-weight,kind='stable')[:max_pseudo]
                xx,yy,weight=xx[keep],yy[keep],weight[keep]
            cov+=lam*pseudo_strength*cov_from_pairs(xx,yy,weight,min(len(x_pool),len(pool)))
            for k,v in log.items():info[name+'_'+k]=v
            info[name+'_used']=len(weight)
        candidate=polar(cov)
        info['candidate_w_change_fro']=float(np.linalg.norm(candidate-w))
        nxt=bounded_orthogonal_update(w,candidate,max_w_change)
        info['w_change_fro']=float(np.linalg.norm(nxt-w))
        info['step_capped']=bool(max_w_change is not None and
                                 info['candidate_w_change_fro']>max_w_change)
        w=nxt
        history.append(info)
    return RefinementResult(w,history)