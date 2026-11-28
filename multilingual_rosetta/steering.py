"""Training-anchor-only embedding-space steering; no VLM parameters or test pairs fitted.

All input vectors are already in the same projected 128D CLIP target space.
This is NOT decoder activation steering.  The residual correction is bounded
and projected into the tangent plane to avoid changing radial magnitude.
"""
from __future__ import annotations
import numpy as np

STYLES = ('global', 'local', 'local_shuffled')


def unit(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('Expected finite rank-2 embeddings')
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def anchor_residuals(src, tgt):
    """Residuals computed from paired *TRAINING anchors only*."""
    x, y = unit(src), unit(tgt)
    if x.shape != y.shape or not len(x):
        raise ValueError('Anchor source/target must have matching nonempty shape')
    return y-x


def shuffled_target_residuals(src, tgt, seed):
    """Break alignment without changing the target embedding marginal."""
    x, y = unit(src), unit(tgt)
    if x.shape != y.shape or len(x) < 2:
        raise ValueError('Shuffle control requires >=2 matched anchors')
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    if np.array_equal(perm, np.arange(len(y))):
        perm = np.roll(perm, 1)
    return y[perm]-x


def steering_shift(query, src_anchor, residuals, style, temperature=0.10, top_k=5):
    q, a = unit(query), unit(src_anchor)
    r = np.asarray(residuals, dtype=np.float64)
    if q.shape[1] != a.shape[1] or a.shape != r.shape:
        raise ValueError('Source query, training anchors and training residual dimensions mismatch')
    if not np.isfinite(r).all():
        raise ValueError('Nonfinite training residual')
    if style == 'global':
        return np.broadcast_to(r.mean(axis=0, keepdims=True), q.shape).copy()
    if style not in ('local', 'local_shuffled'):
        raise ValueError('Unknown steering style')
    if not temperature > 0 or not 1 <= top_k <= len(a):
        raise ValueError('Invalid top-k or softmax temperature')
    cosine = q @ a.T
    # Deterministic full stable order prevents stochastic tied-neighbor behavior.
    indices = np.argsort(-cosine, axis=1, kind='stable')[:, :top_k]
    scores = np.take_along_axis(cosine, indices, axis=1) / temperature
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum('nk,nkd->nd', weights, r[indices])


def apply_steering(query, src_anchor, residuals, style, alpha, cap=0.20,
                   temperature=0.10, top_k=5, tangent=True):
    """Return unit-normalized, cap-bounded, additive steering on *projected* source.

    `alpha` scales matched-anchor residual vectors directly (not unit-rescaled
    directions). `cap` bounds the absolute perturbation per unit-norm sample.
    No labels, held-out English vectors or test identities may enter this call.
    """
    q = unit(query)
    if not 0 <= alpha or not 0 < cap <= 1:
        raise ValueError('Invalid alpha or cap')
    if alpha == 0:
        return q.copy()
    shift = steering_shift(q, src_anchor, residuals, style, temperature, top_k)
    if tangent:
        shift = shift - (shift * q).sum(axis=1, keepdims=True) * q
    scaled = alpha * shift
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    scaled *= np.minimum(1., cap/np.maximum(norm, 1e-12))
    return unit(q+scaled)