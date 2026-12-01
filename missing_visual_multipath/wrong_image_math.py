"""Deterministic no-fixed-point corruption of training image correspondences."""
import hashlib
import numpy as np


def image_derangement(selected_ids, seed, repeat):
    """Keep the image set; give every selected text an incorrect image ID."""
    ids=np.asarray(selected_ids)
    n=len(ids)
    if n<2 or len(np.unique(ids))!=n:
        raise ValueError("Expected at least two distinct selected image IDs")
    if seed<0 or repeat<0:
        raise ValueError("Seed and repeat must be >=0")
    rng=np.random.default_rng(seed+803001+n*1009+repeat*10007)
    cycle=rng.permutation(n)
    p=np.empty(n,dtype=np.int64)
    p[cycle]=np.roll(cycle,1)
    if np.any(p==np.arange(n)) or len(np.unique(p))!=n:
        raise AssertionError("Permutation has a fixed point or repeated image")
    return p


def corruption_audit(selected_ids, permutation, seed, repeat):
    ids=np.asarray(selected_ids)
    p=np.asarray(permutation)
    if len(p)!=len(ids) or sorted(p.tolist())!=list(range(len(ids))):
        raise ValueError("Invalid image permutation")
    return {
        "seed":seed,"shuffle_id":repeat,"image_pairs":len(ids),
        "unchanged_correct_pairs":int(np.sum(p==np.arange(len(ids)))),
        "same_training_image_set":bool(set(ids.tolist())==set(ids[p].tolist())),
        "unique_images_before":len(np.unique(ids)),
        "unique_images_after":len(np.unique(ids[p])),
        "permutation_sha256":hashlib.sha256(p.astype(np.int64).tobytes()).hexdigest(),
    }
