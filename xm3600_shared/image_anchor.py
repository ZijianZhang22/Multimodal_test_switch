#!/usr/bin/env python3
"""Image-ID-supervised cross-language alignment using existing XM3600 Rosetta maps.

Training: independent ZH->EN and DE->EN text-anchor maps already fitted by
xm3600_shared/run.py.  An extra *train-only* bank of shared image IDs supplies
language->image correspondences. No direct ZH<->DE text loss is used.

One orthogonal Procrustes update per language solves exactly:
    max_{W.T W=I} Tr(W.T [prior*W_base + X.T@I/n])
for paired, normalized source X and CLIP-image I. For the negative control,
image IDs are deranged separately for Chinese and German. There is no test
feedback in fitting, and encoders/PCA remain frozen.

IMPORTANT: Shared image IDs *are* indirect ZH-DE supervision. Do not label
this experiment zero-indirect-supervision or unpaired visual OT.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'visual_anchor'))
sys.path.insert(0, str(ROOT / 'multilingual_rosetta'))
import core as rosetta_core
from geometry import unit, pair_hits, compare_hits
# Import the sibling XM3600 base script by explicit path: the repository also
# contains multilingual_rosetta/run.py and visual_anchor/run.py.
import importlib.util
_spec = importlib.util.spec_from_file_location("xm3600_base_run", HERE / "run.py")
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load xm3600_shared/run.py")
xm_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xm_run)


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def polar(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    return u @ vt


def derangement(n: int, seed: int) -> np.ndarray:
    """Uniform random cycle, every position mapped to a different index."""
    if n < 2:
        raise ValueError('Derangement needs >=2 images')
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    p = np.empty(n, dtype=int)
    p[order] = np.roll(order, 1)
    assert np.all(p != np.arange(n))
    return p


def chosen_image_indices(n: int, seed: int, budget: int) -> np.ndarray:
    if budget < 1 or budget > n:
        raise ValueError(f'Image pair budget {budget} outside [1,{n}]')
    # Nested prefixes across increasing budgets for the same seed.
    return np.random.default_rng(seed + 45711).permutation(n)[:budget]


def align_image_pairs(ckpt: dict, source: np.ndarray, image_targets: np.ndarray,
                      prior: float) -> tuple[dict, float, float]:
    """Frozen-base orthogonal update; all inputs are strictly TRAIN features.

    `source` is train-fitted source-PCA normalized (before model mean_x).
    `image_targets` is common-CLIP-PCA normalized and train image-bank-centered.
    """
    w0 = np.asarray(ckpt['W'], dtype=np.float64)
    if w0.ndim != 2 or w0.shape[0] != w0.shape[1]:
        raise ValueError('Base W must be square')
    if not np.allclose(w0.T @ w0, np.eye(w0.shape[0]), atol=.03):
        raise ValueError('Rosetta W is not approximately orthogonal')
    if not np.isfinite(prior) or prior < 0:
        raise ValueError('prior must be finite and >= 0; zero disables the frozen-map anchor')
    x = unit(source - ckpt['mean_x'])
    y = unit(image_targets)
    if x.shape != y.shape or len(x) < 1:
        raise ValueError('Paired image/text embeddings must share [N,D] shape')
    m = prior * w0 + x.T @ y / len(x)
    w = polar(m)
    before = float(np.mean(np.sum((x @ w0) * y, axis=1)))
    after = float(np.mean(np.sum((x @ w) * y, axis=1)))
    return {**ckpt, 'W': w}, before, after



def jointly_refine_two_maps(
    zh_ckpt: dict, de_ckpt: dict,
    zh_source: np.ndarray, de_source: np.ndarray,
    zh_image_targets: np.ndarray, de_image_targets: np.ndarray,
    *, prior: float, cross_weight: float, iterations: int,
    cross_permutation: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Alternating orthogonal Procrustes for two shared-CLIP pivot matrices.

    Same-image paired Chinese/German descriptions give INDIRECT cross-language
    supervision, so this method is not fully unpaired. In the shuffled negative
    control, shuffle both language-image IDs and cross-language rows.
    """
    if (not np.isfinite(prior) or prior < 0 or
            not np.isfinite(cross_weight) or cross_weight < 0 or iterations < 1):
        raise ValueError('prior >= 0, cross_weight >= 0, iterations >= 1 required')
    xz = unit(zh_source - zh_ckpt['mean_x'])
    xd = unit(de_source - de_ckpt['mean_x'])
    iz = unit(zh_image_targets)
    id_ = unit(de_image_targets)
    if not (xz.shape == xd.shape == iz.shape == id_.shape):
        raise ValueError('Image/text matched supervision requires identical N,D')
    n, d = xz.shape
    if cross_permutation is not None:
        if sorted(np.asarray(cross_permutation).tolist()) != list(range(n)):
            raise ValueError('Cross permutation is not a complete permutation')
        xd_cross = xd[cross_permutation]
    else:
        xd_cross = xd
    wz0 = np.asarray(zh_ckpt['W'], dtype=np.float64)
    wd0 = np.asarray(de_ckpt['W'], dtype=np.float64)
    if wz0.shape != (d, d) or wd0.shape != (d, d):
        raise ValueError('Map dimensionality mismatch')
    az = prior * wz0 + xz.T @ iz / n
    ad = prior * wd0 + xd.T @ id_ / n
    c = xz.T @ xd_cross / n
    wz, wd = wz0.copy(), wd0.copy()
    for _ in range(iterations):
        wz = polar(az + cross_weight * c @ wd)
        wd = polar(ad + cross_weight * c.T @ wz)
    return ({**zh_ckpt, 'W': wz}, {**de_ckpt, 'W': wd})


def composition_error(zh_source: np.ndarray, de_source: np.ndarray,
                      zh_map: dict, de_map: dict) -> float:
    """Numerically verify composed Wzh @ Wde.T equals direct cosine scores."""
    xz = unit(zh_source - zh_map['mean_x'])
    xd = unit(de_source - de_map['mean_x'])
    # Map checkpoints can store W as float32. If Wzh @ Wde.T is
    # multiplied in float32, roundoff (~1e-7 at d=128) can falsely trigger
    # the algebraic equality assertion even though composition is correct.
    # Evaluate both routes in float64 so this audit tests composition rather
    # than mixed-precision accumulation error.
    wz = np.asarray(zh_map['W'], dtype=np.float64)
    wd = np.asarray(de_map['W'], dtype=np.float64)
    a, b = xz @ wz, xd @ wd
    direct = unit(a) @ unit(b).T
    composed = xz @ (wz @ wd.T) @ xd.T
    composed /= np.maximum(np.linalg.norm(a,axis=1)[:,None] *
                           np.linalg.norm(b,axis=1)[None,:], 1e-12)
    return float(np.max(np.abs(direct-composed)))


def project(z: np.ndarray, ckpt: dict) -> np.ndarray:
    return unit(unit(z - ckpt['mean_x']) @ ckpt['W'])


def load_inputs(args):
    base = args.base_out
    protocol_file = base / 'protocol.json'
    manifest_file = base / 'split_manifest.json'
    if not protocol_file.is_file() or not manifest_file.is_file():
        raise FileNotFoundError('Run xm3600_shared/run_oneclick.sh first to fit base maps and produce protocol')
    protocol = json.loads(protocol_file.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    if protocol.get('split_seed') != args.split_seed or protocol.get('dim') != args.dim:
        raise ValueError('Split seed/dimension differs from base mapping protocol')
    if protocol.get('chinese_pairs') != 50:
        raise ValueError('This experiment fixes Chinese text paired anchors at 50')
    if not set(args.methods).issubset(set(protocol.get('methods', []))):
        raise ValueError('Method missing in base map protocol')
    if not set(args.budgets).issubset(set(protocol.get('german_budgets', []))):
        raise ValueError('German budget not included in base map protocol')
    if not set(args.seeds).issubset(set(protocol.get('seeds', []))):
        raise ValueError('Seed missing in base map protocol')
    if args.eval_split not in ('val','test'):
        raise ValueError('Refusing to evaluate the training set')

    archive = args.data_dir / 'captions.zip'
    ids, captions = xm_run.read_captions(archive)
    split = xm_run.fixed_split(ids, args.split_seed)
    for k, v in split.items():
        if manifest.get(k) != ids[v].tolist():
            raise ValueError(f'Split manifest image IDs mismatched: {k}')
    train_set = set(map(str, ids[split['train']]))
    eval_set = set(map(str, ids[split[args.eval_split]]))
    anchor_set = set(map(str, ids[split['visual_bank']]))
    if train_set & eval_set or anchor_set & eval_set:
        raise ValueError('Train/test image leakage')
    if anchor_set & (set(map(str,ids[split['zh_anchors']])) | set(map(str,ids[split['de_anchors']]))):
        raise ValueError('Paired visual-bank images overlap supervised text anchor IDs')

    # Frozen original embeddings prepared and cached by xm3600_shared/run.py.
    raw = {}
    for l in ('zh','de','en'):
        p = args.data_dir / f'text_{l}.npz'
        if not p.is_file():
            raise FileNotFoundError(p)
        with np.load(p,allow_pickle=False) as z:
            raw[l] = z['embedding'].copy()
            stored = json.loads(str(z['signature']))
        expected = {
            'archive':protocol['caption_archive_sha256'],
            'encoder':protocol['models'][l],
            'rev':protocol['revisions'][l],
            'pooling':('CLIP projected text' if l == 'en' else
                       'SentenceTransformer' if l == 'zh' else 'masked_mean')
        }
        if stored != expected:
            raise ValueError(f'{l}: cached embeddings come from a different dataset/model revision')
        if len(raw[l]) != len(ids):
            raise ValueError('Cached text rows differ from XM3600 image IDs')
    p = args.data_dir / f'images_{args.eval_split}.npz'
    if not p.is_file():
        raise FileNotFoundError(f'Missing image cache {p}; run baseline for this eval split first')
    with np.load(p,allow_pickle=False) as z:
        image_raw = z['embedding'].copy()
        actual_sig = json.loads(str(z['signature']))
    expected_ids = ids[np.concatenate([split['visual_bank'],split[args.eval_split]])].tolist()
    expected_image_sig = {
        'images_sha':protocol['images_archive_sha256'],
        'ids':expected_ids,
        'encoder':protocol['models']['en'],
        'rev':protocol['revisions']['en'],
        'pooling':'CLIP projected vision'
    }
    if actual_sig != expected_image_sig:
        raise ValueError('Image features have wrong IDs, archive hash or CLIP revision')
    if len(image_raw) != len(expected_ids):
        raise ValueError('Image feature cache length mismatch')
    count = len(split['visual_bank'])
    train_images = image_raw[:count]
    eval_images = image_raw[count:]

    # Reconstruct *exactly* the PCA used in the baseline script.
    en_pca, image_pca = rosetta_core.PCA.fit_shared(
        args.dim, [raw['en'][split['train']], train_images], 0)
    source_pcas = {l:rosetta_core.PCA(args.dim,0).fit(raw[l][split['train']])
                   for l in ('zh','de')}
    image_mean = image_pca.transform(train_images).mean(axis=0,keepdims=True)
    bank_images = unit(image_pca.transform(train_images) - image_mean)
    eval_image = unit(image_pca.transform(eval_images) - image_mean)
    return protocol, split, ids, captions, raw, source_pcas, en_pca, bank_images, eval_image


def load_map(base_dir:Path, language:str, method:str, budget:int, seed:int, dim:int,
             protocol:dict):
    p = base_dir / 'maps' / f'{language}_{method}_b{budget}_s{seed}.npz'
    if not p.is_file():
        raise FileNotFoundError('Missing base checkpoint ' + str(p))
    with np.load(p,allow_pickle=False) as z:
        ckpt = {k:z[k].copy() for k in ('W','mean_x','mean_y')}
        stored = json.loads(str(z['settings']))
        stored_indices = z['anchor_indices'].copy()
    if stored != protocol:
        raise ValueError('Map was fitted using a different XM3600 protocol: ' + str(p))
    if len(stored_indices) != budget or len(np.unique(stored_indices)) != budget:
        raise ValueError('Map anchor indices do not match its stated budget: ' + str(p))
    if ckpt['W'].shape != (dim,dim):
        raise ValueError('Map dimension mismatch')
    return ckpt


def metrics(x, y, ids):
    h = pair_hits(x,y,ids,ids)
    return h, {key:float(value.mean()) for key,value in h.items()}


def run(args):
    (protocol,split,ids,captions,raw,src_pca,en_pca,bank_images,
     eval_images) = load_inputs(args)
    pos = split[args.eval_split]
    eval_ids = ids[pos].astype(str)
    text_eval = {l:src_pca[l].transform(raw[l][pos]) for l in ('zh','de')}
    bank_text = {l:src_pca[l].transform(raw[l][split['visual_bank']]) for l in ('zh','de')}
    en_eval = en_pca.transform(raw['en'][pos])
    # Both map-specific target offsets refer to the same CLIP PCA axes;
    # optionally recover both to a single train-only English origin.
    global_en_center = en_pca.transform(raw['en'][split['train']]).mean(axis=0,keepdims=True)
    export = args.out
    export.mkdir(parents=True,exist_ok=True)
    settings = {
        'method':'image_anchored_polar_v1',
        'base_protocol_sha256':hashlib.sha256((args.base_out/'protocol.json').read_bytes()).hexdigest(),
        'split_seed':args.split_seed, 'split':args.eval_split,
        'methods':args.methods, 'german_pair_budgets':args.budgets,
        'image_pairs':args.image_pairs, 'seeds':args.seeds,
        'prior':args.prior, 'pivot_frame':args.pivot_frame,
        'joint_cross_weight':args.joint_cross_weight,
        'joint_iterations':args.joint_iterations,
        'image_ID_supervision':'ZH and DE captions from the SAME bank image IDs -> shared image vector',
        'negative_control':'Independent derangements of bank image IDs for each language',
        'test_in_fit':False,
        'data_note':'XM3600 same-image semantic captions are not necessarily literal translations'
    }
    config=export/'protocol_image_anchor.json'
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError('New experiment settings in existing OUT. Use a new OUT directory')
    config.write_text(json.dumps(settings,indent=2,ensure_ascii=False))
    rows, diagnostics, deltas, examples, matrix_audit = [], [], [], [], []
    hit_cache = {}
    for seed in args.seeds:
        for method in args.methods:
            zh_base = load_map(args.base_out,'zh',method,50,seed,args.dim,protocol)
            for de_budget in args.budgets:
                de_base = load_map(args.base_out,'de',method,de_budget,seed,args.dim,protocol)
                for n in args.image_pairs:
                    idx = chosen_image_indices(len(bank_images),seed,n)
                    selected_source = {l:bank_text[l][idx] for l in ('zh','de')}
                    real_target = bank_images[idx]
                    conditions = ('base','matched','shuffled','matched_joint','shuffled_joint')
                    for condition in conditions:
                        new_maps = {}
                        if condition in ('matched_joint','shuffled_joint'):
                            if condition == 'matched_joint':
                                tz=td=real_target
                                cross_perm=None
                            else:
                                dz=derangement(len(bank_images),seed+1001)
                                dd=derangement(len(bank_images),seed+101001)
                                tz,td=bank_images[dz[idx]],bank_images[dd[idx]]
                                cross_perm=derangement(n,seed+982731)
                            new_maps['zh'],new_maps['de']=jointly_refine_two_maps(
                                zh_base,de_base,selected_source['zh'],selected_source['de'],
                                tz,td,prior=args.prior,cross_weight=args.joint_cross_weight,
                                iterations=args.joint_iterations,cross_permutation=cross_perm)
                            for l,base_map,target in (('zh',zh_base,tz),('de',de_base,td)):
                                x=unit(selected_source[l]-base_map['mean_x'])
                                before=float(np.mean(np.sum((x@base_map['W'])*unit(target),axis=1)))
                                after=float(np.mean(np.sum((x@new_maps[l]['W'])*unit(target),axis=1)))
                                diagnostics.append({'seed':seed,'method':method,
                                    'de_pair_budget':de_budget,'image_pairs':n,
                                    'language':l,'condition':condition,
                                    'pair_cosine_before':before,'pair_cosine_after':after})
                        else:
                            for l,base_map in (('zh',zh_base),('de',de_base)):
                                if condition == 'base':
                                    new_maps[l]=base_map
                                    continue
                                if condition == 'matched':
                                    target=real_target
                                else:
                                    # Independent wrong image IDs in each language
                                    der=derangement(len(bank_images),
                                        seed+1001+(0 if l=='zh' else 100000))
                                    target=bank_images[der[idx]]
                                new_maps[l],before,after=align_image_pairs(
                                    base_map,selected_source[l],target,args.prior)
                                diagnostics.append({'seed':seed,'method':method,
                                    'de_pair_budget':de_budget,'image_pairs':n,
                                    'language':l,'condition':condition,
                                    'pair_cosine_before':before,'pair_cosine_after':after})
                        err=composition_error(text_eval['zh'],text_eval['de'],
                                              new_maps['zh'],new_maps['de'])
                        if err>1e-6:
                            raise AssertionError(f'Composed Wzh@Wde.T does not match: {err}')
                        matrix_audit.append({'seed':seed,'method':method,
                            'de_text_pairs':de_budget,'image_pairs':n,
                            'condition':condition,'composition_max_abs_error':err,
                            'zh_orthogonality_max_error':float(np.max(np.abs(
                                new_maps['zh']['W'].T@new_maps['zh']['W']-np.eye(args.dim)))),
                            'de_orthogonality_max_error':float(np.max(np.abs(
                                new_maps['de']['W'].T@new_maps['de']['W']-np.eye(args.dim))))})
                        zh=project(text_eval['zh'],new_maps['zh'])
                        de=project(text_eval['de'],new_maps['de'])
                        if args.pivot_frame == 'common':
                            zh=unit(zh+new_maps['zh']['mean_y']-global_en_center)
                            de=unit(de+new_maps['de']['mean_y']-global_en_center)
                            en_zh=en_de=unit(en_eval-global_en_center)
                        else:
                            en_zh=unit(en_eval-new_maps['zh']['mean_y'])
                            en_de=unit(en_eval-new_maps['de']['mean_y'])
                        pairs = {'ZH-DE':(zh,de),'DE-ZH':(de,zh),
                                 'ZH-EN':(zh,en_zh),'DE-EN':(de,en_de),
                                 'ZH-I':(zh,eval_images),'DE-I':(de,eval_images)}
                        for direction,(q,cand) in pairs.items():
                            h,m = metrics(q,cand,eval_ids)
                            key=(seed,method,de_budget,n,condition,direction)
                            hit_cache[key] = h['R@1']
                            rows.append({'split':args.eval_split,'seed':seed,
                                'method':method,'zh_text_pairs':50,
                                'de_text_pairs':de_budget,'image_pairs':n,
                                'condition':condition,'prior':args.prior,
                                'pivot_frame':args.pivot_frame,
                                'direction':direction,'n':len(eval_ids),**m})
                        if condition in ('base','matched','matched_joint'):
                            scores=zh @ de.T
                            chosen=np.argmax(scores,axis=1)
                            for ix in range(min(15,len(eval_ids))):
                                j=int(chosen[ix]); a=int(pos[ix]); b=int(pos[j])
                                examples.append({'seed':seed,'method':method,
                                    'de_text_pairs':de_budget,'image_pairs':n,
                                    'condition':condition,
                                    'query_image_id':eval_ids[ix],
                                    'matched_image_id':eval_ids[j],
                                    'correct_image_id':int(ix==j),
                                    'query_zh':captions['zh'][a],
                                    'matched_de':captions['de'][b]})
                    for direction in pairs:
                        base=hit_cache[(seed,method,de_budget,n,'base',direction)]
                        matched=hit_cache[(seed,method,de_budget,n,'matched',direction)]
                        shuffled=hit_cache[(seed,method,de_budget,n,'shuffled',direction)]
                        matched_joint=hit_cache[(seed,method,de_budget,n,'matched_joint',direction)]
                        shuffled_joint=hit_cache[(seed,method,de_budget,n,'shuffled_joint',direction)]
                        for compared,baseline,aa,bb in (
                            ('matched','base',matched,base),
                            ('matched','shuffled',matched,shuffled),
                            ('shuffled','base',shuffled,base),
                            ('matched_joint','matched',matched_joint,matched),
                            ('matched_joint','base',matched_joint,base),
                            ('matched_joint','shuffled_joint',matched_joint,shuffled_joint),
                        ):
                            deltas.append({'split':args.eval_split,'seed':seed,
                                'method':method,'de_text_pairs':de_budget,
                                'image_pairs':n,'direction':direction,
                                'compared':compared,'baseline':baseline,
                                **compare_hits(aa,bb,seed=seed,repeats=args.bootstrap)})
                    observed={condition:float(hit_cache[(seed,method,de_budget,n,condition,'ZH-DE')].mean())
                              for condition in conditions}
                    print(f'{args.eval_split} frame={args.pivot_frame} seed={seed} de_text={de_budget} image_pairs={n} '
                          f'{method}: '+ ' '.join(f'{name}={score:.3f}' for name,score in observed.items()),flush=True)
                    save_csv(export / f'{args.eval_split}_image_anchor_retrieval.csv',rows)
                    save_csv(export / f'{args.eval_split}_image_anchor_deltas.csv',deltas)
                    save_csv(export / f'{args.eval_split}_image_anchor_train_diagnostics.csv',diagnostics)
                    save_csv(export / f'{args.eval_split}_image_anchor_examples.csv',examples)
                    save_csv(export / f'{args.eval_split}_image_anchor_matrix_audit.csv',matrix_audit)
    print('FINISHED',export / f'{args.eval_split}_image_anchor_retrieval.csv',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=HERE/'data')
    p.add_argument('--base-out',type=Path,required=True,
                   help='Existing output from xm3600_shared/run_oneclick.sh')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--budgets',type=int,nargs='+',default=[50,100])
    p.add_argument('--image-pairs',type=int,nargs='+',default=[50,100])
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--methods',nargs='+',default=['pairs_only','text_only','joint','joint_caption'])
    p.add_argument('--eval-split',choices=['val','test'],default='val')
    p.add_argument('--split-seed',type=int,default=20261130)
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--pivot-frame',choices=('local','common'),default='local')
    p.add_argument('--joint-cross-weight',type=float,default=0.1)
    p.add_argument('--joint-iterations',type=int,default=5)
    p.add_argument('--prior',type=float,default=0.02,
                   help='Polar refinement prior strength to original Rosetta map')
    p.add_argument('--bootstrap',type=int,default=1000)
    args=p.parse_args()
    if (not args.budgets or not args.methods or not args.image_pairs or not args.seeds
        or any(not 1<=b<=300 for b in args.budgets)
        or any(not 2<=b<=400 for b in args.image_pairs)
        or any(s<0 for s in args.seeds)
        or len(set(args.methods))!=len(args.methods)
        or len(set(args.budgets))!=len(args.budgets)
        or len(set(args.image_pairs))!=len(args.image_pairs)
        or len(set(args.seeds))!=len(args.seeds)
        or args.dim<1 or args.prior<=0 or args.bootstrap<1
        or args.joint_cross_weight<0 or args.joint_iterations<1):
        p.error('Invalid budgets, prior, seeds or methods')
    args.data_dir=args.data_dir.resolve()
    args.base_out=args.base_out.resolve()
    args.out=args.out.resolve()
    run(args)


if __name__ == '__main__':
    main()
