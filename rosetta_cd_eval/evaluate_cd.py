#!/usr/bin/env python3
"""Independent C+D evaluation for existing multilingual_rosetta checkpoints.

C: ZH<->DE composable retrieval and held-out pseudo-pair diagnostics.
D: ZH/DE zero-shot CIFAR-10 classification with frozen encoders.

Training uses only existing, pre-fitted mapping files; held-out retrieval/test
labels are never used to train an encoder, PCA, projection or mapping.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
import gc
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'low_resource_clip_transfer'), str(ROOT / 'visual_anchor'),
                str(ROOT / 'multilingual_rosetta')]

from core import PCA, fit_space_pcas
from geometry import audit_ids, unit, pair_hits, compare_hits
from transfer_core import (CIFAR10_EN, CIFAR10_ZH, EN_TEMPLATES, ZH_TEMPLATES,
                           read_cifar_test, select_balanced_indices,
                           class_prototypes, classify, paired_bootstrap,
                           project_map, project_images, sha256_file)
from run import download_cifar  # low_resource_clip_transfer/run.py (see notes about sys.path)

# Explicitly fixed prompts; no CIFAR label-based selection or tuning.
DE_NOM = ('ein Flugzeug', 'ein Auto', 'ein Vogel', 'eine Katze', 'ein Hirsch',
          'ein Hund', 'ein Frosch', 'ein Pferd', 'ein Schiff', 'ein Lastwagen')
DE_DAT = ('einem Flugzeug', 'einem Auto', 'einem Vogel', 'einer Katze', 'einem Hirsch',
          'einem Hund', 'einem Frosch', 'einem Pferd', 'einem Schiff', 'einem Lastwagen')
DE_PROMPTS = [p for nom, dat in zip(DE_NOM, DE_DAT)
              for p in (f'Ein Foto von {dat}.', f'Auf dem Bild ist {nom} zu sehen.')]
ZH_PROMPTS = [t.format(label=c) for c in CIFAR10_ZH for t in ZH_TEMPLATES]
EN_PROMPTS = [t.format(label=c) for c in CIFAR10_EN for t in EN_TEMPLATES]
PROMPTS = {'zh': ZH_PROMPTS, 'de': DE_PROMPTS}


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader()
        w.writerows(rows)


def assert_orthogonal(w):
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(f'W must be square: {w.shape}')
    if not np.allclose(w.T @ w, np.eye(len(w)), atol=0.03):
        raise ValueError('Checkpoint contains nonorthogonal map')


def compose_orthogonal(w_a, w_b):
    """Row vectors: A @ Wa @ Wb.T returns B-coordinate representations."""
    assert_orthogonal(w_a)
    assert_orthogonal(w_b)
    if w_a.shape != w_b.shape:
        raise ValueError('Source maps need identical target dimension')
    return w_a @ w_b.T


def csls_scores(x, y, k=10):
    x, y = unit(x), unit(y)
    sim = x @ y.T
    kk = min(k, len(x), len(y))
    rx = np.partition(sim, -kk, axis=1)[:, -kk:].mean(axis=1)
    ry = np.partition(sim, -kk, axis=0)[-kk:, :].mean(axis=0)
    return 2.0 * sim - rx[:, None] - ry[None, :]


def prepare(args):
    with np.load(args.clip_work/'features.npz', allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    audit_ids(d)
    lock = json.loads((args.clip_work/'model_revisions.json').read_text())
    if lock['models']['e'] != lock['models']['i'] or 'clip' not in lock['models']['e'].lower():
        raise ValueError('Expected native CLIP English + image checkpoint')
    protocol = json.loads((args.map_dir/'protocol.json').read_text())
    if (protocol.get('dimension') != args.dim or args.budget not in protocol.get('budgets', [])
            or args.map_seed not in protocol.get('seeds', [])):
        raise ValueError('Mapping protocol dimension, budget, or seed mismatch')
    if file_hash(args.clip_work/'features.npz') != protocol.get('original_features_sha256'):
        raise ValueError('Underlying frozen features changed since training')
    if not set(args.languages).issubset(set(protocol.get('languages', []))):
        raise ValueError('Requested language was not trained in map protocol')
    if not set(args.methods).issubset(set(protocol.get('methods', []))):
        raise ValueError('Requested method was not trained in map protocol')
    # EXACT PCA protocol from multilingual_rosetta/run.py.
    pcas = fit_space_pcas(d, args.dim, 0, shared_ei=True, joint_ei=False)
    target_i_bank = pcas['i'].transform(d['i_bank'])
    mean_image = target_i_bank.mean(axis=0, keepdims=True)
    src_pcas, ckpts, original_texts = {}, {}, {}
    for lang in args.languages:
        if lang == 'zh':
            pair, pool, test = d['l_pair'], d['l_pool'], d['l_test']
        else:
            feat = args.lang_work/f'{lang}_features.npz'
            if protocol.get('language_features_sha256', {}).get(lang) != file_hash(feat):
                raise ValueError(f'{lang}: language features changed since fit')
            with np.load(feat, allow_pickle=False) as z:
                pair, pool, test = (z[k].copy() for k in ('l_pair','l_pool','e_test'))
                for split, expected in [('l_pair', 'e_pair'), ('l_pool', 'l_pool'), ('e_test','e_test')]:
                    if split == 'l_pool':
                        continue  # source L pool IDs differ from target English E pool
                    if not np.array_equal(z[split+'_ids'].astype(str), d[expected+'_ids'].astype(str)):
                        raise ValueError(f'{lang} {split} IDs mismatch')
        if len(pair) != len(d['e_pair']) or len(test) != len(d['e_test']):
            raise ValueError('Incorrect language feature split size')
        src_pcas[lang] = PCA(args.dim, 0).fit(np.concatenate([pair,pool],axis=0))
        original_texts[lang] = src_pcas[lang].transform(test)
        for method in args.methods:
            p = args.map_dir/f'{lang}_{method}_b{args.budget}_seed{args.map_seed}.npz'
            if not p.is_file():
                raise FileNotFoundError(f'Missing mapped checkpoint: {p}\nFirst run multilingual_rosetta/run_oneclick.sh')
            with np.load(p, allow_pickle=False) as z:
                ckpt = {k:z[k] for k in ('W','mean_x','mean_y','anchor_indices')}
            assert_orthogonal(ckpt['W'])
            rng = np.random.default_rng(args.map_seed)
            expected = rng.choice(len(pair), args.budget, replace=False)
            if not np.array_equal(ckpt['anchor_indices'], expected):
                raise ValueError(f'Anchor IDs mismatch: {p}')
            ckpts[(lang,method)] = ckpt
    return d, lock, protocol, pcas, mean_image, src_pcas, ckpts, original_texts


def mapped(x, chk):
    return project_map(x,chk)


def load_example_captions(args, d):
    """Optional qualitative captions; their texts are never used for model fitting."""
    try:
        from prepare_real import parse_captions
        raw = args.clip_work/'raw'
        en = parse_captions((raw/'flickr8kenc.caption.txt').read_text())
        zh = parse_captions((raw/'flickr8kzhmtest.captions.txt').read_text())
        de_file = args.lang_work/'de'/'translations.json'
        de = json.loads(de_file.read_text()) if de_file.exists() else {}
        return {str(i):{'english':en.get((str(i),0),''),
                         'zh':zh.get((str(i),0),''),
                         'de':de.get(en.get((str(i),0),''),'')}
                for i in d['e_test_ids']}
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print('Optional caption display unavailable:',exc,flush=True)
        return {}


def evaluate_c(args, d, ckpts, test):
    if not {'zh','de'}.issubset(set(args.languages)):
        print('C requires zh and de, skipping C',flush=True)
        return
    ids = d['e_test_ids'].astype(str)
    samples = load_example_captions(args,d)
    summary, mined, diagnostics = [], [], []
    for method in args.methods:
        a, b = ckpts['zh',method], ckpts['de',method]
        q = mapped(test['zh'],a)
        t = mapped(test['de'],b)
        # Test exact mathematical consistency of composed W and shared-pivot scoring.
        q_base = unit(test['zh'] - a['mean_x'])
        t_base = unit(test['de'] - b['mean_x'])
        composed = compose_orthogonal(a['W'], b['W'])
        direct = q @ t.T
        via = unit(q_base @ composed) @ t_base.T
        err = float(np.max(np.abs(direct-via)))
        if err > 1e-5:
            raise AssertionError(f'Broken map composition: {method} max |cosine diff|={err}')
        diagnostics.append({'method':method,'max_cosine_error':err,'composed_W_orth_error':float(
            np.linalg.norm(composed.T@composed-np.eye(args.dim)))})
        for name, lang_q, lang_t, emb_q, emb_t in [('zh-de','zh','de',q,t),('de-zh','de','zh',t,q)]:
            h = pair_hits(emb_q, emb_t, ids, ids)
            summary.append({'method':method,'direction':name,'budget':args.budget,
                            'seed':args.map_seed,'n':len(ids),
                            **{key:float(val.mean()) for key,val in h.items()}})
            scores = csls_scores(emb_q,emb_t)
            best = np.argmax(scores,axis=1)
            order = np.argsort(-scores,axis=1)
            for ix in range(len(ids)):
                jx = int(best[ix]); target_id = ids[jx]
                truth_rank = int(np.flatnonzero(order[ix]==ix)[0]+1)
                mined.append({'method':method,'direction':name,'query_index':ix,
                              'query_id':ids[ix],'retrieved_id':target_id,
                              'same_image_id':int(ids[ix]==target_id),
                              'correct_rank':truth_rank,
                              'csls_score':float(scores[ix,jx]),
                              'query_text':samples.get(ids[ix],{}).get(lang_q,''),
                              'retrieved_text':samples.get(target_id,{}).get(lang_t,'')})
        print('C:',method,'ZH->DE',summary[-2]['R@1'],'DE->ZH',summary[-1]['R@1'],flush=True)
    deltas=[]
    for direction in ('zh-de','de-zh'):
        per = {r['method']:np.asarray([z['same_image_id'] for z in mined
                                       if z['method']==r['method'] and z['direction']==direction],bool)
               for r in summary if r['direction']==direction}
        for method,base in (('joint','text_only'),('joint','joint_caption'),('joint_caption','text_only')):
            if method in per and base in per:
                deltas.append({'direction':direction,'method':method,'baseline':base,
                               **compare_hits(per[method],per[base],seed=args.map_seed,
                                              repeats=args.bootstrap)})
    write_csv(args.report_dir/'C_cross_language.csv',summary)
    write_csv(args.report_dir/'C_mined_heldout_pairs.csv',mined)
    write_csv(args.report_dir/'C_composition_check.csv',diagnostics)
    write_csv(args.report_dir/'C_paired_bootstrap.csv',deltas)
    # Explicitly mark mined held-out pairs as EVALUATION diagnostics, not new training labels.
    (args.report_dir/'C_WARNING.txt').write_text(
        'C_mined_heldout_pairs.csv is mined from EVALUATION instances. '
        'Do not use it as training pseudo-pairs or tune on this held-out set.\n'
        'same_image_id indicates image-ID semantic matching, not exact translations.\n')


def get_clip_cache(args, indices, images, lock):
    import clip_encoders
    from PIL import Image
    model_id = lock['models']['e']; revision = lock['revisions']['e']
    signature = json.dumps({'model':model_id,'revision':revision,'indices':indices.tolist()},sort_keys=True)
    key = hashlib.sha256(signature.encode()).hexdigest()[:16]
    path = args.report_dir/f'clip_images_{key}.npz'
    if path.is_file():
        with np.load(path,allow_pickle=False) as z:
            if str(z['signature']) != signature:
                raise ValueError('Stale cached image features')
            img_raw = z['images'].copy()
        print('Reusing CIFAR raw CLIP image embeddings',path,flush=True)
        # Text prompts are tiny, still encode under same pinned CLIP model.
        model,tokenizer,processor = clip_encoders.load_clip(model_id,revision,args.device)
    else:
        model,tokenizer,processor = clip_encoders.load_clip(model_id,revision,args.device)
        chunks=[]
        for start in range(0,len(images),args.batch_size):
            batch = [Image.fromarray(img) for img in images[start:start+args.batch_size]]
            chunks.append(clip_encoders.encode_images(model,processor,batch,args.device))
            print('Encoded CIFAR images:',min(start+args.batch_size,len(images)),'/',len(images),flush=True)
        img_raw = np.concatenate(chunks)
        np.savez_compressed(path,images=img_raw,signature=np.asarray(signature))
    clip_prompts = {'en':EN_PROMPTS}
    clip_prompts.update({lang:PROMPTS[lang] for lang in args.languages})
    direct = {lang:clip_encoders.encode_texts(model,tokenizer,prompts,args.device)
              for lang,prompts in clip_prompts.items()}
    del model,tokenizer,processor
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    except ImportError:pass
    return img_raw,direct


def get_source_prompts(args,lang,lock):
    prompts=PROMPTS[lang]
    if lang=='zh':
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(lock['models']['l'],revision=lock['revisions']['l'],
                                  trust_remote_code=False,device=args.device)
        model.max_seq_length=128
        x=model.encode(prompts,batch_size=args.batch_size,convert_to_numpy=True,
                       normalize_embeddings=False,show_progress_bar=False)
    elif lang=='de':
        from transformers import AutoModel, AutoTokenizer
        import torch
        model_id='deepset/gbert-base'
        tok=AutoTokenizer.from_pretrained(model_id,trust_remote_code=False)
        model=AutoModel.from_pretrained(model_id,trust_remote_code=False).eval().to(args.device)
        parts=[]
        for start in range(0,len(prompts),args.batch_size):
            batch=tok(prompts[start:start+args.batch_size],padding=True,truncation=True,
                      max_length=128,return_tensors='pt').to(args.device)
            with torch.inference_mode():
                hidden=model(**batch).last_hidden_state.float()
                mask=batch['attention_mask'].unsqueeze(-1)
                parts.append(((hidden*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().numpy())
        x=np.concatenate(parts)
    else:
        raise ValueError(f'Not yet supported for CIFAR classification: {lang}')
    del model
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    except ImportError:pass
    return x


def evaluate_d(args, d, lock, pcas, mean_image, src_pcas, ckpts):
    archive = args.data_dir/'cifar-10-binary.tar.gz'
    download_cifar(archive)  # Official checksum verification and resumable transfer
    images,labels=read_cifar_test(archive)
    idx=select_balanced_indices(labels,args.n_images,args.seed)
    labels=labels[idx]; images=images[idx]
    raw_images,clip_texts=get_clip_cache(args,idx,images,lock)
    preds={}
    direct_base=class_prototypes(clip_texts['en'],2)
    preds[('en','clip_reference')]=classify(raw_images,direct_base)[0]
    for lang in args.languages:
        if lang not in PROMPTS:
            print('Skipping D for unsupported language',lang,flush=True)
            continue
        clip_proto=class_prototypes(clip_texts[lang],2)
        preds[lang,'clip_direct']=classify(raw_images,clip_proto)[0]
    img_pca=project_images(raw_images,pcas['i'],mean_image)
    for lang in args.languages:
        if lang not in PROMPTS:continue
        source_embs=get_source_prompts(args,lang,lock)
        source_pc=src_pcas[lang].transform(source_embs)
        for method in args.methods:
            q=project_map(source_pc,ckpts[lang,method])
            proto=class_prototypes(q,2)
            preds[lang,method]=classify(img_pca,proto)[0]
    summary=[];examples=[];byclass=[];deltas=[]
    for (lang,arm),prediction in preds.items():
        summary.append({'language':lang,'method':arm,'n':len(labels),
                        'correct':int((prediction==labels).sum()),
                        'accuracy':float((prediction==labels).mean())})
        for cls in range(10):
            subset=labels==cls
            byclass.append({'language':lang,'method':arm,'class':CIFAR10_EN[cls],
                            'n':int(subset.sum()),'accuracy':float((prediction[subset]==labels[subset]).mean())})
    for i,(ix,y) in enumerate(zip(idx,labels)):
        e={'test_index':int(ix),'true_index':int(y),'label':CIFAR10_EN[y]}
        for (lang,arm),p in preds.items():
            e[f'{lang}__{arm}']=int(p[i])
        examples.append(e)
    for lang in args.languages:
        for m,base in (('joint','text_only'),('joint','joint_caption'),('joint_caption','text_only'),
                       ('text_only','pairs_only'),('joint','clip_direct')):
            if (lang,m) in preds and (lang,base) in preds:
                stat=paired_bootstrap(labels,preds[lang,base],preds[lang,m],
                                      seed=args.seed,n_boot=args.bootstrap)
                deltas.append({'language':lang,'method':m,'baseline':base,**stat})
    write_csv(args.report_dir/'D_cifar_classification.csv',summary)
    write_csv(args.report_dir/'D_cifar_predictions.csv',examples)
    write_csv(args.report_dir/'D_cifar_per_class.csv',byclass)
    write_csv(args.report_dir/'D_paired_bootstrap.csv',deltas)
    print('D classification:')
    for row in summary:
        print(f"  {row['language']:>2} {row['method']:>16}: {row['correct']}/{row['n']} = {row['accuracy']:.2%}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['C','D','both'],default='both')
    ap.add_argument('--clip-work',type=Path,default=ROOT/'visual_anchor/real_work_clip_native')
    ap.add_argument('--lang-work',type=Path,default=ROOT/'multilingual_rosetta/work')
    ap.add_argument('--map-dir',type=Path,required=True,help='Output of multilingual_rosetta/run.py')
    ap.add_argument('--report-dir',type=Path,required=True)
    ap.add_argument('--data-dir',type=Path,default=ROOT/'low_resource_clip_transfer/data')
    ap.add_argument('--languages',nargs='+',choices=['zh','de'],default=['zh','de'])
    ap.add_argument('--methods',nargs='+',default=['pairs_only','text_only','joint','joint_caption'])
    ap.add_argument('--budget',type=int,default=50)
    ap.add_argument('--map-seed',type=int,default=0)
    ap.add_argument('--dim',type=int,default=128)
    ap.add_argument('--n-images',type=int,default=500,help='0 uses all 10000 CIFAR-10 test images')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--batch-size',type=int,default=48)
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    if args.dim<1 or args.budget<1 or args.map_seed<0 or args.bootstrap<1 or args.batch_size<1:
        ap.error('Invalid dimension, budget, seed or bootstrap')
    for p in ('clip_work','lang_work','map_dir','report_dir','data_dir'):
        setattr(args,p,getattr(args,p).resolve())
    args.report_dir.mkdir(parents=True,exist_ok=True)
    d,lock,protocol,pcas,im_mean,src_pcas,ckpts,test=prepare(args)
    metadata={'base_protocol_sha256':file_hash(args.map_dir/'protocol.json'),
              'base_feature_sha256':file_hash(args.clip_work/'features.npz'),
              'map_sha256':{f'{l}/{m}':file_hash(args.map_dir/f'{l}_{m}_b{args.budget}_seed{args.map_seed}.npz')
                            for l in args.languages for m in args.methods},
              'mode':args.mode,'budget':args.budget,'map_seed':args.map_seed,
              'languages':args.languages,'methods':args.methods,'dim':args.dim,
              'n_images':args.n_images,'seed':args.seed,
              'note':'C uses held-out pseudo pair diagnostics only; D uses official CIFAR test only and no downstream fitting.'}
    meta_path=args.report_dir/'protocol.json'
    if meta_path.exists() and json.loads(meta_path.read_text())!=metadata:
        raise ValueError('Different settings previously used in report-dir; select a NEW report-dir')
    meta_path.write_text(json.dumps(metadata,indent=2))
    if args.mode in ('C','both'):
        evaluate_c(args,d,ckpts,test)
    if args.mode in ('D','both'):
        evaluate_d(args,d,lock,pcas,im_mean,src_pcas,ckpts)
    print('Results:',args.report_dir,flush=True)

if __name__=='__main__':main()
