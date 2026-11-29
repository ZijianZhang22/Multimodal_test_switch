#!/usr/bin/env python3
"""Encode extra Chinese variants + anchor-candidate images for source-shift ablation.

No training/optimization. IDs follow the already frozen Flickr8K split. Only
original train anchor candidates are encoded here (NOT the official test IDs).
Do not put the val image embeddings into any PCA or OT fit in run_zh_shift.py.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'visual_anchor'))


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def read_caption_variants(work, d):
    from prepare_real import parse_captions
    raw=work/'raw'
    mt=parse_captions((raw/'flickr8kzhg.caption.txt').read_text(encoding='utf-8'))
    native=parse_captions((raw/'flickr8kzhc.caption.txt').read_text(encoding='utf-8'))
    pair_ids=d['l_pair_ids'].astype(str)
    pool_ids=d['l_pool_ids'].astype(str)
    if len(set(pair_ids))!=len(pair_ids) or len(set(pool_ids))!=len(pool_ids):
        raise ValueError('Duplicate caption IDs')
    if set(pair_ids)&set(pool_ids):raise ValueError('Anchor and source pool IDs overlap')
    return {'pair_native':[native[(i,0)] for i in pair_ids],
            'pool_mt':[mt[(i,0)] for i in pool_ids]},pair_ids,pool_ids


def revision_lock(work):
    lock=json.loads((work/'model_revisions.json').read_text(encoding='utf-8'))
    if 'models' not in lock or 'revisions' not in lock:
        raise ValueError('Expected pinned CLIP work revision lock')
    names=lock['models']
    if names.get('l')!='shibing624/text2vec-base-chinese' or names.get('e')!=names.get('i'):
        raise ValueError('Encoder lock not compatible with original text2vec + native CLIP feature set')
    return names,lock['revisions']


def cache_provenance(work):
    """Fingerprint ALL data sources and locked frozen encoder revisions.

    A prepared embedding file must not silently survive changes in raw Chinese
    captions or model revision metadata while features.npz stays unchanged.
    """
    raw=work/'raw'
    _,revs=revision_lock(work)
    return {
        'schema': 'zh_shift_extra_v2',
        'features_sha256': file_hash(work/'features.npz'),
        'mt_caption_sha256': file_hash(raw/'flickr8kzhg.caption.txt'),
        'native_caption_sha256': file_hash(raw/'flickr8kzhc.caption.txt'),
        'model_revisions_json': json.dumps(revs,sort_keys=True),
    }


def validate_extra_provenance(work,variants):
    expected=cache_provenance(work)
    for key,want in expected.items():
        if key not in variants or str(variants[key])!=str(want):
            raise ValueError('Extra feature cache input mismatch for '+key+
                             '; create a NEW extra .npz with prepare_zh_shift.py')
    return True


def encode_zh(texts,name,revision,device,batch):
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(name,revision=revision,device=device,trust_remote_code=False)
    model.max_seq_length=128
    arrays={}
    for key,items in texts.items():
        chunks=[]
        for start in range(0,len(items),batch):
            arr=model.encode(items[start:start+batch],batch_size=min(batch,len(items)-start),
                             show_progress_bar=False,convert_to_numpy=True,normalize_embeddings=False)
            chunks.append(np.asarray(arr,dtype=np.float32))
        arrays[key]=np.concatenate(chunks)
        print('Encoded',key,arrays[key].shape,flush=True)
    del model
    return arrays


def encode_anchor_images(work,ids,name,revision,device,batch):
    from PIL import Image
    from clip_encoders import load_clip,encode_images
    model,tokenizer,processor=load_clip(name,revision,device)
    rows=[]
    for start in range(0,len(ids),batch):
        pictures=[]
        for id_ in ids[start:start+batch]:
            path=work/'raw'/'images'/(str(id_)+'.jpg')
            if not path.exists():raise FileNotFoundError(path)
            with Image.open(path) as im:pictures.append(im.convert('RGB'))
        rows.append(np.asarray(encode_images(model,processor,pictures,device),dtype=np.float32))
        if (start//batch)%10==0 or start+batch>=len(ids):
            print('Encoded anchor images',min(start+batch,len(ids)),'/',len(ids),flush=True)
    del model,tokenizer,processor
    return np.concatenate(rows)


def validate_variant_arrays(d, variants):
    pair_ids=np.asarray(d['l_pair_ids']).astype(str)
    pool_ids=np.asarray(d['l_pool_ids']).astype(str)
    if not np.array_equal(variants['pair_ids'].astype(str),pair_ids):raise ValueError('Native pair IDs reordered')
    if not np.array_equal(variants['pool_ids'].astype(str),pool_ids):raise ValueError('MT pool IDs reordered')
    if not np.array_equal(variants['i_pair_ids'].astype(str),pair_ids):raise ValueError('Anchor image IDs reordered')
    for key,n,dim in [('pair_native',len(pair_ids),d['l_pair'].shape[1]),
                      ('pool_mt',len(pool_ids),d['l_pool'].shape[1]),
                      ('i_pair',len(pair_ids),d['i_bank'].shape[1])]:
        a=variants[key]
        if a.shape!=(n,dim) or not np.isfinite(a).all():raise ValueError('Bad '+key+' array')
    if set(pair_ids)&set(map(str,d['e_test_ids'])):
        raise ValueError('Anchor images overlap official held-out test set')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--text-batch',type=int,default=64)
    p.add_argument('--image-batch',type=int,default=24)
    a=p.parse_args()
    if min(a.text_batch,a.image_batch)<=0:p.error('Batch sizes must be positive')
    a.work=a.work.resolve();a.out=a.out.resolve()
    with np.load(a.work/'features.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    names,revs=revision_lock(a.work)
    provenance=cache_provenance(a.work)
    if a.out.exists():
        with np.load(a.out,allow_pickle=False) as f:existing={k:f[k] for k in f.files}
        validate_extra_provenance(a.work,existing)
        validate_variant_arrays(d,existing)
        print('Verified existing',a.out,flush=True)
        return
    texts,pair_ids,pool_ids=read_caption_variants(a.work,d)
    zh=encode_zh(texts,names['l'],revs['l'],a.device,a.text_batch)
    images=encode_anchor_images(a.work,pair_ids,names['i'],revs['i'],a.device,a.image_batch)
    result={**zh,'pair_ids':pair_ids,'pool_ids':pool_ids,
            'i_pair':images,'i_pair_ids':pair_ids,
            **{key:np.asarray(value) for key,value in provenance.items()}}
    validate_variant_arrays(d,result)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_name(a.out.stem+'.partial.npz')
    np.savez_compressed(tmp,**result)
    tmp.replace(a.out)
    print('SAVED',a.out,flush=True)

if __name__=='__main__':main()