#!/usr/bin/env python3
"""Frozen CLIP Rosetta3 + frozen PaliGemma2 steering, paired CVBench/VSR/GQA.

A: retrieved English captions + VLM-native steering.
B: MMBench-independent, Tune-trained binary steering gate on Rosetta confidence.
GQA remains OPEN-answer (normalized exact match); no synthetic distractors.
"""
from __future__ import annotations
import argparse,csv,gc,hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/'vlm_semantic_bridge'),str(ROOT/'rosetta3_steering'),
              str(ROOT/'visual_anchor'),str(ROOT/'vlm_unsupervised_transfer')]
from dataset_core import (jsonl,atomic_jsonl,audit_rows,parse_prediction,score,retrieval_prompt,
                          sha256_file)
from joint_core import (digest_object,unit,confidence_features,train_gate,gate_mask,
                        combine_gated,paired_stats,steer_operator)
from bridge_core import map_vectors,random_rankings

ARMS=('baseline_en','baseline_zh','steering_only','text_retrieval','visual_retrieval',
      'random_retrieval','text_retrieval_steering','visual_retrieval_steering',
      'random_retrieval_steering')
GATES=('text_dynamic_steering','visual_dynamic_steering')


def load_data(data):
    m=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    result={}
    for key in ('tune','test'):
        fp=data/(key+'.jsonl')
        if sha256_file(fp)!=m['sha256'][key]:raise ValueError('Data manifest SHA mismatch: '+str(fp))
        result[key]=jsonl(fp)
        audit_rows(result[key])
    if {x['id'] for x in result['tune']}&{x['id'] for x in result['test']}:
        raise ValueError('Tune/Test share IDs')
    if {x['image_pixel_sha256'] for x in result['tune']}&{x['image_pixel_sha256'] for x in result['test']}:
        raise ValueError('Tune/Test share images')
    if len({x['benchmark'] for key in result for x in result[key]})!=1:
        raise ValueError('Mixed benchmark rows')
    return result,m


def config(args, rows, m):
    needed=[args.data_dir/'manifest.json',args.clip_work/'features.npz',
            args.clip_work/'model_revisions.json',args.clip_work/'raw/flickr8kenc.caption.txt',
            args.map_dir/'report.json']+[args.map_dir/f'{i}_{args.map_seed}.npz' for i in ('text_only','joint')]
    missing=[str(x) for x in needed if not x.is_file()]
    if missing:raise FileNotFoundError('Missing original CLIP Rosetta files: '+str(missing))
    result={'protocol':'cross_benchmark_rosetta3_steering_v1',
            'benchmark':m['requested']['benchmark'], 'model':args.model,'layer':args.layer,
            'alpha':args.alpha,'cap':args.cap,'top_k':args.top_k,
            'max_new_tokens':args.max_new_tokens,'seed':args.seed,'map_seed':args.map_seed,
            'data_dir':str(args.data_dir),'clip_work':str(args.clip_work),
            'map_dir':str(args.map_dir),'vector_from':str(args.vector_from) if args.vector_from else None,
            'source_hashes':{str(p):sha256_file(p) for p in needed},
            'ids':{sp:[r['id'] for r in vals] for sp,vals in rows.items()},
            'note':'Steering direction trained ONLY on 50 Flickr bilingual anchors; B gate supervised on local Tune.'}
    if args.vector_from:
        if not args.vector_from.is_file():raise FileNotFoundError(args.vector_from)
        result['vector_sha256']=sha256_file(args.vector_from)
    return result


def ensure_config(args,cfg,create):
    fp=args.out/'config.json'
    if fp.exists():
        if json.loads(fp.read_text())!=cfg:raise ValueError('Output config changed. Choose new OUT.')
    elif create:
        args.out.mkdir(parents=True,exist_ok=True)
        fp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    else:raise FileNotFoundError('No prepared run. Run STAGE=prepare first.')


def original_rossetta(args,rows):
    from run import load_maps_and_features  # vlm_semantic_bridge/run.py
    ns=SimpleNamespace(clip_work=args.clip_work,map_dir=args.map_dir,map_seed=args.map_seed,
                       arms=['text_only','joint'])
    names,revs,l_pca,bank_z,captions,bank_ids,maps=load_maps_and_features(ns,rows)
    return names,revs,l_pca,bank_z,captions,bank_ids,maps


def prepare(args,rows,cfg):
    """Frozen embedding/retrieval preparation; uses *actual query image* for B."""
    all_rows=rows['tune']+rows['test']
    names,revs,l_pca,bank_z,captions,bank_ids,maps=original_rossetta(args,all_rows)
    from sentence_transformers import SentenceTransformer
    from core import fit_space_pcas
    import clip_encoders
    print('Encoding',len(all_rows),'Chinese benchmark questions...',flush=True)
    lm=SentenceTransformer(names['l'],revision=revs['l'],device=args.encoder_device,trust_remote_code=False)
    lm.max_seq_length=128
    texts=[r['question_stems']['zh'] for r in all_rows]
    l_features=np.vstack([lm.encode(texts[i:i+args.encoder_batch],batch_size=args.encoder_batch,
                                    show_progress_bar=False,normalize_embeddings=False,
                                    convert_to_numpy=True)
                          for i in range(0,len(texts),args.encoder_batch)])
    del lm;gc.collect()
    l_z=l_pca.transform(l_features)
    with np.load(args.clip_work/'features.npz',allow_pickle=False) as f:
        pca_data={k:f[k] for k in ('l_fit','e_fit','i_fit','i_bank')}
    protocol=json.loads((args.map_dir/'report.json').read_text())['config']
    pcas=fit_space_pcas(pca_data,int(protocol['dim']),float(protocol.get('whiten',0)),
                        shared_ei=bool(protocol['shared_ei_pca']),joint_ei=bool(protocol['joint_ei_pca']))
    train_i_mean=pcas['i'].transform(pca_data['i_bank']).mean(0,keepdims=True)
    with np.load(args.map_dir/f'joint_{args.map_seed}.npz',allow_pickle=False) as z:
        if 'image_mean' not in z or not np.allclose(z['image_mean'],train_i_mean,atol=1e-5):
            raise ValueError('Image mean differs from original Rosetta checkpoint')
    # Cache identical image bytes, no labels used in encoding.
    paths={r['image_pixel_sha256']:r['image'] for r in all_rows}
    clip,tokenizer,processor=clip_encoders.load_clip(names['e'],revs['e'],args.clip_device)
    embeddings={};hashes=sorted(paths)
    for start in range(0,len(hashes),args.encoder_batch):
        subset=hashes[start:start+args.encoder_batch]
        images=[]
        for h in subset:
            with Image.open(paths[h]) as img:
                images.append(img.convert('RGB'))
        vec=clip_encoders.encode_images(clip,processor,images,args.clip_device)
        for h,v in zip(subset,vec):embeddings[h]=v
        print('CLIP images',min(start+len(subset),len(hashes)),'/',len(hashes),flush=True)
    del clip,tokenizer,processor;gc.collect()
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    except ImportError:pass
    image_z=unit(pcas['i'].transform(np.stack([embeddings[r['image_pixel_sha256']] for r in all_rows]))-train_i_mean)
    retrieval={};features={}
    for method in ('text_only','joint'):
        q,t=map_vectors(l_z,bank_z,maps[method])
        idx,sims,confidence=confidence_features(q,t,image_z,args.top_k)
        retrieval[method]=(idx,sims)
        features[method]=confidence
    rand=random_rankings(len(all_rows),len(captions),args.top_k,
                         [r['id'] for r in all_rows],args.seed)
    for split in ('tune','test'):
        begin=0 if split=='tune' else len(rows['tune'])
        result=[]
        for j,r in enumerate(rows[split]):
            k=begin+j
            snippets={}
            for method in ('text_only','joint'):
                ids,sim=retrieval[method]
                snippets[method]=[{'bank_id':bank_ids[int(pos)],'caption':captions[int(pos)],
                                   'cosine':float(sim[k,ni])}
                                  for ni,pos in enumerate(ids[k])]
            snippets['random']=[{'bank_id':bank_ids[int(pos)],'caption':captions[int(pos)]}
                                for pos in rand[k]]
            base=r['questions']['zh'];typ=r['answer_type']
            prompts={'baseline_en':r['questions']['en'], 'baseline_zh':base,'steering_only':base,
                     'text_retrieval':retrieval_prompt(base,[x['caption'] for x in snippets['text_only']],typ),
                     'visual_retrieval':retrieval_prompt(base,[x['caption'] for x in snippets['joint']],typ),
                     'random_retrieval':retrieval_prompt(base,[x['caption'] for x in snippets['random']],typ)}
            for c in ('text','visual','random'):
                prompts[c+'_retrieval_steering']=prompts[c+'_retrieval']
            result.append({'id':r['id'],'prompts':prompts,'retrieved':snippets,
                           'image_pixel_sha256':r['image_pixel_sha256'],
                           'confidence':{m:features[m][k].tolist() for m in ('text_only','joint')}})
        atomic_jsonl(args.out/f'prepared_{split}.jsonl',result)
        print('Prepared',split,len(result),'items',flush=True)


def load_prepared(args,rows,split):
    a=jsonl(args.out/f'prepared_{split}.jsonl')
    if [x['id'] for x in a]!=[x['id'] for x in rows]:raise ValueError('Stale prepared rows')
    return {x['id']:x for x in a}


def expected_anchor_ids(args):
    with np.load(args.clip_work/'features.npz',allow_pickle=False) as f:
        l=[str(x) for x in f['l_pair_ids']]
        e=[str(x) for x in f['e_pair_ids']]
        if l!=e:raise ValueError('Rosetta paired training ID mismatch')
    with np.load(args.map_dir/f'joint_{args.map_seed}.npz',allow_pickle=False) as z:
        ids=z['anchor_indices']
    return [l[int(i)] for i in ids]


def get_vector(args,cfg,model,processor):
    expected=expected_anchor_ids(args)
    path=args.vector_from
    if path:
        with np.load(path,allow_pickle=False) as z:
            if not {'direction','layer','source_ids'}<=set(z.files):
                raise ValueError('Steering vector missing source provenance: '+str(path))
            if int(z['layer'])!=args.layer or [str(x) for x in z['source_ids']]!=expected:
                raise ValueError('Steering vector layer/paired-anchor IDs differ from CLIP Rosetta map')
            v=z['direction'].astype(np.float32)
        print('Reusing checked VLM hidden-space Steering Vector',path,flush=True)
    else:
        from experiment import fit_steering  # rosetta3_steering/experiment.py
        v=fit_steering(args,cfg,model,processor)
    if v.ndim!=1 or not np.isfinite(v).all() or abs(np.linalg.norm(v)-1)>0.02:
        raise ValueError('Invalid steering vector norm/shape')
    return v


def fp_sig(args,cfg,vector):
    vector_sha=sha256_file(args.vector_from if args.vector_from else args.out/f'steering_layer{args.layer}.npz')
    return digest_object(cfg),vector_sha


def eval_split(args,rows,split,cfg,model,processor,vector):
    from vlm import generate
    prompts=load_prepared(args,rows,split)
    sig,vec_sha=fp_sig(args,cfg,vector)
    result={};pdir=args.out/'predictions';pdir.mkdir(exist_ok=True)
    op=steer_operator(vector,args.alpha,args.cap)
    for arm in ARMS:
        fn=pdir/f'{split}_{arm}.jsonl'
        saved={}
        if fn.is_file():
            # Appended JSONL may be truncated at last line if Pod is interrupted.
            raw=fn.read_bytes()
            if raw and not raw.endswith(b'\n'):
                cut=raw.rfind(b'\n')+1
                with fn.open('rb+') as f:f.truncate(cut)
                raw=raw[:cut]
            for ln in raw.decode('utf-8').splitlines():
                x=json.loads(ln)
                if x['id'] in saved:raise ValueError('Duplicate prediction '+x['id'])
                saved[x['id']]=x
        result[arm]={}
        with fn.open('a',encoding='utf-8',buffering=1) as f:
            for count,r in enumerate(rows,1):
                prompt=prompts[r['id']]['prompts'][arm]
                rec={'id':r['id'],'arm':arm,'answer':r['answer'],'answer_type':r['answer_type'],
                     'image_pixel_sha256':r['image_pixel_sha256'],'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                     'config_sha256':sig,'vector_sha256':vec_sha}
                if r['id'] in saved:
                    old=saved[r['id']]
                    if any(old.get(k)!=v for k,v in rec.items()):raise ValueError('Stale pred '+str(fn)+' '+r['id'])
                    result[arm][r['id']]=old
                    continue
                do_steer=arm=='steering_only' or arm.endswith('_retrieval_steering')
                output=generate(model,processor,r,prompt,
                                layer=args.layer if do_steer else None,
                                operator=op if do_steer else None,
                                max_new_tokens=args.max_new_tokens)
                parsed=parse_prediction(output,r['answer_type'])
                valid=int(bool(parsed) and (r['answer_type']=='short' or parsed in r['allowed']))
                row={**rec,'prediction':output.replace('\n',' '),'parsed':parsed,
                     'valid':valid,'correct':int(valid and score(parsed,r['answer'],r['answer_type']))}
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
                result[arm][r['id']]=row
                if count%10==0 or count==len(rows):print(split,arm,count,'/',len(rows),flush=True)
        if set(result[arm])!={r['id'] for r in rows}:raise ValueError('Incomplete predictions for '+arm)
    return result,prompts


def fit_gates(args,rows,preds,prompts,cfg):
    fit={}
    for kind,m in (('text','text_only'),('visual','joint')):
        x=np.asarray([prompts[r['id']]['confidence'][m] for r in rows])
        b=[preds['baseline_zh'][r['id']]['correct'] for r in rows]
        s=[preds['steering_only'][r['id']]['correct'] for r in rows]
        fit[kind]=train_gate(x,b,s)
    payload={'config_sha256':digest_object(cfg),'fitted_on':'TUNE answers only','gates':fit}
    fn=args.out/'fitted_gates.json'
    if fn.is_file():
        if json.loads(fn.read_text())!=payload:raise ValueError('Gate differs from saved Tune fit')
    else:fn.write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    print('Fitted B gates (Tune only):',json.dumps(fit,ensure_ascii=False),flush=True)


def summarize(args,rows,preds,prompts,cfg):
    gate=json.loads((args.out/'fitted_gates.json').read_text())
    if gate['config_sha256']!=digest_object(cfg):raise ValueError('Gate not fitted for this protocol')
    for kind,method in (('text','text_only'),('visual','joint')):
        x=np.asarray([prompts[r['id']]['confidence'][method] for r in rows])
        decisions=gate_mask(x,gate['gates'][kind])
        arm=kind+'_dynamic_steering'
        preds[arm]=combine_gated(rows,preds['baseline_zh'],preds['steering_only'],decisions,arm)
        atomic_jsonl(args.out/'predictions'/f'test_{arm}.jsonl',[preds[arm][r['id']] for r in rows])
    summary=[];comparisons=[]
    for arm,items in preds.items():
        good=sum(items[r['id']]['correct'] for r in rows)
        summary.append({'benchmark':rows[0]['benchmark'],'arm':arm,'n':len(rows),'correct':good,
                        'accuracy':good/len(rows),
                        'valid_rate':sum(items[r['id']]['valid'] for r in rows)/len(rows)})
    for candidate in preds:
        if candidate=='baseline_zh':continue
        for baseline in ('baseline_zh','steering_only','text_dynamic_steering'):
            if baseline==candidate:continue
            comparisons.append({'candidate':candidate,'baseline':baseline,
                                **paired_stats(rows,preds[baseline],preds[candidate],seed=args.seed)})
    out={k['arm']:k['accuracy'] for k in summary}
    gap=out['baseline_en']-out['baseline_zh']
    interactions={
        'visual_retrieval_x_steering_pp':100*((out['visual_retrieval_steering']-out['visual_retrieval'])-
                                              (out['steering_only']-out['baseline_zh'])),
        'english_minus_chinese_pp':100*gap,
        'visual_gate_minus_zh_pp':100*(out['visual_dynamic_steering']-out['baseline_zh']),
        'visual_gate_gap_recovery_fraction':((out['visual_dynamic_steering']-out['baseline_zh'])/gap if gap>0 else None)}
    by_cat=[]
    for cat in sorted({r['category'] for r in rows}):
        selected=[r for r in rows if r['category']==cat]
        for arm,items in preds.items():
            by_cat.append({'category':cat,'arm':arm,'n':len(selected),
                           'accuracy':sum(items[r['id']]['correct'] for r in selected)/len(selected)})
    report={'config_sha256':digest_object(cfg),'summary':summary,'comparisons':comparisons,
            'interactions':interactions,'gate_fit':gate['gates'],'by_category':by_cat,
            'cautions':['Local image-disjoint partitions of PUBLIC benchmark data, not official leaderboards.',
                        'Machine translated questions have not been independently reviewed.',
                        'GQA uses normalized short-answer exact match; other datasets use exact option letters.',
                        'B gate fit uses supervised Tune labels; not fully unsupervised.',
                        'CLIP Rosetta uses Flickr cross-lingual training, which is different from steering in the VLM hidden space.']}
    fn=args.out/'test_results.json'
    if fn.is_file() and json.loads(fn.read_text())!=report:
        raise ValueError('Result differs from stored final test; use new OUT')
    fn.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with (args.out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    with (args.out/'by_category.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['category','arm','n','accuracy']);w.writeheader();w.writerows(by_cat)
    for r in summary:print(r['arm'],f"{r['correct']}/{r['n']} = {r['accuracy']:.2%}",flush=True)
    print('English-Chinese gap (pp):',f'{100*gap:+.2f}','; result:',args.out/'comparison.csv',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','prepare','fit','tune','test'),default='all')
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--clip-work',type=Path,required=True)
    p.add_argument('--map-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--vector-from',type=Path,default=None)
    p.add_argument('--map-seed',type=int,default=0)
    p.add_argument('--layer',type=int,default=13)
    p.add_argument('--alpha',type=float,default=.10)
    p.add_argument('--cap',type=float,default=.15)
    p.add_argument('--top-k',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-new-tokens',type=int,default=12)
    p.add_argument('--encoder-batch',type=int,default=16)
    p.add_argument('--encoder-device',default='cpu')
    p.add_argument('--clip-device',default='cuda')
    p.add_argument('--model',default='google/paligemma2-3b-mix-448')
    a=p.parse_args()
    if not 0<a.alpha<=a.cap<=1 or a.layer<0 or a.top_k<2 or a.encoder_batch<1:
        p.error('Invalid alpha/cap/layer/top-k/encoder-batch')
    for k in ('data_dir','clip_work','map_dir','out','vector_from'):
        if getattr(a,k) is not None:setattr(a,k,getattr(a,k).resolve())
    rows,m=load_data(a.data_dir)
    cfg=config(a,rows,m)
    ensure_config(a,cfg,a.stage in ('prepare','all'))
    if a.stage in ('prepare','all'):prepare(a,rows,cfg)
    if a.stage=='prepare':return
    from vlm import load_model
    processor,model=load_model(a.model)
    vec=get_vector(a,cfg,model,processor)
    if a.stage=='fit':return
    if a.stage in ('tune','all'):
        preds,prompts=eval_split(a,rows['tune'],'tune',cfg,model,processor,vec)
        fit_gates(a,rows['tune'],preds,prompts,cfg)
    if a.stage in ('test','all'):
        if not (a.out/'fitted_gates.json').is_file():raise ValueError('Tune B gate before test')
        preds,prompts=eval_split(a,rows['test'],'test',cfg,model,processor,vec)
        summarize(a,rows['test'],preds,prompts,cfg)
if __name__=='__main__':main()