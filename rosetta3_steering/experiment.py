#!/usr/bin/env python3
"""Two-stage Rosetta3 + PaliGemma2 steering pilot.

A = retrieval prompt plus frozen-VLM steering. B = Rosetta-guided binary
steering gate fitted only on local MMBench tune accuracy. The only steering
vector training uses the EXACT 50 Flickr bilingual Rosetta anchor IDs. CLIP W
and pretrained VLM remain frozen; NOT end-to-end gradient joint training.
"""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/'vlm_semantic_bridge'),str(ROOT/'vlm_unsupervised_transfer'),str(ROOT/'visual_anchor')]
from joint_core import (ARMS,GATED_ARMS,sha256,digest_object,read_jsonl,unit,
                  confidence_features,steer_operator,train_gate,gate_mask,
                  combine_gated,paired_stats)
from bridge_core import (build_prompt,extract_question_for_embedding,
                         map_vectors,parse_flickr_captions,random_rankings)


def validate_data(args):
    data=args.data_dir
    manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    if 'image_disjoint' not in manifest.get('protocol',''):
        raise ValueError('Expected pinned prepared MMBench local image-disjoint split')
    for split in ('tune','test'):
        if sha256(data/f'{split}.jsonl')!=manifest['sha256'][split]:
            raise ValueError('MMBench prepared split hash mismatch')
    train=read_jsonl(data/'tune.jsonl')[:args.tune_limit or None]
    test=read_jsonl(data/'test.jsonl')[args.test_offset:]
    test=test[:args.test_limit] if args.test_limit else test
    if len(train)<5 or len(test)<5:
        raise ValueError(f'Too few examples: tune={len(train)} test={len(test)}')
    if {r['image_pixel_sha256'] for r in train}&{r['image_pixel_sha256'] for r in test}:
        raise ValueError('Train/test images overlap')
    if len({r['id'] for r in train+test})!=len(train)+len(test):
        raise ValueError('Duplicate item IDs')
    for r in train+test:
        if not Path(r['image']).is_file() or not {'zh','en'}<=r['questions'].keys() or r['answer'] not in r['allowed']:
            raise ValueError('Missing image, bilingual question or answer')
    return {'tune':train,'test':test},manifest


def run_config(args,rows):
    needed=[args.clip_work/'features.npz',args.clip_work/'model_revisions.json',
            args.clip_work/'raw/flickr8kzhg.caption.txt',args.clip_work/'raw/flickr8kenc.caption.txt',
            args.map_dir/'report.json',args.map_dir/f'text_only_{args.map_seed}.npz',
            args.map_dir/f'joint_{args.map_seed}.npz',args.data_dir/'manifest.json']
    missing=[str(x) for x in needed if not x.is_file()]
    if missing:raise FileNotFoundError('Missing required original assets:\n  '+'\n  '.join(missing))
    return {'protocol':'rosetta3_steering_v1','model':args.model,
            'map_seed':args.map_seed,'layer':args.layer,'alpha':args.alpha,
            'max_relative_norm':args.max_relative_norm,'max_new_tokens':args.max_new_tokens,
            'top_k':args.top_k,'random_seed':args.seed,'tune_limit':args.tune_limit,
            'test_offset':args.test_offset,'test_limit':args.test_limit,
            'clip_work':str(args.clip_work),'map_dir':str(args.map_dir),
            'data_dir':str(args.data_dir),'file_sha256':{str(p):sha256(p) for p in needed},
            'rows':{k:[r['id'] for r in v] for k,v in rows.items()},
            'note':'Flickr anchor bilingual direction; MMBench tune-fitted 1D gate. Test labels never fit maps/direction/gates. Previous MMBench test first 100 were inspected; offset >= 100.'}


def config_file(args,cfg,create):
    file=args.out/'config.json'
    if file.exists():
        if json.loads(file.read_text())!=cfg:
            raise ValueError('Changed input/config for existing output directory; use a NEW OUT')
    elif create:
        args.out.mkdir(parents=True,exist_ok=True)
        file.write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    else:raise FileNotFoundError(f'Run --stage prepare first: {file}')


def _image_signatures(rows):
    """Cache one image per actual pixel hash; no evaluation label used."""
    image_rows={}
    for r in rows:
        p=Path(r['image'])
        with Image.open(p) as image:
            rgb=image.convert('RGB')
            h=hashlib.sha256(f'{rgb.size}'.encode()+rgb.tobytes()).hexdigest()
        if h!=r['image_pixel_sha256']:
            raise ValueError('MMBench image pixels changed: '+str(p))
        image_rows.setdefault(h,p)
    return image_rows


def prepare(args,rows,cfg):
    """Only frozen CLIP/text2vec encoders; no PaliGemma required in this stage."""
    from run import load_maps_and_features  # reuses the audited old Rosetta retrieval pipeline
    from core import fit_space_pcas  # ORIGINAL visual_anchor/core.py, never a new PCA convention
    import clip_encoders
    all_rows=rows['tune']+rows['test']
    args.arms=['text_only','joint']
    models,revs,lpca,bank_z,captions,bank_ids,maps=load_maps_and_features(args,all_rows)
    stems=[extract_question_for_embedding(r['questions']['zh']) for r in all_rows]
    from sentence_transformers import SentenceTransformer
    lm=SentenceTransformer(models['l'],revision=revs['l'],device=args.encoder_device,trust_remote_code=False)
    lm.max_seq_length=128
    parts=[]
    for start in range(0,len(stems),args.encoder_batch):
        part=stems[start:start+args.encoder_batch]
        parts.append(lm.encode(part,batch_size=len(part),show_progress_bar=False,
                               normalize_embeddings=False,convert_to_numpy=True))
    l_z=lpca.transform(np.vstack(parts))
    del lm
    with np.load(args.clip_work/'features.npz',allow_pickle=False) as src:
        pca_data={k:src[k] for k in ('l_fit','e_fit','i_fit','i_bank')}
    protocol=json.loads((args.map_dir/'report.json').read_text())['config']
    pcas=fit_space_pcas(pca_data,int(protocol['dim']),float(protocol.get('whiten',0)),
                        shared_ei=bool(protocol['shared_ei_pca']),joint_ei=bool(protocol['joint_ei_pca']))
    with np.load(args.map_dir/f'joint_{args.map_seed}.npz',allow_pickle=False) as z:
        visual_train_mean=np.asarray(z['image_mean'],dtype=np.float64)
    expected_image_mean=pcas['i'].transform(pca_data['i_bank']).mean(0,keepdims=True)
    if not np.allclose(visual_train_mean,expected_image_mean,atol=1e-5):
        raise ValueError('Image PCA/train-mean mismatch with original visual checkpoint')
    image_paths=_image_signatures(all_rows)
    model,tokenizer,processor=clip_encoders.load_clip(models['e'],revs['e'],args.clip_device)
    raw_images={}
    keys=list(image_paths)
    for start in range(0,len(keys),args.encoder_batch):
        subset=keys[start:start+args.encoder_batch]
        pics=[]
        for k in subset:
            with Image.open(image_paths[k]) as im:pics.append(im.convert('RGB'))
        features=clip_encoders.encode_images(model,processor,pics,args.clip_device)
        raw_images.update(zip(subset,features))
        print('Frozen CLIP image:',min(start+len(subset),len(keys)),'/',len(keys),flush=True)
    del model,tokenizer,processor
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    except ImportError:pass
    i_z=unit(pcas['i'].transform(np.stack([raw_images[r['image_pixel_sha256']] for r in all_rows]))-visual_train_mean)

    retrieved={}
    all_feats={}
    for mapping_name in ('text_only','joint'):
        q,t=map_vectors(l_z,bank_z,maps[mapping_name])
        idx,score,feat=confidence_features(q,t,i_z,args.top_k)
        retrieved[mapping_name]=(idx,score)
        all_feats[mapping_name]=feat
    rand_idx=random_rankings(len(all_rows),len(captions),args.top_k,
                             [r['id'] for r in all_rows],args.seed)
    for split in ('tune','test'):
        subset=rows[split]
        start=0 if split=='tune' else len(rows['tune'])
        prepared=[]
        for k,row in enumerate(subset):
            i=start+k
            base=build_prompt(row,'baseline_zh',[])
            picks={}
            for method in ('text_only','joint'):
                indices,scores=retrieved[method]
                picks[method]=[{'bank_id':bank_ids[int(pos)],'caption':captions[int(pos)],
                                 'cosine':float(scores[i,j])} for j,pos in enumerate(indices[i])]
            picks['random']=[{'bank_id':bank_ids[int(pos)],'caption':captions[int(pos)]}
                             for pos in rand_idx[i]]
            prompts={
                'baseline':base,'steering_only':base,
                'text_retrieval':build_prompt(row,'text_only',[p['caption'] for p in picks['text_only']]),
                'visual_retrieval':build_prompt(row,'joint',[p['caption'] for p in picks['joint']]),
                'random_retrieval':build_prompt(row,'random',[p['caption'] for p in picks['random']]),
            }
            prompts.update(text_retrieval_steering=prompts['text_retrieval'],
                           visual_retrieval_steering=prompts['visual_retrieval'],
                           random_retrieval_steering=prompts['random_retrieval'])
            prepared.append({'id':row['id'],'image_pixel_sha256':row['image_pixel_sha256'],
                             'prompts':prompts,'retrieved':picks,
                             'confidence':{m:all_feats[m][i].tolist() for m in ('text_only','joint')}})
        file=args.out/f'prepared_{split}.jsonl'
        if file.exists():
            if read_jsonl(file)!=prepared:raise ValueError('Prepared prompts changed; use fresh OUT')
        else:
            with file.open('w',encoding='utf-8') as f:
                for entry in prepared:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
        print('Prepared',split,len(prepared),'questions, 8 arms',flush=True)


def steering_filename(args):return args.out/f'steering_layer{args.layer}.npz'


def fit_steering(args,cfg,model,processor):
    """Fit one language vector on the SAME numbered Flickr bilingual anchors as W."""
    f=steering_filename(args)
    if f.exists():
        with np.load(f,allow_pickle=False) as z:
            if str(z['config_sha256'])!=digest_object(cfg):raise ValueError('Stale steering direction')
            direction=z['direction'].copy()
        print('Reusing frozen VLM steering direction:',f,flush=True)
        return direction
    with np.load(args.clip_work/'features.npz',allow_pickle=False) as z:
        l_ids=[str(x) for x in z['l_pair_ids']]
        e_ids=[str(x) for x in z['e_pair_ids']]
    if l_ids!=e_ids:raise ValueError('Flickr anchor Chinese/English image IDs not aligned')
    report=json.loads((args.map_dir/'report.json').read_text())
    budget=int(report['config']['budget'])
    with np.load(args.map_dir/f'joint_{args.map_seed}.npz',allow_pickle=False) as z:
        idx=z['anchor_indices']
    with np.load(args.map_dir/f'text_only_{args.map_seed}.npz',allow_pickle=False) as z:
        if not np.array_equal(z['anchor_indices'],idx):
            raise ValueError('Joint and text-only maps are not paired on same anchors')
    if len(idx)!=budget or len(set(idx.tolist()))!=budget:
        raise ValueError('Wrong fitted anchor set')
    en=parse_flickr_captions(args.clip_work/'raw/flickr8kenc.caption.txt')
    zh=parse_flickr_captions(args.clip_work/'raw/flickr8kzhg.caption.txt')
    from vlm import captured_states,inputs,CAPTION_PREFIX
    diffs=[]
    ids=[l_ids[int(i)] for i in idx]
    for j,identifier in enumerate(ids,1):
        image=args.clip_work/'raw/images'/f'{identifier}.jpg'
        if not image.is_file() or identifier not in zh or identifier not in en:
            raise FileNotFoundError(f'Missing bilingual anchor caption/image: {identifier}')
        row={'image':str(image)}
        en_state=captured_states(model,inputs(processor,row,CAPTION_PREFIX+en[identifier]),[args.layer])[args.layer]['text']
        zh_state=captured_states(model,inputs(processor,row,CAPTION_PREFIX+zh[identifier]),[args.layer])[args.layer]['text']
        diffs.append(en_state.astype(np.float64)-zh_state.astype(np.float64))
        if j%10==0 or j==len(ids):print('Flickr steering pairs:',j,'/',len(ids),flush=True)
    mean=np.mean(diffs,axis=0)
    norm=np.linalg.norm(mean)
    if not np.isfinite(norm) or norm<1e-8:raise ValueError('Zero/nonfinite VLM steering direction')
    direction=(mean/norm).astype('float32')
    temp=f.with_suffix('.partial.npz')
    np.savez_compressed(temp,direction=direction,source_ids=np.asarray(ids),
                        layer=np.array(args.layer),norm=np.array(norm),
                        config_sha256=np.asarray(digest_object(cfg)))
    temp.replace(f)
    print('Saved VLM-native steering vector:',f,'original norm=',norm,flush=True)
    return direction


def get_prepared(args,rows,split):
    prepared=read_jsonl(args.out/f'prepared_{split}.jsonl')
    if [x['id'] for x in prepared]!=[x['id'] for x in rows]:
        raise ValueError(f'Stale prepared rows for {split}')
    return {x['id']:x for x in prepared}


def eval_split(args,rows,split,cfg,model,processor,vec):
    from vlm import generate,letter
    prompts=get_prepared(args,rows,split)
    preds={}
    pred_dir=args.out/'predictions';pred_dir.mkdir(exist_ok=True)
    config_sha=digest_object(cfg);vector_sha=sha256(steering_filename(args))
    op=steer_operator(vec,args.alpha,args.max_relative_norm)
    for arm in ARMS:
        path=pred_dir/f'{split}_{arm}.jsonl'
        saved={}
        if path.exists():
            for x in read_jsonl(path):
                if x['id'] in saved:raise ValueError('Duplicate prediction: '+str(path))
                saved[x['id']]=x
        with path.open('a',encoding='utf-8',buffering=1) as f:
            for i,row in enumerate(rows,1):
                r=prompts[row['id']]
                prompt=r['prompts'][arm]
                prompt_sha=hashlib.sha256(prompt.encode()).hexdigest()
                signature={'id':row['id'],'arm':arm,'prompt_sha256':prompt_sha,
                           'image_pixel_sha256':row['image_pixel_sha256'],
                           'answer':row['answer'],'config_sha256':config_sha,
                           'vector_sha256':vector_sha}
                if row['id'] in saved:
                    if any(saved[row['id']].get(k)!=v for k,v in signature.items()):
                        raise ValueError('Stale prediction record: '+path.name+' '+row['id'])
                    continue
                steered=arm=='steering_only' or arm.endswith('_steering')
                out=generate(model,processor,row,prompt,
                             layer=args.layer if steered else None,
                             operator=op if steered else None,
                             max_new_tokens=args.max_new_tokens)
                parsed=letter(out)
                valid=int(parsed in row['allowed'])
                record={**signature,'prediction':out.replace('\n',' '),'parsed':parsed,
                        'valid':valid,'correct':int(valid and parsed==row['answer'])}
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
                saved[row['id']]=record
                if i%20==0 or i==len(rows):
                    f.flush();os.fsync(f.fileno())
                    print(split,arm,i,'/',len(rows),flush=True)
        if set(saved)!={r['id'] for r in rows}:raise ValueError('Predictions not complete for '+arm)
        preds[arm]=saved
    return preds,prompts


def fit_gates(args,rows,preds,prompts,cfg):
    gates={}
    for kind,mapname in [('text','text_only'),('visual','joint')]:
        x=np.asarray([prompts[r['id']]['confidence'][mapname] for r in rows])
        base=[preds['baseline'][r['id']]['correct'] for r in rows]
        steer=[preds['steering_only'][r['id']]['correct'] for r in rows]
        gates[kind]=train_gate(x,base,steer)
    payload={'config_sha256':digest_object(cfg),'steering_sha256':sha256(steering_filename(args)),
             'gate_training_only':'MMBench local TUNE labels, NEVER test',
             'gates':gates}
    file=args.out/'fitted_gates.json'
    if file.exists():
        if json.loads(file.read_text())!=payload:raise ValueError('Fitted gates changed; use fresh OUT')
    else:file.write_text(json.dumps(payload,indent=2,ensure_ascii=False))
    print('Fitted B gates on tune only:',json.dumps(gates,indent=2),flush=True)


def test_summary(args,rows,preds,prompts,cfg):
    fit=json.loads((args.out/'fitted_gates.json').read_text())
    if fit['config_sha256']!=digest_object(cfg) or fit['steering_sha256']!=sha256(steering_filename(args)):
        raise ValueError('Gate from different fit / vector')
    for kind,mapname in [('text','text_only'),('visual','joint')]:
        x=np.asarray([prompts[r['id']]['confidence'][mapname] for r in rows])
        mask=gate_mask(x,fit['gates'][kind])
        arm=kind+'_dynamic_steering'
        preds[arm]=combine_gated(rows,preds['baseline'],preds['steering_only'],mask,arm)
        file=args.out/'predictions'/f'test_{arm}.jsonl'
        lines=[preds[arm][r['id']] for r in rows]
        if file.exists():
            if read_jsonl(file)!=lines:raise ValueError('Gated output changed for '+arm)
        else:
            with file.open('w',encoding='utf-8') as f:
                for item in lines:f.write(json.dumps(item,ensure_ascii=False)+'\n')
    summary=[]
    for arm,d in preds.items():
        correct=sum(d[r['id']]['correct'] for r in rows)
        summary.append({'arm':arm,'n':len(rows),'correct':correct,'accuracy':correct/len(rows)})
    chosen={x['arm']:x['accuracy'] for x in summary}
    synergy=(chosen['visual_retrieval_steering']-chosen['visual_retrieval'])-(chosen['steering_only']-chosen['baseline'])
    comparisons=[]
    for comparison in preds:
        for baseline in ('baseline','steering_only','text_dynamic_steering','visual_retrieval'):
            if comparison==baseline:continue
            comparisons.append({'compared':comparison,'baseline':baseline,
                                **paired_stats(rows,preds[baseline],preds[comparison],seed=args.seed)})
    result={'config_sha256':digest_object(cfg),'test_size':len(rows),
            'gates_train_only':fit['gates'],'summary':summary,
            'visual_retrieval_steering_interaction_pp':100*synergy,
            'paired_differences':comparisons,
            'note':'B binary gate combines deterministic same-prompt baseline/steering generation per item; exact equivalent of binary gate at inference. Test set first 100 previously inspected, new default starts at offset 100. Public DEV local test; not MMBench leaderboard.'}
    target=args.out/'test_results.json'
    if target.exists() and json.loads(target.read_text())!=result:
        raise ValueError('Existing test summary changed; use new OUT')
    target.write_text(json.dumps(result,indent=2,ensure_ascii=False))
    with (args.out/'comparison.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    for row in summary:print(row['arm'],f"{row['correct']}/{row['n']} = {row['accuracy']:.2%}",flush=True)
    print('A interaction visual retrieval x steering:',f'{100*synergy:+.2f} pp',flush=True)
    print('FINAL:',args.out/'comparison.csv',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','prepare','fit','tune','test'],default='all')
    p.add_argument('--clip-work',type=Path,required=True)
    p.add_argument('--map-dir',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',default='google/paligemma2-3b-mix-448')
    p.add_argument('--map-seed',type=int,default=0)
    p.add_argument('--layer',type=int,default=13)
    p.add_argument('--alpha',type=float,default=0.10)
    p.add_argument('--max-relative-norm',type=float,default=0.15)
    p.add_argument('--top-k',type=int,default=2)
    p.add_argument('--max-new-tokens',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tune-limit',type=int,default=80,help='0=full tune split')
    p.add_argument('--test-offset',type=int,default=100,help='skip previously inspected first 100 test items')
    p.add_argument('--test-limit',type=int,default=100,help='0=rest of local test split')
    p.add_argument('--encoder-batch',type=int,default=16)
    p.add_argument('--encoder-device',default='cpu')
    p.add_argument('--clip-device',default='cuda')
    a=p.parse_args()
    if not 0<a.alpha<=a.max_relative_norm<=1 or a.layer<0 or a.top_k<2 or a.max_new_tokens<1 or a.encoder_batch<1 or any(v<0 for v in (a.tune_limit,a.test_limit,a.test_offset,a.map_seed)):
        p.error('Invalid strength/layer/top-k/limits. 0 < alpha <= norm cap <=1; top-k >=2.')
    for attr in ('clip_work','map_dir','data_dir','out'):
        setattr(a,attr,getattr(a,attr).resolve())
    rows,_=validate_data(a)
    cfg=run_config(a,rows)
    config_file(a,cfg,create=a.stage in ('prepare','all'))
    if a.stage in ('prepare','all'):prepare(a,rows,cfg)
    if a.stage=='prepare':return
    if a.stage in ('fit','all') or a.stage in ('tune','test'):
        if not (a.out/'prepared_tune.jsonl').is_file() or not (a.out/'prepared_test.jsonl').is_file():
            raise FileNotFoundError('Run --stage prepare before extracting steering vectors')
    from vlm import load_model
    if a.stage in ('fit','all','tune','test'):
        processor,model=load_model(a.model)
        if a.stage in ('fit','all'):
            vec=fit_steering(a,cfg,model,processor)
        else:
            file=steering_filename(a)
            if not file.is_file():raise FileNotFoundError('Run --stage fit first: '+str(file))
            vec=fit_steering(a,cfg,model,processor)
        if a.stage in ('tune','all'):
            preds,prepared=eval_split(a,rows['tune'],'tune',cfg,model,processor,vec)
            fit_gates(a,rows['tune'],preds,prepared,cfg)
        if a.stage in ('test','all'):
            if not (a.out/'fitted_gates.json').is_file():
                raise FileNotFoundError('Fit gate with --stage tune BEFORE test')
            preds,prepared=eval_split(a,rows['test'],'test',cfg,model,processor,vec)
            test_summary(a,rows['test'],preds,prepared,cfg)


if __name__=='__main__':main()