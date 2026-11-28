#!/usr/bin/env python3
"""Make German/French synthetic parallel views of an existing, frozen Flickr8K-CN split.

Only train splits are used to fit PCA/maps; test translation uses held-out texts.
Machine translation is explicitly NOT an independently collected low-resource corpus.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'visual_anchor'))

MODELS={'de':'deepset/gbert-base','fr':'camembert-base'}
NLLB_CODES={'de':'deu_Latn','fr':'fra_Latn'}


def atomic_json(p,obj):
    tmp=p.with_name(p.name+'.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(p)


def select_texts(features,english_captions):
    ids={name:list(map(str,features[name+'_ids'])) for name in ('l_pair','l_pool','e_test')}
    for key in ids:
        if len(ids[key])!=len(set(ids[key])):raise ValueError('Duplicate input IDs')
    if (set(ids['l_pair'])|set(ids['l_pool']))&set(ids['e_test']):
        raise ValueError('Train/test caption IDs overlap')
    text={key:[english_captions[(i,0)] for i in rows] for key,rows in ids.items()}
    return text,ids


def translate(texts,language,cache_file,device='cuda',batch_size=16):
    cache=json.loads(cache_file.read_text(encoding='utf-8')) if cache_file.exists() else {}
    todo=list(dict.fromkeys(s for seq in texts.values() for s in seq if s not in cache))
    if todo:
        from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
        import torch
        model_id='facebook/nllb-200-distilled-600M'
        tokenizer=AutoTokenizer.from_pretrained(model_id,src_lang='eng_Latn')
        model=AutoModelForSeq2SeqLM.from_pretrained(model_id).eval().to(device)
        lang_id=tokenizer.convert_tokens_to_ids(NLLB_CODES[language])
        if lang_id==tokenizer.unk_token_id:raise RuntimeError('Missing NLLB language code')
        for j in range(0,len(todo),batch_size):
            part=todo[j:j+batch_size]
            inputs=tokenizer(part,padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
            with torch.inference_mode():
                gen=model.generate(**inputs,forced_bos_token_id=lang_id,max_new_tokens=130,num_beams=3)
            out=tokenizer.batch_decode(gen,skip_special_tokens=True)
            if len(out)!=len(part) or not all(s.strip() for s in out):
                raise ValueError('Failed language translation')
            cache.update({src:trg.strip() for src,trg in zip(part,out)})
            if (j//batch_size)%10==0 or j+batch_size>=len(todo):
                atomic_json(cache_file,cache)
                print('NLLB',language,min(j+batch_size,len(todo)),'/',len(todo),flush=True)
        del model,tokenizer
        if torch.cuda.is_available():torch.cuda.empty_cache()
    return {name:[cache[t] for t in vals] for name,vals in texts.items()}


def encode(texts,language,device='cuda',batch_size=32):
    from transformers import AutoTokenizer,AutoModel
    import torch
    model_id=MODELS[language]
    tok=AutoTokenizer.from_pretrained(model_id,trust_remote_code=False)
    model=AutoModel.from_pretrained(model_id,trust_remote_code=False).eval().to(device)
    arrays={}
    for name,items in texts.items():
        parts=[]
        for j in range(0,len(items),batch_size):
            chunk=items[j:j+batch_size]
            batch=tok(chunk,padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
            with torch.inference_mode():
                hidden=model(**batch).last_hidden_state.float()
                mask=batch['attention_mask'].unsqueeze(-1)
                vector=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
                parts.append(vector.cpu().numpy())
            if j+batch_size>=len(items):print('Encoded',language,name,len(items),flush=True)
        arrays[name]=np.concatenate(parts).astype('float32')
    return arrays


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--languages',nargs='+',choices=sorted(MODELS),default=['de'])
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.batch_size<1:p.error('Invalid batch size')
    data_path=args.work/'features.npz'
    if not data_path.is_file():raise FileNotFoundError(data_path)
    with np.load(data_path,allow_pickle=False) as f:inputs={k:f[k] for k in ('l_pair_ids','l_pool_ids','e_test_ids')}
    from prepare_real import parse_captions
    captions=parse_captions((args.work/'raw'/'flickr8kenc.caption.txt').read_text(encoding='utf-8'))
    texts,ids=select_texts(inputs,captions)
    for lang in args.languages:
        path=args.out/f'{lang}_features.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                for key in ('l_pair','l_pool','e_test'):
                    if not np.array_equal(z[key+'_ids'],np.asarray(ids[key])):
                        raise ValueError('Stale '+str(path)+' source IDs differ')
            print('Reusing',path,flush=True);continue
        target_dir=args.out/lang;target_dir.mkdir(exist_ok=True)
        translated=translate(texts,lang,target_dir/'translations.json',args.device,args.batch_size)
        en_src={key:hashlib.sha256('\n'.join(items).encode()).hexdigest() for key,items in texts.items()}
        meta={'language':lang,'encoder':MODELS[lang],
              'encoder_pooling':'attention_mask_mean_last_hidden_state',
              'translation':'facebook/nllb-200-distilled-600M',
              'source_text_sha256':en_src,
              'provenance':'NLLB synthetic translated English captions; NOT native-authored descriptions'}
        emb=encode(translated,lang,args.device,args.batch_size)
        payload={key:emb[key] for key in emb}
        payload.update({key+'_ids':np.asarray(ids[key]) for key in ids})
        payload['metadata']=np.asarray(json.dumps(meta,ensure_ascii=False))
        tmp=path.with_suffix('.partial.npz');np.savez_compressed(tmp,**payload);tmp.replace(path)
        with (target_dir/'translation_audit.tsv').open('w',encoding='utf-8') as f:
            f.write('source_split\tenglish\ttranslation\n')
            for key in texts:
                for en,tr in list(zip(texts[key],translated[key]))[:15]:
                    f.write(key+'\t'+en.replace('\t',' ')+'\t'+tr.replace('\t',' ')+'\n')
        print('Saved independent monolingual features:',path,flush=True)

if __name__=='__main__':main()