#!/usr/bin/env python3
"""Build paired EN/ZH local splits for CV-Bench, VSR and open-answer GQA.

Never trains on these benchmarks. Only Tune labels fit dynamic-steering gates.
Machine translation is unreviewed; do not claim human-quality Chinese labels.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,urllib.request,urllib.parse,time
from pathlib import Path
from PIL import Image
from dataset_core import (correct_letter,selected_unique_images,make_prompt,atomic_jsonl,
                          audit_rows,sha256_file)

SOURCES={'cvbench':('nyu-visionx/CV-Bench','test'),
         'vsr':('cambridgeltl/vsr_zeroshot','test'),
         'gqa':('Mineru/GQA','testdev_balanced')}


def records_from_dataset(ds,name):
    """Use only text columns to avoid decoding all 12.6k GQA images in memory."""
    cols={'cvbench':['idx','question','choices','answer','task','source','source_filename','filename'],
          'vsr':['image','image_link','caption','label','relation'],
          'gqa':['question_id','question','answer','image_id','image']}[name]
    meta=ds.select_columns([x for x in cols if x in ds.column_names])
    records=[]
    for j,r in enumerate(meta):
        if name=='cvbench':
            cs=[str(x) for x in r['choices']]
            if not 2<=len(cs)<=6:continue
            image_id=str(r.get('source',''))+'|'+str(r.get('source_filename') or r.get('filename') or r['idx'])
            records.append(dict(id='cv_'+str(r['idx']),image_id=image_id,source_index=j,
                                question_en=str(r['question']),choices_en=cs,
                                answer=correct_letter(r['answer'],cs),answer_type='letter',
                                category=str(r['task']).lower(),source=str(r.get('source',''))))
        elif name=='vsr':
            records.append(dict(id='vsr_'+str(j),image_id=str(r['image']),source_index=j,
                                question_en='Is this statement true in the image? '+str(r['caption']),
                                to_translate=str(r['caption']),choices_en=['True','False'],
                                answer='A' if int(r['label'])==1 else 'B',answer_type='binary',
                                category=str(r.get('relation','spatial')),source='COCO2017',
                                image_link=str(r['image_link'])))
        else:
            if not str(r.get('answer','')).strip():continue
            # GQA has many different QUESTION IDs for the SAME 398 source images.
            # Never group by question_id: that would leak images across Tune/Test.
            source_image_id=r.get('image_id')
            if source_image_id is None or str(source_image_id).strip()=='':
                raw=r.get('image')
                if not isinstance(raw,dict):
                    raise ValueError('GQA requires image_id or a raw image bytes/path column')
                original=raw.get('bytes')
                if original is None:
                    image_path=raw.get('path')
                    if not image_path:
                        raise ValueError('GQA image lacks both bytes and path')
                    original=Path(image_path).read_bytes()
                source_image_id='sha256:'+hashlib.sha256(original).hexdigest()
            records.append(dict(id='gqa_'+str(j),image_id=str(source_image_id),source_index=j,
                                question_en=str(r['question']),answer=str(r['answer']).strip(),
                                answer_type='short',choices_en=[],category='open_answer',source='GQA testdev_balanced'))
    return records


def _valid_image(path):
    try:
        with Image.open(path) as im:im.verify()
        return True
    except (OSError,ValueError):return False


def save_image(ds,row,name,image_dir):
    image_dir.mkdir(parents=True,exist_ok=True)
    dest=image_dir/(hashlib.sha256(row['image_id'].encode()).hexdigest()[:24]+'.png')
    if dest.exists() and _valid_image(dest):return dest
    if name=='vsr':
        old=row['image_link']
        parsed=urllib.parse.urlparse(old)
        # Only allow the known COCO bucket, fixed split, numeric JPG filename.
        import re
        match=re.fullmatch(r'/(train2017|val2017)/(\d{12}\.jpg)',parsed.path)
        if parsed.hostname!='images.cocodataset.org' or parsed.scheme not in ('http','https') or not match:
            raise ValueError('Unexpected VSR COCO image URL '+old)
        split,filename=match.groups()
        # Optional official COCO cache. Never silently substitute a different
        # image: the actual filename and split must match the VSR link.
        local_root=os.environ.get('COCO_IMAGE_ROOT','').strip()
        local=Path(local_root)/split/filename if local_root else None
        if local is not None and local.is_file() and _valid_image(local):
            with Image.open(local) as im:im.convert('RGB').save(dest)
        else:
            # COCO's official download page documents the public GCS bucket
            # gs://images.cocodataset.org. Its HTTPS endpoint avoids the
            # images.cocodataset.org certificate-name mismatch on some pods.
            rel=f'{split}/{filename}'
            urls=[f'https://storage.googleapis.com/images.cocodataset.org/{rel}',
                  f'https://images.cocodataset.org/{rel}']
            last_errors=[]
            from io import BytesIO
            for url in urls:
                for attempt in range(2):
                    try:
                        req=urllib.request.Request(url,headers={'User-Agent':'Rosetta-CrossBenchmark/1.0'})
                        with urllib.request.urlopen(req,timeout=40) as resp:
                            content=resp.read(12*1024*1024+1)
                        if len(content)>12*1024*1024:
                            raise ValueError('Unexpectedly large COCO JPEG')
                        with Image.open(BytesIO(content)) as im:
                            im.verify()
                        with Image.open(BytesIO(content)) as im:
                            im.convert('RGB').save(dest)
                        break
                    except (OSError,ValueError) as exc:
                        last_errors.append(f'{url}: {type(exc).__name__}: {exc}')
                        if attempt==0:time.sleep(1)
                if dest.exists() and _valid_image(dest):break
            else:
                hint=('Set COCO_IMAGE_ROOT=/path/to/coco where '
                      'train2017/ and val2017/ contain original COCO JPGs; '
                      'or retry when the official GCS mirror is reachable.')
                raise RuntimeError('VSR COCO image download failed for '+rel+'\n'
                                   +'\n'.join(last_errors)+'\n'+hint)
    else:
        img=ds[int(row['source_index'])]['image']
        if isinstance(img,dict):
            from io import BytesIO
            img=Image.open(BytesIO(img['bytes'])) if img.get('bytes') else Image.open(img['path'])
        img.convert('RGB').save(dest)
    if not _valid_image(dest):raise ValueError('Corrupted benchmark image '+str(dest))
    return dest


def pixel_hash(path):
    with Image.open(path) as im:
        rgb=im.convert('RGB')
        return hashlib.sha256(f'{rgb.size}'.encode()+rgb.tobytes()).hexdigest()


class NLLB:
    def __init__(self,model_id='facebook/nllb-200-distilled-600M',device='cuda',batch_size=8):
        import torch
        from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
        self.torch=torch;self.device=device;self.batch=batch_size
        self.tokenizer=AutoTokenizer.from_pretrained(model_id,src_lang='eng_Latn')
        self.model=AutoModelForSeq2SeqLM.from_pretrained(model_id).eval().to(device)
        self.target=self.tokenizer.convert_tokens_to_ids('zho_Hans')
        if self.target==self.tokenizer.unk_token_id:raise ValueError('NLLB tokenizer lacks zho_Hans')
    def translate(self,strings):
        answers=[]
        for i in range(0,len(strings),self.batch):
            x=self.tokenizer(strings[i:i+self.batch],return_tensors='pt',padding=True,
                             truncation=True,max_length=256).to(self.device)
            with self.torch.inference_mode():
                tokens=self.model.generate(**x,forced_bos_token_id=self.target,
                                           max_new_tokens=130,num_beams=3)
            answers.extend(self.tokenizer.batch_decode(tokens,skip_special_tokens=True))
        return answers


def translate_selected(rows,data_dir,model,device,batch_size):
    cache_path=data_dir/'translation_cache.json'
    cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.is_file() else {}
    to_translate=[]
    for r in rows:
        if r['answer_type']=='binary':
            texts=[r['to_translate']]
        else:
            texts=[r['question_en']]+[c for c in r['choices_en'] if not c.strip().isnumeric()]
        for s in texts:
            if s not in cache and s not in to_translate:to_translate.append(s)
    if to_translate:
        print(f'Translating {len(to_translate)} unique EN strings to Chinese with {model}',flush=True)
        translator=NLLB(model,device,batch_size)
        for i in range(0,len(to_translate),64):
            batch=to_translate[i:i+64]
            zh=translator.translate(batch)
            for a,b in zip(batch,zh):
                if not b.strip():raise ValueError('Empty translation of '+repr(a))
                cache[a]=b.strip()
            temp=cache_path.with_suffix('.tmp')
            temp.write_text(json.dumps(cache,ensure_ascii=False,sort_keys=True),encoding='utf-8')
            temp.replace(cache_path)
            print('Translated',min(i+64,len(to_translate)),'/',len(to_translate),flush=True)
        del translator
        try:
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
        except ImportError:pass
    return cache


def _curated(path):
    from dataset_core import jsonl
    items=jsonl(path)
    records=[]
    for j,r in enumerate(items):
        if not {'en','zh'}<=set(r.get('questions',{})):
            raise ValueError('Curated CV row lacks EN/ZH prompts')
        image=Path(r['image'])
        if not image.is_absolute():image=Path(path).parent/image
        records.append(dict(id=str(r.get('id','curated_'+str(j))),image_id=str(image.resolve()),
                            question_en=r['questions']['en'],question_zh=r['questions']['zh'],
                            image_path=str(image.resolve()),answer=str(r['answer']),
                            answer_type='letter',category=str(r.get('task','unknown')),
                            source=str(r.get('source','curated_cvbench')),choices_en=[]))
    return records


def prepare(args):
    out=args.data_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    manifest_file=out/'manifest.json'
    if manifest_file.exists():
        old=json.loads(manifest_file.read_text(encoding='utf-8'))
        opts={k:getattr(args,k) for k in ('benchmark','tune','test','seed')}
        if any(old['requested'][k]!=v for k,v in opts.items()):
            raise ValueError('Existing data settings differ. Use a fresh DATA_DIR.')
        for split in ('tune','test'):
            if sha256_file(out/f'{split}.jsonl')!=old['sha256'][split]:
                raise ValueError('Dataset file changed: '+split)
        print('Reusing prepared',args.benchmark,old['counts'],flush=True)
        return
    if args.cv_curated:
        if args.benchmark!='cvbench':raise ValueError('--cv-curated only for CV-Bench')
        source_records=_curated(args.cv_curated)
        ds=None
    else:
        from datasets import load_dataset
        ds_name,split=SOURCES[args.benchmark]
        print('Loading dataset',ds_name,split,flush=True)
        ds=load_dataset(ds_name,split=split)
        if args.benchmark=='gqa' and 'image_id' not in ds.column_names:
            # Hash original JPEG bytes, not question_id. Do not decode 12.6k
            # repeated PIL images just to derive 398 unique image IDs.
            from datasets import Image as HFImage
            ds=ds.cast_column('image',HFImage(decode=False))
        source_records=records_from_dataset(ds,args.benchmark)
    selection=selected_unique_images(source_records,args.tune,args.test,args.seed)
    all_records=selection['tune']+selection['test']
    if args.cv_curated:
        translated=False
        cache={}
    else:
        cache=translate_selected(all_records,out,args.translation_model,args.translation_device,args.translation_batch)
        translated=True
    rows={}
    for split,src in selection.items():
        items=[]
        for i,r in enumerate(src,1):
            img=Path(r['image_path']) if args.cv_curated else save_image(ds,r,args.benchmark,out/'images')
            if not img.is_file():raise FileNotFoundError(img)
            if args.cv_curated:
                prompts={'en':r['question_en'],'zh':r['question_zh']}
                stem_zh=r['question_zh'].splitlines()[1] if len(r['question_zh'].splitlines())>1 else r['question_zh']
                stem_en=r['question_en'].splitlines()[1] if len(r['question_en'].splitlines())>1 else r['question_en']
                answer=r['answer'].strip('(). ').upper()
                allowed=list('ABCDEF')
            else:
                if r['answer_type']=='binary':
                    stem_en=r['question_en'];stem_zh='图中的下列陈述正确吗？ '+cache[r['to_translate']]
                    choices_zh=['正确','错误']
                else:
                    stem_en=r['question_en'];stem_zh=cache[r['question_en']]
                    choices_zh=[c if c.strip().isnumeric() else cache[c] for c in r['choices_en']]
                prompts={'en':make_prompt(stem_en,'en',r['answer_type'],r['choices_en']),
                         'zh':make_prompt(stem_zh,'zh',r['answer_type'],choices_zh)}
                answer=r['answer'];allowed=list('ABCDEF'[:len(r['choices_en'])]) if r['answer_type']!='short' else []
            items.append(dict(id=args.benchmark+'_'+r['id'],image=str(img.resolve()),
                              image_pixel_sha256=pixel_hash(img),source_image_id=r['image_id'],
                              benchmark=args.benchmark,split=split,category=r['category'],source=r['source'],
                              questions=prompts,question_stems={'en':stem_en,'zh':stem_zh},
                              answer=answer,allowed=allowed,answer_type=r['answer_type']))
            if i%25==0 or i==len(src):print(args.benchmark,split,'prepared',i,'/',len(src),flush=True)
        audit_rows(items);rows[split]=items
    hashes={x['image_pixel_sha256'] for x in rows['tune']}&{x['image_pixel_sha256'] for x in rows['test']}
    if hashes:raise ValueError('TUNE/TEST same image bytes, even though IDs differ')
    for split,items in rows.items():atomic_jsonl(out/f'{split}.jsonl',items)
    with (out/'translation_audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['id','benchmark','category','en','zh','answer'])
        w.writeheader()
        for r in (rows['tune']+rows['test'])[:60]:
            w.writerow({'id':r['id'],'benchmark':args.benchmark,'category':r['category'],
                        'en':r['questions']['en'],'zh':r['questions']['zh'],'answer':r['answer']})
    manifest={'requested':{k:getattr(args,k) for k in ('benchmark','tune','test','seed')},
              'source':str(args.cv_curated) if args.cv_curated else SOURCES[args.benchmark][0],
              'original_split':'user_curated' if args.cv_curated else SOURCES[args.benchmark][1],
              'translation':{'machine_translated':translated,'model':args.translation_model if translated else None,
                             'human_verified':False if translated else 'user_supplied_not_independently_verified'},
              'protocol':'paired_EN_ZH_one_question_per_unique_image_local_image_disjoint_v1',
              'counts':{k:len(v) for k,v in rows.items()},
              'sha256':{k:sha256_file(out/f'{k}.jsonl') for k in rows}}
    manifest_file.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Prepared',args.benchmark,'->',out,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--benchmark',choices=list(SOURCES),required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--tune',type=int,default=20)
    p.add_argument('--test',type=int,default=60)
    p.add_argument('--seed',type=int,default=20261128)
    p.add_argument('--translation-model',default='facebook/nllb-200-distilled-600M')
    p.add_argument('--translation-device',default='cuda')
    p.add_argument('--translation-batch',type=int,default=8)
    p.add_argument('--cv-curated',type=Path,default=None,
                   help='Use your existing EN/ZH CV-Bench visual_eval.jsonl, no retranslation')
    args=p.parse_args()
    if args.tune<2 or args.test<2 or args.translation_batch<1:p.error('Invalid sizes')
    prepare(args)
if __name__=='__main__':main()