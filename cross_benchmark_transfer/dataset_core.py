"""Pure validation / selection / prompt / scoring for paired EN-ZH VQA datasets."""
from __future__ import annotations
import hashlib, json, random, re, string
from collections import defaultdict
from pathlib import Path

PREFIX = 'answer en '


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def atomic_jsonl(path, items):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in items)
    if path.exists():
        if path.read_text(encoding='utf-8')!=data:
            raise ValueError('Different data already in '+str(path))
        return
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(data,encoding='utf-8');temp.replace(path)


def correct_letter(answer,choices):
    m=re.fullmatch(r'\(?([A-Ha-h])\)?[.)]?',str(answer).strip())
    if m and ord(m.group(1).upper())-65<len(choices):return m.group(1).upper()
    for i,c in enumerate(choices):
        if str(answer).strip().casefold()==str(c).strip().casefold():return chr(65+i)
    raise ValueError(f'Cannot identify letter for {answer!r}, choices={choices!r}')


def selected_unique_images(records,n_tune,n_test,seed):
    """One question per source-image ID, deterministic local split. Never split an image."""
    if n_tune<2 or n_test<2:raise ValueError('Tune and test must each contain >=2 examples')
    groups=defaultdict(list)
    for x in records:
        if not x['image_id'] or not x['question_en'] or not x['answer']:
            raise ValueError('Incomplete benchmark row')
        groups[str(x['image_id'])].append(x)
    rng=random.Random(seed)
    images=sorted(groups)
    rng.shuffle(images)
    if len(images)<n_tune+n_test:
        raise ValueError(f'Only {len(images)} distinct images; need {n_tune+n_test}')
    selected=[]
    for image_id in images[:n_tune+n_test]:
        rows=sorted(groups[image_id],key=lambda x:x['id'])
        selected.append(rows[rng.randrange(len(rows))])
    return {'tune':selected[:n_tune],'test':selected[n_tune:]}


def make_prompt(question,language,answer_type,choices=None):
    if answer_type=='short':
        instr='Answer the question using one short English word or phrase only.' if language=='en' else '请根据图片作答。只输出简短的英文单词或短语，不要解释。'
        return PREFIX+instr+'\n'+question
    if answer_type not in ('letter','binary'):
        raise ValueError('Unknown answer type')
    if not choices or not 2<=len(choices)<=6:
        raise ValueError('Multiple choice expects 2-6 choices')
    instr='Select the correct option. Output only one capital letter.' if language=='en' else '根据图片选择正确选项，只输出一个大写英文字母。'
    body='\n'.join(f'({chr(65+i)}) {v}' for i,v in enumerate(choices))
    return PREFIX+instr+'\n'+question+'\n'+body


def retrieval_prompt(base, snippets, answer_type):
    if not snippets:raise ValueError('At least one language hint expected')
    hints='\n'.join(f'[{i+1}] {str(s).strip()[:240]}' for i,s in enumerate(snippets))
    ending='Output the correct option letter only.' if answer_type!='short' else 'Output a short English answer only.'
    return (base+'\nEnglish descriptions of OTHER, unrelated training images (language cues, NOT facts about this image):\n'
            +hints+'\nDo NOT infer current-image content from these descriptions. '+ending)


def normalized_short(text):
    s=str(text).lower().strip().replace('’',"'")
    # GQA pilot: deterministic normalized exact-match, NOT official GQA evaluation metric.
    s=re.sub(r'[^\w\s]', ' ',s,flags=re.UNICODE)
    s=re.sub(r'\b(a|an|the)\b',' ',s)
    s=re.sub(r'\s+',' ',s).strip()
    return s


def parse_prediction(text,answer_type):
    s=str(text).strip()
    if answer_type=='short':
        return normalized_short(s.splitlines()[0] if s else '')
    for regex in (r'^\s*\(?([A-Fa-f])\)?(?=\W|$)',r'^\s*(?:answer|option|choice|答案|选项)\s*[:：]?\s*\(?([A-Fa-f])\)?(?=\W|$)'):
        m=re.match(regex,s,re.I)
        if m:return m.group(1).upper()
    return ''


def score(pred,answer,answer_type):
    a=normalized_short(answer) if answer_type=='short' else answer
    return int(bool(pred) and pred==a)


def audit_rows(rows):
    ids=set()
    for r in rows:
        if r['id'] in ids:raise ValueError('Duplicate ID '+r['id'])
        ids.add(r['id'])
        if r['answer_type'] in ('letter','binary') and r['answer'] not in r['allowed']:
            raise ValueError('Bad answer letter '+r['id'])
        if r['answer_type']=='short' and not normalized_short(r['answer']):raise ValueError('Empty GQA answer')
        for lang in ('en','zh'):
            if not r['questions'][lang].strip():raise ValueError('Empty translation for '+r['id'])
        if not Path(r['image']).is_file():raise FileNotFoundError(r['image'])
    return True