#!/usr/bin/env python3
"""Summarize completed XM3600 dimension, frame and image-anchor sweeps."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(root: Path, split: str):
    grouped = defaultdict(list)
    for filename in sorted(root.glob('d*/image_anchor_*/'+split+'_image_anchor_retrieval.csv')):
        try:
            dim=int(filename.parent.parent.name.removeprefix('d'))
        except ValueError:
            continue
        frame=filename.parent.name.removeprefix('image_anchor_')
        with filename.open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                key=(dim,frame,int(row['de_text_pairs']),int(row['image_pairs']),
                     row['method'],row['condition'],row['direction'])
                grouped[key].append((int(row['seed']),float(row['R@1']),
                                     float(row['R@5']),float(row['R@10'])))
    result=[]
    for (dim,frame,de_pairs,image_pairs,method,condition,direction),values in sorted(grouped.items()):
        seeds=[s for s,*_ in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError('Duplicate seed in '+str((dim,frame,de_pairs,image_pairs,method,condition,direction)))
        result.append({
            'dim':dim, 'pivot_frame':frame, 'zh_text_pairs':50,
            'de_text_pairs':de_pairs, 'image_pairs':image_pairs, 'method':method,
            'condition':condition,'direction':direction,'seeds':len(seeds),
            'R@1_mean_pct':round(100*statistics.mean(x[1] for x in values),4),
            'R@1_std_pct':round(100*statistics.stdev(x[1] for x in values),4)
                if len(values)>1 else '',
            'R@5_mean_pct':round(100*statistics.mean(x[2] for x in values),4),
            'R@10_mean_pct':round(100*statistics.mean(x[3] for x in values),4)
        })
    return result


def save(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--split',choices=('val','test'),default='val')
    args=p.parse_args()
    rows=summarize(args.root,args.split)
    if not rows:raise FileNotFoundError('No completed result CSV in '+str(args.root))
    save(args.root/(args.split+'_dimension_sweep_summary.csv'),rows)
    ranked=[r for r in rows if r['direction']=='ZH-DE' and r['de_text_pairs']==100]
    ranked.sort(key=lambda row:row['R@1_mean_pct'],reverse=True)
    save(args.root/(args.split+'_zh_de_top.csv'),ranked)
    print('Summarized',len(rows),'rows')
    for r in ranked[:12]:
        print(f"d={r['dim']:3d} pivot={r['pivot_frame']:6s} image_pairs={r['image_pairs']:3d} "
              f"{r['method']:14s} {r['condition']:16s} "
              f"R@1={r['R@1_mean_pct']:.2f}% seeds={r['seeds']}")


if __name__=='__main__':
    main()
