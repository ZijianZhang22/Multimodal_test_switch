#!/usr/bin/env python3
"""Run the actual upstream GPA/GCPA/GCCA classes on the prepared matched feature bundle.
Run inside upstream's uv environment. No modifications to upstream methods.
"""
import argparse,csv,json,subprocess
from pathlib import Path
import numpy as np
import torch
from cycloreps.translator.gpa import GeneralizedProcrustesTranslator
from cycloreps.translator.gcca import GeneralizedCCATranslator

def save(path,rows):
    t=path.with_suffix(".tmp")
    with t.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(path)

def metrics(x,y):
    x=torch.nn.functional.normalize(x,dim=1);y=torch.nn.functional.normalize(y,dim=1)
    s=x@y.T
    k=min(10,s.shape[0])
    r=s.topk(k,dim=1).indices
    match=r==torch.arange(len(x),device=x.device)[:,None]
    return {f"R@{i}":float(match[:,:i].any(1).float().mean()) for i in (1,5,10)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("/workspace/audio_paper_compare"))
    p.add_argument("--dims",type=int,nargs="+",default=[256,512])
    p.add_argument("--budgets",type=int,nargs="+",default=[1000])
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--gc-epochs",type=int,default=50)
    p.add_argument("--gc-steps",type=int,default=200)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    out=a.data/"official";out.mkdir(exist_ok=True)
    (out/"COMPLETE").unlink(missing_ok=True)
    import cycloreps
    source=Path(cycloreps.__file__).resolve()
    try: commit=subprocess.check_output(["git","-C",str(source.parent),"rev-parse","HEAD"],text=True).strip()
    except Exception:commit="unknown"
    (out/"protocol.json").write_text(json.dumps({"upstream_commit":commit,"source":str(source),
        "dims":a.dims,"budgets":a.budgets,"seed":a.seed,"gc_epochs":a.gc_epochs,"gc_steps":a.gc_steps,
        "gc_tau":.08,"gc_lam":.7,"note":"Official classes, our preaggregated cached features and smaller train split; not exact paper reproduction. Cosine retrieval, both universe and transformed. Fully paired four-view supervision."},indent=2))
    torch.set_num_threads(4)
    names=("audio","bert","clip","dino");rows=[]
    for dim in a.dims:
        with np.load(a.data/f"official_input_{dim}.npz",allow_pickle=False) as f:
            train={l:torch.from_numpy(f[l+"_train"]).float().to(a.device) for l in names}
            test={l:torch.from_numpy(f[l+"_test"]).float().to(a.device) for l in names}
            if set(f["train_ids"])&set(f["test_ids"]):raise ValueError("Train/test overlap")
        total=len(train["audio"])
        for n in sorted(set([v for v in a.budgets if v<=total]+[total])):
            fit={l:x[:n] for l,x in train.items()}
            for name in ("GPA","GCCA","GCPA"):
                torch.manual_seed(a.seed)
                if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
                if name=="GCCA":
                    t=GeneralizedCCATranslator(device=a.device)
                else:
                    t=GeneralizedProcrustesTranslator(device=a.device,max_iter=100,tol=1e-8,
                        gc_enabled=name=="GCPA",gc_epochs=a.gc_epochs,gc_steps_per_epoch=a.gc_steps,
                        gc_batch_size=4096,gc_lr=.002,gc_weight_decay=.0001,gc_hidden_mult=2.,
                        gc_dropout=0.,gc_val_fraction=.1,gc_tau=.08,gc_lam=.7,gc_val_batches=50)
                t.fit(fit)
                with torch.no_grad():
                    u={l:t.to_universe(test[l],src=l) for l in names}
                    for s in names:
                        for v in names:
                            if s==v:continue
                            row={"method":name,"dim":dim,"train_pairs":n,"direction":s+"->"+v,
                                 "n_gallery":len(test[v])}
                            rows.append(dict(row,space="universe",**metrics(u[s],u[v])))
                            translated=t.transform(test[s],src=s,tgt=v)
                            mu=fit[v].mean(0);std=fit[v].std(0,unbiased=False)+1e-8
                            rows.append(dict(row,space="transformed",**metrics((translated-mu)/std,(test[v]-mu)/std)))
                save(out/"retrieval.csv",rows)
                print("OFFICIAL",dim,n,name,"complete",flush=True)
                del t,u
                if torch.cuda.is_available():torch.cuda.empty_cache()
    (out/"COMPLETE").touch()
    print("COMPLETE official GPA/GCCA/GCPA",flush=True)

if __name__=="__main__":main()
