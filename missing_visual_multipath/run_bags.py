#!/usr/bin/env python3
"""Budget-aware Geometry Selection (BAGS), fixed rule, no downstream-label tuning.
Flickr8K observed pairs; CIFAR-10 previous 9000 and new CIFAR-100 10000.
All PCA dimensions use nested prefixes of the same training-only PCA basis.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","PIVOT_THREADS"):
    os.environ[key]=os.environ.get("OEAA_THREADS","4")
import argparse,itertools,json,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from run_pivot_fusion import METHODS,fit,unit,cosine,ranks,reliability

def distortion(x,w):
    before=unit(x);after=unit(x@w)
    delta=before@before.T-after@after.T
    np.fill_diagonal(delta,0.)
    return float(np.sqrt(np.sum(delta**2)/(len(x)*(len(x)-1))))

def choose(q,g,beta):
    return max(METHODS,key=lambda m:q[m]-beta*g[m])

def edge(x,y,seed,kind):
    n,d=x.shape
    nv=max(2,n//5)
    perm=np.random.default_rng(seed).permutation(n)
    tr,va=perm[nv:],perm[:nv]
    q={};g={};maps={}
    for m in METHODS:
        w=fit(x[tr],y[tr],m)
        q[m]=reliability(ranks(cosine(x[va]@w,y[va])))
        g[m]=distortion(x[va],w)
        maps[m]=fit(x,y,m)
    ratio=len(tr)/d
    factor=ratio/(1+ratio)
    base=.5 if kind=="visual" else .1
    beta=base*factor
    choices={"local":choose(q,g,0.),"budget":choose(q,g,beta),
             "constant":choose(q,g,base),"uniform":choose(q,g,.5*factor)}
    return maps,choices,q,g,beta,ratio

def selection_flags(candidate,choices):
    # Prefix flags so the policy named budget cannot collide with pair budget.
    return {"selected_"+policy:int(candidate==chosen) for policy,chosen in choices.items()}

def self_test():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(100,8))
    w=np.linalg.qr(rng.normal(size=(8,8)))[0]
    assert distortion(x,w)<1e-10
    assert distortion(x,np.diag(np.arange(1,9)))>.01
    maps,c,q,g,beta,ratio=edge(x,x@w,1,"visual")
    assert set(maps)==set(METHODS) and all(v in METHODS for v in c.values())
    assert 0<beta<.5 and ratio==10
    assert g["orth"]<1e-10 and c["budget"]=="orth"
    row=dict(budget=100,**selection_flags("orth",c))
    assert row["budget"]==100 and row["selected_budget"]==1
    assert set(selection_flags("orth",c))=={"selected_local","selected_budget","selected_constant","selected_uniform"}
    assert choose(dict.fromkeys(METHODS,1.),dict.fromkeys(METHODS,0.),1.)=="orth"
    print("BAGS synthetic checks passed",flush=True)

# Fixed class-name dictionary, keyed by dataset class name (no target images or labels).
C100="""apple|苹果|Apfel|pomme
aquarium_fish|观赏鱼|Aquarienfisch|poisson d'aquarium
baby|婴儿|Baby|bébé
bear|熊|Bär|ours
beaver|海狸|Biber|castor
bed|床|Bett|lit
bee|蜜蜂|Biene|abeille
beetle|甲虫|Käfer|coléoptère
bicycle|自行车|Fahrrad|vélo
bottle|瓶子|Flasche|bouteille
bowl|碗|Schüssel|bol
boy|男孩|Junge|garçon
bridge|桥|Brücke|pont
bus|公共汽车|Bus|bus
butterfly|蝴蝶|Schmetterling|papillon
camel|骆驼|Kamel|chameau
can|罐头|Dose|boîte de conserve
castle|城堡|Burg|château
caterpillar|毛毛虫|Raupe|chenille
cattle|牛|Rind|bovin
chair|椅子|Stuhl|chaise
chimpanzee|黑猩猩|Schimpanse|chimpanzé
clock|钟|Uhr|horloge
cloud|云|Wolke|nuage
cockroach|蟑螂|Kakerlake|cafard
couch|沙发|Sofa|canapé
crab|螃蟹|Krabbe|crabe
crocodile|鳄鱼|Krokodil|crocodile
cup|杯子|Tasse|tasse
dinosaur|恐龙|Dinosaurier|dinosaure
dolphin|海豚|Delfin|dauphin
elephant|大象|Elefant|éléphant
flatfish|比目鱼|Plattfisch|poisson plat
forest|森林|Wald|forêt
fox|狐狸|Fuchs|renard
girl|女孩|Mädchen|fille
hamster|仓鼠|Hamster|hamster
house|房子|Haus|maison
kangaroo|袋鼠|Känguru|kangourou
keyboard|键盘|Tastatur|clavier
lamp|灯|Lampe|lampe
lawn_mower|割草机|Rasenmäher|tondeuse à gazon
leopard|豹子|Leopard|léopard
lion|狮子|Löwe|lion
lizard|蜥蜴|Eidechse|lézard
lobster|龙虾|Hummer|homard
man|男人|Mann|homme
maple_tree|枫树|Ahorn|érable
motorcycle|摩托车|Motorrad|moto
mountain|山|Berg|montagne
mouse|老鼠|Maus|souris
mushroom|蘑菇|Pilz|champignon
oak_tree|橡树|Eiche|chêne
orange|橙子|Orange|orange
orchid|兰花|Orchidee|orchidée
otter|水獭|Otter|loutre
palm_tree|棕榈树|Palme|palmier
pear|梨|Birne|poire
pickup_truck|皮卡车|Pickup|pick-up
pine_tree|松树|Kiefer|pin
plain|平原|Ebene|plaine
plate|盘子|Teller|assiette
poppy|罂粟花|Mohnblume|coquelicot
porcupine|豪猪|Stachelschwein|porc-épic
possum|负鼠|Opossum|opossum
rabbit|兔子|Kaninchen|lapin
raccoon|浣熊|Waschbär|raton laveur
ray|鳐鱼|Rochen|raie
road|道路|Straße|route
rocket|火箭|Rakete|fusée
rose|玫瑰|Rose|rose
sea|海洋|Meer|mer
seal|海豹|Robbe|phoque
shark|鲨鱼|Hai|requin
shrew|鼩鼱|Spitzmaus|musaraigne
skunk|臭鼬|Stinktier|moufette
skyscraper|摩天大楼|Wolkenkratzer|gratte-ciel
snail|蜗牛|Schnecke|escargot
snake|蛇|Schlange|serpent
spider|蜘蛛|Spinne|araignée
squirrel|松鼠|Eichhörnchen|écureuil
streetcar|有轨电车|Straßenbahn|tramway
sunflower|向日葵|Sonnenblume|tournesol
sweet_pepper|甜椒|Paprika|poivron
table|桌子|Tisch|table
tank|坦克|Panzer|char d'assaut
telephone|电话|Telefon|téléphone
television|电视|Fernseher|téléviseur
tiger|老虎|Tiger|tigre
tractor|拖拉机|Traktor|tracteur
train|火车|Zug|train
trout|鳟鱼|Forelle|truite
tulip|郁金香|Tulpe|tulipe
turtle|乌龟|Schildkröte|tortue
wardrobe|衣柜|Kleiderschrank|armoire
whale|鲸鱼|Wal|baleine
willow_tree|柳树|Weide|saule
wolf|狼|Wolf|loup
woman|女人|Frau|femme
worm|蠕虫|Wurm|ver"""

def c100_features(a,work):
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from bridge_downstream import TEMPLATES,read_npz,read_json
    from modal_validation import text_encode,save_npz,signature
    from prepare_languages import encode
    import clip_encoders
    lock=read_json(work/"model_revisions.json")
    dictionary={r[0]:r[1:] for r in (l.split("|") for l in C100.splitlines())}
    assert len(dictionary)==100
    dataset_id="uoft-cs/cifar100"
    revision="aadb3af77e9048adbea6b47c21a81e47dd092ae5"
    filename="cifar100/test-00000-of-00001.parquet"
    sig=signature(dict(lock=lock,dictionary=dictionary,templates=TEMPLATES,
                       dataset=dataset_id,revision=revision,file=filename,split="test",
                       encoder="original bridge encoders"))
    path=a.out/"cifar100_features.npz"
    if path.exists():
        q=read_npz(path)
        if str(q["signature"])!=sig:raise ValueError("CIFAR100 feature cache mismatch")
        return q
    # Download exactly one test parquet, never the train split.
    print("Downloading CIFAR100 test parquet from Hugging Face (23.8 MB)",flush=True)
    local=hf_hub_download(repo_id=dataset_id,repo_type="dataset",revision=revision,
                          filename=filename,cache_dir=str(a.dataset_cache/"hub"))
    ds=load_dataset("parquet",data_files={"test":local},split="test",
                    cache_dir=str(a.dataset_cache/"arrow"))
    # Upstream HF metadata misspells class 26 as cra; original CIFAR100 is crab.
    names=[s.replace(" ","_") for s in ds.features["fine_label"].names]
    if len(names)==100 and names[26]=="cra":names[26]="crab"
    if names!=list(dictionary) or len(ds)!=10000:raise ValueError("Unexpected CIFAR100 class order or test size")
    labels=np.asarray(ds["fine_label"],dtype=np.int64)
    if labels.shape!=(10000,) or not np.array_equal(np.bincount(labels,minlength=100),np.full(100,100)):
        raise ValueError("Unexpected CIFAR100 test label distribution")
    print("CIFAR100 test ready:",len(ds),"images",flush=True)
    classes={l:[dictionary[name][i] for name in names] for i,l in enumerate(("zh","de","fr"))}
    texts={l:[t.format(c) for c in classes[l] for t in TEMPLATES[l]] for l in classes}
    (a.out/"cifar100_prompts.json").write_text(json.dumps(dict(classes=classes,english=names,prompts=texts),ensure_ascii=False,indent=2))
    clip,tok,proc=clip_encoders.load_clip(lock["models"]["i"],lock["revisions"]["i"],a.device)
    chunks=[]
    for start in range(0,len(ds),a.batch):
        pics=[ds[i]["img"].convert("RGB") for i in range(start,min(start+a.batch,len(ds)))]
        chunks.append(clip_encoders.encode_images(clip,proc,pics,a.device))
        if start%(a.batch*50)==0:print("CIFAR100 images",start,flush=True)
    images=np.concatenate(chunks)
    del clip,tok,proc
    if torch.cuda.is_available():torch.cuda.empty_cache()
    prompts={"zh":text_encode("zh",texts["zh"],{"models":{"zh":lock["models"]["l"]},"revisions":{"zh":lock["revisions"]["l"]}},a)}
    for l in ("de","fr"):
        prompts[l]=encode({"prompts":texts[l]},l,a.device,a.batch)["prompts"]
    save_npz(path,signature=np.asarray(sig),image=images,labels=labels,indices=np.arange(len(ds)),**prompts)
    return read_npz(path)

def atomic_csv(path,df):
    tmp=path.with_suffix(".tmp");df.to_csv(tmp,index=False);tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("/workspace/bags_v1"))
    p.add_argument("--source",type=Path,default=Path("/workspace/oeaa_constrained_v2/features_full/classification_features.npz"))
    p.add_argument("--flickr-cache",type=Path,default=Path("/workspace/reverse_visual_cache"))
    p.add_argument("--dataset-cache",type=Path,default=Path("/workspace/oeaa_datasets"))
    p.add_argument("--datasets",nargs="+",choices=["cifar10","cifar100"],default=["cifar10","cifar100"])
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(10,30)))
    p.add_argument("--budgets",type=int,nargs="+",default=[100,300,500,1000])
    p.add_argument("--dims",type=int,nargs="+",default=[64,128,256])
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if min(a.dims)<2 or min(a.budgets)<20 or min(a.seeds)<0 or a.batch<1 or any(len(set(v))!=len(v) for v in (a.dims,a.budgets,a.seeds,a.datasets)):
        p.error("Invalid or duplicate parameters")
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from bridge_downstream import ROOT,read_npz,read_json,CLASSES,TEMPLATES
    from modal_validation import load_flickr,audit,signature,digest
    from sklearn.decomposition import PCA
    torch.set_num_threads(int(os.environ.get("OEAA_THREADS","4")))
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"COMPLETE").unlink(missing_ok=True)
    work=ROOT/"visual_anchor/real_work_clip_native"
    raw,bank,ids,prov,_,ifit=load_flickr(SimpleNamespace(work=work,language_work=ROOT/"multilingual_rosetta/work",dims=a.dims,cache=a.flickr_cache,device=a.device,batch=a.batch))
    audit(raw,bank,ids)
    if max(a.budgets)>min(len(bank)//2,len(ids["pair"])):raise ValueError("Budget exceeds disjoint observed pools")
    tests={}
    if "cifar10" in a.datasets:
        q=read_npz(a.source);ix=q["indices"]
        assert np.array_equal(ix,np.arange(10000))
        lock=read_json(work/"model_revisions.json")
        expected=signature(dict(models={"image":lock["models"]["i"],"zh":lock["models"]["l"]},
            revisions={"image":lock["revisions"]["i"],"zh":lock["revisions"]["l"]},
            classes=CLASSES,templates=TEMPLATES,n=10000,seed=0,dataset="uoft-cs/cifar10 test",
            script=digest(Path(__file__).with_name("bridge_downstream.py"))))
        if str(q["signature"])!=expected:raise ValueError("CIFAR10 source feature provenance mismatch")
        mask=~np.isin(ix,np.random.default_rng(784).choice(10000,1000,replace=False))
        assert mask.sum()==9000
        tests["cifar10"]={**q,"image":q["image"][mask],"labels":q["labels"][mask],"indices":ix[mask]}
    if "cifar100" in a.datasets:tests["cifar100"]=c100_features(a,work)
    cfg=dict(datasets=a.datasets,seeds=a.seeds,budgets=a.budgets,dims=a.dims,
        rule="Q-beta*RMS cosine distortion; beta=base*(0.8n/d)/(1+0.8n/d), actual split size",
        beta_visual=.5,beta_text=.1,source_provenance=prov,
        test_signatures={k:str(v["signature"]) for k,v in tests.items()},
        hashes={f:digest(Path(__file__).with_name(f)) for f in (Path(__file__).name,"run_pivot_fusion.py","bridge_downstream.py","modal_validation.py")},
        note="CIFAR10 9000 previously evaluated: exploratory. CIFAR100 10000 new dataset; fixed translated class names. Same items across all seeds. No target-label tuning. PCA fit only original pools.")
    proto=a.out/"protocol.json"
    if proto.exists() and json.loads(proto.read_text())!=cfg:raise ValueError("Protocol changed; choose new --out")
    proto.write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    # Full SVD is deterministic, nested dimensions use exactly the same coordinates.
    def pca(x):return PCA(n_components=max(a.dims),svd_solver="full").fit(np.asarray(x,dtype=np.float64))
    ip=pca(ifit);pcs={l:pca(raw[l]["pool"]) for l in raw}
    fullv=ip.transform(np.asarray(bank,dtype=np.float64))
    fullz={l:{s:pcs[l].transform(np.asarray(raw[l][s],dtype=np.float64)) for s in ("bank","pair")} for l in raw}
    projected={ds:(ip.transform(np.asarray(q["image"],dtype=np.float64)),
        {l:pcs[l].transform(np.asarray(q[l],dtype=np.float64)) for l in raw},np.asarray(q["labels"]).reshape(-1)) for ds,q in tests.items()}
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=a.device)
    def norm(x):return F.normalize(x,dim=-1,eps=1e-12)
    def image_maps(x,maps):return {m:norm(x@tensor(w)) for m,w in maps.items()}
    def prompt_maps(x,maps,c):
        return {m:norm(norm(x@tensor(w)).reshape(c,3,-1).mean(1)) for m,w in maps.items()}
    def acc(x,y,labels):
        pred=(x@y.T).argmax(1)
        return float((pred==labels).float().mean().item())
    fixed=("orth","ridge_1")
    jobs=a.out/"jobs";jobs.mkdir(exist_ok=True)
    for d in a.dims:
        v=fullv[:,:d];z={l:{k:x[:,:d] for k,x in r.items()} for l,r in fullz.items()}
        evals={ds:(tensor(x[:,:d]),{l:tensor(t[:,:d]) for l,t in pr.items()},
                    torch.as_tensor(y,dtype=torch.long,device=a.device),len(np.unique(y))) for ds,(x,pr,y) in projected.items()}
        for seed in a.seeds:
            order=np.random.default_rng(seed+45711).permutation(len(v))
            tx=np.random.default_rng(seed+60703).permutation(len(ids["pair"]))
            for n in a.budgets:
                path=jobs/f"d{d}_s{seed}_n{n}.json"
                if path.exists():continue
                j,k=order[:n],order[len(order)//2:len(order)//2+n];t=tx[:n]
                assert len(j)==len(k)==len(t)==n and not np.intersect1d(j,k).size
                assert not set(ids["pair"][t])&set(ids["bank"][k])
                V={l:edge(v[k],z[l]["bank"][k],seed+11,"visual") for l in z}
                T={(l,p):edge(z[l]["pair"][t],z[p]["pair"][t],seed+29,"text") for l,p in itertools.permutations(z,2)}
                rows=[];selection=[];gridrows=[]
                def record(kind,l,p,e):
                    _,c,q,g,beta,ratio=e
                    for m in METHODS:
                        selection.append(dict(dim=d,seed=seed,budget=n,edge=kind,language=l,pivot=p,
                            candidate=m,quality=q[m],distortion=g[m],beta=beta,fit_n_over_d=ratio,
                            score=q[m]-beta*g[m],**selection_flags(m,c)))
                for p,e in V.items():record("visual","image",p,e)
                for (l,p),e in T.items():record("text",l,p,e)
                for ds,(x,pr,y,c) in evals.items():
                    vi={p:image_maps(x,V[p][0]) for p in z}
                    direct={}
                    for l in z:
                        for count,ix in [(n,j),(2*n,np.r_[j,k])]:
                            for m in fixed:
                                w=fit(z[l]["bank"][ix],v[ix],m)
                                pp=prompt_maps(pr[l],{m:w},c)[m]
                                direct[l,f"DIRECT_{m}_{'n' if count==n else '2n'}"]=acc(norm(x),pp,y)
                    for l,p in itertools.permutations(z,2):
                        vc=V[p][1];tc=T[l,p][1]
                        pt=prompt_maps(pr[l],T[l,p][0],c)
                        grid={(m,b):acc(vi[p][m],pt[b],y) for m,b in itertools.product(METHODS,repeat=2)}
                        meta=dict(dataset=ds,dim=d,seed=seed,budget=n,language=l,pivot=p,n_test=len(y))
                        for (m,b),value in grid.items():gridrows.append(dict(meta,visual_map=m,text_map=b,accuracy=value))
                        candidates={f"{m}__{b}":(m,b) for m,b in itertools.product(fixed,repeat=2)}
                        candidates.update(OEAA=(vc["local"],tc["local"]),MC_OEAA=("orth",tc["local"]),
                            BAGS=(vc["budget"],tc["budget"]),CONST_PENALTY=(vc["constant"],tc["constant"]),
                            UNIFORM_BUDGET=(vc["uniform"],tc["uniform"]),
                            ORACLE=max(grid,key=grid.get))
                        for name,(m,b) in candidates.items():
                            rows.append(dict(meta,method=name,visual_map=m,text_map=b,accuracy=grid[m,b],total_pairs=2*n,target_pairs=0,oracle=name=="ORACLE"))
                        for (ll,name),value in direct.items():
                            if ll==l:
                                count=n if name.endswith("_n") else 2*n
                                rows.append(dict(meta,method=name,visual_map="direct",text_map="none",accuracy=value,total_pairs=count,target_pairs=count,oracle=False))
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(dict(metrics=rows,selection=selection,grid=gridrows)));tmp.replace(path)
                print("COMPLETE condition",d,seed,n,flush=True)
    # Resume-safe collection. Average paths within each seed before comparisons.
    allrows=[];sel=[];gr=[]
    for d,s,n in itertools.product(a.dims,a.seeds,a.budgets):
        job=json.loads((jobs/f"d{d}_s{s}_n{n}.json").read_text())
        allrows+=job["metrics"];sel+=job["selection"];gr+=job["grid"]
    df=pd.DataFrame(allrows)
    atomic_csv(a.out/"metrics.csv",df);atomic_csv(a.out/"geometry_selection.csv",pd.DataFrame(sel));atomic_csv(a.out/"grid.csv",pd.DataFrame(gr))
    sm=df.groupby(["dataset","dim","seed","budget","method"],as_index=False).accuracy.mean()
    sm["accuracy_pct"]=100*sm.pop("accuracy")
    atomic_csv(a.out/"per_seed.csv",sm)
    summary=sm.groupby(["dataset","dim","budget","method"]).accuracy_pct.agg(["mean","std","count"]).reset_index()
    atomic_csv(a.out/"summary.csv",summary)
    wide=sm.pivot(index=["dataset","dim","seed","budget"],columns="method",values="accuracy_pct")
    diffs=[]
    for ref in ["OEAA","MC_OEAA","orth__orth","orth__ridge_1","ridge_1__orth","ridge_1__ridge_1","CONST_PENALTY","UNIFORM_BUDGET","ORACLE"]:
        for (ds,d,s,n),delta in (wide.BAGS-wide[ref]).items():
            diffs.append(dict(dataset=ds,dim=d,seed=s,budget=n,comparison=ref,delta_pp=delta))
    dd=pd.DataFrame(diffs);atomic_csv(a.out/"paired_seed_deltas.csv",dd)
    delta=dd.groupby(["dataset","dim","budget","comparison"]).delta_pp.agg(["mean","std","count"]).reset_index()
    atomic_csv(a.out/"delta_summary.csv",delta)
    (a.out/"COMPLETE").touch()
    print(summary[summary.method.isin(["BAGS","OEAA","MC_OEAA","CONST_PENALTY","orth__orth","orth__ridge_1"])].to_string(index=False),flush=True)
    print("COMPLETE BAGS",flush=True)
if __name__=="__main__":main()
