"""Article-balanced retrieval, stratified paired inference and fixed development/confirmation gates."""
import gzip
import json
import numpy as np
from features import prefix
from ranker import METHODS,SEEDS

CORE=("bm25","pool","maxsim","uniform")
MECHANISM=("mean","lex_only","r2_no_balance","r2_shift_windows","r2_donor_dense")

def rankrows(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return [json.loads(line) for line in f]

def mean3(position):
    return [float(np.mean(position==1)),float(np.mean(position<=3)),float(np.mean(1./position))]

def interval(delta,strata):
    groups=[np.asarray(delta)[strata==g] for g in sorted(set(strata))]
    rng=np.random.default_rng(831527)
    pieces=[]
    for _ in range(40):
        sample=sum(x[rng.integers(len(x),size=(250,len(x)))].sum(axis=1) for x in groups)/len(delta)
        pieces.append(sample)
    return np.quantile(np.concatenate(pieces),[.025,.975]).tolist()

def assess(root,stage,docs,labels,known,resources):
    pred=root/"predictions"
    n=len(docs)
    qcount=sum(len(d["queries"]) for d in docs)
    strata=np.array([int(len(d["paragraphs"])>=25) for d in docs])
    enough=n>=35 and qcount>=500
    if not n:
        return {"stage":stage,"articles":0,"queries":0,"enough":False,"passes":False,"arms":{}}
    first=rankrows(pred/f"{stage}_bm25_{SEEDS[0]}.jsonl.gz")
    novel=[np.array([prefix(q) not in known for q in d["queries"]]) for d in docs]
    hard=[np.array([r[0]!=g for r,g in zip(pr["rank"],l["gold"],strict=True)]) for pr,l in zip(first,labels,strict=True)]
    matrix={}
    subgroups={"novel":{},"hard":{},"seen_opening":{}}
    arms={}
    for arm in METHODS:
        byseed=[]
        sub_byseed={k:[] for k in subgroups}
        for seed in SEEDS:
            raw=rankrows(pred/f"{stage}_{arm}_{seed}.jsonl.gz")
            main=[]
            parts={k:[] for k in subgroups}
            for i,(d,l,row) in enumerate(zip(docs,labels,raw,strict=True)):
                assert row["id"]==d["id"]==l["id"]
                expected=set(range(len(d["paragraphs"])))
                positions=[]
                for r,g in zip(row["rank"],l["gold"],strict=True):
                    assert set(r)==expected and len(r)==len(expected)
                    positions.append(r.index(g)+1)
                rr=np.array(positions)
                main.append(mean3(rr))
                for name,mask in (("novel",novel[i]),("hard",hard[i]),("seen_opening",~novel[i])):
                    parts[name].append(float(np.mean(rr[mask]==1)) if mask.any() else np.nan)
            byseed.append(main)
            for name in sub_byseed:
                sub_byseed[name].append(parts[name])
        values=np.asarray(byseed)
        matrix[arm]=values
        p=values.mean(axis=(0,1))
        arms[arm]={"top1":float(p[0]),"recall3":float(p[1]),"mrr":float(p[2]),
                   "top1_seed":dict(zip(map(str,SEEDS),values[:,:,0].mean(1).tolist()))}
        for name,data in sub_byseed.items():
            subgroups[name][arm]=np.asarray(data)
    paired={}
    for arm,x in matrix.items():
        if arm!="r2":
            delta=matrix["r2"][:,:,0]-x[:,:,0]
            paired[arm]={"delta":float(delta.mean()),"ci95":interval(delta.mean(0),strata),
                         "per_seed":delta.mean(1).tolist()}
    subsets={}
    for name,ms in subgroups.items():
        valid=np.isfinite(ms["r2"][0])
        nr=sum(v.sum() for v in novel) if name=="novel" else sum(v.sum() for v in hard) if name=="hard" else qcount-sum(v.sum() for v in novel)
        subset={"articles":int(valid.sum()),"queries":int(nr),"top1":{},"r2_delta":{}}
        if valid.any():
            for arm,array in ms.items():
                subset["top1"][arm]=float(array[:,valid].mean())
                if arm!="r2":
                    delta=ms["r2"][:,valid]-array[:,valid]
                    subset["r2_delta"][arm]={"delta":float(delta.mean()),"ci95":interval(delta.mean(0),strata[valid])}
        subsets[name]=subset
    costs_ok=(resources["fit_seconds"]<=3600 and resources["peak_gib"]<=32 and
              resources["r2_query_ms"]<=100 and resources["r2_over_maxsim_latency"]<=10)
    if stage=="dev":
        decision=(all(paired[a]["delta"]>.03 for a in CORE)
                  and all(paired[a]["delta"]>0 for a in MECHANISM))
    else:
        nsub=subsets["novel"]
        decision=(all(paired[a]["delta"]>=.03 and paired[a]["ci95"][0]>0
                      and min(paired[a]["per_seed"])>0 for a in CORE)
                  and all(paired[a]["ci95"][0]>0 for a in MECHANISM)
                  and nsub["articles"]>=12 and nsub["queries"]>=100
                  and all(nsub["r2_delta"][a]["delta"]>0 for a in ("maxsim","uniform")))
    with gzip.open(pred/(stage+"_article_scores.jsonl.gz"),"xt",encoding="utf8") as f:
        for i,d in enumerate(docs):
            f.write(json.dumps({"id":d["id"],"article_size_bin":int(strata[i]),"seeds":SEEDS,
                                "arms":{a:v[:,i,:].tolist() for a,v in matrix.items()}},separators=(",",":"))+"\n")
    return {"stage":stage,"articles":n,"queries":qcount,"paragraphs":sum(len(d["paragraphs"]) for d in docs),
            "enough":enough,"arms":arms,"paired":paired,"subgroups":subsets,"resources":resources,
            "costs_ok":bool(costs_ok),"passes":bool(enough and decision and costs_ok)}
