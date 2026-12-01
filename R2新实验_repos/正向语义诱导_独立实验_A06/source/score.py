"""Measure complete two-sentence retrieval with original literary/news works as paired units."""
from collections import defaultdict
import gzip
import json
import numpy as np
from model import SEEDS,METHODS,opener
CORE=("bm25","pool","maxsim","flat","mixture")
AUX=("noassign","lex_only","r2_collapse","r2_local_sigmoid","r2_donor")
METRICS=("complete_at_2","recall_at_2","any_top1","mrr_first","complete_at_3")

def sample_ci(v):
    rng=np.random.default_rng(918087)
    draw=[]
    for _ in range(40):
        idx=rng.integers(len(v),size=(250,len(v)))
        draw.extend(v[idx].mean(1))
    return np.quantile(draw,[.025,.975]).tolist()
def meas(order,gold):
    a,z=sorted(order.index(i)+1 for i in gold)
    return [z<=2,(int(a<=2)+int(z<=2))/2,a==1,1/a,z<=3]

def report(root,stage,docs,labels,known,cost):
    works=sorted({d["work"] for d in docs})
    if not works:
        return {"stage":stage,"works":0,"passages":0,"queries":0,"arms":{},"enough":False,"passes":False}
    index={w:i for i,w in enumerate(works)}
    workdomain={}
    for d in docs:workdomain.setdefault(d["work"],d["domain"])
    nq=sum(len(d["queries"]) for d in docs)
    novel=[np.array([opener(q) not in known for q in d["queries"]],dtype=bool) for d in docs]
    nnov=sum(int(mask.sum()) for mask in novel)
    full={}
    sub={}
    arms={}
    for arm in METHODS:
        seeds=[]
        novel_seeds=[]
        for seed in SEEDS:
            with gzip.open(root/"predictions"/f"{stage}_{arm}_{seed}.jsonl.gz","rt",encoding="utf8") as f:
                raw=[json.loads(l) for l in f]
            per=defaultdict(list);new=defaultdict(list)
            for d,l,r,mask in zip(docs,labels,raw,novel,strict=True):
                assert d["id"]==l["id"]==r["id"] and len(r["rank"])==len(d["queries"])
                values=[]
                for row,g in zip(r["rank"],l["gold"],strict=True):
                    assert sorted(row)==list(range(len(d["sentences"]))) and len(set(g))==2
                    values.append(meas(row,g))
                a=np.asarray(values,dtype=float)
                per[d["work"]].append(a.mean(0))
                if mask.any():new[d["work"]].append(float(a[mask,0].mean()))
            seeds.append([np.mean(per[w],axis=0) for w in works])
            novel_seeds.append([np.mean(new[w]) if new[w] else np.nan for w in works])
        t=np.asarray(seeds)
        full[arm]=t;sub[arm]=np.asarray(novel_seeds)
        arms[arm]={k:float(v) for k,v in zip(METRICS,t.mean(axis=(0,1)),strict=True)}
        arms[arm]["seed_complete"]=dict(zip(map(str,SEEDS),t[:,:,0].mean(1).tolist()))
        arms[arm]["domain_complete"]={domain:float(t[:,[index[w] for w in works if workdomain[w]==domain],0].mean())
                                      for domain in sorted(set(workdomain.values()))}
    paired={}
    for arm,val in full.items():
        if arm=="r2":continue
        delta=full["r2"][:,:,0]-val[:,:,0]
        paired[arm]={"delta":float(delta.mean()),"ci95":sample_ci(delta.mean(0)),"seed":delta.mean(1).tolist()}
    valid=np.isfinite(sub["r2"][0])
    subset={m:float(sub[m][:,valid].mean()) for m in METHODS} if valid.any() else {}
    sufficient=len(works)>=35 and nq>=250
    budget=cost["fit_seconds"]<=2100 and cost["peak_gib"]<=12
    if stage=="dev":
        passed=all(paired[k]["delta"]>.03 for k in CORE) and all(paired[k]["delta"]>0 for k in AUX)
    else:
        passed=(all(paired[k]["delta"]>=.03 and paired[k]["ci95"][0]>0 and min(paired[k]["seed"])>0 for k in CORE)
                and all(paired[k]["ci95"][0]>0 for k in AUX) and valid.sum()>=12 and nnov>=80
                and subset["r2"]>subset["maxsim"])
    with gzip.open(root/"predictions"/(stage+"_works.jsonl.gz"),"xt",encoding="utf8") as f:
        for j,w in enumerate(works):
            f.write(json.dumps({"work":w,"domain":workdomain[w],"seed_order":SEEDS,"metrics":METRICS,
                                "arms":{k:v[:,j].tolist() for k,v in full.items()}},separators=(",",":"))+"\n")
    return {"stage":stage,"works":len(works),"passages":len(docs),"queries":nq,"arms":arms,"paired":paired,
            "unseen_openings":{"works":int(valid.sum()),"questions":nnov,"complete_at_2":subset},
            "enough":bool(sufficient),"budget":bool(budget),"resources":cost,"passes":bool(sufficient and budget and passed)}
