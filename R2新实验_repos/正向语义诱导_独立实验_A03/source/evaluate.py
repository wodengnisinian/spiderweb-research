"""Day-clustered paired comparison of frozen predictions."""
import gzip,json
from collections import defaultdict
import numpy as np
from features import METHODS,SEEDS

CORE=("bm25","pool","uniform_multi","maxsim")
INTERVENTIONS=("r2_shuffle","scrambled")
def write_ranks(docs,examples,params,path):
    with gzip.open(path,"xt",encoding="utf8") as out:
        for doc,ds in zip(docs,examples):
            ranks={}
            for m in METHODS:
                arm="r2" if m.startswith("r2_") else m
                all_seeds=[]
                for s in SEEDS:
                    scores=[ex["bm25"] for ex in ds] if m=="bm25" else [ex[m] @ np.logaddexp(0,params[s,arm]) for ex in ds]
                    assert all(np.isfinite(v).all() for v in scores)
                    all_seeds.append([np.argsort(-v,kind="stable").tolist() for v in scores])
                ranks[m]=all_seeds
            out.write(json.dumps({"id":doc["id"],"day":doc["day"],"ranks":ranks},separators=(",",":"))+"\n")
def ci(data):
    rng=np.random.default_rng(103177);buf=[];n=len(data)
    for i in range(40):buf.append(data[rng.integers(n,size=(250,n))].mean(axis=1))
    return np.quantile(np.concatenate(buf),[.025,.975]).tolist()
def score(group,rankfile,labels,dayfile):
    all_days=defaultdict(list);questions=0
    with gzip.open(rankfile,"rt",encoding="utf8") as rows:
        for row,y in zip(rows,labels,strict=True):
            r=json.loads(row);assert r["id"]==y["id"]
            gold=np.array(y["gold"]);questions+=len(gold)
            values=[]
            for m in METHODS:
                ranks=np.asarray(r["ranks"][m])
                at=(ranks==gold[None,:,None]).argmax(axis=2)+1
                values.append(np.stack(((at==1).mean(axis=1),(at<=3).mean(axis=1),(1/at).mean(axis=1)),axis=-1))
            all_days[r["day"]].append(values)
    days=sorted(all_days)
    with gzip.open(dayfile,"xt",encoding="utf8") as f:
        for day in days:
            f.write(json.dumps({"date":day,"methods":METHODS,"seeds":SEEDS,"docs":len(all_days[day]),
                                "doc_seed_top1_recall3_mrr":np.asarray(all_days[day]).tolist()},separators=(",",":"))+"\n")
    # day, method, seed, measure
    matrix=np.stack([np.mean(all_days[day],axis=0) for day in days])
    stats={};delta={}
    for i,m in enumerate(METHODS):
        v=matrix[:,i];avg=v.mean(axis=(0,1))
        stats[m]={"top1":float(avg[0]),"recall3":float(avg[1]),"mrr":float(avg[2]),
                  "top1_by_seed":dict(zip(map(str,SEEDS),v[:,:,0].mean(axis=0).tolist()))}
        if m!="r2":
            diff=matrix[:,METHODS.index("r2"),:,0]-v[:,:,0]
            delta[m]={"points":float(diff.mean()),"ci95":ci(diff.mean(axis=1)),"seeds":diff.mean(axis=0).tolist()}
    enough=len(days)>=(6 if group=="dev" else 12) and len(labels)>=35 and questions>=250
    dev=all(delta[c]["points"]>.03 for c in CORE) and all(delta[c]["points"]>0 for c in INTERVENTIONS)
    formal=all(delta[c]["points"]>=.03 and delta[c]["ci95"][0]>0 and min(delta[c]["seeds"])>0 for c in CORE) and all(delta[c]["ci95"][0]>0 for c in INTERVENTIONS)
    return {"split":group,"days":len(days),"documents":len(labels),"questions":questions,"enough":enough,"arms":stats,"contrasts":delta,
            "passes_registered_gate":bool(enough and (dev if group=="dev" else formal))}
