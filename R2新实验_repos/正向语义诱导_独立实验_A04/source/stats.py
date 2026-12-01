"""Chapter-level scoring, stratified paired intervals and mechanism gates."""
import gzip,json
import numpy as np
from model import METHODS,SEEDS
def interval(v,group):
    rng=np.random.default_rng(704133);strata=[v[group==x] for x in sorted(set(group))];draws=[]
    for _ in range(40):
        draws.append(sum((x[rng.integers(len(x),size=(250,len(x)))].sum(axis=1) for x in strata))/len(v))
    return np.quantile(np.concatenate(draws),[.025,.975]).tolist()
def summarize(root,split,docs,labels):
    titles=np.array([d["title_group"] for d in docs]);qcount=sum(len(d["queries"]) for d in docs)
    matrices={};stats={};paired={}
    for m in METHODS:
        using=[]
        for seed in SEEDS:
            f=root/"predictions"/(split+"_"+m+"_"+str(seed)+".jsonl.gz");v=[]
            with gzip.open(f,"rt",encoding="utf8") as inp:
                for ll,d,y in zip(inp,docs,labels,strict=True):
                    r=json.loads(ll);assert r["id"]==d["id"]==y["id"]
                    rr=r["rank"];at=[]
                    for row,g,source in zip(rr,y["gold"],d["source_mask"],strict=True):
                        assert len(row)==len(d["nodes"])-1 and source not in row and len(set(row))==len(row)
                        at.append(row.index(g)+1)
                    at=np.array(at)
                    v.append([np.mean(at==1),np.mean(at<=3),np.mean(1/at)])
            using.append(v)
        x=np.asarray(using);matrices[m]=x
        avg=x.mean(axis=(0,1))
        stats[m]={"top1":float(avg[0]),"recall3":float(avg[1]),"mrr":float(avg[2]),
                  "top1_seeds":dict(zip(map(str,SEEDS),x[:,:,0].mean(axis=1).tolist())),
                  "top1_titles":{str(t):float(x[:,titles==t,0].mean()) for t in sorted(set(titles))}}
    for m,x in matrices.items():
        if m=="r2":continue
        delta=matrices["r2"][:,:,0]-x[:,:,0]
        paired[m]={"delta":float(delta.mean()),"ci95":interval(delta.mean(axis=0),titles),"per_seed":delta.mean(axis=1).tolist()}
    core=("bm25","pool","uniform","maxsim");extra=("additive","r2_no_pair","r2_swap_dense")
    enough=len(docs)>=35 and qcount>=250 and len(set(titles))>=3
    if split=="dev":passed=all(paired[m]["delta"]>.03 for m in core) and all(paired[m]["delta"]>0 for m in extra)
    else:
        passed=all(paired[m]["delta"]>=.03 and paired[m]["ci95"][0]>0 and min(paired[m]["per_seed"])>0 for m in core)
        passed=passed and all(paired[m]["ci95"][0]>0 for m in extra)
    with gzip.open(root/"predictions"/(split+"_chapter_scores.jsonl.gz"),"xt",encoding="utf8") as f:
        for i,d in enumerate(docs):
            f.write(json.dumps({"id":d["id"],"title":int(titles[i]),"seed_order":SEEDS,"methods":{m:x[:,i].tolist() for m,x in matrices.items()}},separators=(",",":"))+"\n")
    return {"split":split,"documents":len(docs),"queries":qcount,"titles":len(set(titles)),"counts_by_title":{str(t):int((titles==t).sum()) for t in sorted(set(titles))},
            "arms":stats,"paired":paired,"enough":enough,"passes":bool(enough and passed)}
