from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from library import R,NAMES,SEEDS,access_guard,now,read,readtab,sha,store,table,writetab

def score(stage):
    audit=access_guard("score",stage)
    p=R/"predictions"/stage
    seal=read(p/"seal.json")
    assert len(seal["files"])==5 and all(sha(p/f)==h for f,h in seal["files"].items())
    ds,ys=readtab(table(stage,"text")),readtab(table(stage,"gold"))
    cubes=defaultdict(list)
    counts=defaultdict(lambda:{"documents":0,"questions":0})
    changes={m:{"pairs":0,"changed":0,"won":0,"lost":0} for m in NAMES if m!="r2"}
    for seed in SEEDS:
        groups=defaultdict(dict)
        for d,l,row in zip(ds,ys,readtab(p/(str(seed)+".jsonl.gz")),strict=True):
            assert d["id"]==l["id"]==row["id"]
            n=len(d["bodies"])
            raw=np.array([row["orders"][m] for m in NAMES])
            assert raw.shape==(len(NAMES),len(l["gold"]),n) and np.all(np.sort(raw,axis=2)==np.arange(n))
            inverse=np.argsort(raw,axis=2)+1
            qs=[]
            for j,g in enumerate(l["gold"]):
                a=np.sort(inverse[:,j,:][:,g],axis=1)
                qs.append(np.stack(((np.arange(1,len(g)+1)/a).mean(axis=1),a[:,0]==1,(a<=3).mean(axis=1),1/a[:,0]),axis=1))
            vals=np.stack(qs,axis=1)
            for sub,mask in (("all",np.ones(len(qs),dtype=bool)),("short",np.array(l["short"],dtype=bool)),("large",np.full(len(qs),n>=40))):
                if mask.any():
                    groups[sub][d["id"]]=vals[:,mask,:].mean(axis=1)
                    if seed==SEEDS[0]:
                        counts[sub]["documents"]+=1
                        counts[sub]["questions"]+=int(mask.sum())
            ix=NAMES.index("r2")
            for i,m in enumerate(NAMES):
                if m=="r2":continue
                c=changes[m]
                c["pairs"]+=len(qs)
                c["changed"]+=int((raw[i,:,0]!=raw[ix,:,0]).sum())
                c["won"]+=int((vals[ix,:,1]>vals[i,:,1]).sum())
                c["lost"]+=int((vals[ix,:,1]<vals[i,:,1]).sum())
        for sub,vals in groups.items():cubes[sub].append(np.stack([vals[k] for k in sorted(vals)]))
    report={}
    for sub,items in cubes.items():
        all_=np.stack(items)
        mean=all_.mean(axis=(0,1))
        ap=all_[:,:,:,0]
        delta=ap[:,:,NAMES.index("r2")][:,:,None]-ap
        paired=delta.mean(axis=0)
        rng=np.random.default_rng(90112026)
        selection=rng.integers(0,len(paired),size=(10000,len(paired)))
        ci=np.quantile(paired[selection].mean(axis=1),[.025,.975],axis=0)
        report[sub]={"metrics":{n:dict(zip(("map","top1","recall3","mrr"),mean[i].tolist(),strict=True)) for i,n in enumerate(NAMES)},
            "comparisons":{n:{"delta":float(paired[:,i].mean()),"ci95":ci[:,i].tolist(),"seeds":delta[:,:,i].mean(axis=1).tolist()}
                           for i,n in enumerate(NAMES) if n!="r2"}}
    checks={"coverage":counts["all"]["documents"]>=40 and counts["all"]["questions"]>=200}
    for n in NAMES[:5]:
        e=report["all"]["comparisons"][n]
        checks["core_"+n]=e["delta"]>.03 if stage=="dev" else e["delta"]>=.03 and e["ci95"][0]>0 and min(e["seeds"])>0
    for n in ("general","neutral","wrong_history","same_body"):
        e=report["all"]["comparisons"][n]
        checks[n]=e["delta"]>0 if stage=="dev" else e["ci95"][0]>0
    if stage!="dev":
        for s in ("short","large"):
            checks["coverage_"+s]=counts[s]["documents"]>=20 and counts[s]["questions"]>=50
            for n in ("base","reuse"):checks[s+"_"+n]=s in report and report[s]["comparisons"][n]["delta"]>0
    store(R/"results"/(stage+".json"),{"utc":now(),"stage":stage,"counts":dict(counts),"subsets":report,
        "changes":changes,"gate":{"pass":all(checks.values()),"checks":checks},"predictions":sha(p/"seal.json"),"access":audit()})
    print(stage,counts["all"],checks,flush=True)
if __name__=="__main__":score(sys.argv[1])
