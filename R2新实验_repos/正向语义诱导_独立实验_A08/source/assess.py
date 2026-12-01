from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from io_tools import ARMS, CORE, R, SEEDS, guard, load_rows, path, read, save, save_rows, sha, utc

def metric(rank,gold):
    z=np.flatnonzero(np.isin(rank,gold))+1
    assert len(z)==len(gold)
    return np.array([(np.arange(1,len(z)+1)/z).mean(),float(z[0]==1),1/z[0],np.count_nonzero(z<=3)/len(z)])

def assess(stage):
    access=guard("assess",stage)
    rd=R/"ranks"/stage
    seal=read(rd/"freeze.json")
    assert len(seal["files"])==len(SEEDS) and all(sha(rd/n)==v for n,v in seal["files"].items())
    visible=load_rows(path(stage,"visible"))
    labels=load_rows(path(stage,"gold"))
    assert [v["id"] for v in visible]==[v["id"] for v in labels]
    summary=defaultdict(list)
    counts=defaultdict(lambda:{"papers":0,"questions":0})
    changes={m:{"paired":0,"different_first":0,"won":0,"lost":0} for m in ARMS if m!="r2"}
    group_ids={}
    for seed in SEEDS:
        bypaper=defaultdict(dict)
        for v,l,row in zip(visible,labels,load_rows(rd/(str(seed)+".jsonl.gz")),strict=True):
            assert v["id"]==row["id"]
            arrays={m:np.asarray(row["order"][m]) for m in ARMS}
            n=len(v["nodes"])
            nq=len(v["queries"])
            assert all(x.shape==(nq,n) and np.all(np.sort(x,axis=-1)==np.arange(n)) for x in arrays.values())
            mat=np.array([[metric(a,g) for a,g in zip(arrays[m],l["gold"],strict=True)] for m in ARMS])
            masks={"all":np.ones(nq,dtype=bool),"unseen_opening":np.asarray(l["novel"],dtype=bool),
                   "large":np.full(nq,n>=35),"lexical_miss":mat[0,:,1]==0,
                   "multiple_gold":np.array([len(g)>1 for g in l["gold"]])}
            for name,mask in masks.items():
                if mask.any():
                    bypaper[name][v["id"]]=mat[:,mask,:].mean(axis=1)
                    if seed==SEEDS[0]:
                        counts[name]["papers"]+=1
                        counts[name]["questions"]+=int(mask.sum())
            ix=ARMS.index("r2")
            for i,m in enumerate(ARMS):
                if m=="r2":
                    continue
                c=changes[m]
                c["paired"]+=nq
                c["different_first"]+=int(np.count_nonzero(arrays[m][:,0]!=arrays["r2"][:,0]))
                c["won"]+=int(np.count_nonzero(mat[ix,:,1]>mat[i,:,1]))
                c["lost"]+=int(np.count_nonzero(mat[ix,:,1]<mat[i,:,1]))
        for name,g in bypaper.items():
            ids=sorted(g)
            if name in group_ids:
                assert ids==group_ids[name]
            group_ids[name]=ids
            summary[name].append(np.stack([g[i] for i in ids]))
    estimates={}
    paper_results=[]
    for sub,arr in summary.items():
        x=np.stack(arr)
        assert x.shape[0]==len(SEEDS)
        means=x.mean(axis=(0,1))
        m=x[:,:,:,0]
        delta=m[:,:,ARMS.index("r2")][:,:,None]-m
        across=delta.mean(axis=0)
        rng=np.random.default_rng(8120126)
        sel=rng.integers(0,len(across),size=(10000,len(across)))
        ci=np.quantile(across[sel].mean(axis=1),[.025,.975],axis=0)
        estimates[sub]={"metrics":{arm:dict(zip(("map","top1","mrr","recall3"),means[i].tolist(),strict=True)) for i,arm in enumerate(ARMS)},
                "effects":{arm:{"delta":float(across[:,i].mean()),"ci":ci[:,i].tolist(),"seeds":delta[:,:,i].mean(axis=1).tolist()}
                           for i,arm in enumerate(ARMS) if arm!="r2"}}
        for j,pid in enumerate(group_ids[sub]):
            paper_results.append({"subset":sub,"id":pid,"map_by_method":dict(zip(ARMS,m[:,j,:].mean(axis=0).tolist(),strict=True))})
    checks={"sample":counts["all"]["papers"]>=60 and counts["all"]["questions"]>=160}
    for name in CORE:
        e=estimates["all"]["effects"][name]
        checks["core_"+name]=e["delta"]>.03 if stage=="dev" else e["delta"]>=.03 and e["ci"][0]>0 and min(e["seeds"])>0
    for name in ("same_free","same_donor","same_lex"):
        e=estimates["all"]["effects"][name]
        checks["intervention_"+name]=e["delta"]>0 if stage=="dev" else e["ci"][0]>0
    if stage!="dev":
        for sub in ("unseen_opening","large"):
            checks["coverage_"+sub]=counts[sub]["papers"]>=25 and counts[sub]["questions"]>=50
            for name in ("base","maxsim"):
                checks[sub+"_"+name]=sub in estimates and estimates[sub]["effects"][name]["delta"]>0
    result={"stage":stage,"utc":utc(),"counts":dict(counts),"subsets":estimates,"first_rank_changes":changes,
            "gate":{"pass":all(checks.values()),"checks":checks},"rank_sha256":sha(rd/"freeze.json"),"access":access()}
    save_rows(R/"results"/(stage+"_paper_metrics.jsonl.gz"),paper_results)
    save(R/"results"/(stage+".json"),result)
    print(stage,result["gate"],counts["all"],flush=True)

if __name__=="__main__":
    assess(sys.argv[1])
