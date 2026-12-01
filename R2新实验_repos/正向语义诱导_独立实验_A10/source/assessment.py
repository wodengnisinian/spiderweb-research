from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from io_core import ARMS,CORE,SEEDS,R,guarded,iterrows,jsonout,now,read,sha,src,write_rows

def ap(positions,g):
    ranks=np.sort(positions[:,g],axis=1)
    return (np.arange(1,len(g)+1)/ranks).mean(axis=1)
def study(d,l,orders):
    n=len(d["nodes"]);q=len(d["fields"]);gold=l["gold"]
    assert orders.shape==(len(ARMS),q,n) and np.all(np.sort(orders,axis=2)==np.arange(n))
    pos=np.argsort(orders,axis=2)+1
    metrics=[]
    for i,g in enumerate(gold):
        ranks=np.sort(pos[:,i,:][:,g],axis=1)
        metrics.append(np.stack(((np.arange(1,len(g)+1)/ranks).mean(axis=1),ranks[:,0]==1,
                                 (ranks<=3).mean(axis=1),1/ranks[:,0]),axis=1))
    m=np.stack(metrics,axis=1)
    paired=[];same=[];eligible=set()
    categories=Counter()
    for i,j,kind in l["pairs"]:
        eligible.update((i,j));categories[kind]+=1
        g1,g2=set(gold[i]),set(gold[j])
        if kind=="identical":
            same.append((m[:,i,0]+m[:,j,0])/2)
        if not (g1-g2 and g2-g1):continue
        own=sorted(g1-g2);other=sorted(g2-g1)
        margin=ap(pos[:,i,:],own)-ap(pos[:,i,:],other)+ap(pos[:,j,:],other)-ap(pos[:,j,:],own)
        paired.append(np.where(abs(margin)<1e-12,.5,(margin>0).astype(float)))
    masks={"all":np.ones(q,dtype=bool),"unseen":np.array(l["unseen"],dtype=bool),
           "fully_aligned":np.array(l["complete"],dtype=bool),"companion":np.array([j in eligible for j in range(q)])}
    docstats={k:m[:,v,:].mean(axis=1) for k,v in masks.items() if v.any()}
    counts={k:int(v.sum()) for k,v in masks.items() if v.any()}
    if paired:docstats["switch"]=np.mean(paired,axis=0)[:,None];counts["switch"]=len(paired)
    if same:docstats["same_evidence"]=np.mean(same,axis=0)[:,None];counts["same_evidence"]=len(same)
    changed={}
    ri=ARMS.index("r2")
    for i,arm in enumerate(ARMS):
        if arm=="r2":continue
        changed[arm]=[q,int((orders[ri,:,0]!=orders[i,:,0]).sum()),int((m[ri,:,1]>m[i,:,1]).sum()),int((m[ri,:,1]<m[i,:,1]).sum())]
    return docstats,counts,categories,changed
def assess(stage):
    access=guarded("score",stage);pred=R/"predictions"/stage
    sealed=read(pred/"seal.json")
    assert len(sealed["files"])==5 and all(sha(pred/k)==v for k,v in sealed["files"].items())
    docs=list(iterrows(src(stage,"input")));labels=list(iterrows(src(stage,"labels")))
    assert [d["id"] for d in docs]==[l["id"] for l in labels]
    cube=defaultdict(list);totals=defaultdict(lambda:{"articles":0,"examples":0});pairs=Counter()
    changes={a:np.zeros(4,dtype=int) for a in ARMS if a!="r2"};order={}
    for seed in SEEDS:
        per=defaultdict(dict)
        for d,l,r in zip(docs,labels,iterrows(pred/(str(seed)+".jsonl.gz")),strict=True):
            assert d["id"]==r["id"]
            result,counts,types,ch=study(d,l,np.asarray([r["order"][k] for k in ARMS]))
            for s,v in result.items():
                per[s][d["id"]]=v
                if seed==SEEDS[0]:totals[s]["articles"]+=1;totals[s]["examples"]+=counts[s]
            if seed==SEEDS[0]:pairs.update(types)
            for k,v in ch.items():changes[k]+=v
        for s,group in per.items():
            ids=sorted(group)
            assert s not in order or ids==order[s]
            order[s]=ids;cube[s].append(np.stack([group[i] for i in ids]))
    reports={};study_rows=[]
    for s,arr in cube.items():
        a=np.stack(arr);mean=a.mean(axis=(0,1));first=a[:,:,:,0]
        delta=first[:,:,ARMS.index("r2")][:,:,None]-first
        cluster=delta.mean(axis=0)
        rng=np.random.default_rng(101201)
        pick=rng.integers(0,len(cluster),size=(10000,len(cluster)))
        interval=np.quantile(cluster[pick].mean(axis=1),[.025,.975],axis=0)
        metric=["switch_accuracy"] if s=="switch" else ["map"] if s=="same_evidence" else ["map","top1","recall3","mrr"]
        reports[s]={"metrics":{m:dict(zip(metric,mean[i].tolist(),strict=True)) for i,m in enumerate(ARMS)},
            "r2_minus":{m:{"delta":float(cluster[:,i].mean()),"ci95":interval[:,i].tolist(),
                           "seeds":delta[:,:,i].mean(axis=1).tolist()} for i,m in enumerate(ARMS) if m!="r2"}}
        for j,i in enumerate(order[s]):
            study_rows.append({"subset":s,"study":i,"seed_mean_primary":dict(zip(ARMS,first[:,j,:].mean(axis=0).tolist(),strict=True))})
    def pass_diff(sub,m,critical,mode):
        if sub not in reports:return False
        e=reports[sub]["r2_minus"][m]
        if mode=="positive":return e["delta"]>0
        if mode=="intervention":return e["delta"]>0 if stage=="dev" else e["ci95"][0]>0
        return e["delta"]>.03 if stage=="dev" else e["delta"]>=.03 and e["ci95"][0]>0 and min(e["seeds"])>0
    checks={"coverage_all":totals["all"]["articles"]>=55 and totals["all"]["examples"]>=120,
            "coverage_switch":totals["switch"]["articles"]>=30 and totals["switch"]["examples"]>=55}
    for m in CORE:
        checks["full_"+m]=pass_diff("all",m,True,"critical")
        checks["switch_"+m]=pass_diff("switch",m,m in ("base","independent"),"critical" if m in ("base","independent") else "positive")
    for m in ("same_independent","rotate","donor"):
        checks["remove_"+m]=pass_diff("companion" if m=="donor" else "all",m,False,"intervention")
    if stage!="dev":
        for s in ("unseen","fully_aligned"):
            checks["coverage_"+s]=totals[s]["articles"]>=25 and totals[s]["examples"]>=50
            for m in ("base","independent"):checks[s+"_"+m]=pass_diff(s,m,False,"positive")
    write_rows(R/"results"/(stage+"_study_means.jsonl.gz"),study_rows)
    result={"stage":stage,"utc":now(),"counts":dict(totals),"native_pair_counts":dict(pairs),"subsets":reports,
            "top_changes":{a:dict(zip(("seed_queries","changed","gained","lost"),v.tolist(),strict=True)) for a,v in changes.items()},
            "gate":{"pass":all(checks.values()),"checks":checks},"rank_seal":sha(pred/"seal.json"),"access":access()}
    jsonout(R/"results"/(stage+".json"),result)
    print("decision",stage,result["gate"]["pass"],totals["all"],totals["switch"],flush=True)
if __name__=="__main__":assess(sys.argv[1])
