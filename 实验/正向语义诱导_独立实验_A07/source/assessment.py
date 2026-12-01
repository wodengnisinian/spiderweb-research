import collections
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import CORE, METHODS, ROOT, SEEDS, WORDINGS, data_path, digest, get, put, rows, utc, write_rows
from guard import install

SUBSETS = ("all","cold","seen","entailment","contradiction")
METRICS = ("map","top1","recall3","mrr")

def score(rank, gold):
    g = set(gold)
    ix = np.array([i for i,x in enumerate(rank,1) if x in g],dtype=np.float64)
    assert len(ix)==len(g) and len(g)
    return [float((np.arange(1,len(ix)+1)/ix).mean()),float(ix[0]==1),
            float((ix<=3).sum()/len(ix)),float(1/ix[0])]

def assess_stage(stage):
    pred = ROOT/"predictions"/stage
    audit = install("assess",stage)
    sealed = get(pred/"seal.json")
    assert len(sealed["files"]) == len(SEEDS)*len(WORDINGS)
    for name,h in sealed["files"].items():
        assert digest(pred/name)==h
    docs = rows(data_path(stage,"inputs"))
    labels = rows(data_path(stage,"labels"))
    assert [d["id"] for d in docs]==[l["id"] for l in labels]
    sub_counts = collections.defaultdict(lambda:{"q":0,"docs":0,"groups":set()})
    submasks = []
    for d,l in zip(docs,labels,strict=True):
        q = len(l["gold"])
        masks = {"all":np.ones(q,dtype=bool),"cold":np.array(l["cold"],dtype=bool),
                 "seen":~np.array(l["cold"],dtype=bool),"entailment":np.array(l["choice"])=="Entailment",
                 "contradiction":np.array(l["choice"])=="Contradiction"}
        submasks.append(masks)
        for s,m in masks.items():
            if m.any():
                c = sub_counts[s]
                c["q"]+=int(m.sum())
                c["docs"]+=1
                c["groups"].add(d["group"])
    counts = {s:{"queries":c["q"],"documents":c["docs"],"groups":len(c["groups"])} for s,c in sub_counts.items()}
    report = {}
    for wording in WORDINGS:
        cubes = {s:[] for s in SUBSETS}
        changes = {m:collections.Counter() for m in METHODS if m!="r2"}
        for seed in SEEDS:
            groups = {s:collections.defaultdict(list) for s in SUBSETS}
            predrows = rows(pred/(str(seed)+"_"+wording+".jsonl.gz"))
            for d,l,ms,row in zip(docs,labels,submasks,predrows,strict=True):
                assert row["id"]==d["id"]
                ranks = row["ranks"]
                allm = []
                for m in METHODS:
                    assert len(ranks[m])==len(l["gold"])
                    mat = np.array(ranks[m])
                    assert np.all(np.sort(mat,axis=1)==np.arange(len(d["nodes"]))[None,:])
                    allm.append([score(r,g) for r,g in zip(mat,l["gold"],strict=True)])
                mat = np.array(allm)
                r2first = np.array(ranks["r2"])[:,0]
                for i,m in enumerate(METHODS):
                    if m=="r2":
                        continue
                    c = changes[m]
                    c["paired_seed_queries"] += len(r2first)
                    c["first_node_changed"] += int((np.array(ranks[m])[:,0]!=r2first).sum())
                    c["r2_gained_top1"] += int((mat[METHODS.index("r2"),:,1]>mat[i,:,1]).sum())
                    c["r2_lost_top1"] += int((mat[METHODS.index("r2"),:,1]<mat[i,:,1]).sum())
                for sub,mask in ms.items():
                    if mask.any():
                        groups[sub][d["group"]].append(mat[:,mask,:].mean(axis=1))
            for sub in SUBSETS:
                if groups[sub]:
                    cubes[sub].append(np.stack([np.mean(groups[sub][g],axis=0) for g in sorted(groups[sub])]))
        estimates = {}
        cluster_rows = []
        for sub,cube in cubes.items():
            if not cube:
                continue
            arr = np.stack(cube) # seed, source, method, metric
            means = arr.mean(axis=(0,1))
            group_map = arr[:,:,:,0].mean(axis=0)
            rng = np.random.default_rng(7071201)
            draws = rng.integers(0,len(group_map),size=(10000,len(group_map)))
            gaps = group_map[:,METHODS.index("r2")][:,None]-group_map
            bootstrap = gaps[draws,:].mean(axis=1)
            diffs = {}
            for i,m in enumerate(METHODS):
                if m=="r2":
                    continue
                seed_delta = (arr[:,:,METHODS.index("r2"),0]-arr[:,:,i,0]).mean(axis=1)
                interval = np.quantile(bootstrap[:,i],[.025,.975]).tolist()
                diffs[m] = {"delta":float(gaps[:,i].mean()),"ci95":interval,"seed_deltas":seed_delta.tolist()}
            estimates[sub] = {"metrics":{m:dict(zip(METRICS,means[i].tolist(),strict=True)) for i,m in enumerate(METHODS)},
                              "r2_minus":diffs}
            for i,g in enumerate(sorted(groups[sub])):
                cluster_rows.append({"subset":sub,"group":g,"seed_mean_AP":dict(zip(METHODS,group_map[i].tolist(),strict=True))})
        write_rows(ROOT/"results"/(stage+"_"+wording+"_group_AP.jsonl.gz"),cluster_rows)
        report[wording] = {"subsets":estimates,"rank_changes":{k:dict(v) for k,v in changes.items()}}
    checks = {}
    n = counts.get("all",{})
    checks["source_coverage"] = n.get("groups",0)>=35
    checks["question_coverage"] = n.get("queries",0)>=250
    allgap = report["canonical"]["subsets"].get("all",{}).get("r2_minus",{})
    for m in CORE:
        checks["core_"+m] = bool(m in allgap and (allgap[m]["delta"]>.03 if stage=="dev" else
                                   allgap[m]["delta"]>=.03 and allgap[m]["ci95"][0]>0 and min(allgap[m]["seed_deltas"])>0))
    for m in ("raw","same_flat","same_donor"):
        checks["mechanism_"+m] = bool(m in allgap and (allgap[m]["delta"]>0 if stage=="dev" else allgap[m]["ci95"][0]>0))
    if stage != "dev":
        n = counts.get("cold",{})
        checks["cold_coverage"] = n.get("groups",0)>=12 and n.get("queries",0)>=40
        for wording,sub in (("canonical","cold"),("alias","all")):
            dif = report[wording]["subsets"].get(sub,{}).get("r2_minus",{})
            for m in ("base","maxsim"):
                checks[wording+"_"+sub+"_"+m] = m in dif and dif[m]["delta"]>0
    gate = {"pass":all(checks.values()),"checks":checks}
    put(ROOT/"results"/(stage+".json"),{"utc":utc(),"stage":stage,"counts":counts,"wordings":report,
                "gate":gate,"prediction_seal":digest(pred/"seal.json"),"access":audit()})
    print("decision",stage,gate["pass"],counts.get("all"),{m:round(x["delta"],5) for m,x in allgap.items()},flush=True)

if __name__ == "__main__":
    assess_stage(sys.argv[1])
