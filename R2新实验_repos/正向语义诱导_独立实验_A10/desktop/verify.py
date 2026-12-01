from collections import defaultdict
import datetime
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from source_replay import D,clinical_source,filehash,read,rows

def values(rank,g):
    # A direct scan of the ranked node IDs, independent of the server's inverse-rank implementation.
    g=set(g);at=np.array([i for i,n in enumerate(rank,1) if n in g])
    assert len(at)==len(g)
    return [(np.arange(1,len(at)+1)/at).mean(),float(at[0]==1),(at<=3).mean(),1/at[0]]
def verify_metrics(stage,truth):
    recorded=read("results/"+stage+".json")
    names=list(recorded["subsets"]["all"]["metrics"])
    cube=defaultdict(list);change=defaultdict(lambda:np.zeros(4,dtype=int));total=0
    for sd in (5801,6029,6257,6473,6719):
        allstudies=defaultdict(dict)
        for row in rows("predictions/"+stage+"/"+str(sd)+".jsonl.gz"):
            mid=row["id"];n,items,pairs=truth[mid]
            r=np.asarray([row["order"][m] for m in names],dtype=int)
            assert r.shape==(len(names),len(items),n) and np.all(np.sort(r,axis=-1)==np.arange(n))
            mm=np.array([[values(v,g["g"]) for v,g in zip(order,items,strict=True)] for order in r])
            companion={k for i,j,t in pairs for k in (i,j)}
            subset={"all":list(range(len(items))),"fully_aligned":[i for i,q in enumerate(items) if q["complete"]],
                    "unseen":[i for i,q in enumerate(items) if q["unseen"]],"companion":sorted(companion)}
            for s,which in subset.items():
                if which:allstudies[s][mid]=mm[:,which,:].mean(axis=1)
            switches=[];same=[]
            for i,j,t in pairs:
                if t=="identical":same.append(.5*(mm[:,i,0]+mm[:,j,0]))
                first,second=set(items[i]["g"]),set(items[j]["g"])
                one,two=first-second,second-first
                if not one or not two:continue
                margins=[]
                for mat in r:
                    margins.append(values(mat[i],one)[0]+values(mat[j],two)[0]-values(mat[i],two)[0]-values(mat[j],one)[0])
                switches.append([.5 if abs(x)<1e-12 else float(x>0) for x in margins])
            if same:allstudies["same_evidence"][mid]=np.mean(same,axis=0)[:,None]
            if switches:allstudies["switch"][mid]=np.mean(switches,axis=0)[:,None]
            target=names.index("r2");total+=len(items)*len(names)
            for j,m in enumerate(names):
                if m=="r2":continue
                change[m]+=[len(items),np.count_nonzero(r[target,:,0]!=r[j,:,0]),
                            np.count_nonzero(mm[target,:,1]>mm[j,:,1]),np.count_nonzero(mm[target,:,1]<mm[j,:,1])]
        for s,mids in allstudies.items():cube[s].append(np.stack([mids[k] for k in sorted(mids)]))
    error=0.
    for s,values_ in cube.items():
        a=np.stack(values_);mean=a.mean(axis=(0,1));primary=a[:,:,:,0]
        ds=primary[:,:,names.index("r2")][:,:,None]-primary
        trials=ds.mean(axis=0);rng=np.random.default_rng(101201)
        draws=rng.integers(0,len(trials),size=(10000,len(trials)))
        intervals=np.quantile(trials[draws].mean(axis=1),[.025,.975],axis=0)
        report=recorded["subsets"][s]
        for i,m in enumerate(names):
            metkeys=("switch_accuracy",) if s=="switch" else ("map",) if s=="same_evidence" else ("map","top1","recall3","mrr")
            expected=[report["metrics"][m][k] for k in metkeys]
            error=max(error,float(abs(mean[i]-expected).max()))
            if m!="r2":
                p=report["r2_minus"][m]
                error=max(error,abs(trials[:,i].mean()-p["delta"]),float(abs(intervals[:,i]-p["ci95"]).max()),
                          float(abs(ds[:,:,i].mean(axis=1)-p["seeds"]).max()))
    for m,v in change.items():assert v.tolist()==[recorded["top_changes"][m][k] for k in ("seed_queries","changed","gained","lost")]
    assert error<1e-10,error
    return {"rankings_recomputed":total,"max_metric_and_interval_error":float(error)}
def replay(stage):
    sys.path.insert(0,str(D/"source"))
    from representation import Device,Encoder,prepare,features
    from fit_loss import score
    with np.load(D/"weights/shared.npz",allow_pickle=False) as f:shared={k:f[k] for k in f.files}
    enc=Encoder(next(rows("weights/terms.jsonl.gz")),shared["idf"]);rt=Device(cpu=True)
    batch=[prepare(d,enc,shared) for d in rows("data/"+stage+"/input.jsonl.gz")]
    count=equal=head=0;swapped=None
    for seed in (5801,6029,6257,6473,6719):
        cfg=read("weights/"+str(seed)+".json");basis=enc.query(cfg["outcome_anchors"])
        with np.load(D/("weights/"+str(seed)+".npz"),allow_pickle=False) as f:w=f["projection"]
        for i,(b,saved) in enumerate(zip(batch,rows("predictions/"+stage+"/"+str(seed)+".jsonl.gz"),strict=True)):
            computed=score(features(b,basis,w,rt),cfg["params"])
            for name,v in computed.items():
                actual=np.argsort(-v.round(6),axis=1,kind="stable");expected=np.array(saved["order"][name])
                count+=len(v);equal+=int((actual==expected).all(axis=1).sum());head+=int((actual[:,0]==expected[:,0]).sum())
            if swapped is None:
                first=next(rows("data/"+stage+"/input.jsonl.gz"))
                fields=[[b,a,c] for a,b,c in first["fields"]]
                alt=score(features(prepare({**first,"fields":fields},enc,shared),basis,w,rt),cfg["params"])
                swapped=max(float(abs(alt[m]-computed[m]).max()) for m in computed)
    assert swapped is not None and swapped<2e-5
    return {"rankings":count,"full_order_identical":equal,"top1_identical":head,"arm_swap_max_score_error_first_paper":swapped}
def main():
    manifest=read("manifest.json")["files"];assert all(filehash(D/path)==v for path,v in manifest.items())
    registration=read("registration.json");assert all(filehash(D/k)==v for k,v in registration["files"].items())
    dec=read("decision.json");fit=read("weights/seal.json")
    stages=list(dec["stages"])
    assert not fit["access"]["refused"] and not any(p.startswith(("acquisition/","data/dev/","data/confirm")) for p in fit["access"]["research_files"])
    for s in stages:
        pred=read("predictions/"+s+"/seal.json")
        assert pred["utc"]<read("results/"+s+".json")["utc"] and not pred["access"]["refused"]
        assert not any(p.endswith("/labels.jsonl.gz") for p in pred["access"]["research_files"])
        assert fit["utc"]<read("acquisition/"+s+"_receipt.json")["utc"]
    if not dec["confirmation_opened"]:
        assert not any(k.startswith(("acquisition/packages/confirm","data/confirm","predictions/confirm")) for k in manifest)
    src,truth=clinical_source(["bank","readout",*stages])
    print("reconstructed original offsets and all accepted labels",flush=True)
    results={s:verify_metrics(s,truth[s]) for s in stages}
    print("replayed full and contrast endpoints",results,flush=True)
    hardware={s:replay(s) for s in stages}
    out={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"manifest_files":len(manifest),
         "original_source":src,"metrics":results,"cpu_checkpoint_replay":hardware,"confirmation_opened":dec["confirmation_opened"],
         "max_projected_gradient":max(c["projected_gradient"] for v in fit["seeds"] for c in v["params"]["checks"].values())}
    with (D/"desktop_verification.json").open("x",encoding="utf8") as f:json.dump(out,f,indent=2)
    print(json.dumps(out))
if __name__=="__main__":main()
