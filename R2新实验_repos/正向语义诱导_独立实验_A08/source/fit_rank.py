import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import scipy
import sklearn
from io_tools import ARMS, R, SEEDS, STAGES, guard, load_rows, path, read, save, save_rows, sha, utc
from matching import Runtime, Text, allocations, features, paired_bank, projections, rank_scores, readouts

W=R/"weights"

def store_np(p,**v):
    assert not p.exists()
    with p.open("xb") as f:
        np.savez_compressed(f,**v)

def read_np(p):
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def numeric(rt):
    access=guard("check")
    u=np.zeros((1,3,2,4),dtype=np.float64)
    for i in range(3):
        u[0,i,0,0]=1
        u[0,i,1,i]=1
    c,f,m,h=allocations(u)
    v=u.copy()
    v[0,1,0,3]+=.01
    more=allocations(v)[0]
    fake=np.array([[0.,1.],[1.,0.]])
    feat=(fake,fake,{k:fake for k in ("pool","maxsim","free","hard","r2","lex")})
    result=rank_scores(feat,{"beta":[1.,1.],"lambda":dict.fromkeys(("pool","maxsim","free","hard","r2"),0.)})
    checks={"same_independent_maximum":bool(m[0,0]==m[0,1] and abs(f[0,0]-f[0,1])<1e-12),
            "collision_reduces_injective":bool(c[0,1]>c[0,0] and h[0,1]>h[0,0]),
            "positive_partial":bool(0<(more[0,0]-c[0,0])/.01<1/3),
            "within_node_permutation":bool(np.allclose(allocations(u[:,:,:,[2,3,1,0]])[0],c)),
            "candidate_permutation":bool(np.allclose(allocations(u[:,:,::-1,:])[0],c[:,::-1])),
            "zero_addition":all(np.array_equal(result[k],result["base"]) for k in ARMS if k!="bm25")}
    assert all(checks.values()),checks
    save(R/"results/math.json",{"checks":checks,"toy_constrained":c.tolist(),"toy_free":f.tolist(),"utc":utc(),"access":access()})

def train(rt):
    t0=time.monotonic()
    access=guard("train")
    parts=[]
    for stage in STAGES[:2]:
        d,l=load_rows(path(stage,"visible")),load_rows(path(stage,"gold"))
        assert d and [v["id"] for v in d]==[v["id"] for v in l]
        parts.append(list(zip(d,l,strict=True)))
    bank,readout=parts
    text,words=Text.from_bank(bank)
    q,d=paired_bank(bank,text)
    W.mkdir(exist_ok=True)
    save_rows(W/"words.jsonl.gz",[{"words":words}])
    store_np(W/"idf.npz",idf=text.idf)
    prep=[text.paper(v["nodes"],v["queries"]) for v,_ in readout]
    labels=[a for _,a in readout]
    seedinfo=[]
    for seed in SEEDS:
        start=time.monotonic()
        wq,wd,s=projections(q,d,seed)
        bq,bd=rt.bind(wq),rt.bind(wd)
        batch=[features(x,rt,bq,bd) for x in prep]
        params=readouts(batch,labels)
        save(W/(str(seed)+".json"),params)
        store_np(W/(str(seed)+".npz"),question=wq,evidence=wd,singular=s)
        saved=read_np(W/(str(seed)+".npz"))
        reloaded=Text(load_rows(W/"words.jsonl.gz")[0]["words"],read_np(W/"idf.npz")["idf"])
        doc=readout[0][0]
        new=features(reloaded.paper(doc["nodes"],doc["queries"]),rt,rt.bind(saved["question"]),rt.bind(saved["evidence"]))
        s1=rank_scores(batch[0],params)
        s2=rank_scores(new,read(W/(str(seed)+".json")))
        err=max(float(np.abs(s1[n]-s2[n]).max()) for n in ARMS)
        assert err<2e-5 and all(np.array_equal(np.argsort(-s1[n],kind="stable"),np.argsort(-s2[n],kind="stable")) for n in ARMS)
        ended=time.monotonic()
        seedinfo.append({"seed":seed,"seconds":ended-start,"reload_max_error":err,"parameters":params})
        assert ended-t0<5400
        print(seed,"seconds",round(ended-start,1),"lambda",round(params["lambda"]["r2"],4),flush=True)
    save(W/"freeze.json",{"utc":utc(),"seconds":time.monotonic()-t0,"seed_info":seedinfo,"compute":rt.status(),
          "vocabulary":len(words),"training_pairs":q.shape[0],"supervised_rank":wq.shape[1],
          "versions":{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__},
          "files":{p.name:sha(p) for p in sorted(W.iterdir())},"access":access()})

def rank(stage,rt):
    access=guard("rank",stage)
    frozen=read(W/"freeze.json")
    assert all(sha(W/p)==h for p,h in frozen["files"].items())
    text=Text(load_rows(W/"words.jsonl.gz")[0]["words"],read_np(W/"idf.npz")["idf"])
    docs=load_rows(path(stage,"visible"))
    prep=[text.paper(x["nodes"],x["queries"]) for x in docs]
    ranks=R/"ranks"/stage
    files={}
    for seed in SEEDS:
        params=read(W/(str(seed)+".json"))
        state=read_np(W/(str(seed)+".npz"))
        wq,wd=rt.bind(state["question"]),rt.bind(state["evidence"])
        def predicted():
            for x,v in zip(prep,docs,strict=True):
                feat=features(x,rt,wq,wd)
                scores=rank_scores(feat,params)
                assert all(np.isfinite(z).all() for z in scores.values())
                yield {"id":v["id"],"order":{n:np.argsort(-scores[n],axis=1,kind="stable").tolist() for n in ARMS}}
        f=ranks/(str(seed)+".jsonl.gz")
        save_rows(f,predicted())
        files[f.name]=sha(f)
    save(ranks/"freeze.json",{"utc":utc(),"files":files,"train_freeze":sha(W/"freeze.json"),"access":access(),"compute":rt.status()})
    print("predictions frozen",stage,len(docs),len(files),flush=True)

if __name__=="__main__":
    rt=Runtime()
    if sys.argv[1]=="check":
        numeric(rt)
    elif sys.argv[1]=="train":
        train(rt)
    elif sys.argv[1]=="rank":
        rank(sys.argv[2],rt)
