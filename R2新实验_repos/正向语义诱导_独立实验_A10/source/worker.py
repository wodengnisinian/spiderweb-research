from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import scipy
import sklearn
from sklearn.utils.parallel import _get_threadpool_controller
from io_core import ARMS,PHASES,R,SEEDS,guarded,iterrows,jsonout,now,read,sha,src,write_rows
from representation import Device,Encoder,features,kernel,lme,padded_windows,prepare,train_projection,training_arrays
from fit_loss import fit,objective,observations,score
W=R/"weights"
def npout(p,**arrays):
    assert not p.exists(),p
    with p.open("xb") as f:np.savez_compressed(f,**arrays)
def npr(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def ranking(x):return np.argsort(-np.round(x,6),axis=1,kind="stable")
def numerical(rt):
    access=guarded("selftest")
    a=np.array([[[.9,.2,.1],[.9,.2,.1]]]);b=np.array([[[.9,.2,.1],[.1,.2,.9]]])
    coupled=lme(a*b,2);free=lme((a[:,:,:,None]*b[:,:,None,:]).reshape(1,2,9),2)
    changed=a.copy();changed[0,0,1]+=.001
    f=np.array([[[.2,.7],[.8,.3],[.1,.8]],[[.9,.1],[.2,.8],[.5,.5]]])
    labs={"gold":[[1],[0]],"pairs":[[0,1,"disjoint"]]}
    row=observations(f,np.zeros((2,3)),labs)
    v=np.array([.8,.4]);center=np.array([.5,.5])
    ev,g=objective(v,[row],center,.02);delta=.0001;eye=np.eye(2)
    fd=np.array([(objective(v+delta*e,[row],center,.02)[0]-objective(v-delta*e,[row],center,.02)[0])/(2*delta) for e in eye])
    blank=np.full((2,3,3),.5)
    feat=(np.ones((2,3,6)),{n:blank for n in ARMS if n not in ("base","bm25")})
    params={"beta":[1.]*6,"residual":{"r2":[0.,0.,0.]}}
    rr=score(feat,params)
    checks={"positive_derivative":bool(lme(changed*b,2)[0,0]>coupled[0,0]),
            "coincident_matches_distinguished":bool(coupled[0,0]>coupled[0,1] and np.allclose(free[0,0],free[0,1])),
            "joint_window_permutation":bool(np.allclose(lme((a*b)[:,:,::-1],2),coupled)),
            "candidate_permutation":bool(np.allclose(lme((a*b)[:,::-1,:],2),coupled[:,::-1])),
            "short_block_slot_alignment":len(padded_windows(["short","one two three four five six seven eight nine ten eleven twelve"]))==6,
            "zero_residual":all(np.array_equal(w,rr["base"]) for k,w in rr.items() if k!="bm25"),
            "analytic_gradient":float(abs(fd-g).max())}
    assert all(val for k,val in checks.items() if k!="analytic_gradient") and checks["analytic_gradient"]<1e-7
    jsonout(R/"results/math.json",{"utc":now(),"checks":checks,"access":access()})
def train(rt):
    t0=time.monotonic();audit=guarded("train")
    parts=[]
    for s in PHASES[:2]:
        d=list(iterrows(src(s,"input")));l=list(iterrows(src(s,"labels")))
        assert d and [x["id"] for x in d]==[v["id"] for v in l]
        parts.append(list(zip(d,l,strict=True)))
    bank,readout=parts
    e,vocab=Encoder.fit(bank)
    print("training vocabulary",len(vocab),flush=True)
    q,y,weights,terms,report,report_diag=training_arrays(bank,e)
    print("trained report language",report_diag,flush=True)
    W.mkdir(exist_ok=True)
    write_rows(W/"terms.jsonl.gz",[vocab]);npout(W/"shared.npz",idf=e.idf,**report)
    batch=[prepare(d,e,report) for d,l in readout];answers=[l for d,l in readout]
    records=[]
    for seed in SEEDS:
        start=time.monotonic()
        names,w,err=train_projection(q,y,weights,terms,e,seed)
        anchor=e.query(names);matrix=rt.bind(w)
        feats=[features(pre,anchor,matrix,rt) for pre in batch]
        params=fit(feats,answers)
        npout(W/(str(seed)+".npz"),projection=w)
        jsonout(W/(str(seed)+".json"),{"outcome_anchors":names,"params":params})
        shared=npr(W/"shared.npz");copy=Encoder(next(iterrows(W/"terms.jsonl.gz")),shared["idf"])
        conf=read(W/(str(seed)+".json"));ww=rt.bind(npr(W/(str(seed)+".npz"))["projection"])
        fresh=features(prepare(readout[0][0],copy,shared),copy.query(conf["outcome_anchors"]),ww,rt)
        original=score(feats[0],params);replay=score(fresh,conf["params"])
        gap=max(float(np.max(np.abs(original[m]-replay[m]))) for m in ARMS)
        assert gap<2e-5 and all(np.array_equal(ranking(original[m]),ranking(replay[m])) for m in ARMS)
        records.append({"seed":seed,"seconds":time.monotonic()-start,"ridge_residual":err,"reload_error":gap,
                        "params":params})
        print("fit seed",seed,"seconds",round(records[-1]["seconds"],1),"R2 coefficients",params["residual"]["r2"],flush=True)
        del feats;gc.collect()
        assert time.monotonic()-t0<5400
    jsonout(W/"seal.json",{"utc":now(),"seconds":time.monotonic()-t0,"seeds":records,"window_model":report_diag,
         "outcome_terms":len(terms),"vocabulary":len(vocab),"runtime":{"python":sys.version,"sklearn":sklearn.__version__,
         "scipy":scipy.__version__,"numpy":np.__version__},"compute":rt.status(),
         "files":{p.name:sha(p) for p in sorted(W.iterdir())},"access":audit()})
def rank(s,rt):
    access=guarded("rank",s);frozen=read(W/"seal.json")
    assert all(sha(W/k)==v for k,v in frozen["files"].items())
    shared=npr(W/"shared.npz");e=Encoder(next(iterrows(W/"terms.jsonl.gz")),shared["idf"])
    docs=list(iterrows(src(s,"input")));batch=[prepare(d,e,shared) for d in docs]
    out=R/"predictions"/s;files={}
    for seed in SEEDS:
        state=read(W/(str(seed)+".json"));m=rt.bind(npr(W/(str(seed)+".npz"))["projection"]);anchor=e.query(state["outcome_anchors"])
        def pred():
            for d,b in zip(docs,batch,strict=True):
                scores=score(features(b,anchor,m,rt),state["params"])
                assert all(np.isfinite(v).all() for v in scores.values())
                yield {"id":d["id"],"order":{n:ranking(scores[n]).tolist() for n in ARMS}}
        p=out/(str(seed)+".jsonl.gz");write_rows(p,pred());files[p.name]=sha(p)
    jsonout(out/"seal.json",{"utc":now(),"files":files,"weights":sha(W/"seal.json"),"access":access(),"compute":rt.status()})
    print("ranked",s,len(files),flush=True)
if __name__=="__main__":
    _get_threadpool_controller()
    rt=Device()
    if sys.argv[1]=="selftest":numerical(rt)
    elif sys.argv[1]=="train":train(rt)
    elif sys.argv[1]=="rank":rank(sys.argv[2],rt)
