from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import scipy
import sklearn
from library import R,SEEDS,STAGES,NAMES,access_guard,now,read,readtab,sha,store,table,writetab
from response import Device,Encoder,f_and_g,feature_set,fit_mapping,fit_readout,geo,local,prepare,scores,solve,train_matrix
W=R/"weights"

def test(device):
    audit=access_guard("check")
    f=np.array([[[.4,.3],[1.,.5],[.02,.7]],[[0.,.7],[1.,.05],[.2,.3]]],dtype=np.float64)
    base=np.zeros((2,3))
    y=np.array([[0,1,0],[0,0,1]],dtype=np.float64)
    center=np.array([.5,.5])
    c=np.array([.7,1.2])
    args=([f],[base],[y],center,.025)
    loss,g=f_and_g(c,*args)
    fd=[(f_and_g(c+np.eye(2)[i]*1e-4,*args)[0]-f_and_g(c-np.eye(2)[i]*1e-4,*args)[0])/.0002 for i in range(2)]
    opt,ck=solve(*args)
    a,b,ct,d=.8,.1,.3,.7
    p=local(a,b,ct,d,.8)
    checks={"gradient_central":float(np.abs(g-fd).max()),"toy_projected_gradient":ck["projected_gradient"],
            "positive":bool(local(a+.001,b,ct,d,.8)>p),
            "nonlinear_mixed_difference":float(geo(a+.1,d+.1)-geo(a+.1,d)-geo(a,d+.1)+geo(a,d)),
            "role_swap_changes_score":bool(abs(p-local(b,a,d,ct,.8))>.05),
            "same_body_degeneracy":bool(np.isclose(local(a,a,ct,ct,.8),geo(a,ct)))}
    assert checks["gradient_central"]<1e-7 and checks["nonlinear_mixed_difference"]>0 and checks["positive"] and checks["role_swap_changes_score"] and checks["same_body_degeneracy"]
    store(R/"results/math.json",{"utc":now(),"tests":checks,"access":audit()})

def save_np(p,**v):
    assert not p.exists()
    with p.open("xb") as f:np.savez_compressed(f,**v)
def load_np(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def train(rt):
    start=time.monotonic()
    audit=access_guard("train")
    sets=[]
    for s in STAGES[:2]:
        d,l=readtab(table(s,"text")),readtab(table(s,"gold"))
        assert d and [v["id"] for v in d]==[v["id"] for v in l]
        sets.append(list(zip(d,l,strict=True)))
    bank,readout=sets
    e,terms=Encoder.fit(bank)
    W.mkdir(exist_ok=True)
    writetab(W/"lexicon.jsonl.gz",[terms])
    save_np(W/"idf.npz",idf=e.idf)
    pre=train_matrix(bank,e)
    batch=[prepare(v,e) for v,l in readout]
    truth=[l for v,l in readout]
    records=[]
    for seed in SEEDS:
        st=time.monotonic()
        anchors,m,err=fit_mapping(pre,e,seed)
        basis=e.encode(anchors)
        mat=rt.bind(m)
        features=[feature_set(b,basis,mat,rt) for b in batch]
        params=fit_readout(features,truth)
        save_np(W/(str(seed)+".npz"),mapping=m)
        store(W/(str(seed)+".json"),{"params":params,"utterance_anchors":anchors})
        reload_e=Encoder(readtab(W/"lexicon.jsonl.gz")[0],load_np(W/"idf.npz")["idf"])
        reload_m=rt.bind(load_np(W/(str(seed)+".npz"))["mapping"])
        reload=read(W/(str(seed)+".json"))
        if len(batch):
            expected=scores(features[0],params)
            f=feature_set(prepare(readout[0][0],reload_e),reload_e.encode(reload["utterance_anchors"]),reload_m,rt)
            actual=scores(f,reload["params"])
            gap=max(float(abs(actual[n]-expected[n]).max()) for n in NAMES)
            assert gap<1e-5 and all(np.array_equal(np.argsort(-actual[n],kind="stable"),np.argsort(-expected[n],kind="stable")) for n in NAMES)
        records.append({"seed":seed,"seconds":time.monotonic()-st,"ridge_relative_residual":err,"reload_error":gap,
            "max_projected_gradient":max(v["projected_gradient"] for v in params["checks"].values()),"parameters":params})
        print("seed",seed,"kkt",records[-1]["max_projected_gradient"],"R2 coefficient",params["residuals"]["r2"],flush=True)
        assert time.monotonic()-start<5400
    store(W/"seal.json",{"utc":now(),"seconds":time.monotonic()-start,"per_seed":records,"compute":rt.report(),
        "runtime":{"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"python":sys.version},
        "vocabulary_size":len(terms),"files":{f.name:sha(f) for f in sorted(W.iterdir())},"access":audit()})
def rank(s,rt):
    audit=access_guard("rank",s)
    seal=read(W/"seal.json")
    assert all(sha(W/f)==v for f,v in seal["files"].items())
    e=Encoder(readtab(W/"lexicon.jsonl.gz")[0],load_np(W/"idf.npz")["idf"])
    docs=readtab(table(s,"text"))
    batch=[prepare(d,e) for d in docs]
    dest=R/"predictions"/s
    out={}
    for seed in SEEDS:
        cfg=read(W/(str(seed)+".json"))
        mat=rt.bind(load_np(W/(str(seed)+".npz"))["mapping"])
        basis=e.encode(cfg["utterance_anchors"])
        def rows():
            for b,d in zip(batch,docs,strict=True):
                value=scores(feature_set(b,basis,mat,rt),cfg["params"])
                assert all(np.isfinite(a).all() for a in value.values())
                yield {"id":d["id"],"orders":{k:np.argsort(-value[k],axis=1,kind="stable").tolist() for k in NAMES}}
        p=dest/(str(seed)+".jsonl.gz")
        writetab(p,rows())
        out[p.name]=sha(p)
    store(dest/"seal.json",{"utc":now(),"files":out,"weights":sha(W/"seal.json"),"access":audit(),"compute":rt.report()})
    print(s,"sealed",len(out),flush=True)
if __name__=="__main__":
    rt=Device()
    if sys.argv[1]=="check":test(rt)
    elif sys.argv[1]=="train":train(rt)
    elif sys.argv[1]=="rank":rank(sys.argv[2],rt)
