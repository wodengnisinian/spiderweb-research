import gc
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import scipy
import sklearn
from common import ROOT, METHODS, SEEDS, STAGES, WORDINGS, data_path, digest, get, put, rows, utc, write_rows
from guard import install
from retrieval import (Features, Projector, Scorer, background_samples, base_bank, calibrate, clusters,
                       final_scores, fit_base, fit_lambdas, load_npz, reference_tables, smooth, write_npz)

CK = ROOT/"checkpoints"

def check(p):
    audit = install("check")
    ref = np.linspace(0,0.8,47)
    x = np.array([0,.12,.41,.78,1.])
    tail = calibrate(x,ref)
    raw = np.array([[[.9,.1,.0]],[[.0,.1,.9]]])
    flipped = np.log(np.array([[[.85,.10,.05]],[[.05,.10,.85]]]))
    y = smooth(raw,flipped)[:,:,0]
    higher = raw.copy()
    higher[0,0,2] += .05
    node = np.array([[1.,2.,4.],[4.,2.,1.]])
    from common import RESIDUAL
    zz = {m:node*.16 for m in RESIDUAL}
    s = final_scores((node,2*node,zz),[1.,1.],dict.fromkeys(RESIDUAL,0.))
    tests = {"background_monotone":bool(np.all(np.diff(tail)>=0) and tail[-1]>tail[0]),
             "positive_finite_difference":bool((smooth(higher,flipped)[:,0,0]>y[:,0]).all()),
             "different_questions_switch_first_node":list(np.argmax(y,axis=1))==[0,1],
             "permutation_equivariant":bool(np.allclose(smooth(raw[::-1],flipped)[:,:,0],y[:,::-1])),
             "zero_increment":all(np.array_equal(s[name],s["base"]) for name in RESIDUAL)}
    assert all(tests.values()),tests
    put(ROOT/"results/numerical_checks.json",{"utc":utc(),"checks":tests,"compute":p.status(),"access":audit()})

def fit(p):
    start = time.monotonic()
    audit = install("fit")
    parts = {}
    for stage in STAGES[:3]:
        a,b = rows(data_path(stage,"inputs")),rows(data_path(stage,"labels"))
        assert a and len(a)==len(b)
        assert all(x["id"]==y["id"] and "aliases" not in x and not any(y["cold"]) for x,y in zip(a,b,strict=True))
        parts[stage] = list(zip(a,b,strict=True))
    f,words = Features.fit(parts["bank"])
    topics,shared,positives,doc_ids,styles,accounting = base_bank(parts["bank"],f)
    bg = background_samples(parts["reference"],f,topics)
    CK.mkdir(exist_ok=True)
    write_rows(CK/"vocabulary.jsonl.gz",[{"words":words,"topics":topics}])
    write_npz(CK/"shared.npz",{**shared,"idf":f.idf})
    beta,common_pool,base_objective = None,None,None
    summaries = []
    for seed in SEEDS:
        t = time.monotonic()
        state = clusters(positives,doc_ids,styles,seed)
        state.update(reference_tables(bg,shared,state,p))
        scorer = Scorer(f,shared,state,p)
        pre = [(*scorer.features(d["nodes"],d["queries"]), lab["gold"]) for d,lab in parts["readout"]]
        if beta is None:
            beta,base_objective = fit_base(pre)
        lam = fit_lambdas(pre,beta,common_pool)
        common_pool = lam["pool"]
        path = CK/(str(seed)+".npz")
        write_npz(path,state)
        put(CK/(str(seed)+".json"),{"lambda":lam,"beta":beta.tolist()})
        loaded = load_npz(path)
        assert all(np.array_equal(loaded[k],state[k]) for k in state)
        meta = get(CK/(str(seed)+".json"))
        reload_shared = load_npz(CK/"shared.npz")
        saved_words = rows(CK/"vocabulary.jsonl.gz")[0]["words"]
        reload_scorer = Scorer(Features(saved_words,reload_shared["idf"]),reload_shared,loaded,p)
        d = parts["readout"][0][0]
        original = final_scores(pre[0][:3],beta,lam)
        replay = final_scores(reload_scorer.features(d["nodes"],d["queries"]),meta["beta"],meta["lambda"])
        error = max(float(np.max(abs(original[k]-replay[k]))) for k in METHODS)
        assert error < 1e-5 and all(np.array_equal(np.argsort(-original[k],kind="stable"),np.argsort(-replay[k],kind="stable")) for k in METHODS)
        summary = {"seed":seed,"lambda":lam,"beta":beta.tolist(),"reference_counts":state["ref_n"].tolist(),
                   "kmeans_iterations":state["kmeans_iter"].tolist(),"reloaded_max_error":error,
                   "seconds":round(time.monotonic()-t,2)}
        summaries.append(summary)
        print("fit seed",seed,"lambda R2",round(lam["r2"],5),"seconds",summary["seconds"],flush=True)
        del pre, reload_scorer, scorer
        gc.collect()
        if time.monotonic()-start >= 90*60:
            raise TimeoutError("registered fit time ceiling")
    files = {v.name:digest(v) for v in sorted(CK.iterdir()) if v.is_file()}
    put(CK/"seal.json",{"utc":utc(),"seconds":time.monotonic()-start,"files":files,"compute":p.status(),
        "software":{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__},
        "topic_evidence":accounting,"base_objective":base_objective,"seeds":summaries,"access":audit()})

def predict(stage,p):
    audit = install("predict",stage)
    seal = get(CK/"seal.json")
    for name,sha in seal["files"].items():
        assert digest(CK/name) == sha
    docs = rows(data_path(stage,"inputs"))
    pred = ROOT/"predictions"/stage
    words = rows(CK/"vocabulary.jsonl.gz")[0]["words"]
    shared = load_npz(CK/"shared.npz")
    f = Features(words,shared["idf"])
    files = {}
    for seed in SEEDS:
        scorer = Scorer(f,shared,load_npz(CK/(str(seed)+".npz")),p)
        params = get(CK/(str(seed)+".json"))
        for wording in WORDINGS:
            def ranked():
                for d in docs:
                    q = d["queries" if wording=="canonical" else "aliases"]
                    feat = scorer.features(d["nodes"],q)
                    scores = final_scores(feat,params["beta"],params["lambda"])
                    assert all(np.isfinite(s).all() for s in scores.values())
                    yield {"id":d["id"],"ranks":{k:np.argsort(-scores[k],axis=1,kind="stable").tolist() for k in METHODS}}
            path = pred/(str(seed)+"_"+wording+".jsonl.gz")
            write_rows(path,ranked())
            files[path.name] = digest(path)
    put(pred/"seal.json",{"utc":utc(),"files":files,"seeds":SEEDS,"wordings":WORDINGS,"arms":METHODS,
                         "fit_seal":digest(CK/"seal.json"),"access":audit(),"compute":p.status()})
    print("prediction seal",stage,len(files),flush=True)

if __name__ == "__main__":
    p = Projector()
    print("compute",p.status(),flush=True)
    role = sys.argv[1]
    if role == "check":
        check(p)
    elif role == "fit":
        fit(p)
    elif role == "predict":
        predict(sys.argv[2],p)
