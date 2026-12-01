"""Train or blind-score A02 inside a separate root. Call with python -I -B."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
SOURCE=Path(__file__).resolve().parent
ROOT=SOURCE.parent
sys.path.insert(0,str(SOURCE))
extra=ROOT.with_name(ROOT.name+"_lib")/"packages"
if extra.is_dir():sys.path.insert(1,str(extra))
import numpy as np
from ranker import ARMS,SEEDS,check,features,fit_language,one,train
def utc():return datetime.now(timezone.utc).isoformat()
def h(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(262144),b""):digest.update(b)
    return digest.hexdigest()
def js(path,x):
    with path.open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def load(path):
    with path.open(encoding="utf-8") as f:return json.load(f)
def lines(path):
    with path.open(encoding="utf-8") as f:return [json.loads(l) for l in f]
def stamp(paths):
    return {f.relative_to(ROOT).as_posix():h(f) for f in sorted(paths)}
def code():
    return stamp([ROOT/"protocol.md",ROOT/"scoring_plan.md",SOURCE/"ranker.py",SOURCE/"run.py",SOURCE/"prepare.py"])
def log(s):print(utc(),s,flush=True)
seen=set();denied=[];stage="init";released=set()
libroots=[Path(sys.prefix).resolve()/"lib",Path(sys.base_prefix).resolve()/"lib",Path(np.__file__).resolve().parent.parent]
if extra.is_dir():libroots.append(extra)
def guard(ev,args):
    if ev in ("subprocess.Popen","socket.connect","socket.bind","os.system","os.posix_spawn"):
        denied.append(ev);raise PermissionError(ev)
    if ev!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.fsdecode(args[0])).resolve()
    if path==ROOT or ROOT in path.parents:
        rel=path.relative_to(ROOT).as_posix()
        if rel.startswith("acquisition/") or (stage=="fit" and rel.startswith("data/confirm")) or (rel.startswith("data/confirm") and rel.endswith("/labels.jsonl") and rel.split("/")[1] not in released):
            denied.append(rel);raise PermissionError(rel)
        seen.add(rel)
    elif not any(path==p or p in path.parents for p in libroots) and path.as_posix() not in ("/dev/urandom","/dev/null","/etc/localtime"):
        denied.append(str(path));raise PermissionError(str(path))
def lang_for_feats(l):
    df,num,terms,ctx=l
    return df,num,{w:i for i,w in enumerate(terms)},ctx
def unique(rows):
    keys=[r["id"] for r in rows]
    assert len(keys)==len(set(keys))
    return keys
def bootstrap(v):
    rng=np.random.default_rng(5436019);n=len(v);vals=[]
    for _ in range(40):vals.append(v[rng.integers(n,size=(250,n))].mean(axis=1))
    return np.quantile(np.concatenate(vals),[.025,.975]).tolist()
def fit():
    t=time.monotonic(); d=ROOT/"data"/"fit"; ck=ROOT/"checkpoints";ck.mkdir()
    js(ROOT/"scoring_registration.json",{"utc":utc(),"files":code(),"fit_pool":stamp(d.glob("*.jsonl")),"fit_only":True,
        "python":sys.version,"numpy":np.__version__,"host":platform.node(),"seeds":SEEDS,"gradient_checks":check()})
    docs=lines(d/"inputs.jsonl");labels=lines(d/"labels.jsonl");assert unique(docs)==unique(labels)
    assert len(docs)>=30
    language=fit_language(docs); df,num,terms,ctx=language
    js(ck/"language.json",{"df":df,"section_count":num,"terms":terms})
    with (ck/"contexts.npy").open("xb") as f: np.save(f,ctx,allow_pickle=False)
    exs=[features(doc,lang_for_feats(language)) for doc in docs]; y=[l["gold"] for l in labels]
    training_logs={}; probe=exs[0][0]
    for seed in SEEDS:
        for arm in ARMS:
            params,loss=train(exs,y,arm,seed)
            file=ck/(arm+"_"+str(seed)+".npy")
            with file.open("xb") as f:np.save(f,params,allow_pickle=False)
            loaded=np.load(file,allow_pickle=False)
            np.testing.assert_array_equal(one(params,probe,arm),one(loaded,probe,arm))
            training_logs[arm+"_"+str(seed)]={"loss_by_epoch":loss,"shared_parameter_count":len(params),"reload_exact":True}
        log("sealed five fits for seed "+str(seed))
    js(ROOT/"fit_logs.json",training_logs)
    assert not denied and code()==load(ROOT/"scoring_registration.json")["files"]
    js(ROOT/"fit_access_audit.json",{"paths":sorted(seen),"denied":denied})
    js(ROOT/"checkpoint_seal.json",{"utc":utc(),"weights":stamp(ck.glob("*")),"code":code(),"fit_data":stamp(d.glob("*.jsonl")),
           "fit_docs":len(docs),"fit_queries":sum(map(len,y)),"seconds":time.monotonic()-t})
    log("FIT_SEALED")
def score():
    t=time.monotonic();ck=ROOT/"checkpoints"
    seal=load(ROOT/"checkpoint_seal.json")
    assert seal["weights"]==stamp(ck.glob("*")) and seal["code"]==code()
    d0=load(ck/"language.json")
    lang=lang_for_feats((d0["df"],d0["section_count"],d0["terms"],np.load(ck/"contexts.npy",allow_pickle=False)))
    params={(s,a):np.load(ck/(a+"_"+str(s)+".npy"),allow_pickle=False) for s in SEEDS for a in ARMS}
    out=ROOT/"predictions";out.mkdir()
    methods=(*ARMS,"bm25","r2_swap","r2_uniform")
    overall={}; previous=set(unique(lines(ROOT/"data"/"fit"/"inputs.jsonl")))
    for split in ("confirm_1","confirm_2"):
        directory=ROOT/"data"/split; inputs=directory/"inputs.jsonl";docs=lines(inputs);unique(docs)
        assert not previous.intersection(d["id"] for d in docs)
        previous.update(d["id"] for d in docs)
        if not docs:
            overall[split]={"documents":0,"gate":False,"outcome":"no eligible documents"}
            continue
        rank_path=out/(split+".jsonl.gz")
        comp_methods={m:[] for m in methods}
        with gzip.open(rank_path,"xt",encoding="utf-8") as f:
            for doc in docs:
                examples=features(doc,lang)
                predictions={}
                for m in methods:
                    rankings=[]
                    for s in SEEDS:
                        if m=="bm25":scores=[ex[-1] for ex in examples]
                        else:
                            arm=m if m in ARMS else "r2"
                            intervention=m.split("_",1)[1] if m in ("r2_swap","r2_uniform") else ""
                            scores=[one(params[s,arm],ex,arm,intervention) for ex in examples]
                        assert all(np.isfinite(x).all() for x in scores)
                        rankings.append([np.argsort(-x,kind="stable").tolist() for x in scores])
                    predictions[m]=rankings
                f.write(json.dumps({"id":doc["id"],"ranks":predictions},separators=(",",":"))+"\n")
        js(out/(split+"_before_labels.json"),{"utc":utc(),"predictions_sha256":h(rank_path),"inputs_sha256":h(inputs),
              "model_seal_sha256":h(ROOT/"checkpoint_seal.json"),"labels_were_unopened":True})
        released.add(split)
        labels=lines(directory/"labels.jsonl");assert unique(docs)==unique(labels)
        record=[]
        with gzip.open(rank_path,"rt",encoding="utf-8") as f:
            for row,label in zip(f,labels):
                obj=json.loads(row);assert obj["id"]==label["id"]
                truth=label["gold"];perdoc={}
                for m in methods:
                    all_ranks=np.array(obj["ranks"][m])
                    at=(all_ranks==np.asarray(truth)[None,:,None]).argmax(axis=2)+1
                    values=np.stack(((at==1).mean(axis=1),(at<=3).mean(axis=1),(1/at).mean(axis=1)),axis=1)
                    comp_methods[m].append(values);perdoc[m]=values.tolist()
                record.append({"id":label["id"],"per_seed_top1_recall3_mrr":perdoc})
        with gzip.open(out/(split+"_doc_metrics.json.gz"),"xt",encoding="utf-8") as f:json.dump(record,f,separators=(",",":"))
        metric={};contrasts={}
        for m,vals in comp_methods.items():
            v=np.stack(vals);comp_methods[m]=v
            metric[m]={"top1":float(v[:,:,0].mean()),"recall3":float(v[:,:,1].mean()),"mrr":float(v[:,:,2].mean()),
                       "top1_by_seed":dict(zip(map(str,SEEDS),v[:,:,0].mean(axis=0).tolist()))}
        for m,v in comp_methods.items():
            if m=="r2":continue
            diff=comp_methods["r2"][:,:,0]-v[:,:,0]
            contrasts[m]={"delta":float(diff.mean()),"ci95":bootstrap(diff.mean(axis=1)),"seeds":diff.mean(axis=0).tolist()}
        controls=("bm25","pool","uniform_multi","r2_swap")
        gate=len(docs)>=30 and all(contrasts[m]["delta"]>=.03 and contrasts[m]["ci95"][0]>0 and min(contrasts[m]["seeds"])>0 for m in controls)
        overall[split]={"documents":len(docs),"queries":sum(len(x["gold"]) for x in labels),"candidate_counts":[min(len(d["cards"]) for d in docs),max(len(d["cards"]) for d in docs)],
                       "arms":metric,"contrasts":contrasts,"gate":bool(gate)}
        log("completed blinded scoring "+split)
    assert not denied and seal["weights"]==stamp(ck.glob("*")) and seal["code"]==code()
    js(ROOT/"score_access_audit.json",{"paths":sorted(seen),"denied":denied})
    js(ROOT/"results.json",{"batches":overall,"both_pass":all(v["gate"] for v in overall.values()),"scoring_seconds":time.monotonic()-t,"utc":utc()})
    with (ROOT/"metrics.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f); w.writerow(["split","arm","top1","recall3","mrr"])
        for split,rr in overall.items():
            for m,v in rr.get("arms",{}).items():w.writerow([split,m,v["top1"],v["recall3"],v["mrr"]])
    log("SCORED")
if __name__=="__main__":
    assert sys.flags.isolated and sys.dont_write_bytecode
    stage=sys.argv[1];assert stage in ("fit","score");sys.addaudithook(guard)
    (fit if stage=="fit" else score)()
