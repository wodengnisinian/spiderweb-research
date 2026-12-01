"""Isolated numerical worker. No outgoing network, no access to acquisition files."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
from datetime import datetime,timezone
import gzip,hashlib,json,sys,time,platform
SRC=Path(__file__).resolve().parent;ROOT=SRC.parent
sys.path.insert(0,str(SRC))
LIB=ROOT.with_name(ROOT.name+"_lib")/"packages"
if LIB.is_dir():sys.path.insert(1,str(LIB))
import numpy as np
from features import ARMS,SEEDS,compute,doc_text,estimate,fit_ranker,self_check
from evaluate import write_ranks,score
stage=sys.argv[1];release=False;opened=set();denied=[]
def utc():return datetime.now(timezone.utc).isoformat()
def hx(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while b:=f.read(262144):h.update(b)
    return h.hexdigest()
def js(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def load(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def rows(p):
    with p.open(encoding="utf8") as f:return [json.loads(l) for l in f]
def files():
    return {f.relative_to(ROOT).as_posix():hx(f) for f in sorted([ROOT/"protocol.md",*SRC.glob("*.py")])}
allow=[Path(sys.base_prefix).resolve()/"lib",Path(sys.prefix).resolve()/"lib",Path(np.__file__).resolve().parent.parent,LIB]
def guard(ev,args):
    if ev in ("socket.connect","socket.bind","os.system","subprocess.Popen","os.posix_spawn"):
        denied.append(ev);raise PermissionError(ev)
    if ev!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(args[0])).resolve()
    if ROOT in p.parents:
        rel=p.relative_to(ROOT).as_posix()
        if rel.startswith("acquisition/") or (rel.startswith("data/") and rel.split("/")[1]!=stage) or (rel.startswith("data/") and rel.endswith("/labels.jsonl") and stage!="fit" and not release):
            denied.append(rel);raise PermissionError(rel)
        opened.add(rel);return
    if not any(p==a or a in p.parents for a in allow) and p.as_posix() not in ("/dev/urandom","/dev/null","/etc/localtime"):
        denied.append(str(p));raise PermissionError(str(p))
def train():
    base=ROOT/"data/fit";ck=ROOT/"checkpoints";ck.mkdir()
    assert not (ROOT/"data/dev").exists()
    docs=[doc_text(x) for x in rows(base/"inputs.jsonl")]; yy=rows(base/"labels.jsonl")
    assert [d["id"] for d in docs]==[v["id"] for v in yy]
    lab=[v["gold"] for v in yy];days=sorted({d["day"] for d in docs})
    assert len(days)>=6 and len(docs)>=35 and sum(map(len,lab))>=250
    examples=[None]*len(docs)
    for fold in (0,1):
        hold=set(days[fold::2]);tr=[i for i,d in enumerate(docs) if d["day"] not in hold]
        lang=estimate([docs[i] for i in tr],[lab[i] for i in tr])
        for i,d in enumerate(docs):
            if d["day"] in hold:examples[i]=compute(d,lang)
        print(utc(),"cross-fit fold",fold,"complete",flush=True)
    assert all(d is not None for d in examples)
    lang=estimate(docs,lab)
    with gzip.open(ck/"association.json.gz","xt",encoding="utf8") as f:json.dump(lang,f,ensure_ascii=False,separators=(",",":"))
    params={}; hist={}
    for seed in SEEDS:
        for arm in ARMS:
            p,loss=fit_ranker(examples,lab,arm,seed);k=arm+"_"+str(seed)
            params[k]=p.tolist();hist[k]=loss
        print(utc(),"trained all arms",seed,flush=True)
    js(ck/"heads.json",params);js(ROOT/"logs/fit_loss.json",hist)
    reload=load(ck/"heads.json")
    for k,learned in params.items():np.testing.assert_array_equal(reload[k],learned)
    js(ROOT/"checkpoint_seal.json",{"utc":utc(),"code":files(),"fit_data":{p.name:hx(p) for p in base.glob("*.jsonl")},
       "weights":{p.name:hx(p) for p in ck.glob("*")},"fit_dates":len(days),"fit_docs":len(docs),"fit_questions":sum(map(len,lab)),
       "seeds":SEEDS,"readouts":len(params),"reloaded_equal":True,"python":sys.version,"numpy":np.__version__,"hostname":platform.node(),
       "cross_fitting":"alternating unique fit dates; each training feature uses the opposite dates' true and null association tables"})
def evaluate():
    global release
    ck=ROOT/"checkpoints";s=load(ROOT/"checkpoint_seal.json")
    assert s["code"]==files() and {p.name:hx(p) for p in ck.glob("*")}==s["weights"]
    folder=ROOT/"data"/stage;inputs=folder/"inputs.jsonl";docs=[doc_text(d) for d in rows(inputs)]
    with gzip.open(ck/"association.json.gz","rt",encoding="utf8") as f:lang=json.load(f)
    heads=load(ck/"heads.json");ps={(seed,arm):np.array(heads[arm+"_"+str(seed)]) for seed in SEEDS for arm in ARMS}
    if not docs:
        js(ROOT/"logs"/(stage+"_result.json"),{"split":stage,"days":0,"documents":0,"questions":0,"enough":False,"arms":{},"contrasts":{},"passes_registered_gate":False})
        return
    pred=ROOT/"predictions"/(stage+".jsonl.gz")
    write_ranks(docs,(compute(d,lang) for d in docs),ps,pred)
    js(ROOT/"predictions"/(stage+"_prelabel_seal.json"),{"utc":utc(),"ranks_sha256":hx(pred),"inputs_sha256":hx(inputs),"checkpoint_seal_sha256":hx(ROOT/"checkpoint_seal.json"),"labels_unopened":True})
    release=True
    yy=rows(folder/"labels.jsonl")
    assert [d["id"] for d in docs]==[y["id"] for y in yy]
    result=score(stage,pred,yy,ROOT/"predictions"/(stage+"_day_metrics.jsonl.gz"))
    js(ROOT/"logs"/(stage+"_result.json"),result)
    print(utc(),stage,"gate",result["passes_registered_gate"],flush=True)
if __name__=="__main__":
    assert stage in ("fit","dev","confirm_1","confirm_2") and sys.flags.isolated and sys.dont_write_bytecode
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(10800,10800));resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    sys.addaudithook(guard)
    assert files()==load(ROOT/"preanalysis_commitment.json")["files"]
    start=time.monotonic()
    if stage=="fit":
        js(ROOT/"logs/numerical_checks.json",self_check());train()
    else:evaluate()
    assert not denied
    js(ROOT/"logs"/(stage+"_access.json"),{"paths":sorted(opened),"denied":denied,"seconds":time.monotonic()-start})
