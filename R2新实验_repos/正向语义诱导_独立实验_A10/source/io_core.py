import collections
import datetime
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
PHASES=("bank","readout","dev","confirm_early","confirm_late")
SEEDS=(5801,6029,6257,6473,6719)
ARMS=("bm25","base","pool","maxsim","independent","local_sum","r2","same_independent","rotate","donor")
CORE=ARMS[:6]
FIT=("pool","maxsim","independent","local_sum","r2")
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf8"))
def jsonout(p,v):
    assert not p.exists(),p
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(p.name+".partial")
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    os.replace(tmp,p)
def src(s,name):return R/"data"/s/(name+".jsonl.gz")
def iterrows(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        for row in f:yield json.loads(row)
def write_rows(p,rows):
    assert not p.exists(),p
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(p.name+".partial")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=5) as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    os.replace(tmp,p)
def guarded(role, stage=""):
    root=str(R)+os.sep
    allow=["source/","registration.json","weights/"]
    writes={"train":["weights/"],"rank":["predictions/"+stage+"/"],"score":["results/"],"selftest":["results/"]}[role]
    allow+=writes
    if role=="train":allow+=["data/"+s+"/"+n+".jsonl.gz" for s in PHASES[:2] for n in ("input","labels")]
    if role in ("rank","score"):allow.append("data/"+stage+"/input.jsonl.gz")
    if role=="score":allow+=["data/"+stage+"/labels.jsonl.gz","predictions/"+stage+"/"]
    runtime=tuple(os.path.realpath(p)+os.sep for p in (sys.prefix,sys.base_prefix,"/usr","/etc","/lib","/lib64","/dev","/proc","/sys"))
    seen=collections.Counter();refused=[]
    def deny(p):
        refused.append(p)
        raise PermissionError(p)
    def hook(event,args):
        if event in ("socket.connect","subprocess.Popen","os.system"):deny(event)
        if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=os.path.realpath(os.fsdecode(args[0]))
        writing=args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if p.startswith(root):
            rel=p[len(root):].replace(os.sep,"/")
            fits=lambda v:rel.startswith(v) if v.endswith("/") else v==rel
            if not any(fits(v) for v in allow) or writing and not any(fits(v) for v in writes):deny(rel)
            seen[rel]+=1
        elif not p.startswith(runtime) or writing and not p.startswith("/dev/"):deny(p)
    sys.addaudithook(hook)
    return lambda:{"role":role,"stage":stage,"research_files":dict(seen),"refused":refused}
