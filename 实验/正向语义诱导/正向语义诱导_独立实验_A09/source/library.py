import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
from collections import Counter
R=Path(__file__).resolve().parents[1]
STAGES=("bank","readout","dev","confirm_dmv","confirm_student")
SEEDS=(4421,4591,4759,4931,5101)
NAMES=("bm25","base","pool","maxsim","reuse","general","r2","neutral","wrong_history","same_body")
def words(s):
    return re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",s).lower())
def norm(s):
    return " ".join(words(s))
def key(s):
    return hashlib.sha256(s.encode()).hexdigest()
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def store(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists(),p
    tmp=p.with_name(p.name+".writing")
    tmp.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    os.replace(tmp,p)
def table(s,k):
    return R/"data"/s/(k+".jsonl.gz")
def readtab(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return [json.loads(v) for v in f]
def writetab(p,items):
    p.parent.mkdir(exist_ok=True,parents=True)
    assert not p.exists()
    tmp=p.with_name(p.name+".writing")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=4) as f:
        for item in items:f.write(json.dumps(item,ensure_ascii=False,separators=(",",":"))+"\n")
    os.replace(tmp,p)
def access_guard(role,stage=""):
    inside=(str(R)+os.sep)
    allow=["source/","weights/","protocol_seal.json"]
    writes={"train":["weights/"],"rank":["predictions/"+stage+"/"],"score":["results/"],"check":["results/"]}[role]
    allow+=writes
    if role=="train":
        allow += ["data/"+s+"/"+n+".jsonl.gz" for s in STAGES[:2] for n in ("text","gold")]
    if role in ("rank","score"):
        allow+=["data/"+stage+"/text.jsonl.gz"]
    if role=="score":
        allow+=["data/"+stage+"/gold.jsonl.gz","predictions/"+stage+"/"]
    sys_paths=tuple(os.path.realpath(v)+os.sep for v in (sys.prefix,sys.base_prefix,"/usr","/lib","/lib64","/etc","/dev","/proc","/sys"))
    logged=Counter()
    refusals=[]
    def deny(s):
        refusals.append(s)
        raise PermissionError(s)
    def hook(ev,args):
        if ev in ("socket.connect","subprocess.Popen","os.system"):
            deny(ev)
        if ev!="open" or not isinstance(args[0],(str,os.PathLike,bytes)):return
        p=os.path.realpath(os.fsdecode(args[0]))
        writing=args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC)
        if p.startswith(inside):
            rel=p[len(inside):].replace(os.sep,"/")
            match=lambda x:rel.startswith(x) if x.endswith("/") else rel==x
            if not any(map(match,allow)) or writing and not any(map(match,writes)):deny(rel)
            logged[rel]+=1
        elif not p.startswith(sys_paths) or writing and not p.startswith("/dev/"):deny(p)
    sys.addaudithook(hook)
    return lambda:{"role":role,"stage":stage,"opened":dict(logged),"denied":refusals}
