import datetime
import gzip
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[1]
STAGES = ("bank","readout","dev","confirm_a","confirm_b")
SEEDS = (2311,2539,2767,2999,3203)
ARMS = ("bm25","base","pool","maxsim","free","hard","r2","same_free","same_lex","same_donor")
CORE = ARMS[:5]
FIT_ARMS = ("pool","maxsim","free","hard","r2")

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()

def tokens(s):
    return re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",s).lower())

def normalize(s):
    return " ".join(tokens(s))

def path(stage,part):
    return R/"samples"/stage/(part+".jsonl.gz")

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        while b:=f.read(1<<20):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))

def save(p,item):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists(),p
    tmp=p.with_name(p.name+".writing")
    tmp.write_text(json.dumps(item,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    os.replace(tmp,p)

def load_rows(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return [json.loads(s) for s in f]

def save_rows(p,items):
    p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists(),p
    tmp=p.with_name(p.name+".writing")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=4) as out:
        for a in items:
            out.write(json.dumps(a,separators=(",",":"),ensure_ascii=False)+"\n")
    os.replace(tmp,p)

def guard(role, stage=""):
    permitted = ["source/","commitment.json","weights/"]
    writable = ["weights/"] if role=="train" else ["ranks/"+stage+"/"] if role=="rank" else ["results/"]
    if role=="train":
        for s in STAGES[:2]:
            permitted.extend("samples/"+s+"/"+p+".jsonl.gz" for p in ("visible","gold"))
    elif role in ("rank","assess"):
        permitted.append("samples/"+stage+"/visible.jsonl.gz")
        if role=="assess":
            permitted.extend(("samples/"+stage+"/gold.jsonl.gz","ranks/"+stage+"/","results/"))
    permitted.extend(writable)
    base=str(R)+os.sep
    system=[os.path.realpath(p)+os.sep for p in (sys.prefix,sys.base_prefix,"/lib","/lib64","/usr","/etc","/dev","/proc","/sys")]
    access=Counter()
    refused=[]
    def deny(x):
        refused.append(x)
        raise PermissionError(x)
    def hook(e,a):
        if e in ("socket.connect","subprocess.Popen","os.system"):
            deny(e)
        if e!="open" or not isinstance(a[0],(str,bytes,os.PathLike)):
            return
        name=os.path.realpath(os.fsdecode(a[0]))
        writing=a[2] & (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC)
        if name.startswith(base):
            rel=name[len(base):].replace(os.sep,"/")
            allowed=lambda x:rel.startswith(x) if x.endswith("/") else rel==x
            if not any(allowed(p) for p in permitted) or writing and not any(allowed(p) for p in writable):
                deny(rel)
            access[rel]+=1
        elif not any(name.startswith(p) for p in system) or writing and not name.startswith("/dev/"):
            deny(name)
    sys.addaudithook(hook)
    return lambda:{"phase":role,"stage":stage,"files":dict(access),"refused":refused}
