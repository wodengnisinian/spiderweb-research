"""Author-provided labels and disjoint literary/news work partitions for two-sentence retrieval."""
from collections import Counter
from datetime import datetime,timezone
import gzip
import hashlib
import html
import json
from pathlib import Path
import os
import re
import sys
import unicodedata
import zipfile
ROOT=Path(__file__).resolve().parent.parent
SALT="A06-sets-20261130"
STAGES=("fit","dev","confirm_a","confirm_b")
RAW="35fc7ba1a703a0dc499c8de174b051721ce560e93775a4954493344bbf3b570e"
TAG=re.compile(r"<b>\s*Sent\s*(\d+)\s*:\s*</b>",re.I)
def utc():return datetime.now(timezone.utc).isoformat()
def h(s):return hashlib.sha256(s.encode("utf8")).hexdigest()
def norm(s):return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold()))
def read(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def record(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2)
def source(name):
    s=name.lower().replace("\\","/")
    if "wiki" in s or "sept" in s:return
    if "mctest" in s:
        m=re.search(r"mc(?:160|500)\.(?:train|dev|test)\.\d+",s)
        return ("mctest","mctest/"+m[0]) if m else None
    if "cnn" in s:
        m=re.search(r"[a-f0-9]{32,}",s)
        return ("cnn","cnn/"+m[0]) if m else None
    if "wsj" in s:
        m=re.search(r"wsj[_-](\d+)",s)
        return ("wsj","wsj/"+m[1]) if m else None
    if "nyt" in s:
        stem=re.sub(r"[-_]\d+\.txt$","",s.split("/")[-1])
        return "nyt","nyt/"+norm(stem)
    if "gutenberg" in s:
        m=re.search(r"gutenberg[-_](\d+)",s)
        return ("gutenberg","gutenberg/"+m[1]) if m else None
    if "science-textbook" in s:
        m=re.search(r"science[-_]g(\d+)",s)
        return ("science","science/grade"+m[1]) if m else None
    family="history" if "history" in s else "society" if "society" in s else "fiction" if "fiction" in s else None
    m=re.search(r"(?:masc|oanc)[-_](.+?)\.txt$",s)
    if m and family:
        stem=re.sub(r"[-_]\d+$","",m[1])
        return family,"work/"+norm(stem)
def group(domain,work):
    if domain in ("cnn","wsj"):return "confirm_a"
    if domain in ("mctest","nyt"):return "confirm_b"
    if domain=="science":return "fit"
    return "fit" if int(h(SALT+"\n"+work)[:16],16)%100<60 else "dev"
def sentences(markup):
    parts=TAG.split(markup)
    if len(parts)<3 or any(int(k)!=j for j,k in enumerate(parts[1::2],start=1)):return []
    return [" ".join(html.unescape(re.sub(r"<[^>]+>"," ",v)).split()) for v in parts[2::2]]
def collect(stage):
    assert stage in STAGES
    if stage!="fit":assert (ROOT/"checkpoint_seal.json").exists()
    if stage.startswith("confirm"):assert read(ROOT/"development_decision.json")["open_confirmation"]
    ac=ROOT/"acquisition"
    raw=ac/"raw/mutlirc-v2.zip"
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==RAW==read(ac/"raw/author_receipt.json")["sha256"]
    previous={k:set() for k in ("work","passage","question","id")}
    for earlier in STAGES[:STAGES.index(stage)]:
        for k,v in read(ac/(earlier+"_signatures.json")).items():
            previous[k].update(v)
    fresh={k:set() for k in previous}
    records=[]
    with zipfile.ZipFile(raw) as z:
        for member in sorted(z.namelist()):
            for item in json.loads(z.read(member))["data"]:
                key=source(item["id"])
                if key and group(*key)==stage:
                    records.append((h(SALT+"/document/"+member+"/"+item["id"]),member,item,*key))
    dest=ROOT/"data"/stage
    temp=ROOT/"data"/(stage+".pending."+str(os.getpid()))
    temp.mkdir(parents=True)
    counts=Counter()
    domains=Counter()
    with (temp/"inputs.jsonl").open("x",encoding="utf8") as x,(temp/"labels.jsonl").open("x",encoding="utf8") as y,          gzip.open(temp/"provenance.gz","xt",encoding="utf8") as p:
        for did,member,item,domain,work in sorted(records,key=lambda v:v[0]):
            units=sentences(item["paragraph"]["text"])
            if not 6<=len(units)<=45 or not all(map(norm,units)):continue
            if any("most young mammals including humans like to play" in norm(s) for s in units):continue
            sig=h(" ".join(map(norm,units)))
            if sig in previous["passage"] or sig in fresh["passage"]:continue
            w=h(work)
            assert w not in previous["work"]
            perm=sorted(range(len(units)),key=lambda i:h(SALT+"/permutation/"+did+"/"+str(i)))
            pos={n:i for i,n in enumerate(perm)}
            local=set();eligible=[]
            for entry in item["paragraph"]["questions"]:
                gs=sorted(set(entry["sentences_used"]))
                if entry["multisent"] is not True or len(gs)!=2 or min(gs)<0 or max(gs)>=len(units):continue
                query=entry["question"]
                qh=h(norm(query));qid=h(member+"/"+item["id"]+"/"+str(entry["idx"]))
                if (not norm(query) or qh in local or qh in previous["question"] or qh in fresh["question"]
                    or qid in previous["id"] or qid in fresh["id"]):continue
                local.add(qh)
                eligible.append((h(SALT+"/question/"+qid),query,sorted(pos[v] for v in gs),entry["idx"],qid,qh))
            if len(eligible)<2:continue
            eligible.sort()
            d={"id":did,"work":w,"domain":domain,"sentences":[units[i] for i in perm],"queries":[q[1] for q in eligible]}
            l={"id":did,"gold":[q[2] for q in eligible]}
            prov={"id":did,"work_key":work,"source_id":item["id"],"member":member,"source_sentence_indices":perm,"official_question_indices":[q[3] for q in eligible]}
            for f,v in ((x,d),(y,l),(p,prov)):f.write(json.dumps(v,ensure_ascii=False,separators=(",",":"))+"\n")
            fresh["work"].add(w);fresh["passage"].add(sig)
            fresh["question"].update(q[5] for q in eligible);fresh["id"].update(q[4] for q in eligible)
            counts["passages"]+=1;counts["questions"]+=len(eligible);counts["sentences"]+=len(units);domains[domain]+=1
    (temp/"provenance.gz").rename(ac/(stage+"_provenance.jsonl.gz"))
    temp.rename(dest)
    counts["works"]=len(fresh["work"])
    record(ac/(stage+"_signatures.json"),{k:sorted(v) for k,v in fresh.items()})
    record(ac/(stage+"_receipt.json"),{"utc":utc(),"stage":stage,"counts":counts,"passages_by_source":domains,
           "raw_sha256":RAW,"inputs_sha256":hashlib.sha256((dest/"inputs.jsonl").read_bytes()).hexdigest(),
           "labels_sha256":hashlib.sha256((dest/"labels.jsonl").read_bytes()).hexdigest()})
    print(utc(),stage,dict(counts),flush=True)
if __name__=="__main__":collect(sys.argv[1])
