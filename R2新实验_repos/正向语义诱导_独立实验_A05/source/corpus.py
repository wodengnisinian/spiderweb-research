"""Create article-wide retrieval groups from the authors' release. Only emit the requested split."""
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parent.parent
SALT = "A05-squad-20261130-01"
ORDER = ("fit", "dev", "confirm_a", "confirm_b")
CAP = {"fit": 220, "dev": 65, "confirm_a": 65, "confirm_b": 999999}
def utc():
    return datetime.now(timezone.utc).isoformat()
def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()
def rawhash(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
def tok(s):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold(), re.UNICODE)
def norm(s):
    return " ".join(tok(s))
def ident(title):
    return sha(SALT+"\n"+norm(title))
def which(code):
    value = int(code[:16],16)%100
    return "fit" if value < 66 else "dev" if value < 83 else "confirm_a"
def write_json(path, val):
    with path.open("x", encoding="utf8") as f:
        json.dump(val, f, ensure_ascii=False, indent=2, allow_nan=False)
def read_json(path):
    with path.open(encoding="utf8") as f:
        return json.load(f)
def download(kind):
    base = ROOT / "acquisition" / "raw"
    base.mkdir(parents=True, exist_ok=True)
    name = kind+"-v1.1.json"
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"+name
    file = base / name
    receipt = base / (name+".receipt.json")
    if receipt.exists():
        info = read_json(receipt)
        assert info["url"] == url and info["sha256"] == rawhash(file)
    else:
        for attempt in range(3):
            temp = base / (name+"."+str(time.time_ns())+".receiving")
            result = subprocess.run(["curl","-fLsS","--connect-timeout","15","--max-time","180","-o",str(temp),url],capture_output=True)
            if result.returncode == 0:
                parsed = read_json(temp)
                assert parsed["version"] == "1.1" and isinstance(parsed["data"], list)
                started = rawhash(temp)
                if file.exists():
                    assert started == rawhash(file)
                    temp.unlink()
                else:
                    os.replace(temp,file)
                write_json(receipt, {"utc":utc(),"url":url,"bytes":file.stat().st_size,"sha256":started})
                break
            if attempt==2:
                raise RuntimeError(result.stderr.decode(errors="replace")[-250:])
    return read_json(file)["data"], read_json(receipt)

def shingles(words):
    if len(words) < 12:
        return set()
    return {int.from_bytes(hashlib.blake2b(" ".join(words[i:i+5]).encode("utf8"),digest_size=8).digest(),"big")
            for i in range(len(words)-4)}

class Overlap:
    def __init__(self):
        self.named = {key:set() for key in ("title","question","question_id","paragraph")}
        self.sets = []
        self.postings = defaultdict(list)
    def add(self, row):
        for key in self.named:
            self.named[key].update(row[key])
        for sh in row["gram"]:
            if sh:
                ids = set(sh)
                index = len(self.sets)
                self.sets.append(ids)
                for value in ids:
                    self.postings[value].append(index)
    def near(self, sh):
        if not sh:
            return False
        # Jaccard >= .85 implies at least ceil(.85*|sh|) members of sh occur in the older set.
        first = sorted(sh)[:len(sh)-math.ceil(.85*len(sh))+1]
        candidates = {idx for w in first for idx in self.postings.get(w,())}
        for idx in candidates:
            other = self.sets[idx]
            if min(len(sh),len(other)) < .85*max(len(sh),len(other)):
                continue
            common = len(sh & other)
            if 100*common >= 85*(len(sh)+len(other)-common):
                return True
        return False

def construct(article, code, previous, reasons):
    paragraphs = article["paragraphs"]
    if not 8 <= len(paragraphs) <= 180:
        reasons["article_size"] += 1
        return
    texts = [p["context"] for p in paragraphs]
    pwords = [tok(s) for s in texts]
    norms = [" ".join(w) for w in pwords]
    para_hash = [sha(s) for s in norms]
    if (not all(norms) or len(set(para_hash))!=len(texts)
            or set(para_hash)&previous.named["paragraph"] or code in previous.named["title"]):
        reasons["article_exact_overlap"] += 1
        return
    sh = [shingles(w) for w in pwords]
    if any(previous.near(v) for v in sh):
        reasons["article_near_paragraph_overlap"] += 1
        return
    ordered = sorted(range(len(texts)),key=lambda i:sha(SALT+"/node/"+code+"/"+para_hash[i]))
    position = {p:i for i,p in enumerate(ordered)}
    haystacks = [" "+s+" " for s in norms]
    local_ids = set()
    local_questions = set()
    queues = []
    question_schedule = sorted(range(len(texts)),key=lambda i:sha(SALT+"/qschedule/"+code+"/"+para_hash[i]))
    for p in question_schedule:
        entries = []
        for item in paragraphs[p]["qas"]:
            q = item["question"]
            qhash = sha(norm(q))
            qid = item["id"]
            answers = item["answers"]
            if (len(tok(q))<4 or not answers or qid in local_ids or qhash in local_questions
                    or qhash in previous.named["question"] or qid in previous.named["question_id"]):
                continue
            ranges = []
            alternatives = set()
            for ans in answers:
                s = ans["answer_start"]
                answer = ans["text"]
                if s<0 or texts[p][s:s+len(answer)] != answer or not norm(answer):
                    break
                ranges.append((s,s+len(answer)))
                alternatives.add(" "+norm(answer)+" ")
            else:
                if any(a in h for i,h in enumerate(haystacks) if i!=p for a in alternatives):
                    reasons["answer_in_multiple_paragraphs"] += 1
                    continue
                local_ids.add(qid)
                local_questions.add(qhash)
                entries.append((sha(SALT+"/q/"+qid),q,qid,qhash,sorted(set(ranges)),position[p]))
        if entries:
            queues.append(deque(sorted(entries)))
    chosen = []
    while queues and len(chosen) < 32:
        remaining = []
        for queue in queues:
            chosen.append(queue.popleft())
            if queue:
                remaining.append(queue)
            if len(chosen)==32:
                break
        queues = remaining
    if len(chosen) < 8:
        reasons["too_few_unique_questions"] += 1
        return
    # Ordering of query rows must not encode their gold paragraph.
    chosen.sort(key=lambda x:x[0])
    doc = {"id":code,"paragraphs":[texts[p] for p in ordered],"queries":[row[1] for row in chosen]}
    labels = {"id":code,"gold":[row[5] for row in chosen],"answer_ranges":[row[4] for row in chosen]}
    prov = {"id":code,"title":article["title"],"paragraph_indices":ordered,"question_ids":[row[2] for row in chosen]}
    signs = {"title":[code],"paragraph":para_hash,"question":[row[3] for row in chosen],
             "question_id":[row[2] for row in chosen],"gram":[sorted(s) for s in sh]}
    return doc,labels,prov,signs

def collect(stage):
    assert stage in ORDER and (ROOT/"preanalysis_commitment.json").is_file()
    if stage!="fit":
        assert (ROOT/"checkpoint_seal.json").is_file()
    if stage.startswith("confirm"):
        assert read_json(ROOT/"development_decision.json")["open_confirmation"]
    dest = ROOT / "data" / stage
    assert not dest.exists()
    temp = ROOT/"data"/(stage+".pending."+str(time.time_ns()))
    temp.mkdir(parents=True)
    ac = ROOT / "acquisition"
    ac.mkdir(exist_ok=True)
    prior = Overlap()
    for name in ORDER[:ORDER.index(stage)]:
        with gzip.open(ac/(name+"_fingerprints.jsonl.gz"),"rt",encoding="utf8") as f:
            for line in f:
                prior.add(json.loads(line))
    raw, receipt = download("dev" if stage=="confirm_b" else "train")
    selected = sorted(((ident(a["title"]),a) for a in raw
                       if stage=="confirm_b" or which(ident(a["title"]))==stage),key=lambda pair:pair[0])
    reasons = Counter()
    counts = Counter()
    provtemp = temp/"provenance.jsonl.gz"
    sigtemp = temp/"fingerprints.jsonl.gz"
    with (temp/"inputs.jsonl").open("x",encoding="utf8") as x,(temp/"labels.jsonl").open("x",encoding="utf8") as y,          gzip.open(provtemp,"xt",encoding="utf8") as p,gzip.open(sigtemp,"xt",encoding="utf8") as h:
        for code,article in selected:
            result = construct(article,code,prior,reasons)
            if result is None:
                continue
            doc,lab,prov,signs = result
            for out,obj in zip((x,y,p,h),(doc,lab,prov,signs)):
                out.write(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")
            prior.add(signs)
            counts["articles"]+=1
            counts["queries"]+=len(doc["queries"])
            counts["paragraphs"]+=len(doc["paragraphs"])
            if counts["articles"]>=CAP[stage]:
                break
    provtemp.rename(ac/(stage+"_provenance.jsonl.gz"))
    sigtemp.rename(ac/(stage+"_fingerprints.jsonl.gz"))
    temp.rename(dest)
    write_json(ac/(stage+"_receipt.json"),{"utc":utc(),"stage":stage,"official":receipt,
               "title_partition_before_eligibility":len(selected),"counts":counts,"exclusions":reasons,
               "inputs_sha256":rawhash(dest/"inputs.jsonl"),"labels_sha256":rawhash(dest/"labels.jsonl")})
    print(utc(),stage,dict(counts),flush=True)

if __name__=="__main__":
    collect(sys.argv[1])
