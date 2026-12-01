"""Reconstruct the accepted labels from the authors' release without importing the collector."""
from bisect import bisect_left
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256,file_digest
from pathlib import Path
from itertools import combinations
import csv,gzip,io,json,re,tarfile,unicodedata
import numpy as np

D=Path(__file__).resolve().parents[1]
WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
PUNCT=re.compile(r"\w+|[^\w\s]")
def read(n):return json.loads((D/n).read_text(encoding="utf8"))
def filehash(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()
def rows(n):
    with gzip.open(D/n,"rt",encoding="utf8") as f:
        for line in f:yield json.loads(line)
def key(s):return sha256(s.encode()).hexdigest()
def norm(s):return " ".join(x.group().casefold() for x in WORD.finditer(unicodedata.normalize("NFKC",s)))
def LF(s):return s.replace("\r\n","\n").replace("\r","\n")
def seq(s):return tuple(unicodedata.normalize("NFKC",x.group()).casefold() for x in PUNCT.finditer(s))
class Quotes:
    def __init__(self,body):
        self.s=body
        pieces=list(PUNCT.finditer(body))
        self.bound=[(g.start(),g.end()) for g in pieces]
        self.codes=[seq(g.group())[0] for g in pieces]
        self.first=defaultdict(list)
        for i,t in enumerate(self.codes):self.first[t].append(i)
    def recover(self,row):
        q=LF(row["Annotations"]).strip()
        if len(norm(q).split())<4:return None
        qq=seq(q)
        try:i,j=int(row["Evidence Start"]),int(row["Evidence End"])
        except (ValueError,TypeError):i,j=-1,-1
        if 0<=i<j<=len(self.s):
            if seq(self.s[i:j])==qq:return (i,j,"offset_verified")
            if seq(self.s[i:min(j+1,len(self.s))])==qq:return (i,min(j+1,len(self.s)),"offset_verified")
        first=self.s.find(q)
        if first>=0 and self.s.find(q,first+1)<0:return (first,first+len(q),"unique_verbatim")
        n=len(qq)
        candidates=[i for i in self.first.get(qq[0],()) if tuple(self.codes[i:i+n])==qq]
        if len(candidates)!=1:return None
        start=candidates[0]
        return self.bound[start][0],self.bound[start+n-1][1],"unique_word_punctuation"
@lru_cache(maxsize=160000)
def whash(w):return int.from_bytes(sha256(w.encode()).digest()[:8],"little")
def ng(words):
    if len(words)<5:return np.array([],dtype=np.uint64)
    v=np.fromiter(map(whash,words),dtype=np.uint64,count=len(words))
    out=v[:-4].copy()
    for j in range(1,5):out=out*np.uint64(16777619)+v[j:len(v)-4+j]
    return np.unique(out)
class SimilarityAudit:
    def __init__(self,percentage):
        self.k=percentage;self.sets=[];self.matches=defaultdict(list)
    def prefix(self,x):return x[:len(x)+1-(self.k*len(x)+99)//100]
    def insert(self,x):
        if not x.size:return
        for g in self.prefix(x):self.matches[int(g)].append(len(self.sets))
        self.sets.append(x)
    def check(self,x):
        for j in {j for g in self.prefix(x) for j in self.matches.get(int(g),())}:
            v=self.sets[j]
            if 100*min(v.size,x.size)>=self.k*max(v.size,x.size):
                hits=np.intersect1d(v,x,assume_unique=True).size
                assert 100*hits<self.k*(len(v)+len(x)-hits)
def clinical_source(stages):
    archive=D/"acquisition/raw/v2.0.tar.gz"
    assert filehash(archive)==read("acquisition/source_register.json")["raw_sha256"]
    accepted=set()
    for s in stages:accepted.update(row["article"] for row in rows("data/"+s+"/origin.jsonl.gz"))
    with tarfile.open(archive) as t:
        readcsv=lambda name:csv.DictReader(io.TextIOWrapper(t.extractfile(name),encoding="utf-8-sig"))
        author_split={}
        for phase,part in (("train","train"),("dev","validation"),("confirm_early","ev1_test"),("confirm_late","ev2_test")):
            for pid in t.extractfile("splits/"+part+"_article_ids.txt").read().decode("utf-8-sig").split():author_split[pid]=phase
        prompts={};judges=defaultdict(list);texts={}
        for p in readcsv("prompts_merged.csv"):
            if p["PMCID"] in accepted:prompts[(p["PMCID"],p["PromptID"])]=[p[k].strip() for k in ("Intervention","Comparator","Outcome")]
        for a in readcsv("annotations_merged.csv"):
            if a["PMCID"] in accepted and all(a[k].strip().lower() in ("true","1","1.0") for k in ("Valid Label","Valid Reasoning")):
                judges[(a["PMCID"],a["PromptID"])].append(a)
        for m in t.getmembers():
            match=re.fullmatch(r"txt_files/PMC(\d+)\.txt",m.name)
            if match and match[1] in accepted:texts[match[1]]=LF(t.extractfile(m).read().decode("utf-8-sig"))
    article_index=SimilarityAudit(80);node_index=SimilarityAudit(85)
    exact_node=set();ids=set();families=set();previous_outcomes=set();report={};truth={}
    for s in stages:
        base="data/"+s+"/"
        n_docs=n_q=cites=nwindow=0;cases=Counter()
        stage_labels={};new_nodes=set();near_checked=set();newoutcomes=set()
        for doc,lab,orig in zip(rows(base+"input.jsonl.gz"),rows(base+"labels.jsonl.gz"),rows(base+"origin.jsonl.gz"),strict=True):
            pid=orig["article"]
            assert pid not in ids and orig["family"] not in families and author_split[pid]==("train" if s in ("bank","readout") else s)
            ids.add(pid);families.add(orig["family"])
            body=texts[pid]
            signature=ng(norm(body).split());article_index.check(signature);article_index.insert(signature)
            assert doc["id"]==lab["id"]==orig["id"]==key("A10-document/"+pid)[:24]
            assert all(body[i:j]==node for (i,j),node in zip(orig["offsets"],doc["nodes"],strict=True))
            ordered=sorted(orig["offsets"])
            assert all(y<=a for (x,y),(a,b) in zip(ordered,ordered[1:]))
            assert sum(len(WORD.findall(body[x:y])) for x,y in ordered)==len(WORD.findall(body))
            indices=sorted(range(len(ordered)),key=lambda i:key("A10-nodes/"+pid+"/"+str(i)))
            assert [ordered[i] for i in indices]==orig["offsets"]
            coords=[m.start() for m in WORD.finditer(body)]
            lengths=[bisect_left(coords,y)-bisect_left(coords,x) for x,y in orig["offsets"]]
            signed=Quotes(body);paper_truth=[]
            assert len(orig["judgments"])==len(doc["fields"])
            for i,(names,judgment) in enumerate(zip(doc["fields"],orig["judgments"],strict=True)):
                qids=judgment["prompts"]
                assert all(tuple(map(norm,prompts[(pid,k)]))==tuple(map(norm,names)) for k in qids)
                g=set();win=defaultdict(set);origc=[];nv=0
                for qid in qids:
                    for v in judges[(pid,qid)]:
                        nv+=1
                        resolved=signed.recover(v)
                        if not resolved:continue
                        lo,hi,method=resolved
                        nwords=bisect_left(coords,hi)-bisect_left(coords,lo)
                        owned=False
                        for j,((aa,bb),size) in enumerate(zip(orig["offsets"],lengths,strict=True)):
                            if aa>=hi or bb<=lo:continue
                            words_here=bisect_left(coords,min(bb,hi))-bisect_left(coords,max(aa,lo))
                            if words_here<3 or 100*words_here<35*min(size,nwords):continue
                            g.add(j);owned=True;win[j]
                            if size<12:win[j].update((0,1,2));continue
                            starts=[m.start()+aa for m in WORD.finditer(doc["nodes"][j])]
                            h=(size+1)//2
                            for kk,offset in enumerate((0,(size-h)//2,size-h)):
                                hits=sum(lo<=ww<hi for ww in starts[offset:offset+h])
                                if hits>=3 and 100*hits>=35*min(h,len(norm(body[lo:hi]).split())):win[j].add(kk)
                        if owned:origc.append([lo,hi,method])
                assert sorted(origc)==sorted(judgment["citations"])
                assert sorted(g)==lab["gold"][i] and [[j,sorted(z)] for j,z in sorted(win.items())]==lab["windows"][i]
                assert bool(nv==len(origc))==lab["complete"][i]
                if s not in ("bank","readout"):assert (norm(names[2]) not in previous_outcomes)==lab["unseen"][i]
                for j in g:
                    normalized=norm(doc["nodes"][j]);finger=key(normalized)
                    assert finger not in exact_node
                    if len(normalized.split())>=15 and finger not in near_checked:
                        node_index.check(ng(normalized.split()));near_checked.add(finger)
                newoutcomes.add(norm(names[2]));nwindow+=any(lengths[k]>=12 for k in g);cites+=len(origc)
                paper_truth.append({"g":sorted(g),"complete":nv==len(origc),"unseen":lab["unseen"][i]})
            groups=defaultdict(list)
            for i,(a,b,c) in enumerate(doc["fields"]):groups[(norm(a),norm(b))].append(i)
            natural=[]
            for grp in groups.values():
                for i,j in combinations(grp,2):
                    if norm(doc["fields"][i][2])==norm(doc["fields"][j][2]):continue
                    u,v=set(paper_truth[i]["g"]),set(paper_truth[j]["g"])
                    typ="identical" if u==v else "nested" if u<=v or v<=u else "overlap" if u&v else "disjoint"
                    natural.append([i,j,typ]);cases[typ]+=1
            assert sorted(natural)==sorted(lab["pairs"])
            n_docs+=1;n_q+=len(paper_truth)
            new_nodes.update(norm(v) for v in doc["nodes"])
            if s not in ("bank","readout"):stage_labels[doc["id"]]=(len(doc["nodes"]),paper_truth,natural)
        for n in new_nodes:
            finger=key(n)
            if finger not in exact_node and len(n.split())>=15:node_index.insert(ng(n.split()))
            exact_node.add(finger)
        if s in ("bank","readout"):previous_outcomes.update(newoutcomes)
        rec=read("acquisition/"+s+"_receipt.json")
        assert (n_docs,n_q,nwindow)==(rec["documents"],rec["queries"],rec["queries_with_multiwindow_gold"])
        assert dict(cases)==rec["pair_categories"]
        report[s]={"articles":n_docs,"queries":n_q,"validated_excerpts":cites,"eligible_pair_counts":dict(cases)}
        if stage_labels:truth[s]=stage_labels
    return report,truth
