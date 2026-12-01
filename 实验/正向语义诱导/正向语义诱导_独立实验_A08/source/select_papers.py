import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from io_tools import R, STAGES, hashed, load_rows, normalize, path, read, save, save_rows, sha, utc

def grams(t):
    w=t.split()
    return frozenset(hash(g) for g in zip(w,w[1:],w[2:],w[3:],w[4:]))

class PrefixIndex:
    def __init__(self,t):
        self.t=t
        self.ordered=[]
        self.posts=collections.defaultdict(list)

    def prefix(self,g):
        return sorted(g)[:1+len(g)-(self.t*len(g)+99)//100]

    def add(self,g):
        if not g:
            return
        j=len(self.ordered)
        self.ordered.append(g)
        for w in self.prefix(g):
            self.posts[w].append(j)

    def overlaps(self,g):
        if not g:
            return False
        for j in {i for w in self.prefix(g) for i in self.posts.get(w,())}:
            b=self.ordered[j]
            if 100*min(len(g),len(b))<self.t*max(len(g),len(b)):
                continue
            n=len(g&b)
            if 100*n>=self.t*(len(g)+len(b)-n):
                return True
        return False

def select(stage):
    assert (R/"commitment.json").is_file()
    if stage=="dev":
        assert (R/"weights/freeze.json").is_file()
    if stage.startswith("confirm_"):
        assert read(R/"results/dev.json")["gate"]["pass"]
    member="train" if stage in STAGES[:2] else "dev" if stage=="dev" else "test"
    group="test" if member=="test" else "train_dev"
    reg=read(R/"acquisition"/(group+"_source.json"))["members"][member]
    raw=gzip.decompress((R/"acquisition/members"/(member+".json.gz")).read_bytes())
    assert hashlib.sha256(raw).hexdigest()==reg["sha256"]
    source=json.loads(raw)
    previous_nodes, previous_questions, seen_papers, seen_titles, exact_docs=set(),set(),set(),set(),set()
    docs_near, nodes_near=PrefixIndex(80),PrefixIndex(85)
    for s in STAGES[:STAGES.index(stage)]:
        old=load_rows(path(s,"visible"))
        origins=load_rows(path(s,"origin"))
        for d,o in zip(old,origins,strict=True):
            seen_papers.add(o["paper"])
            seen_titles.add(o["title_norm"])
            exact_docs.add(hashed(o["normalized_full"]))
            docs_near.add(grams(o["normalized_full"]))
            previous_questions.update(normalize(v) for v in d["queries"])
            for node in d["nodes"]:
                v=normalize(node)
                if v not in previous_nodes:
                    previous_nodes.add(v)
                    if len(v.split())>=15:
                        nodes_near.add(grams(v))
    openings=set()
    if stage not in STAGES[:2]:
        for s in STAGES[:2]:
            for d in load_rows(path(s,"visible")):
                openings.update(" ".join(normalize(q).split()[:3]) for q in d["queries"])
    visible, golds, origins=[],[],[]
    count=collections.Counter()
    cached={}
    for key,p in sorted(source.items(),key=lambda kv:hashed("A08-source-order/"+kv[0])):
        if member=="train":
            bucket=int(hashed("A08-supervision/"+key),16)%10
            if ("bank" if bucket<8 else "readout")!=stage:
                continue
        elif member=="test" and ("confirm_a","confirm_b")[int(hashed("A08-confirmation/"+key),16)%2]!=stage:
            continue
        count["assigned_papers"]+=1
        title=normalize(p["title"])
        if key in seen_papers or title in seen_titles or not title:
            count["id_or_title"]+=1
            continue
        candidates=[]
        if p.get("abstract","") and normalize(p["abstract"]):
            candidates.append(([-1,-1],p["abstract"]))
        candidates.extend(([si,pi],v) for si,sect in enumerate(p["full_text"]) for pi,v in enumerate(sect["paragraphs"])
                          if v and normalize(v))
        if len(candidates)<8:
            count["fewer_than_eight_nodes"]+=1
            continue
        normalized_nodes=[normalize(text) for _,text in candidates]
        doc=" ".join(normalized_nodes)
        sign=grams(doc)
        if hashed(doc) in exact_docs or docs_near.overlaps(sign):
            count["duplicate_paper"]+=1
            continue
        positions=collections.defaultdict(list)
        for i,v in enumerate(normalized_nodes):
            positions[v].append(i)
        order=sorted(range(len(candidates)),key=lambda i:hashed("A08-paragraph-order/"+key+"/"+str(i)))
        inverse={orig:i for i,orig in enumerate(order)}
        qs,ys,meta=[],[],[]
        localq=set()
        for qi,item in enumerate(p["qas"]):
            q=item["question"]
            query=normalize(q)
            if len(query.split())<3 or query in previous_questions or query in localq:
                count["short_or_repeated_question"]+=1
                continue
            evidence=[e for a in item["answers"] if not a["answer"]["unanswerable"]
                      for e in (a["answer"].get("evidence") or []) if e and e.strip()]
            if not evidence:
                count["no_text_annotation"]+=1
                continue
            ev={normalize(e) for e in evidence}
            if any(e.lstrip().upper().startswith("FLOAT SELECTED") for e in evidence) or any(len(positions[s])!=1 for s in ev):
                count["nonunique_or_nontext_evidence"]+=1
                continue
            contaminated=False
            for t in ev:
                if t not in cached:
                    cached[t]=t in previous_nodes or len(t.split())>=15 and nodes_near.overlaps(grams(t))
                if cached[t]:
                    contaminated=True
                    break
            if contaminated:
                count["cross_stage_evidence_match"]+=1
                continue
            ranked_gold=sorted(inverse[positions[t][0]] for t in ev)
            if len(ranked_gold)==len(order):
                continue
            localq.add(query)
            qs.append(q)
            ys.append(ranked_gold)
            meta.append(qi)
        if len(qs)<2:
            count["fewer_than_two_eligible_questions"]+=1
            continue
        ident=hashed("A08-id/"+key)[:24]
        visible.append({"id":ident,"nodes":[candidates[i][1] for i in order],"queries":qs})
        golds.append({"id":ident,"gold":ys,"novel":[" ".join(normalize(q).split()[:3]) not in openings for q in qs] if stage not in STAGES[:2] else []})
        origins.append({"id":ident,"paper":key,"title_norm":title,"normalized_full":doc,"locations":[candidates[i][0] for i in order],
                        "question_indices":meta})
        seen_papers.add(key)
        seen_titles.add(title)
        exact_docs.add(hashed(doc))
        docs_near.add(sign)
    for part,values in (("visible",visible),("gold",golds),("origin",origins)):
        save_rows(path(stage,part),values)
    summary={"stage":stage,"utc":utc(),"member":member,"authors_member_sha256":reg["sha256"],"papers":len(visible),
             "questions":sum(len(d["queries"]) for d in visible),"removed":dict(count),
             "hashes":{part:sha(path(stage,part)) for part in ("visible","gold","origin")}}
    save(R/"acquisition"/(stage+"_receipt.json"),summary)
    print(stage,summary["papers"],summary["questions"],flush=True)

if __name__=="__main__":
    select(sys.argv[1])
