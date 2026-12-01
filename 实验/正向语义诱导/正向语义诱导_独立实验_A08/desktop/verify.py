from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import datetime
import gzip
import json
import re
import sys
import tarfile
import unicodedata
import numpy as np

R=Path(__file__).resolve().parents[1]
def load(f):
    return json.loads((R/f).read_text(encoding="utf8"))
def readlines(f):
    with gzip.open(R/f,"rt",encoding="utf8") as out:
        return [json.loads(s) for s in out]
def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",s).lower()))
def sh(p):
    h=sha256()
    with p.open("rb") as f:
        while b:=f.read(1<<20):
            h.update(b)
    return h.hexdigest()
def grams(s):
    w=s.split()
    return {hash(tuple(w[i:i+5])) for i in range(len(w)-4)}

class AuditIndex:
    def __init__(self,threshold):
        self.k=threshold
        self.lists=defaultdict(list)
        self.groups=[]
    def prefix(self,g):
        return sorted(g)[:len(g)+1-(self.k*len(g)+99)//100]
    def assert_unique(self,g):
        for j in {i for v in self.prefix(g) for i in self.lists.get(v,())}:
            b=self.groups[j]
            if 100*min(len(g),len(b))>=self.k*max(len(g),len(b)):
                assert 100*len(g&b)<self.k*len(g|b)
    def add(self,g):
        if g:
            for v in self.prefix(g):
                self.lists[v].append(len(self.groups))
            self.groups.append(g)

def read_original(member):
    bucket="test" if member=="test" else "train_dev"
    source=load("acquisition/"+bucket+"_source.json")
    archive=R/"acquisition/raw"/source["url"].rsplit("/",1)[1]
    assert sh(archive)==source["archive_sha256"]
    reg=source["members"][member]
    with tarfile.open(archive,"r:gz") as tf:
        data=tf.extractfile(reg["name"]).read()
    assert sha256(data).hexdigest()==reg["sha256"]
    g=R/("acquisition/members/"+member+".json.gz")
    assert sha256(gzip.decompress(g.read_bytes())).hexdigest()==reg["sha256"]
    return json.loads(data)

def originals(stages):
    checked={}
    keys,titles,fulldocs,priorq,priornode,trainheads=(set() for _ in range(6))
    near_doc,near_para=AuditIndex(80),AuditIndex(85)
    current_member,memberdata=None,None
    for split in stages:
        root="samples/"+split+"/"
        receipt=load("acquisition/"+split+"_receipt.json")
        member=receipt["member"]
        if member!=current_member:
            memberdata=read_original(member)
            current_member=member
        inputs,golds,origin=[readlines(root+p+".jsonl.gz") for p in ("visible","gold","origin")]
        records,nodes_in_split,qs_in_split={},set(),set()
        tested=set()
        for paper,lab,info in zip(inputs,golds,origin,strict=True):
            key=info["paper"]
            p=memberdata[key]
            assert key not in keys and norm(p["title"]) not in titles
            keys.add(key)
            titles.add(norm(p["title"]))
            arr=[]
            if p.get("abstract","") and norm(p["abstract"]):
                arr.append(([-1,-1],p["abstract"]))
            arr.extend(([s,i],v) for s,section in enumerate(p["full_text"]) for i,v in enumerate(section["paragraphs"]) if v and norm(v))
            original=" ".join(norm(txt) for loc,txt in arr)
            assert original==info["normalized_full"] and sha256(original.encode()).hexdigest() not in fulldocs
            fulldocs.add(sha256(original.encode()).hexdigest())
            sg=grams(original)
            near_doc.assert_unique(sg)
            near_doc.add(sg)
            order=sorted(range(len(arr)),key=lambda i:sha256(("A08-paragraph-order/"+key+"/"+str(i)).encode()).hexdigest())
            assert info["locations"]==[arr[i][0] for i in order] and paper["nodes"]==[arr[i][1] for i in order]
            assert paper["id"]==info["id"]==lab["id"] and len(arr)>=8 and len(paper["queries"])>=2
            normalized_nodes=[norm(v) for v in paper["nodes"]]
            nodes_in_split.update(normalized_nodes)
            truth=[]
            for j,qi in enumerate(info["question_indices"]):
                q=p["qas"][qi]
                assert q["question"]==paper["queries"][j] and norm(q["question"]) not in priorq
                clean=norm(q["question"])
                qs_in_split.add(clean)
                judges=[a["answer"] for a in q["answers"] if not a["answer"]["unanswerable"]]
                annotated={norm(e) for a in judges for e in (a["evidence"] or []) if e and e.strip()}
                assert annotated and all(normalized_nodes.count(e)==1 for e in annotated)
                expected=sorted(normalized_nodes.index(e) for e in annotated)
                assert expected==lab["gold"][j]
                for e in annotated:
                    assert e not in priornode
                    if e not in tested and len(e.split())>=15:
                        near_para.assert_unique(grams(e))
                        tested.add(e)
                novel=" ".join(clean.split()[:3]) not in trainheads
                if split not in ("bank","readout"):
                    assert bool(lab["novel"][j])==novel
                truth.append((expected,novel))
            records[paper["id"]]=(len(arr),truth)
        for e in nodes_in_split-priornode:
            if len(e.split())>=15:
                near_para.add(grams(e))
        priornode.update(nodes_in_split)
        priorq.update(qs_in_split)
        if split in ("bank","readout"):
            trainheads.update(" ".join(q.split()[:3]) for q in qs_in_split)
        assert len(records)==receipt["papers"] and sum(len(a[1]) for a in records.values())==receipt["questions"]
        checked[split]=records
    return checked

def verification(stage,truth):
    actual=load("results/"+stage+".json")
    names=list(actual["subsets"]["all"]["metrics"])
    seeds=(2311,2539,2767,2999,3203)
    aggregation=defaultdict(list)
    total=0
    for sd in seeds:
        groups=defaultdict(dict)
        for row in readlines("ranks/"+stage+"/"+str(sd)+".jsonl.gz"):
            n,questions=truth[row["id"]]
            positions=[]
            for m in names:
                v=np.array(row["order"][m])
                assert v.shape==(len(questions),n) and np.all(np.sort(v,axis=1)==np.arange(n))
                positions.append(np.argsort(v,axis=1)+1)
            pos=np.stack(positions)
            subsets=defaultdict(list)
            for j,(gold,novel) in enumerate(questions):
                ranked=np.sort(pos[:,j,gold],axis=1)
                met=np.column_stack(((np.arange(1,len(gold)+1)/ranked).mean(axis=1),ranked[:,0]==1,
                                    1/ranked[:,0],(ranked<=3).mean(axis=1)))
                subsets["all"].append(met)
                for s,yes in (("unseen_opening",novel),("large",n>=35),
                              ("multiple_gold",len(gold)>1),("lexical_miss",met[names.index("bm25"),1]==0)):
                    if yes:
                        subsets[s].append(met)
            total+=len(questions)*len(names)
            for s,val in subsets.items():
                groups[s][row["id"]]=np.mean(val,axis=0)
        for s,items in groups.items():
            aggregation[s].append(np.stack([items[k] for k in sorted(items)]))
    err=0.
    for s,series in aggregation.items():
        a=np.stack(series)
        mean=a.mean(axis=(0,1))
        m=a[:,:,:,0]
        effects=m[:,:,names.index("r2")][:,:,None]-m
        bypaper=effects.mean(axis=0)
        gen=np.random.default_rng(8120126)
        draws=gen.integers(0,len(bypaper),size=(10000,len(bypaper)))
        boot=np.quantile(bypaper[draws].mean(axis=1),[.025,.975],axis=0)
        reported=actual["subsets"][s]
        for i,name in enumerate(names):
            expected=[reported["metrics"][name][k] for k in ("map","top1","mrr","recall3")]
            err=max(err,float(np.abs(mean[i]-expected).max()))
            if name=="r2":
                continue
            pair=reported["effects"][name]
            err=max(err,abs(pair["delta"]-bypaper[:,i].mean()),float(np.abs(boot[:,i]-pair["ci"]).max()),
                    float(np.abs(effects[:,:,i].mean(axis=1)-pair["seeds"]).max()))
    assert err<1e-10
    return {"rankings":total,"maximum_numeric_difference":err}

def checkpoint_replay(stage):
    sys.path.insert(0,str(R/"source"))
    from matching import Text,features,rank_scores,unit
    class CPU:
        @staticmethod
        def project(x,w):
            return unit(x@w)
    words=readlines("weights/words.jsonl.gz")[0]["words"]
    with np.load(R/"weights/idf.npz",allow_pickle=False) as f:
        text=Text(words,f["idf"])
    docs=readlines("samples/"+stage+"/visible.jsonl.gz")
    matrix=[text.paper(p["nodes"],p["queries"]) for p in docs]
    same=top=total=0
    rt=CPU()
    for seed in (2311,2539,2767,2999,3203):
        with np.load(R/("weights/"+str(seed)+".npz"),allow_pickle=False) as f:
            wq,wd=f["question"],f["evidence"]
        params=load("weights/"+str(seed)+".json")
        ranks=readlines("ranks/"+stage+"/"+str(seed)+".jsonl.gz")
        for p,x,l in zip(docs,matrix,ranks,strict=True):
            assert p["id"]==l["id"]
            estimates=rank_scores(features(x,rt,wq,wd),params)
            for name,v in estimates.items():
                ordered=np.argsort(-v,axis=1,kind="stable")
                expected=np.asarray(l["order"][name])
                same+=int(np.all(ordered==expected,axis=1).sum())
                top+=int(np.count_nonzero(ordered[:,0]==expected[:,0]))
                total+=len(ordered)
    return {"rankings":total,"entire_order_identical":same,"top1_identical":top}

def main():
    files=load("manifest.json")["files"]
    assert all(sh(R/n)==v for n,v in files.items())
    assert all(sh(R/n)==v for n,v in load("commitment.json")["files"].items())
    decisions=load("decision.json")
    assert not load("weights/freeze.json")["access"]["refused"]
    assert not any("acquisition" in f or f.startswith(("samples/dev","samples/confirm")) for f in load("weights/freeze.json")["access"]["files"])
    for s in decisions["decisions"]:
        seal=load("ranks/"+s+"/freeze.json")
        assert seal["utc"]<load("results/"+s+".json")["utc"] and not seal["access"]["refused"]
        assert not any(f.endswith("/gold.jsonl.gz") for f in seal["access"]["files"])
    if not decisions["confirmation_opened"]:
        assert not (R/"acquisition/test_source.json").exists()
    checked=originals(["bank","readout",*decisions["decisions"]])
    m={s:verification(s,checked[s]) for s in decisions["decisions"]}
    replay={s:checkpoint_replay(s) for s in decisions["decisions"]}
    result={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"manifest_files":len(files),
            "author_ground_truth_and_stage_isolation":{s:{"papers":len(v),"questions":sum(len(z[1]) for z in v.values())} for s,v in checked.items()},
            "metric_replay":m,"cpu_checkpoint_replay":replay,"confirmation_opened":decisions["confirmation_opened"]}
    with (R/"desktop_verification.json").open("x",encoding="utf8") as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
