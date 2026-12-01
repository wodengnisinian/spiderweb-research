from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import datetime
import gzip
import hashlib
import json
import re
import sys
import unicodedata
import numpy as np

D=Path(__file__).resolve().parents[1]
def j(n):
    return json.loads((D/n).read_text(encoding="utf8"))
def rows(n):
    with gzip.open(D/n,"rt",encoding="utf8") as f:return [json.loads(x) for x in f]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def normal(x):
    return " ".join(re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",x).lower()))
def grams(x):
    v=x.split()
    return {hash(tuple(v[i:i+5])) for i in range(len(v)-4)}
class Near:
    def __init__(self,t):
        self.t=t;self.sets=[];self.post=defaultdict(list)
    def keys(self,x):
        return sorted(x)[:len(x)+1-(len(x)*self.t+99)//100]
    def clear(self,x):
        for j in {j for a in self.keys(x) for j in self.post.get(a,())}:
            b=self.sets[j]
            if 100*min(len(b),len(x))>=self.t*max(len(b),len(x)):
                assert 100*len(b&x)<self.t*len(b|x)
    def insert(self,x):
        if not x:return
        for w in self.keys(x):self.post[w].append(len(self.sets))
        self.sets.append(x)
def verify_source(stages):
    src=j("acquisition/source.json")
    archive=D/"acquisition/raw/doc2dial_v1.0.1.zip"
    assert sha(archive)==src["raw_sha256"]
    with ZipFile(archive) as source:
        containers=[]
        for name,field in (("docs","doc_data"),("dialogue","dial_data")):
            b=source.read(src["members"][name]["member"])
            assert hashlib.sha256(b).hexdigest()==src["members"][name]["sha256"]
            containers.append(json.loads(b)[field])
    docs,talk=containers
    ids,pastqs,pastnodes,full=set(),set(),set(),set()
    nd,ns=Near(80),Near(85)
    checked={}
    for s in stages:
        root="data/"+s+"/"
        ds,ys,os=[rows(root+k+".jsonl.gz") for k in ("text","gold","origin")]
        block,queries,newnodes={},set(),set()
        verified=set()
        for d,y,o in zip(ds,ys,os,strict=True):
            domain,k=o["domain"],o["key"]
            obj=docs[domain][k]
            assert domain in (("dmv",) if s=="confirm_dmv" else ("studentaid",) if s=="confirm_student" else ("ssa","va"))
            assert (domain,k) not in ids
            ids.add((domain,k))
            tt=normal(obj["doc_text"])
            assert tt==o["whole"] and tt not in full
            full.add(tt);gg=grams(tt);nd.clear(gg);nd.insert(gg)
            by_id=obj["spans"]
            ident=domain+"/"+k
            perm=sorted((key for key,v in by_id.items() if normal(v["text_sp"])),key=lambda key:hashlib.sha256(("A09-node/"+ident+"/"+key).encode()).hexdigest())
            assert o["span_ids"]==perm and d["bodies"]==[by_id[n]["text_sp"] for n in perm]
            heads=[]
            for n in perm:
                objspan=by_id[n]
                h=[p["text"].strip() for p in objspan["parent_titles"] if p.get("text")]
                if objspan["title"] and objspan["title"].strip() not in h:h.append(objspan["title"].strip())
                heads.append(" ".join(h))
            assert heads==d["headings"]
            positions={key:i for i,key in enumerate(perm)}
            dialogs={a["dial_id"]:a for a in talk[domain][k]}
            items=[]
            for qn,(dial,index) in enumerate(o["turns"]):
                turns=dialogs[dial]["turns"]
                assert turns[index]["role"]=="user" and turns[index+1]["role"]=="agent"
                prev=next(v["utterance"] for v in reversed(turns[:index]) if v["role"]=="user")
                cur=turns[index]["utterance"]
                assert [cur,prev]==d["queries"][qn]
                pair=normal(cur),normal(prev)
                assert pair not in pastqs
                queries.add(pair)
                refs={v["sp_id"] for v in turns[index+1]["references"] if v["label"].lower() in ("solution","precondition")}
                gold=sorted(positions[str(v)] for v in refs)
                assert gold==y["gold"][qn] and (len(pair[0].split())<=8)==y["short"][qn]
                for z in gold:
                    p=normal(d["bodies"][z]);assert p not in pastnodes
                    if len(p.split())>=12 and p not in verified:
                        ns.clear(grams(p));verified.add(p)
                items.append((gold,len(pair[0].split())<=8))
            newnodes.update(map(normal,d["bodies"]))
            block[d["id"]]=(len(perm),items)
        for t in newnodes-pastnodes:
            if len(t.split())>=12:ns.insert(grams(t))
        pastnodes.update(newnodes);pastqs.update(queries)
        receipt=j("acquisition/"+s+"_receipt.json")
        assert len(block)==receipt["documents"] and sum(len(l) for _,l in block.values())==receipt["questions"]
        checked[s]=block
    return checked

def metrics(stage,truth):
    result=j("results/"+stage+".json")
    methods=list(result["subsets"]["all"]["metrics"])
    cube=defaultdict(list)
    scored=0
    for seed in (4421,4591,4759,4931,5101):
        grouped=defaultdict(dict)
        for d in rows("predictions/"+stage+"/"+str(seed)+".jsonl.gz"):
            n,questions=truth[d["id"]]
            arr=np.array([d["orders"][m] for m in methods])
            assert np.all(np.sort(arr,axis=2)==np.arange(n)) and arr.shape[1]==len(questions)
            bysub=defaultdict(list)
            for qi,(g,short) in enumerate(questions):
                scores=[]
                for mat in arr:
                    positive=np.flatnonzero(np.isin(mat[qi],g))+1
                    scores.append([(np.arange(1,len(g)+1)/positive).mean(),positive[0]==1,(positive<=3).mean(),1/positive[0]])
                bysub["all"].append(scores)
                if n>=40:bysub["large"].append(scores)
                if short:bysub["short"].append(scores)
            for s,v in bysub.items():grouped[s][d["id"]]=np.mean(v,axis=0)
            scored+=len(questions)*len(methods)
        for s,v in grouped.items():cube[s].append(np.stack([v[k] for k in sorted(v)]))
    err=0.
    for s,v in cube.items():
        a=np.stack(v)
        ref=result["subsets"][s]
        m=a.mean(axis=(0,1))
        primary=a[:,:,:,0]
        deltas=primary[:,:,methods.index("r2")][:,:,None]-primary
        dd=deltas.mean(axis=0)
        rng=np.random.default_rng(90112026)
        picks=rng.integers(0,len(dd),size=(10000,len(dd)))
        ints=np.quantile(dd[picks].mean(axis=1),[.025,.975],axis=0)
        for i,method in enumerate(methods):
            exp=np.array([ref["metrics"][method][k] for k in ("map","top1","recall3","mrr")])
            err=max(err,float(abs(m[i]-exp).max()))
            if method!="r2":
                gap=ref["comparisons"][method]
                err=max(err,abs(dd[:,i].mean()-gap["delta"]),float(abs(ints[:,i]-gap["ci95"]).max()),
                        float(abs(deltas[:,:,i].mean(axis=1)-gap["seeds"]).max()))
    assert err<1e-10
    return {"rankings":scored,"max_error":err}
def cpu(s):
    sys.path.insert(0,str(D/"source"))
    from response import Encoder,feature_set,prepare,scores
    class CPU:
        def directional(self,k,w):
            m=k@w
            return m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-9)
    with np.load(D/"weights/idf.npz",allow_pickle=False) as f:idf=f["idf"]
    e=Encoder(rows("weights/lexicon.jsonl.gz")[0],idf)
    docs=rows("data/"+s+"/text.jsonl.gz")
    prepared=[prepare(d,e) for d in docs]
    complete=first=n=0
    for seed in (4421,4591,4759,4931,5101):
        conf=j("weights/"+str(seed)+".json")
        with np.load(D/("weights/"+str(seed)+".npz"),allow_pickle=False) as f:mat=f["mapping"]
        anchors=e.encode(conf["utterance_anchors"])
        for pre,row in zip(prepared,rows("predictions/"+s+"/"+str(seed)+".jsonl.gz"),strict=True):
            fitted=scores(feature_set(pre,anchors,mat,CPU()),conf["params"])
            for a,v in fitted.items():
                saved=np.array(row["orders"][a]);actual=np.argsort(-v,axis=1,kind="stable")
                complete+=int(np.all(actual==saved,axis=1).sum());first+=int((actual[:,0]==saved[:,0]).sum());n+=len(v)
    return {"rankings":n,"full_identical":complete,"top1_identical":first}
def main():
    manifest=j("manifest.json")["files"]
    assert all(sha(D/k)==h for k,h in manifest.items())
    decision=j("decision.json")
    train=j("weights/seal.json")
    assert not train["access"]["denied"] and not any(v.startswith(("acquisition/","data/dev/","data/confirm")) for v in train["access"]["opened"])
    for s in decision["gates"]:
        seal=j("predictions/"+s+"/seal.json")
        assert seal["utc"]<j("results/"+s+".json")["utc"] and not seal["access"]["denied"]
        assert not any(v.endswith("/gold.jsonl.gz") for v in seal["access"]["opened"])
    if not decision["confirmation_opened"]:assert not any(k.startswith(("acquisition/packages/confirm","data/confirm","predictions/confirm")) for k in manifest)
    subset=verify_source(["bank","readout",*decision["gates"]])
    record={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"manifest_files":len(manifest),
      "source_checks":{k:{"documents":len(v),"questions":sum(len(t) for n,t in v.values())} for k,v in subset.items()},
      "metric_replay":{s:metrics(s,subset[s]) for s in decision["gates"]},"cpu_replay":{s:cpu(s) for s in decision["gates"]},
      "max_projected_gradient":max(z["max_projected_gradient"] for z in train["per_seed"]),
      "confirmation_opened":decision["confirmation_opened"]}
    with (D/"desktop_verification.json").open("x",encoding="utf8") as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
if __name__=="__main__":main()
