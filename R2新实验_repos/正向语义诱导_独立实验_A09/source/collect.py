from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from library import R,STAGES,key,norm,now,read,readtab,sha,store,table,writetab

def shingles(s):
    w=s.split()
    return set(map(hash,zip(w,w[1:],w[2:],w[3:],w[4:])))
class Near:
    def __init__(self,t):
        self.t=t
        self.sets=[]
        self.post=defaultdict(list)
    def prefix(self,x):
        return sorted(x)[:len(x)+1-(self.t*len(x)+99)//100]
    def add(self,x):
        if x:
            for a in self.prefix(x):self.post[a].append(len(self.sets))
            self.sets.append(x)
    def has(self,x):
        for j in {j for a in self.prefix(x) for j in self.post.get(a,())}:
            b=self.sets[j]
            if 100*min(len(b),len(x))>=self.t*max(len(b),len(x)):
                n=len(b&x)
                if n*100>=self.t*(len(b)+len(x)-n):return True
        return False

def collect(s):
    assert (R/"protocol_seal.json").is_file()
    if s=="dev":assert (R/"weights/seal.json").is_file()
    if s.startswith("confirm"):assert read(R/"results/dev.json")["gate"]["pass"]
    pack=R/"acquisition/packages"/(s+".json.gz")
    assert sha(pack)==read(R/"acquisition/package_hashes.json")[s]["compressed_sha256"]
    with gzip.open(pack,"rt",encoding="utf8") as f: originals=json.load(f)
    ids,exact,nodes,qs=set(),set(),set(),set()
    di,ni=Near(80),Near(85)
    for prior in STAGES[:STAGES.index(s)]:
        for d,o in zip(readtab(table(prior,"text")),readtab(table(prior,"origin")),strict=True):
            ids.add(o["source_id"])
            exact.add(key(o["whole"]))
            di.add(shingles(o["whole"]))
            qs.update((norm(a),norm(b)) for a,b in d["queries"])
            for v in d["bodies"]:
                t=norm(v)
                if t not in nodes:
                    nodes.add(t)
                    if len(t.split())>=12:ni.add(shingles(t))
    counted=Counter()
    texts,labels,origins=[],[],[]
    cache={}
    for entry in sorted(originals,key=lambda a:key("A09-doc-order/"+a["domain"]+"/"+a["key"])):
        d=entry["document"]
        ident=entry["domain"]+"/"+entry["key"]
        whole=norm(d["doc_text"])
        sig=shingles(whole)
        if ident in ids or key(whole) in exact or di.has(sig):
            counted["repeated_doc"]+=1
            continue
        idslist=sorted((k for k,a in d["spans"].items() if norm(a["text_sp"])),key=lambda k:key("A09-node/"+ident+"/"+k))
        if len(idslist)<8:
            counted["too_few_nodes"]+=1
            continue
        body=[d["spans"][k]["text_sp"] for k in idslist]
        heads=[]
        for k in idslist:
            item=d["spans"][k]
            texts_here=[str(v["text"]).strip() for v in item["parent_titles"] if v.get("text")]
            if item["title"] and item["title"].strip() not in texts_here:texts_here.append(item["title"].strip())
            heads.append(" ".join(texts_here))
        ntext=[norm(b) for b in body]
        mult=Counter(ntext)
        inv={k:i for i,k in enumerate(idslist)}
        pairs={}
        for dialog in entry["dialogues"]:
            last=None
            ts=dialog["turns"]
            for i,turn in enumerate(ts):
                if turn["role"]!="user":continue
                prev,last=last,turn["utterance"]
                if prev is None or not norm(last) or not norm(prev) or i+1>=len(ts) or ts[i+1]["role"]!="agent":continue
                sigq=norm(last),norm(prev)
                refs=[str(v["sp_id"]) for v in ts[i+1]["references"] if v["label"].lower() in ("solution","precondition")]
                if not refs or any(k not in inv for k in refs):continue
                g=sorted({inv[k] for k in refs})
                if any(mult[ntext[j]]!=1 for j in g) or len(g)==len(idslist):
                    counted["ambiguous_gold"]+=1
                    continue
                if sigq in qs:
                    counted["cross_stage_query"]+=1
                    continue
                contaminated=False
                for j in g:
                    v=ntext[j]
                    if v not in cache:cache[v]=v in nodes or len(v.split())>=12 and ni.has(shingles(v))
                    contaminated|=cache[v]
                if contaminated:
                    counted["cross_stage_gold"]+=1
                    continue
                if sigq in pairs:
                    if pairs[sigq] and g!=pairs[sigq][2]:pairs[sigq]=None
                    continue
                pairs[sigq]=(last,prev,g,[dialog["dial_id"],i])
        keep=[v for k,v in sorted(pairs.items(),key=lambda a:key("A09-turn-selection/"+ident+"/"+str(a[0]))) if v][:32]
        if len(keep)<2:
            counted["too_few_turns"]+=1
            continue
        opaque=key("A09-id/"+ident)[:24]
        texts.append({"id":opaque,"bodies":body,"headings":heads,"queries":[[v[0],v[1]] for v in keep]})
        labels.append({"id":opaque,"gold":[v[2] for v in keep],"short":[len(norm(v[0]).split())<=8 for v in keep]})
        origins.append({"id":opaque,"domain":entry["domain"],"key":entry["key"],"source_id":ident,"whole":whole,"span_ids":idslist,
                        "turns":[v[3] for v in keep]})
        ids.add(ident)
        exact.add(key(whole))
        di.add(sig)
    for n,v in (("text",texts),("gold",labels),("origin",origins)):writetab(table(s,n),v)
    receipt={"utc":now(),"stage":s,"documents":len(texts),"questions":sum(len(v["queries"]) for v in texts),
             "domains":dict(Counter(v["domain"] for v in origins)),"exclusions":dict(counted),
             "source":sha(pack),"files":{n:sha(table(s,n)) for n in ("text","gold","origin")}}
    store(R/"acquisition"/(s+"_receipt.json"),receipt)
    print(s,receipt["documents"],receipt["questions"],flush=True)
if __name__=="__main__":collect(sys.argv[1])
