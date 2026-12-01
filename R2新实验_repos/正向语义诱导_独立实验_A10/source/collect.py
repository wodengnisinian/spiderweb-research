import collections
import itertools
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from io_core import PHASES,R,iterrows,jsonout,now,read,sha,src,write_rows
from signatures import Index,shingles
from text_units import Locator,WORD,digest,plain,tokens

def types(fields,gold):
    grouped=collections.defaultdict(list)
    for j,(a,b,c) in enumerate(fields):grouped[(plain(a),plain(b))].append(j)
    pairs=[]
    for group in grouped.values():
        for i,j in itertools.combinations(group,2):
            if plain(fields[i][2])==plain(fields[j][2]):continue
            a,b=set(gold[i]),set(gold[j])
            typ="identical" if a==b else "nested" if a<=b or b<=a else "overlap" if a&b else "disjoint"
            pairs.append([i,j,typ])
    return pairs
def winlabel(text,bounds,span):
    a,b,n=bounds
    w=list(WORD.finditer(text[a:b]))
    if n<12:return [0,1,2]
    width=(n+1)//2
    starts=(0,(n-width)//2,n-width)
    out=[]
    for k,ix in enumerate(starts):
        ww=w[ix:ix+width]
        hits=sum(span[0]<=a+x.start()<span[1] for x in ww)
        # More than three matched words, or most of a small signed excerpt; labels stay in the training compartment.
        if hits>=3 and (hits>=.35*len(ww) or hits>=.35*len(tokens(text[span[0]:span[1]]))):out.append(k)
    return out
def collect(phase,mode):
    training_probe=mode=="feasibility"
    assert not training_probe or phase=="bank"
    if not training_probe:
        assert (R/"registration.json").is_file()
        if phase=="dev":assert (R/"weights/seal.json").is_file()
        if phase.startswith("confirm"):assert read(R/"results/dev.json")["gate"]["pass"]
    package=R/"acquisition/packages"/(phase+".jsonl.gz")
    assert sha(package)==read(R/"acquisition/blind_inventory.json")["sources"][phase]["compressed_sha256"]
    known=set();novels=set();near=Index(85)
    for p in PHASES[:PHASES.index(phase)]:
        for d in iterrows(src(p,"input")):
            if p in PHASES[:2]:novels.update(plain(q[2]) for q in d["fields"])
            for v in d["nodes"]:
                t=plain(v)
                if t in known:continue
                known.add(t)
                w=t.split()
                if len(w)>=15:near.add(shingles(w),0)
    cache={}
    counts=collections.Counter()
    pair_counts=collections.Counter()
    docs,qs,pairdocs,swdocs,largedocs=0,0,0,0,0
    inputs,labels,origins=[],[],[]
    for item in iterrows(package):
        if training_probe and int(digest("A10-offset-pilot/"+item["family"]),16)%8:continue
        text=item["article_text"];loc=Locator(text);units=loc.boundaries
        if len(units)<8:counts["small_document"]+=1;continue
        perm=sorted(range(len(units)),key=lambda i:digest("A10-nodes/"+item["article"]+"/"+str(i)))
        rev={v:j for j,v in enumerate(perm)}
        ns=[text[a:b] for a,b,k in units]
        merged={}
        for q in item["prompts"]:
            f=tuple(plain(v) for v in q["fields"])
            if f not in merged:merged[f]=[q["fields"],[],[]]
            merged[f][1].extend(q["judgments"]);merged[f][2].append(q["prompt"])
        fields,gold,wins,complete,origin=[],[],[],[],[]
        for f,(raw,judges,ids) in sorted(merged.items(),key=lambda v:digest("A10-query/"+str(v[0]))):
            marks=collections.defaultdict(set);citations=[];nvalid=0
            for judgment in judges:
                if any(judgment[n].strip().casefold() not in ("true","1","1.0") for n in ("Valid Label","Valid Reasoning")):continue
                nvalid+=1
                span,method=loc.locate(judgment);counts["annotation_"+method]+=1
                if not span:continue
                owned=loc.gold(span)
                if not owned:continue
                for i in owned:
                    marks[rev[i]].update(winlabel(text,units[i],span))
                citations.append([*span,method])
            if not marks:counts["no_verified_evidence"]+=1;continue
            dirty=False
            for j in marks:
                t=plain(ns[perm[j]])
                if t not in cache:
                    w=t.split()
                    cache[t]=t in known or bool(len(w)>=15 and known and near.matches(shingles(w),first=True))
                if cache[t]:dirty=True;break
            if dirty:counts["cross_stage_gold_node"]+=1;continue
            fields.append(raw);gold.append(sorted(marks))
            wins.append([[j,sorted(kk)] for j,kk in sorted(marks.items())])
            complete.append(len(citations)==nvalid)
            origin.append({"prompts":ids,"citations":citations})
        if not fields:continue
        pairs=types(fields,gold)
        pair_counts.update(p[2] for p in pairs)
        docs+=1;qs+=len(gold);pairdocs+=bool(pairs);swdocs+=any(p[2] in ("overlap","disjoint") for p in pairs)
        largedocs+=sum(any(units[perm[g]][2]>=12 for g in gs) for gs in gold)
        if training_probe:continue
        ident=digest("A10-document/"+item["article"])[:24]
        inputs.append({"id":ident,"nodes":[ns[i] for i in perm],"fields":fields})
        labels.append({"id":ident,"gold":gold,"windows":wins,"complete":complete,
                       "unseen":[plain(f[2]) not in novels for f in fields],"pairs":pairs})
        origins.append({"id":ident,"family":item["family"],"article":item["article"],
                        "offsets":[units[i][:2] for i in perm],"judgments":origin})
    report={"utc":now(),"stage":phase,"probe":training_probe,"documents":docs,"queries":qs,"documents_with_pairs":pairdocs,
            "documents_with_switches":swdocs,"pair_categories":dict(pair_counts),"queries_with_multiwindow_gold":largedocs,
            "counts":dict(counts),"input_package_sha":sha(package)}
    if training_probe:
        jsonout(R/"acquisition/training_feasibility.json",report)
    else:
        for n,v in (("input",inputs),("labels",labels),("origin",origins)):write_rows(src(phase,n),v)
        report["files"]={n:sha(src(phase,n)) for n in ("input","labels","origin")}
        jsonout(R/"acquisition"/(phase+"_receipt.json"),report)
    print({k:report[k] for k in ("stage","probe","documents","queries","documents_with_pairs","documents_with_switches","pair_categories","queries_with_multiwindow_gold")},flush=True)
if __name__=="__main__":collect(*sys.argv[1:])
