"""Registration metadata and training-only offset diagnostics. Never emits article text."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import csv,io,json,re,tarfile
a=Path(__file__).resolve().parent
def norm(x):return " ".join(re.findall(r"[a-z0-9]+",x.lower()))
with tarfile.open(a/"raw/v2.0.tar.gz") as t:
    names=t.getnames()
    print("README",t.extractfile("README.md").read().decode("utf-8-sig")[:1100])
    print("text variants",Counter(re.sub(r"\d+","N",n.rsplit("/",1)[-1]) for n in names if n.startswith("txt_files/")).most_common(8))
    splits={s:set(t.extractfile("splits/ev2_"+s+"_article_ids.txt").read().decode("utf-8-sig").split()) for s in ("train","validation","test")}
    print("split counts",{s:len(v) for s,v in splits.items()},[(s,u,len(splits[s]&splits[u])) for s,u in combinations(splits,2)])
    def csvrows(n):
        with io.TextIOWrapper(t.extractfile(n),encoding="utf-8-sig") as f:return list(csv.DictReader(f))
    pr=csvrows("prompts_merged.csv")
    train=[v for v in csvrows("annotations_merged.csv") if v["PMCID"] in splits["train"]]
    print("train flag forms",Counter((v["Valid Label"],v["Valid Reasoning"]) for v in train).most_common())
    subset=sorted(train,key=lambda v:sha256(("A10-offset-intake"+v["PromptID"]+v["UserID"]).encode()).hexdigest())[:400]
    ids={a["PMCID"] for a in subset}
    cache={}
    for member in t.getmembers():
        mid=re.fullmatch(r"txt_files/PMC(\d+)\.txt",member.name)
        if mid and mid[1] in ids:
            cache[mid[1]]=t.extractfile(member).read().decode("utf-8-sig")
    m=Counter()
    for y in subset:
        tx=cache.get(y["PMCID"],"")
        qt=y["Annotations"]
        try:i,j=int(y["Evidence Start"]),int(y["Evidence End"])
        except ValueError:continue
        m["annot"]=m["annot"]+1
        if i>=0:m["nonnegative"]+=1
        if tx[i:j]==qt:m["exact"]+=1
        if norm(tx[i:j])==norm(qt):m["normalized"]+=1
        if norm(tx[i:j+1])==norm(qt):m["end_inclusive"]+=1
        if qt and qt in tx:m["quote_found"]+=1
    def texture(tx):
        return [len(tx),len(tx.splitlines()),sum(len(q.strip())>0 for q in tx.splitlines()),len(re.findall(r"[.!?]\s+",tx))]
    print("training offset counts",dict(m),"text shape",list(map(texture,list(cache.values())[:6])))
    census={}
    for stage,ids in splits.items():
        questions=defaultdict(set)
        for row in pr:
            if row["PMCID"] in ids:questions[row["PMCID"]].add(tuple(norm(row[k]) for k in ("Intervention","Comparator","Outcome")))
        per=[sum(x[:2]==y[:2] and x[2]!=y[2] for x,y in combinations(qq,2)) for qq in questions.values()]
        census[stage]={"author_ids":len(ids),"articles_with_fields":len(questions),"pairs_fields_only":sum(per),"articles_with_pairs":sum(v>0 for v in per)}
    print("field-only census",census)
with (a/"intake_counts.json").open("x",encoding="utf8") as f:json.dump({"source_field_counts":census,"training_offset_sample":dict(m),
    "scope":"No held-out annotation values evaluated. Pair counts depend only on the author question fields."},f,indent=2)
