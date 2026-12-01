"""Package author material by blind trial/article identity. Never grade held-out prompts."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,datetime,gzip,hashlib,io,json,re,sys,tarfile
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/"source"))
from text_units import digest,lf,plain,tokens
from signatures import Index,shingles
A=R/"acquisition"
def dump(p,data):
    with p.open("x",encoding="utf8") as f:json.dump(data,f,ensure_ascii=False,indent=2)
with tarfile.open(A/"raw/v2.0.tar.gz") as t:
    def readcsv(name):
        with io.TextIOWrapper(t.extractfile(name),encoding="utf-8-sig") as f:return list(csv.DictReader(f))
    official={}
    for phase,filename in (("train","train"),("dev","validation"),("confirm_early","ev1_test"),("confirm_late","ev2_test")):
        for article in t.extractfile("splits/"+filename+"_article_ids.txt").read().decode("utf-8-sig").split():
            assert article not in official
            official[article]=phase
    readme=t.extractfile("README.md").read().decode("utf-8-sig")
    bad=set(re.findall(r"\b\d+\b",readme.split("### Incorrect:")[-1]))
    ann=defaultdict(list)
    for row in readcsv("annotations_merged.csv"):
        q=row["PromptID"]
        if q in bad:continue
        fields=("Valid Label","Valid Reasoning","Annotations","Evidence Start","Evidence End")
        ann[(row["PMCID"],q)].append({k:row[k] for k in fields})
    prompts=defaultdict(list)
    for row in readcsv("prompts_merged.csv"):
        mid,q=row["PMCID"],row["PromptID"]
        role=[row[k].strip() for k in ("Intervention","Comparator","Outcome")]
        if q in bad or not all(plain(k) for k in role) or mid not in official:continue
        prompts[mid].append({"prompt":q,"fields":role,"judgments":ann.get((mid,q),[])})
    text={}
    for member in t.getmembers():
        m=re.fullmatch(r"txt_files/PMC(\d+)\.txt",member.name)
        if m and m[1] in prompts:
            text[m[1]]=lf(t.extractfile(member).read().decode("utf-8-sig"))
parents={mid:mid for mid in text}
def group(k):
    while k!=parents[k]:
        parents[k]=parents[parents[k]];k=parents[k]
    return k
def join(a,b):
    a,b=group(a),group(b)
    if a!=b:parents[max(a,b)]=min(a,b)
idx=Index(80)
previous={}
tallies=Counter()
for mid,body in sorted(text.items()):
    w=tokens(body)
    lines=[l.strip() for l in body.splitlines() if l.strip()]
    first=lines[0] if lines else ""
    if len(tokens(first))<5 and len(lines)>1:first=lines[1]
    markers=[("text",digest(" ".join(w)))]
    if len(tokens(first))>=5:markers.append(("title",plain(first)))
    regs=re.findall(r"\b(?:NCT[\s-]*\d{8}|ISRCTN[\s-]*\d{8}|ACTRN[\s-]*\d{14})\b",body[:40000],re.I)
    markers.extend(("registry",re.sub(r"[\s-]","",s.upper())) for s in set(regs))
    for marker in markers:
        if marker in previous:
            join(mid,previous[marker]);tallies[marker[0]]+=1
        else:previous[marker]=mid
    sg=shingles(w)
    for other in idx.matches(sg):
        join(mid,other);tallies["near_fulltext"]+=1
    idx.add(sg,mid)
families=defaultdict(list)
for mid in text:families[group(mid)].append(mid)
dest=A/"packages"
dest.mkdir(exist_ok=True)
phase_items=defaultdict(list)
cross=Counter()
for parent,ids in sorted(families.items()):
    stages={official[k] for k in ids}
    if len(stages)>1:
        for j in stages:cross[j]+=sum(official[k]==j for k in ids)
        continue
    phase=next(iter(stages))
    g=digest("A10-family/"+",".join(sorted(ids)))
    if phase=="train":phase="bank" if int(digest("A10-fit/"+g),16)%100<78 else "readout"
    mid=min(ids,key=lambda k:digest("A10-representative/"+k))
    phase_items[phase].append({"article":mid,"family":g,"article_text":text[mid],"prompts":prompts[mid]})
summary={}
for phase,items in phase_items.items():
    items.sort(key=lambda d:digest("A10-sequence/"+d["article"]))
    path=dest/(phase+".jsonl.gz")
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw,mode="wb",mtime=0,compresslevel=5) as f:
            for item in items:f.write((json.dumps(item,ensure_ascii=False,separators=(",",":"))+"\n").encode())
    def has_pair(item):
        group_out=defaultdict(set)
        for v in item["prompts"]:
            a,b,c=map(plain,v["fields"]);group_out[(a,b)].add(c)
        return any(len(o)>1 for o in group_out.values())
    summary[phase]={"articles":len(items),"articles_with_field_pairs":sum(has_pair(x) for x in items),
                    "compressed_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size}
dump(A/"blind_inventory.json",{"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"sources":summary,
    "articles_considered":len(text),"author_flagged_prompt_ids":len(bad),"cross_stage_articles_removed":dict(cross),
    "within_stage_nonrepresentatives_removed":len(text)-sum(cross.values())-sum(len(v) for v in phase_items.values()),
    "identity_matches":dict(tallies),"case_definition_sha256":hashlib.sha256((A/"case_definition.md").read_bytes()).hexdigest()})
print({k:(v["articles"],v["articles_with_field_pairs"],v["bytes"]) for k,v in summary.items()},dict(cross))
