"""Official UK Parliament data acquisition for one prospective study."""
import collections,concurrent.futures,datetime,gzip,hashlib,html,json,math,os,re,subprocess,sys,time,urllib.parse
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
API="https://questions-statements-api.parliament.uk/api/writtenquestions/questions"
DATES={"fit":("2026-01-05","2026-02-26"),"dev":("2026-03-02","2026-03-19"),
       "confirm_1":("2026-04-13","2026-05-28"),"confirm_2":("2026-06-08","2026-07-23")}
STOP=set("a an and are as at be been by for from had has have he her his i in is it its of on or our she that the their these they this those to was we were which who with would you your his her what whether how into than will his".split())
SALT="A03/prospective/UK-House/2026-11-30"
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(blob):return hashlib.sha256(blob).hexdigest()
def key(text):return sha(text.encode("utf8"))
def jwrite(path,x):
    with path.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def clean(text,question):
    s=html.unescape(re.sub(r"<[^>]+>"," ",text or ""))
    s=re.sub(r"https?://\S+|\b[\w.+-]+@[\w.-]+\b"," ",s,flags=re.I)
    s=re.sub(r"\b(?:(?:UIN|(?:written\s+)?question(?:\s+(?:number|no\.?))?)\s*[:#]?\s*(?:HL)?\d+|HL\d{3,})\b"," ",s,flags=re.I)
    s=re.sub(r"\s+"," ",s).strip()
    if question:s=re.sub(r"^to ask [^,;?]{1,210},\s*","",s,flags=re.I)
    return s
def tokens(s):return [w for w in re.findall(r"[a-z][a-z0-9'-]*",s.lower()) if len(w)>1 and w not in STOP]
def date_list(group):
    a,b=map(datetime.date.fromisoformat,DATES[group]); out=[]
    while a<=b:
        if a.weekday()<4:out.append(a.isoformat())
        a+=datetime.timedelta(days=1)
    return out
def digest5(words):
    return {int.from_bytes(hashlib.blake2b(" ".join(words[i:i+5]).encode(),digest_size=8).digest(),"big") for i in range(len(words)-4)}
class NearIndex:
    def __init__(self):
        self.exact=set();self.post=collections.defaultdict(list);self.sets=[]
    @staticmethod
    def prefix(s):
        return sorted(s)[:len(s)-math.ceil(.85*len(s))+1]
    def add(self,t):
        self.exact.add(key(" ".join(t))); grams=digest5(t)
        if not grams:return
        for x in self.prefix(grams):self.post[x].append(len(self.sets))
        self.sets.append(grams)
    def hit(self,t):
        if key(" ".join(t)) in self.exact:return True
        g=digest5(t)
        if not g:return False
        candidates={i for x in self.prefix(g) for i in self.post.get(x,())}
        for i in candidates:
            older=self.sets[i]
            if min(len(g),len(older))>=.85*max(len(g),len(older)) and len(g&older)>=.85*len(g|older):return True
        return False
def get_page(day,skip):
    pars={"answeredWhenFrom":day,"answeredWhenTo":day,"house":"Commons","includeTotalResults":"true","take":100,"skip":skip}
    url=API+"?"+urllib.parse.urlencode(pars)
    directory=ROOT/"acquisition"/"raw"/day; directory.mkdir(parents=True,exist_ok=True)
    file=directory/(str(skip)+".json.gz")
    if file.exists():
        with gzip.open(file,"rb") as f:raw=f.read()
    else:
        for attempt in range(3):
            p=subprocess.run(["curl","-fsSL","--compressed","--connect-timeout","12","--max-time","70",url],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            try:
                if p.returncode:raise OSError(p.stderr.decode(errors="replace")[-200:])
                raw=p.stdout; data=json.loads(raw);assert isinstance(data["results"],list) and isinstance(data["totalResults"],int)
                break
            except (OSError,ValueError,KeyError,AssertionError) as error:
                jwrite(directory/(str(skip)+"_failure_"+str(time.time_ns())+".json"),{"utc":utc(),"attempt":attempt+1,"error":str(error)})
                if attempt==2:raise
                time.sleep(2)
        with gzip.open(file,"xb") as f:f.write(raw)
    data=json.loads(raw)
    return data,{"url":url,"raw_sha256":sha(raw),"bytes":len(raw)}
def day_records(day):
    data,rc=get_page(day,0); pages=[rc]; n=data["totalResults"]; rows=list(data["results"])
    while len(rows)<n:
        more,rec=get_page(day,len(rows));assert more["totalResults"]==n and more["results"],(day,"inconsistent page")
        pages.append(rec);rows.extend(more["results"])
    vals=[r["value"] for r in rows]
    assert len(vals)==len({v["id"] for v in vals})==n,(day,"incomplete or duplicate IDs")
    return day,vals,pages
def setup_prior(group):
    idx={"q":NearIndex(),"a":NearIndex()};ids=set()
    for prev in list(DATES)[:list(DATES).index(group)]:
        base=ROOT/"data"/prev
        with (base/"inputs.jsonl").open(encoding="utf8") as f:
            for l in f:
                d=json.loads(l)
                for q in d["questions"]:idx["q"].add(tokens(q))
                for a in d["nodes"]:idx["a"].add(tokens(a))
        with gzip.open(ROOT/"acquisition"/(prev+"_provenance.jsonl.gz"),"rt",encoding="utf8") as f:
            for l in f:ids.update(json.loads(l)["all_source_ids"])
    return idx,ids
def build(day,body,records,prior,oldids,cnt):
    nodes={}; qs=collections.defaultdict(list)
    for r in records:
        rid=r["id"];assert isinstance(rid,int) and rid not in oldids
        if r.get("isWithdrawn") or r.get("answerIsHolding") or r.get("answerIsCorrection") or r.get("dateAnswerCorrected") or r.get("attachmentCount"):
            cnt["status_or_attachment"]+=1;continue
        q=clean(r.get("questionText"),True);a=clean(r.get("answerText"),False)
        qa,aa=tokens(q),tokens(a)
        if len(qa)<6 or len(aa)<12 or (len(aa)<42 and re.search(r"i refer|refer(?:red)? .* answer|attached (?:document|table)|letter .* library",a,re.I)):
            cnt["short_or_reference_only"]+=1;continue
        if prior["a"].hit(aa):cnt["cross_split_answer"]+=1;continue
        af=key(" ".join(aa)); qf=key(" ".join(qa));nodes.setdefault(af,a)
        if prior["q"].hit(qa):cnt["cross_split_question"]+=1;continue
        qs[qf].append((q,af,rid))
    if len(nodes)<8:cnt["small_groups"]+=1;return
    ordered=sorted(nodes,key=lambda z:key(SALT+day+str(body)+z))
    pos={a:i for i,a in enumerate(ordered)}
    ten=set()
    for a in nodes.values():
        words=tokens(a);ten.update(tuple(words[i:i+10]) for i in range(len(words)-9))
    chosen=[]
    for fp,val in qs.items():
        if len({x[1] for x in val})!=1:cnt["ambiguous_question"]+=1;continue
        q,a,rid=min(val,key=lambda x:x[2]);ww=tokens(q)
        if any(tuple(ww[i:i+10]) in ten for i in range(len(ww)-9)):
            cnt["long_verbatim_overlap"]+=1;continue
        chosen.append((key(SALT+"/query/"+str(rid)),q,pos[a],rid))
    chosen=sorted(chosen)[:12]
    if len(chosen)<3:cnt["few_questions"]+=1;return
    did="pq-"+day+"-"+key(SALT+str(body))[:12]
    inputs={"id":did,"day":day,"nodes":[nodes[z] for z in ordered],"questions":[x[1] for x in chosen]}
    labels={"id":did,"gold":[x[2] for x in chosen]}
    provenance={"id":did,"day":day,"body":body,"question_source_ids":[x[3] for x in chosen],"all_source_ids":[r["id"] for r in records],
                "node_content_fingerprints":ordered}
    return inputs,labels,provenance
def collect(group):
    assert group in DATES
    ac=ROOT/"acquisition";ac.mkdir(exist_ok=True)
    if group=="fit":
        f=ac/"collection_registration.json"
        reg={"protocol":sha((ROOT/"protocol.md").read_bytes()),"collector":sha(Path(__file__).read_bytes()),"windows":DATES}
        if f.exists():
            old=json.loads(f.read_text(encoding="utf8"));assert old["collector"]==reg["collector"] and old["protocol"]==reg["protocol"]
        else:jwrite(f,dict(utc=utc(),**reg))
    else:
        assert (ROOT/"checkpoint_seal.json").is_file()
        if group.startswith("confirm"):
            assert json.loads((ROOT/"development_decision.json").read_text(encoding="utf8"))["open_confirmation"]
    dst=ROOT/"data"/group
    assert not dst.exists()
    pending=ROOT/"data"/(group+"_pending_"+str(time.time_ns()));pending.mkdir(parents=True)
    prior,oldids=setup_prior(group);cnt=collections.Counter();receipts=[]; kept_days=set(); totals=collections.Counter()
    ledger=ac/(group+"_provenance_"+str(time.time_ns())+".inprogress.gz")
    with (pending/"inputs.jsonl").open("x",encoding="utf8") as x,(pending/"labels.jsonl").open("x",encoding="utf8") as y,gzip.open(ledger,"xt",encoding="utf8") as z,concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for day,items,pages in pool.map(day_records,date_list(group)):
            depts=collections.defaultdict(list);receipts.extend(pages)
            for r in items:
                assert str(r.get("dateAnswered",""))[:10]==day and r["house"]=="Commons"
                depts[r["answeringBodyId"]].append(r)
            totals["official_records"]+=len(items)
            for body,rows in sorted(depts.items()):
                result=build(day,body,rows,prior,oldids,cnt)
                if not result:continue
                doc,labels,prov=result;kept_days.add(day)
                for stream,obj in zip((x,y,z),(doc,labels,prov)):stream.write(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")
                totals["documents"]+=1;totals["questions"]+=len(doc["questions"]);totals["nodes"]+=len(doc["nodes"])
            print("acquired",group,day,"cumulative_docs",totals["documents"],flush=True)
    ledger.rename(ac/(group+"_provenance.jsonl.gz"));pending.rename(dst)
    jwrite(ac/(group+"_urls.json"),receipts)
    jwrite(ac/(group+"_receipt.json"),{"utc":utc(),"group":group,"totals":dict(totals),"dates":sorted(kept_days),"exclusions":dict(cnt),
           "inputs_sha256":sha((dst/"inputs.jsonl").read_bytes()),"labels_sha256":sha((dst/"labels.jsonl").read_bytes())})
if __name__=="__main__":collect(sys.argv[1])
