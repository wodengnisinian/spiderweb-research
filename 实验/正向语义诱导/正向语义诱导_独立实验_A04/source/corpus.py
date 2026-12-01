"""Independently compile masked, single-source legal citation retrieval from official USLM."""
import collections,concurrent.futures,datetime,gzip,hashlib,io,itertools,json,os,re,subprocess,sys,time,unicodedata,urllib.parse,zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent.parent
SPLITS={"fit":(5,7,12,15,16,20,25,26,29,42,49),"dev":(11,19,23,30,38),
        "confirm_a":(2,22,31,43,47),"confirm_b":(8,28,33,40,51,54)}
CAP={"fit":240,"dev":70,"confirm_a":70,"confirm_b":70}
RELEASE="119-149";SALT="SpiderWeb-A04-USLM-20261130"
BLOCKS={"content","chapeau","continuation"}
SKIP={"notes","note","sourceCredit","sourceCredits","editorialNote","statutoryNote","quotedContent","toc","footnote","table","num","docPublicationDate","endnote"}
STOP=set("a an the for of in on by to with and it he she they is are be been or this that such shall may not as under upon any which from his its their those these with subsection paragraph section title chapter code".split())
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(data):return hashlib.sha256(data).hexdigest()
def h(t):return sha(t.encode("utf8"))
def normpath(s):
    return unicodedata.normalize("NFKC",urllib.parse.unquote(s or "")).translate(str.maketrans({"–":"-","—":"-","−":"-","‑":"-"})).strip().casefold()
def secid(s):
    m=re.match(r"^(/us/usc/t[0-9]+/s[^/#? ,;]+)(?:/|$)",normpath(s))
    return m[1] if m else None
def tag(el):return el.tag.rsplit("}",1)[-1]
def clean(s):
    s=unicodedata.normalize("NFKC",s)
    s=re.sub(r"https?://\S+|\b\d+\s+U\.?\s*S\.?\s*C\.?[\s\d\w()–-]{0,12}"," ",s,flags=re.I)
    s=re.sub(r"\b(?:sections?|chapters?|titles?|subsections?|paragraphs?)\s+(?:\(\w+\)|\d[\w–-]*(?:\(\w+\))*)"," ",s,flags=re.I)
    s=re.sub(r"§+\s*[\d\w()–-]+"," ",s);return re.sub(r"\s+"," ",s).strip()
def words(s):
    return tuple(w for w in re.findall(r"[a-z][a-z'-]*",s.casefold()) if len(w)>1 and w not in STOP)
def normsig(s):return h(" ".join(words(s)))
def text_and_refs(el):
    chunks=[];refs=[];ambiguous=False
    def visit(node):
        nonlocal ambiguous
        if node.text:chunks.append(node.text)
        for child in node:
            t=tag(child)
            if t=="ref":
                href=child.get("href","")
                if not href or any(k.lower() in ("endhref","to","range","hrefto") for k in child.attrib):ambiguous=True
                refs.append(href);chunks.append(" ")
            elif t not in SKIP:visit(child)
            if child.tail:chunks.append(child.tail)
    visit(el)
    return clean(" ".join(chunks)),refs,ambiguous
def section_info(sec):
    ident=secid(sec.get("identifier",""));title=""
    if not ident:return
    for child in sec:
        if tag(child)=="heading":title=text_and_refs(child)[0];break
    if re.match(r"^[\[\s]*(repealed|omitted|transferred|renumbered|reserved)\b",title,re.I):return
    content=[];asks=[]
    def walk(parent):
        for child in parent:
            t=tag(child)
            if t in BLOCKS:
                text,hrefs,bad=text_and_refs(child)
                if text:content.append(text)
                if hrefs and not bad and len(words(text))>=10:
                    targets=[secid(url) for url in hrefs]
                    if all(targets) and len(set(targets))==1 and targets[0]!=ident:
                        asks.append((text,targets[0],hrefs))
            elif t not in SKIP and t not in ("section","heading","ref"):walk(child)
    walk(sec)
    body=" ".join(content)
    if len(words(body))<15:return
    return ident,title,body,asks
def raw_title(num):
    directory=ROOT/"acquisition"/"raw";directory.mkdir(parents=True,exist_ok=True)
    file=directory/(f"usc{num:02d}@"+RELEASE+".zip")
    url=f"https://uscode.house.gov/download/releasepoints/us/pl/119/149/xml_usc{num:02d}@119-149.zip"
    if not file.exists():
        for attempt in range(3):
            dst=directory/(file.name+"."+str(time.time_ns())+".receiving")
            result=subprocess.run(["curl","-fsSL","--connect-timeout","12","--max-time","160","--output",str(dst),url],capture_output=True)
            try:
                if result.returncode:raise OSError(result.stderr.decode(errors="replace")[-200:])
                with zipfile.ZipFile(dst) as z:
                    if z.testzip() is not None:raise OSError("zip CRC failure")
                os.replace(dst,file);break
            except (OSError,zipfile.BadZipFile) as err:
                report=directory/(file.name+"_"+str(time.time_ns())+"_failure.json")
                with report.open("x",encoding="utf8") as f:json.dump({"utc":utc(),"url":url,"error":str(err),"attempt":attempt+1},f)
                if attempt==2:raise
                time.sleep(2)
    with zipfile.ZipFile(file) as z:
        xml=[x for x in z.namelist() if re.fullmatch(r"(?i)(?:.*/)?usc0*"+str(num)+r"\.xml",x)]
        assert len(xml)==1,(num,"XML count",xml)
        with z.open(xml[0]) as f:root=ET.parse(f).getroot()
    out={};total_sections=0
    for c in root.iter():
        cid=normpath(c.get("identifier",""))
        if tag(c)!="chapter" or not cid.startswith("/us/usc/t"+str(num)+"/") or "/note" in cid:continue
        ds={}
        for sec in c.iter():
            if tag(sec)!="section":continue
            row=section_info(sec)
            if row and row[0].startswith("/us/usc/t"+str(num)+"/"):ds[row[0]]=row
        total_sections+=len(ds)
        if 9<=len(ds)<=160:out[cid]=ds
    return num,out,{"title":num,"url":url,"zip_sha256":sha(file.read_bytes()),"release":RELEASE,"eligible_by_size":len(out),"substantive_sections":total_sections}
def dump(path,obj):
    with path.open("x",encoding="utf8") as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def readj(path):
    with path.open(encoding="utf8") as f:return json.load(f)
def make_doc(num,cid,ds,seen,counters):
    nodes={};local=set()
    for ident,(_,title,body,_) in sorted(ds.items(),key=lambda v:h(SALT+"/node/"+v[0])):
        digest=normsig(body)
        if digest in seen["body"] or digest in local:counters["repeated_body"]+=1;continue
        nodes[ident]=(title,body,digest);local.add(digest)
    if len(nodes)<9:return
    order=list(nodes);order.sort(key=lambda s:h(SALT+"/perm/"+s));pos={s:i for i,s in enumerate(order)}
    buf=collections.Counter();own={}
    for ident,(title,body,_) in nodes.items():
        w=words(title+" "+body);g={tuple(w[i:i+10]) for i in range(len(w)-9)};own[ident]=g;buf.update(g)
    asks=[];local_q=set()
    for source,(_,_,_,qrows) in ds.items():
        if source not in pos:continue
        for text,target,hrefs in qrows:
            if target not in pos:continue
            fingerprint=normsig(text)
            if fingerprint in seen["question"] or fingerprint in local_q:continue
            w=words(text);g={tuple(w[i:i+10]) for i in range(len(w)-9)}
            if any(buf[t]>int(t in own[source]) for t in g):counters["copied_10gram"]+=1;continue
            local_q.add(fingerprint)
            asks.append((h(SALT+"/q/"+source+fingerprint),text,pos[source],pos[target],fingerprint,hrefs))
    asks=sorted(asks)[:16]
    if len(asks)<3:return
    did=h(SALT+cid)[:24]
    doc={"id":did,"title_group":num,"nodes":[[nodes[s][0],nodes[s][1]] for s in order],
         "queries":[a[1] for a in asks],"source_mask":[a[2] for a in asks]}
    label={"id":did,"gold":[a[3] for a in asks]}
    provenance={"id":did,"chapter":cid,"section_ids":order,"links":[a[5] for a in asks],"source_section":[order[a[2]] for a in asks]}
    news={"body":{v[2] for v in nodes.values()},"question":{a[4] for a in asks},"section":set(order),"chapter":{cid}}
    for k,v in news.items():assert not(seen[k]&v)
    return doc,label,provenance,news
def collect(split):
    assert split in SPLITS
    ac=ROOT/"acquisition";ac.mkdir(exist_ok=True)
    if split=="fit":
        reg=ac/"registration.json"
        expected={"release":RELEASE,"protocol":sha((ROOT/"protocol.md").read_bytes()),"collector":sha(Path(__file__).read_bytes())}
        if reg.exists():
            old=readj(reg);assert all(old[k]==v for k,v in expected.items())
        else:dump(reg,dict(utc=utc(),**expected))
    else:
        assert (ROOT/"checkpoint_seal.json").exists()
        if split.startswith("confirm"):assert readj(ROOT/"development_decision.json")["open_confirmation"]
    dest=ROOT/"data"/split;assert not dest.exists()
    temp=ROOT/"data"/(split+"_pending_"+str(time.time_ns()));temp.mkdir(parents=True)
    seen={k:set() for k in ("body","question","chapter","section")}
    for earlier in list(SPLITS)[:list(SPLITS).index(split)]:
        with gzip.open(ac/(earlier+"_hashes.json.gz"),"rt",encoding="utf8") as f:past=json.load(f)
        for k in seen:seen[k].update(past[k])
    fresh={k:set() for k in seen};n_docs=0;questions=0;nodes=0;title_count=collections.Counter();counters=collections.Counter()
    pools={};receipts=[]
    # Parse one title at a time to bound the XML tree memory.
    for num in SPLITS[split]:
        n,ds,receipt=raw_title(num);receipts.append(receipt)
        pools[n]=iter(sorted(ds.items(),key=lambda item:h(SALT+"/chapter/"+item[0])))
        print(utc(),split,"parsed title",num,"eligible chapters by size",len(ds),flush=True)
    prov_file=ac/(split+"_manifest_"+str(time.time_ns())+".partial.gz")
    with (temp/"inputs.jsonl").open("x",encoding="utf8") as x,(temp/"labels.jsonl").open("x",encoding="utf8") as y,gzip.open(prov_file,"xt",encoding="utf8") as pr:
        while pools and n_docs<CAP[split]:
            for n in list(pools):
                for cid,ds in pools[n]:
                    example=make_doc(n,cid,ds,seen,counters)
                    if example is None:continue
                    d,l,p,new=example
                    for file,item in ((x,d),(y,l),(pr,p)):file.write(json.dumps(item,ensure_ascii=False,separators=(",",":"))+"\n")
                    for k in new:seen[k].update(new[k]);fresh[k].update(new[k])
                    n_docs+=1;questions+=len(l["gold"]);nodes+=len(d["nodes"]);title_count[n]+=1;break
                else:del pools[n]
                if n_docs==CAP[split]:break
    prov_file.rename(ac/(split+"_provenance.jsonl.gz"));temp.rename(dest)
    with gzip.open(ac/(split+"_hashes.json.gz"),"xt",encoding="utf8") as f:json.dump({k:sorted(v) for k,v in fresh.items()},f)
    record={"utc":utc(),"split":split,"documents":n_docs,"queries":questions,"sections":nodes,"by_title":title_count,"reasons":counters,
            "sources":receipts,"inputs":sha((dest/"inputs.jsonl").read_bytes()),"labels":sha((dest/"labels.jsonl").read_bytes())}
    dump(ac/(split+"_receipt.json"),record);print(utc(),split,n_docs,questions,nodes,flush=True)
if __name__=="__main__":collect(sys.argv[1])
