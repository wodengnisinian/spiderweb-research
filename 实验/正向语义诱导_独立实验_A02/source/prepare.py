"""A02 independent official-source acquisition. This file is never imported by the model."""
import collections
import concurrent.futures
import datetime
import gzip
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
OFFICIAL="https://www.rfc-editor.org/api/v1/errata.json"
SALT="SpiderWeb/A02/2026-11-30/fresh-rfc-only"
GROUPS=("fit","confirm_1","confirm_2")
LIMITS={"fit":80,"confirm_1":40,"confirm_2":40}
FUN=set("a an and are as at be been by for from had has have he her his i in is it its of on or our she that the their these they this those to was we were which who with would you your".split())
HEAD=re.compile(r"^ {0,2}(\d+(?:\.\d+)*)(?:\.\s+|[ \t]+)(\S.*?)\s*$")
BAD_TITLE=re.compile(r"references|acknowledg|authors?.? address|copyright|intellectual property|table of contents|contributors",re.I)
def iso(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def key(value): return hashlib.sha256(value.encode("utf-8")).hexdigest()
def sig(s):
    return key(" ".join(s.lower().split()))
def js(path,value):
    with path.open("x",encoding="utf-8") as f: json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def readj(path):
    with path.open(encoding="utf-8") as f: return json.load(f)
def roll(rfc):
    q=int(key(SALT+"/allocation/"+str(rfc))[:16],16)%100
    return "fit" if q<50 else "confirm_1" if q<75 else "confirm_2"
def visible(s,quotes=False):
    s=html.unescape(str(s or ""))
    s=re.sub(r"<[^>\n]{1,160}>"," ",s)
    s=re.sub(r"https?://\S+|\b[^\s@]+@[^\s@]+\b"," ",s,flags=re.I)
    s=re.sub(r"\b(?:RFC\s*[- ]?\s*\d+|(?:sections?|sec\.?|subsections?|appendi(?:x|ces)|pages?|para(?:graph)?\.?)\s+[\dA-Z]+(?:\.[\dA-Z]+)*(?:\.[\dA-Z]+)*)\b"," ",s,flags=re.I)
    s=re.sub(r"\b(?:EID|errat(?:a|um)(?:\s+ID)?)\s*[-:#]?\s*\d+\b"," ",s,flags=re.I)
    if quotes:
        s=re.sub(r'["“][^"”\n]{1,400}["”]|[\x60][^\x60\n]{1,400}[\x60]'," ",s)
        s=re.sub(r"(?m)^\s*>.*$"," ",s)
    return re.sub(r"\s+"," ",s).strip()
def words(s):
    return [w for w in re.findall(r"[a-z][a-z0-9_-]*",s.lower()) if len(w)>1 and w not in FUN]
def rawwords(s):
    return re.findall(r"[a-z0-9]+",html.unescape(s).lower())
def shingles(seq,n):
    return set(zip(*(seq[i:] for i in range(n)))) if len(seq)>=n else set()
def get(url):
    if not url.startswith("https://www.rfc-editor.org/"): raise ValueError(url)
    cli=shutil.which("curl.exe") or shutil.which("curl")
    with tempfile.TemporaryDirectory(prefix="a02_http_") as directory:
        target=Path(directory)/"response.bin"
        last=""
        for attempt in range(3):
            p=subprocess.run([cli,"--fail","--silent","--show-error","--location","--compressed","--output",str(target),
                "--connect-timeout","12","--max-time","180" if url==OFFICIAL else "45","--user-agent","SpiderWeb-Evidence-Study/1.0",url],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            if not p.returncode:
                raw=target.read_bytes()
                if url!=OFFICIAL: return raw
                try: json.loads(raw); return raw
                except ValueError as problem: last=f"incomplete or invalid official JSON ({len(raw)} bytes), {problem}"
            else: last=p.stderr.decode("utf-8","replace")[-230:]
            time.sleep(1)
        raise OSError(last)
def parts(raw):
    lines=raw.decode("utf-8","replace").replace("\r","").replace("\f","\n").split("\n")
    lines=["" if re.match(r"^\s*RFC\s+\d+\b",l,re.I) or re.search(r"\[Page\s+\d+\]\s*$",l,re.I) else l for l in lines]
    heads=[]
    for i,l in enumerate(lines):
        m=HEAD.match(l)
        if not m: continue
        number,title=m.groups()
        if len(title)>125 or len(title.split())>16 or re.search(r"\.{2,}\s*\d+\s*$",title): continue
        heads.append((i,number,title))
    out={}
    for z,(i,num,title) in enumerate(heads):
        end=heads[z+1][0] if z+1<len(heads) else len(lines)
        body=" ".join(l.strip() for l in lines[i+1:end] if l.strip())
        if BAD_TITLE.search(title) or len(words(visible(body)))<16: continue
        out[num]=(title,body)
    return out
def download_doc(num):
    path=ROOT/"acquisition"/"raw"/(str(num)+".txt.gz")
    url=f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
    try:
        if path.exists():
            with gzip.open(path,"rb") as f: raw=f.read()
        else:
            raw=get(url)
            if b"<html" in raw[:1400].lower() or not raw.strip(): raise OSError("expected plain RFC text")
            with gzip.open(path,"xb") as f: f.write(raw)
        return num,raw,None
    except OSError as e: return num,None,str(e)
def rows_for(index):
    groups=collections.defaultdict(list)
    reasons=collections.Counter()
    for rec in index:
        if rec.get("errata_status_code","").casefold()!="verified": continue
        r=re.fullmatch(r"RFC0*(\d+)",str(rec.get("doc-id","")),re.I)
        sec=re.fullmatch(r"(?:section\s*)?(\d+(?:\.\d+)*)\.?",str(rec.get("section","")).strip(),re.I)
        if not (r and sec): reasons["missing_unique_numeric_section"]+=1; continue
        note=visible(rec.get("notes"),quotes=True)
        if len(words(note))<12: reasons["short_clean_note"]+=1; continue
        original=rawwords(rec.get("orig_text") or "")
        if len(original)<4: reasons["original_too_short_to_check"]+=1; continue
        num=int(r[1])
        groups[num].append((str(rec["errata_id"]),sec[1],note,original))
    return groups,reasons
def build_doc(num,raw,items,prior,reason):
    sections=parts(raw); kept={}
    seen_here=set()
    for section,(title,body) in sections.items():
        node=visible(title+". "+body)
        fingerprint=sig(visible(body))
        if fingerprint in prior["card"] or fingerprint in seen_here:
            reason["duplicate_section"]+=1; continue
        seen_here.add(fingerprint); kept[section]=(node,fingerprint)
    if len(kept)<8: reason["fewer_than_eight_nodes"]+=1; return None
    order=sorted(kept,key=lambda sec:key(SALT+f"/permutation/{num}/{sec}"))
    cards=[kept[s][0] for s in order]
    gram8=set()
    for card in cards: gram8.update(shingles(words(card),8))
    qs=[]; labels=[]; refs=[]; noteset=set()
    for eid,section,note,orig in sorted(items,key=lambda x:key(SALT+"/erratum/"+x[0])):
        if section not in kept: reason["missing_section"]+=1; continue
        n=min(8,len(orig))
        if not (shingles(orig,n) & shingles(rawwords(sections[section][1]),n)):
            reason["original_not_anchored"]+=1; continue
        if shingles(words(note),8) & gram8: reason["long_verbatim_overlap"]+=1; continue
        if sig(note) in prior["query"] or sig(note) in noteset: reason["duplicate_question"]+=1; continue
        qs.append(note); labels.append(order.index(section)); refs.append({"erratum_id":eid,"declared_section":section,"original_match_words":n})
        noteset.add(sig(note))
        if len(qs)==2: break
    if not qs: reason["no_eligible_question"]+=1;return None
    did="rfc-"+str(num)
    return {"id":did,"cards":cards,"questions":qs},{"id":did,"gold":labels},{"id":did,"source":f"https://www.rfc-editor.org/rfc/rfc{num}.txt",
            "sha256":hashlib.sha256(raw).hexdigest(),"errata":refs,"candidate_sections":order},[kept[s][1] for s in order],list(noteset)
def main(group):
    if group not in GROUPS: raise ValueError(group)
    acq=ROOT/"acquisition"
    if group=="fit":
        if acq.exists():
            assert (acq/"collection_registration.json").is_file() and not (acq/"official_receipt.json").exists() and not (ROOT/"data").exists()
            assert not list((acq/"raw").iterdir())
            receipt=acq/("transport_retry_"+str(time.time_ns())+".json")
        else:
            acq.mkdir(); (acq/"raw").mkdir(); receipt=acq/"collection_registration.json"
        js(receipt,{"utc":iso(),"collection_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "protocol_sha256":hashlib.sha256((ROOT/"protocol.md").read_bytes()).hexdigest(),"source":OFFICIAL,
           "hash_salt":SALT,"selection_limit":210,"cohort_targets":LIMITS})
        data=get(OFFICIAL)
        index=json.loads(data)
        with gzip.open(acq/"official_index.json.gz","xb") as f: f.write(data)
        js(acq/"official_receipt.json",{"utc":iso(),"url":OFFICIAL,"sha256":hashlib.sha256(data).hexdigest(),"records":len(index)})
    else:
        assert (ROOT/"checkpoint_seal.json").is_file()
        assert (acq/"fit_summary.json").is_file()
        if group=="confirm_2": assert (acq/"confirm_1_summary.json").is_file()
        with gzip.open(acq/"official_index.json.gz","rb") as f:index=json.load(f)
    groups,reasons=rows_for(index); del index
    prior={"card":set(),"query":set(),"rfc":set()}
    for prev in GROUPS[:GROUPS.index(group)]:
        lookup=readj(acq/(prev+"_fingerprints.json"))
        for kind,vals in lookup.items(): prior[kind].update(vals)
    local={"card":set(),"query":set(),"rfc":set()}
    nums=sorted([n for n in groups if roll(n)==group],key=lambda n:key(SALT+"/order/"+str(n)))[:210]
    dest=ROOT/"data"/group; dest.mkdir(parents=True,exist_ok=False)
    ledger=[]; n_doc=n_query=attempts=0
    with (dest/"inputs.jsonl").open("x",encoding="utf-8") as x,(dest/"labels.jsonl").open("x",encoding="utf-8") as y,concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(nums),4):
            for num,raw,err in pool.map(download_doc,nums[start:start+4]):
                if n_doc>=LIMITS[group]: break
                attempts+=1
                if err: reasons["fetch_failed"]+=1; ledger.append({"rfc":num,"network_error":err}); continue
                assert str(num) not in prior["rfc"]
                ex=build_doc(num,raw,groups[num],prior,reasons)
                if ex is None:continue
                rec,gold,prov,cards,qs=ex
                x.write(json.dumps(rec,ensure_ascii=False)+"\n");y.write(json.dumps(gold)+"\n")
                ledger.append(prov);n_doc+=1;n_query+=len(qs)
                for kind,vals in (("card",cards),("query",qs),("rfc",[str(num)])):
                    local[kind].update(vals);prior[kind].update(vals)
            if n_doc>=LIMITS[group]:break
    js(acq/(group+"_ledger.json"),ledger)
    js(acq/(group+"_fingerprints.json"),{k:sorted(v) for k,v in local.items()})
    summary={"utc":iso(),"documents":n_doc,"questions":n_query,"attempted":attempts,"eligible_rfc_in_index":sum(roll(n)==group for n in groups),
             "reasons":dict(reasons),"group":group,"max_candidates_sampled":210,"split_salt":SALT}
    js(acq/(group+"_summary.json"),summary)
    print(json.dumps({k:summary[k] for k in ("group","documents","questions","attempted","eligible_rfc_in_index")}),flush=True)
if __name__=="__main__": main(sys.argv[1])
