import gzip
import hashlib
import json
from pathlib import Path

r=Path(__file__).resolve().parents[1]
a=r/"acquisition"
def raw(which,field):
    b=gzip.decompress((a/"members"/(which+".json.gz")).read_bytes())
    assert hashlib.sha256(b).hexdigest()==json.loads((a/"source.json").read_text(encoding="utf8"))["members"][which]["sha256"]
    return json.loads(b)[field]
docs=raw("docs","doc_data")
talk=raw("dialogue","dial_data")
parts={k:[] for k in ("bank","readout","dev","confirm_dmv","confirm_student")}
for domain,collection in talk.items():
    for k,dialogues in collection.items():
        if domain in ("ssa","va"):
            n=int(hashlib.sha256(("A09-stage/"+domain+"/"+k).encode()).hexdigest(),16)%100
            stage="bank" if n<56 else "readout" if n<75 else "dev"
        else:
            stage={"dmv":"confirm_dmv","studentaid":"confirm_student"}[domain]
        parts[stage].append({"domain":domain,"key":k,"document":docs[domain][k],"dialogues":dialogues})
out=a/"packages"
out.mkdir(exist_ok=True)
rec={}
for s,items in parts.items():
    b=json.dumps(items,ensure_ascii=False,separators=(",",":")).encode()
    packed=gzip.compress(b,compresslevel=6,mtime=0)
    p=out/(s+".json.gz")
    if p.exists():assert p.read_bytes()==packed
    else:p.write_bytes(packed)
    rec[s]={"documents_before_filter":len(items),"compressed_sha256":hashlib.sha256(packed).hexdigest(),"raw_sha256":hashlib.sha256(b).hexdigest()}
with (a/"package_hashes.json").open("x",encoding="utf8") as f:json.dump(rec,f,indent=2)
print({s:v["documents_before_filter"] for s,v in rec.items()})
