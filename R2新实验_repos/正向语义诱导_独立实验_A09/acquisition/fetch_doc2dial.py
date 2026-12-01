from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import datetime
import gzip
import io
import json
import urllib.request

a=Path(__file__).resolve().parent
url="https://doc2dial.github.io/file/doc2dial_v1.0.1.zip"
req=urllib.request.Request(url,headers={"User-Agent":"Private reproduction with original public Doc2Dial v1.0.1"})
with urllib.request.urlopen(req,timeout=45) as f:
    raw=f.read(100_000_001)
assert len(raw)<100_000_001
p=a/"raw/doc2dial_v1.0.1.zip"
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():assert p.read_bytes()==raw
else:p.write_bytes(raw)
members={}
with ZipFile(io.BytesIO(raw)) as z:
    assert z.testzip() is None
    for family,suffix in (("docs","doc2dial_doc.json"),("dialogue","doc2dial_dial_train.json")):
        n=next(n for n in z.namelist() if n.rsplit("/",1)[-1]==suffix and "__MACOSX" not in n)
        b=z.read(n)
        dest=a/"members"/(family+".json.gz")
        dest.parent.mkdir(exist_ok=True)
        gz=gzip.compress(b,compresslevel=6,mtime=0)
        if dest.exists():assert dest.read_bytes()==gz
        else:dest.write_bytes(gz)
        members[family]={"member":n,"bytes":len(b),"sha256":sha256(b).hexdigest(),"gzip_sha256":sha256(gz).hexdigest()}
entry={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"url":url,"raw_bytes":len(raw),
       "raw_sha256":sha256(raw).hexdigest(),"members":members,"scope":"original training dialogues only, prospectively partitioned by source document"}
with (a/"source.json").open("x",encoding="utf8") as f:json.dump(entry,f,indent=2)
print(json.dumps(entry))
