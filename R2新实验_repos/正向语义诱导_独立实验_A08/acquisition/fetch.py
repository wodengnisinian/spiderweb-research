from pathlib import Path
from hashlib import sha256
import datetime
import gzip
import io
import json
import os
import sys
import tarfile
import urllib.request

base = Path(__file__).resolve().parent
part = sys.argv[1]
assert part in ("train_dev","test")
if part=="test":
    assert json.loads((base.parent/"results/dev.json").read_text(encoding="utf8"))["gate"]["pass"]
archive = "qasper-train-dev-v0.3.tgz" if part=="train_dev" else "qasper-test-and-evaluator-v0.3.tgz"
requested = ("train","dev") if part=="train_dev" else ("test",)
url = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"+archive
req = urllib.request.Request(url,headers={"User-Agent":"Research archive of public QASPER release"})
(base/"raw").mkdir(parents=True,exist_ok=True)
with urllib.request.urlopen(req,timeout=50) as stream:
    raw = stream.read(110_000_001)
assert len(raw)<110_000_001
path = base/"raw"/archive
if path.exists(): assert path.read_bytes()==raw
else: path.write_bytes(raw)
items = {}
with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as tf:
    for s in requested:
        item = next(m for m in tf.getmembers() if m.isfile() and Path(m.name).name=="qasper-"+s+"-v0.3.json")
        b = tf.extractfile(item).read()
        packed = gzip.compress(b,compresslevel=6,mtime=0)
        p = base/"members"/(s+".json.gz")
        p.parent.mkdir(exist_ok=True)
        if p.exists():assert p.read_bytes()==packed
        else:p.write_bytes(packed)
        items[s]={"name":item.name,"bytes":len(b),"sha256":sha256(b).hexdigest(),"gzip_sha256":sha256(packed).hexdigest()}
record={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"url":url,"archive_sha256":sha256(raw).hexdigest(),
        "archive_bytes":len(raw),"members":items,"authors":"P. Dasigi et al. (NAACL 2021)","data_license":"CC BY 4.0"}
with (base/(part+"_source.json")).open("x",encoding="utf8") as f:json.dump(record,f,indent=2)
print(json.dumps(record))
