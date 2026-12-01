"""Pin the authors' release and keep the byte stream received over verified TLS."""
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import urllib.request

a=Path(__file__).resolve().parent
url="https://evidence-inference.ebm-nlp.com/v2.0.tar.gz"
a.joinpath("raw").mkdir(exist_ok=True)
p=a/"raw"/"v2.0.tar.gz"
if not p.exists():
    destination=p.with_name(p.name+".partial")
    req=urllib.request.Request(url,headers={"User-Agent":"Public research archive; verification of author release"})
    with urllib.request.urlopen(req,timeout=75) as response, destination.open("wb") as out:
        while block:=response.read(1<<20):
            out.write(block)
            if out.tell()>800_000_000:raise ValueError("unexpected release size")
    with tarfile.open(destination,mode="r:gz") as archive:
        assert any(m.name.endswith("prompts_merged.csv") for m in archive.getmembers())
    os.replace(destination,p)
def digest(file):
    with file.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
with tarfile.open(p,mode="r:gz") as archive:
    members=archive.getmembers()
    named=[(m.name,m.size) for m in members if m.isfile() and (m.name.endswith(".csv") or "/splits/" in m.name or "/split_" in m.name)]
    schema={}
    for m in members:
        if any(m.name.endswith(n) for n in ("prompts_merged.csv","annotations_merged.csv")) and not m.name.rsplit("/",1)[-1].startswith("._"):
            with io.TextIOWrapper(archive.extractfile(m),encoding="utf-8-sig") as f:
                schema[m.name]=next(csv.reader(f))
    paths=[m.name for m in members if m.isfile() and not m.name.rsplit("/",1)[-1].startswith("._")]
    tops={}
    for n in paths:
        prefix=n.rsplit("/",1)[0];tops[prefix]=tops.get(prefix,0)+1
receipt={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"url":url,"raw_sha256":digest(p),
         "bytes":p.stat().st_size,"top_directories":tops,"important_files":named,"headers":schema}
with (a/"source_register.json").open("x",encoding="utf8") as f:json.dump(receipt,f,indent=2)
print(json.dumps({k:v for k,v in receipt.items() if k!="important_files"})[:2800])
