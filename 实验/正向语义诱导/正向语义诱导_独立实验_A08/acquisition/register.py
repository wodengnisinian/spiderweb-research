from pathlib import Path
from hashlib import sha256
import datetime
import json

r=Path(__file__).resolve().parents[1]
code=sorted((r/"source").glob("*.py"))+sorted((r/"acquisition").glob("*.py"))
for f in code:
    compile(f.read_bytes(),f.name,"exec")
files=code+[r/"protocol.md",r/"acquisition/train_dev_source.json"]
commit={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"round":"A08",
        "files":{f.relative_to(r).as_posix():sha256(f.read_bytes()).hexdigest() for f in files}}
with (r/"commitment.json").open("x",encoding="utf8") as f:json.dump(commit,f,ensure_ascii=False,indent=2)
print(commit["utc"],len(files),sha256((r/"commitment.json").read_bytes()).hexdigest())
