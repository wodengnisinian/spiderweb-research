from pathlib import Path
import datetime
import hashlib
import json
root=Path(__file__).resolve().parents[1]
src=sorted((root/"acquisition").glob("*.py"))+sorted((root/"source").glob("*.py"))
for f in src:compile(f.read_bytes(),f.name,"exec")
files=src+[root/f for f in ("protocol.md","acquisition/source.json","acquisition/package_hashes.json")]
out={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"files":{f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
with (root/"protocol_seal.json").open("x",encoding="utf8") as f:json.dump(out,f,indent=2)
print(out["utc"],len(files))
