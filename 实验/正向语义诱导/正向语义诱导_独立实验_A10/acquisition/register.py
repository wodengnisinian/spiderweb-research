from pathlib import Path
from hashlib import sha256
import datetime,json
r=Path(__file__).resolve().parents[1]
code=sorted((r/"source").glob("*.py"))+sorted((r/"acquisition").glob("*.py"))
for p in code:compile(p.read_bytes(),p.name,"exec")
files=code+[r/p for p in ("protocol.md","acquisition/case_definition.md","acquisition/source_register.json",
                         "acquisition/intake_counts.json","acquisition/blind_inventory.json","acquisition/training_feasibility.json")]
commit={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"files":{p.relative_to(r).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}}
with (r/"registration.json").open("x",encoding="utf8") as f:json.dump(commit,f,ensure_ascii=False,indent=2)
print(len(files),commit["utc"],sha256((r/"registration.json").read_bytes()).hexdigest())
