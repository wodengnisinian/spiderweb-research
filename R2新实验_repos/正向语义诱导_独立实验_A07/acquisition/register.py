from pathlib import Path
import datetime
import hashlib
import json

root = Path(__file__).resolve().parents[1]
paths = ["protocol.md","来源与许可.md","acquisition/source_register.json","acquisition/obtain_authors.py",
         "acquisition/register.py"] + [p.relative_to(root).as_posix() for p in sorted((root/"source").glob("*.py"))]
for name in paths:
    if name.endswith(".py"):
        compile((root/name).read_bytes(),name,"exec")
commit = {"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"round":"A07",
          "source":"fresh author ContractNLI release; official compressed members separately fingerprinted in source register",
          "sha256":{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in paths}}
with (root/"preanalysis_commitment.json").open("x",encoding="utf8") as out:
    json.dump(commit,out,ensure_ascii=False,indent=2)
print(commit["utc"],len(paths),hashlib.sha256((root/"preanalysis_commitment.json").read_bytes()).hexdigest())
