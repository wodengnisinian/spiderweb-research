from pathlib import Path
import datetime
import hashlib
import itertools
import json

ctl=Path(__file__).resolve().parent
repo=ctl.parent
groups={}
info={}
for i in range(1,10):
    key=f"A{i:02d}"
    f=repo/("正向语义诱导_独立实验_"+key)/"manifest.json"
    b=f.read_bytes()
    files=json.loads(b)["files"]
    selected={n:h for n,h in files.items() if
        (n.startswith(("data/","samples/")) and n.split("/")[-1].split(".")[0] in ("inputs","visible","text")) or
        (n.startswith(("weights/","checkpoints/")) and n.endswith((".npz",".pt",".pth",".safetensors",".jsonl.gz")))}
    assert selected
    groups[key]=set(selected.values())
    info[key]={"manifest_sha256":hashlib.sha256(b).hexdigest(),"manifest_files":len(files),"selected":selected}
pairs={a+"|"+b:sorted(groups[a]&groups[b]) for a,b in itertools.combinations(groups,2)}
out={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"rounds":info,"pairs":pairs,
     "number_of_manifest_entries":sum(i["manifest_files"] for i in info.values()),
     "scope":"Compare existing whole-file hashes of model-visible tables and serialized weights across rounds without opening any earlier research data. Does not test generic language fragments or semantic similarity across corpora."}
with (ctl/"九轮输入与权重清单对照.json").open("x",encoding="utf8") as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(len(pairs),out["number_of_manifest_entries"],sum(len(v) for v in pairs.values()),sum(len(v["selected"]) for v in info.values()))
