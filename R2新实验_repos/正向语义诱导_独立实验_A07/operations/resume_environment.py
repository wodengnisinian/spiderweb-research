from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"source"))
from common import ROOT, STAGES, digest, get, put, utc
from pipeline import launch, collect, rank, assess

assert root == ROOT
for name, sha in get(root/"preanalysis_commitment.json")["sha256"].items():
    assert digest(root/name)==sha
assert not (root/"data/dev").exists() and not (root/"predictions").exists()
assert not (root/"checkpoints/seal.json").exists()
partial = root/"checkpoints"
assert sorted(p.name for p in partial.iterdir()) == ["shared.npz","vocabulary.jsonl.gz"]
artifact = root/"attempts/before_threadpool_prewarm/checkpoints"
artifact.parent.mkdir(parents=True,exist_ok=False)
assert partial.resolve().parent==root and artifact.resolve().is_relative_to(root)
partial.rename(artifact)
put(artifact.parent/"record.json",{"utc":utc(),"training_failure":"threadpoolctl attempted system library discovery after guard installation",
    "action":"resolve runtime threadpool before entering unchanged fit function; rerun same predetermined seeds on same training split",
    "original_fit_log":digest(root/"logs/fit.log"),"unopened":["dev","confirm_a","confirm_b"],
    "partial_files":{f.name:digest(f) for f in artifact.iterdir()},
    "amended_code":{p.name:digest(p) for p in sorted((root/"operations").glob("*.py"))},
    "original_commitment":digest(root/"preanalysis_commitment.json")})
launch("fit_runtime_initialized","../operations/runtime_bootstrap.py",[])
collect("dev")
rank("dev")
assess("dev")
phases = ["dev"]
if get(root/"results/dev.json")["gate"]["pass"]:
    for stage in STAGES[4:]:
        collect(stage)
    for stage in STAGES[4:]:
        rank(stage)
    for stage in STAGES[4:]:
        assess(stage)
        phases.append(stage)
decisions = {s:get(root/("results/"+s+".json"))["gate"]["pass"] for s in phases}
put(root/"decision.json",{"utc":utc(),"decisions":decisions,"confirmation_opened":len(phases)==3,
             "goal_supported_in_round":all(decisions.values()) and len(phases)==3,
             "preregistration_sha256":digest(root/"preanalysis_commitment.json"),
             "execution_amendment":"attempts/before_threadpool_prewarm/record.json"})
manifest = {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not (p.parent==root and p.suffix in (".log",".exit"))}
put(root/"manifest.json",{"utc":utc(),"files":manifest})
print("sealed",decisions,len(manifest),flush=True)
