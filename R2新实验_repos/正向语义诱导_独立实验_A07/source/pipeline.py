import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT, STAGES, digest, get, put, utc

def launch(label, file, args):
    logs = ROOT/"logs"
    logs.mkdir(exist_ok=True)
    path = logs/(label+".log")
    print(utc(),"start",label,flush=True)
    with path.open("xb") as out:
        p = subprocess.run([sys.executable,"-I","-B","-u",str(ROOT/"source"/file),*args],
                          cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,timeout=5400 if label=="fit" else 3600)
    tail = path.read_text(encoding="utf8",errors="replace").splitlines()[-8:]
    print("\n".join(tail),flush=True)
    if p.returncode:
        raise RuntimeError(f"{label} failed {p.returncode}")
    print(utc(),"end",label,flush=True)

def collect(s):
    launch("collect_"+s,"corpus.py",[s])

def rank(s):
    launch("predict_"+s,"worker.py",["predict",s])

def assess(s):
    launch("assess_"+s,"assessment.py",[s])

def run():
    pre = get(ROOT/"preanalysis_commitment.json")
    for name,expected in pre["sha256"].items():
        assert digest(ROOT/name)==expected,name
    launch("numerical","worker.py",["check"])
    for s in STAGES[:3]:
        collect(s)
    launch("fit","worker.py",["fit"])
    collect("dev")
    rank("dev")
    assess("dev")
    phases = ["dev"]
    if get(ROOT/"results/dev.json")["gate"]["pass"]:
        for s in STAGES[4:]:
            collect(s)
        for s in STAGES[4:]:
            rank(s)
        for s in STAGES[4:]:
            assess(s)
            phases.append(s)
    decisions = {s:get(ROOT/("results/"+s+".json"))["gate"]["pass"] for s in phases}
    put(ROOT/"decision.json",{"utc":utc(),"decisions":decisions,"confirmation_opened":"confirm_a" in phases,
                "goal_supported_in_round":all(decisions.values()) and len(phases)==3,
                "preregistration_sha256":digest(ROOT/"preanalysis_commitment.json")})
    manifest = {x.relative_to(ROOT).as_posix():digest(x) for x in sorted(ROOT.rglob("*"))
                if x.is_file() and not (x.parent==ROOT and x.suffix in (".log",".exit"))}
    put(ROOT/"manifest.json",{"utc":utc(),"files":manifest})
    print("sealed",decisions,"files",len(manifest),flush=True)

if __name__ == "__main__":
    run()
