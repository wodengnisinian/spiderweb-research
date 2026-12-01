from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from io_tools import R, STAGES, read, save, sha, utc

def call(name,script,args=()):
    out=R/"logs"/(name+".log")
    out.parent.mkdir(exist_ok=True)
    print(utc(),"start",name,flush=True)
    with out.open("xb") as f:
        rc=subprocess.run([sys.executable,"-I","-B","-u",str(R/script),*args],cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=5400).returncode
    print("\n".join(out.read_text(encoding="utf8",errors="replace").splitlines()[-7:]),flush=True)
    if rc:
        raise RuntimeError(name+" exited "+str(rc))
    print(utc(),"end",name,flush=True)

def collect(s):
    call("acquire_"+s,"source/select_papers.py",[s])

def rank(s):
    call("rank_"+s,"source/fit_rank.py",["rank",s])

def assess(s):
    call("assess_"+s,"source/assess.py",[s])

def run():
    freeze=read(R/"commitment.json")
    assert all(sha(R/n)==v for n,v in freeze["files"].items())
    call("numeric","source/fit_rank.py",["check"])
    for s in STAGES[:2]:
        collect(s)
    call("train","source/fit_rank.py",["train"])
    collect("dev")
    rank("dev")
    assess("dev")
    stages=["dev"]
    if read(R/"results/dev.json")["gate"]["pass"]:
        call("download_test","acquisition/fetch.py",["test"])
        for s in STAGES[3:]:
            collect(s)
        for s in STAGES[3:]:
            rank(s)
        for s in STAGES[3:]:
            assess(s)
            stages.append(s)
    decisions={s:read(R/("results/"+s+".json"))["gate"]["pass"] for s in stages}
    save(R/"decision.json",{"decisions":decisions,"confirmation_opened":len(stages)==3,"all_gates":len(stages)==3 and all(decisions.values()),
                            "utc":utc(),"commitment_sha256":sha(R/"commitment.json")})
    files={f.relative_to(R).as_posix():sha(f) for f in sorted(R.rglob("*")) if f.is_file() and not (f.parent==R and f.suffix in (".log",".exit"))}
    save(R/"manifest.json",{"utc":utc(),"files":files})
    print("sealed",decisions,len(files),flush=True)

if __name__=="__main__":
    run()
